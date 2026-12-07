from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


LOG_MARKER = "inference_request_completed"

DIAGNOSTIC_FIELDS = (
    "provider",
    "worker_id",
    "streaming",
    "outcome",
    "admission_wait_ms",
    "routing_ms",
    "ttft_ms",
    "generation_ms",
    "inference_ms",
    "total_ms",
)

BENCHMARK_FIELDS = (
    "request_number",
    "request_id",
    "diagnostic_id",
    "status",
    "http_status",
    "latency_seconds",
    "ttft_seconds",
    "generation_seconds",
    "completion_tokens",
    "error",
)


def load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read JSON file '{path}': {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"JSON root in '{path}' must be an object.")

    return data


def load_diagnostic_events(
    log_path: Path,
) -> tuple[dict[str, list[dict[str, Any]]], int]:
    events: dict[str, list[dict[str, Any]]] = defaultdict(list)
    malformed_entries = 0

    try:
        lines = log_path.read_text(
            encoding="utf-8-sig",
            errors="replace",
        ).splitlines()
    except OSError as exc:
        raise ValueError(f"Unable to read gateway log '{log_path}': {exc}") from exc

    for line in lines:
        marker_index = line.find(LOG_MARKER)
        if marker_index < 0:
            continue

        json_start = line.find("{", marker_index + len(LOG_MARKER))
        if json_start < 0:
            malformed_entries += 1
            continue

        try:
            event = json.loads(line[json_start:])
        except json.JSONDecodeError:
            malformed_entries += 1
            continue

        if not isinstance(event, dict):
            malformed_entries += 1
            continue

        diagnostic_id = event.get("diagnostic_id")
        if not isinstance(diagnostic_id, str) or not diagnostic_id.strip():
            malformed_entries += 1
            continue

        events[diagnostic_id].append(event)

    return dict(events), malformed_entries


def _benchmark_fields(request: dict[str, Any]) -> dict[str, Any]:
    return {
        field: request.get(field)
        for field in BENCHMARK_FIELDS
    }


def correlate_requests(
    requests: list[dict[str, Any]],
    diagnostic_events: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    for request in requests:
        if not isinstance(request, dict):
            raise ValueError("Every benchmark request must be a JSON object.")

    benchmark_ids = [
        request["diagnostic_id"]
        for request in requests
        if isinstance(request.get("diagnostic_id"), str)
        and request["diagnostic_id"].strip()
    ]
    benchmark_id_counts = Counter(benchmark_ids)

    correlations = []
    status_counts = Counter()

    for request in requests:
        if not isinstance(request, dict):
            raise ValueError("Every benchmark request must be a JSON object.")

        diagnostic_id = request.get("diagnostic_id")

        if not isinstance(diagnostic_id, str) or not diagnostic_id.strip():
            status = "missing_diagnostic_id"
            event = None
        elif benchmark_id_counts[diagnostic_id] > 1:
            status = "duplicate_benchmark_diagnostic_id"
            event = None
        else:
            matches = diagnostic_events.get(diagnostic_id, [])

            if len(matches) == 0:
                status = "diagnostic_not_found"
                event = None
            elif len(matches) > 1:
                status = "duplicate_log_diagnostic_id"
                event = None
            else:
                status = "matched"
                event = {
                    field: matches[0].get(field)
                    for field in DIAGNOSTIC_FIELDS
                }

        status_counts[status] += 1

        benchmark_fields = _benchmark_fields(request)
        correlations.append({
            "status": status,
            "benchmark": benchmark_fields,
            "diagnostic": event,
            "performance_breakdown": (
                build_performance_breakdown(benchmark_fields, event)
                if status == "matched" and event is not None
                else None
            ),
        })

    return {
        "requests_total": len(requests),
        "matched": status_counts["matched"],
        "missing_diagnostic_id": status_counts["missing_diagnostic_id"],
        "diagnostic_not_found": status_counts["diagnostic_not_found"],
        "duplicate_benchmark_diagnostic_id": (
            status_counts["duplicate_benchmark_diagnostic_id"]
        ),
        "duplicate_log_diagnostic_id": (
            status_counts["duplicate_log_diagnostic_id"]
        ),
        "correlations": correlations,
    }


def _finite_number(value: Any) -> bool:
    import math

    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def build_performance_breakdown(
    benchmark: dict[str, Any],
    diagnostic: dict[str, Any],
) -> dict[str, Any]:
    invalid_measurements = []

    def read_number(source: dict[str, Any], field: str, label: str):
        value = source.get(field)

        if value is None:
            return None

        if not _finite_number(value) or value < 0:
            invalid_measurements.append(label)
            return None

        return float(value)

    client = {
        "latency_ms": read_number(
            benchmark, "latency_seconds", "client.latency_seconds"
        ),
        "ttft_ms": read_number(
            benchmark, "ttft_seconds", "client.ttft_seconds"
        ),
        "generation_ms": read_number(
            benchmark, "generation_seconds", "client.generation_seconds"
        ),
    }

    client = {
        key: value * 1000.0 if value is not None else None
        for key, value in client.items()
    }

    gateway = {
        field: read_number(diagnostic, field, f"gateway.{field}")
        for field in (
            "total_ms",
            "inference_ms",
            "admission_wait_ms",
            "routing_ms",
            "ttft_ms",
            "generation_ms",
        )
    }

    pre_inference_ms = None
    if (
        gateway["total_ms"] is not None
        and gateway["inference_ms"] is not None
    ):
        pre_inference_ms = (
            gateway["total_ms"] - gateway["inference_ms"]
        )

    uninstrumented_pre_inference_ms = None
    if (
        pre_inference_ms is not None
        and gateway["admission_wait_ms"] is not None
        and gateway["routing_ms"] is not None
    ):
        uninstrumented_pre_inference_ms = (
            pre_inference_ms
            - gateway["admission_wait_ms"]
            - gateway["routing_ms"]
        )

    streaming = diagnostic.get("streaming") is True

    boundary_deltas = {
        "latency_ms": (
            client["latency_ms"] - gateway["total_ms"]
            if client["latency_ms"] is not None
            and gateway["total_ms"] is not None
            else None
        ),
        "ttft_ms": (
            client["ttft_ms"] - gateway["ttft_ms"]
            if streaming
            and client["ttft_ms"] is not None
            and gateway["ttft_ms"] is not None
            else None
        ),
        "generation_ms": (
            client["generation_ms"] - gateway["generation_ms"]
            if streaming
            and client["generation_ms"] is not None
            and gateway["generation_ms"] is not None
            else None
        ),
    }

    timing_consistent = (
        pre_inference_ms is None
        or uninstrumented_pre_inference_ms is None
        or uninstrumented_pre_inference_ms >= -0.01
    )

    return {
        "measurement_mode": "streaming" if streaming else "non_streaming",
        "client": client,
        "gateway": gateway,
        "decomposition": {
            "pre_inference_ms": pre_inference_ms,
            "uninstrumented_pre_inference_ms": (
                uninstrumented_pre_inference_ms
            ),
        },
        "boundary_deltas": boundary_deltas,
        "quality": {
            "invalid_measurements": invalid_measurements,
            "timing_consistent": timing_consistent,
        },
    }



def summarize_performance(
    correlations: list[dict[str, Any]],
) -> dict[str, Any]:
    matched = [
        item
        for item in correlations
        if item.get("status") == "matched"
        and isinstance(item.get("performance_breakdown"), dict)
    ]

    metric_paths = {
        "client_latency": ("client", "latency_ms"),
        "client_ttft": ("client", "ttft_ms"),
        "client_generation": ("client", "generation_ms"),
        "gateway_total": ("gateway", "total_ms"),
        "gateway_inference": ("gateway", "inference_ms"),
        "gateway_admission_wait": ("gateway", "admission_wait_ms"),
        "gateway_routing": ("gateway", "routing_ms"),
        "gateway_ttft": ("gateway", "ttft_ms"),
        "gateway_generation": ("gateway", "generation_ms"),
        "pre_inference": ("decomposition", "pre_inference_ms"),
        "uninstrumented_pre_inference": (
            "decomposition",
            "uninstrumented_pre_inference_ms",
        ),
        "boundary_latency": ("boundary_deltas", "latency_ms"),
        "boundary_ttft": ("boundary_deltas", "ttft_ms"),
        "boundary_generation": ("boundary_deltas", "generation_ms"),
    }

    metrics = {}

    for metric_name, (section, field) in metric_paths.items():
        values = []

        for item in matched:
            breakdown = item["performance_breakdown"]
            value = breakdown.get(section, {}).get(field)

            if _finite_number(value):
                values.append(float(value))

        values.sort()

        if values:
            percentile_index = math.ceil(0.95 * len(values)) - 1

            metrics[metric_name] = {
                "count": len(values),
                "mean_ms": sum(values) / len(values),
                "median_ms": (
                    values[len(values) // 2]
                    if len(values) % 2
                    else (
                        values[len(values) // 2 - 1]
                        + values[len(values) // 2]
                    ) / 2.0
                ),
                "p95_ms": values[percentile_index],
            }
        else:
            metrics[metric_name] = {
                "count": 0,
                "mean_ms": None,
                "median_ms": None,
                "p95_ms": None,
            }

    invalid_measurements = sum(
        len(item["performance_breakdown"]["quality"]["invalid_measurements"])
        for item in matched
    )

    inconsistent_requests = sum(
        item["performance_breakdown"]["quality"]["timing_consistent"] is False
        for item in matched
    )

    return {
        "matched_requests": len(matched),
        "streaming_requests": sum(
            item["performance_breakdown"]["measurement_mode"] == "streaming"
            for item in matched
        ),
        "non_streaming_requests": sum(
            item["performance_breakdown"]["measurement_mode"] == "non_streaming"
            for item in matched
        ),
        "metrics": metrics,
        "quality": {
            "invalid_measurements": invalid_measurements,
            "timing_inconsistent_requests": inconsistent_requests,
        },
    }


def analyze_diagnostics(
    benchmark: dict[str, Any],
    diagnostic_events: dict[str, list[dict[str, Any]]],
    malformed_log_entries: int = 0,
    benchmark_path: str | None = None,
    log_path: str | None = None,
) -> dict[str, Any]:
    requests = benchmark.get("requests")

    if not isinstance(requests, list):
        raise ValueError("Benchmark report must contain a 'requests' array.")

    result = correlate_requests(requests, diagnostic_events)
    performance_summary = summarize_performance(result["correlations"])

    return {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "benchmark_path": benchmark_path,
            "log_path": log_path,
            "benchmark_run_id": benchmark.get("run_id"),
            "benchmark_timestamp_utc": benchmark.get("timestamp_utc"),
        },
        "units": {
            "benchmark_timing": "seconds",
            "gateway_diagnostic_timing": "milliseconds",
        },
        "summary": {
            "requests_total": result["requests_total"],
            "matched": result["matched"],
            "missing_diagnostic_id": result["missing_diagnostic_id"],
            "diagnostic_not_found": result["diagnostic_not_found"],
            "duplicate_benchmark_diagnostic_id": (
                result["duplicate_benchmark_diagnostic_id"]
            ),
            "duplicate_log_diagnostic_id": (
                result["duplicate_log_diagnostic_id"]
            ),
            "malformed_log_entries": malformed_log_entries,
            "performance": performance_summary,
        },
        "correlations": result["correlations"],
    }



def print_performance_summary(performance: dict[str, Any]) -> None:
    print("\nPERFORMANCE SUMMARY")
    print("=" * 48)
    print(f"Matched requests:           {performance['matched_requests']}")
    print(f"Streaming requests:         {performance['streaming_requests']}")
    print(f"Non-streaming requests:     {performance['non_streaming_requests']}")

    metric_labels = (
        ("client_latency", "Client latency"),
        ("client_ttft", "Client TTFT"),
        ("client_generation", "Client generation"),
        ("gateway_total", "Gateway total"),
        ("gateway_inference", "Gateway inference"),
        ("gateway_ttft", "Gateway TTFT"),
        ("gateway_generation", "Gateway generation"),
        ("pre_inference", "Pre-inference"),
        ("uninstrumented_pre_inference", "Uninstrumented pre-inference"),
    )

    metrics = performance["metrics"]
    print("\nMetrics (mean / median / P95):")

    for metric_key, label in metric_labels:
        stats = metrics.get(metric_key, {})
        count = stats.get("count", 0)
        mean = stats.get("mean_ms")
        median = stats.get("median_ms")
        p95 = stats.get("p95_ms")

        if count == 0 or mean is None or median is None or p95 is None:
            print(f"  {label:<30} N/A (n=0)")
            continue

        print(
            f"  {label:<30} "
            f"{mean:.2f} / {median:.2f} / {p95:.2f} ms "
            f"(n={count})"
        )

    quality = performance["quality"]
    print("\nMeasurement quality:")
    print(f"  Invalid measurements:       {quality['invalid_measurements']}")
    print(
        "  Timing inconsistencies:     "
        f"{quality['timing_inconsistent_requests']}"
    )

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Correlates ARCSPOT benchmark requests with gateway diagnostics."
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        required=True,
        help="Path to an individual benchmark JSON report.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=Path("logs/services/gateway.err.log"),
        help="Path to the gateway diagnostic log.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output JSON path. Defaults to a timestamped file in reports/.",
    )

    args = parser.parse_args()

    benchmark = load_json(args.benchmark)
    diagnostic_events, malformed = load_diagnostic_events(args.log)

    report = analyze_diagnostics(
        benchmark=benchmark,
        diagnostic_events=diagnostic_events,
        malformed_log_entries=malformed,
        benchmark_path=str(args.benchmark),
        log_path=str(args.log),
    )

    output_path = args.output
    if output_path is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_path = Path("reports") / f"diagnostics_correlation_{timestamp}.json"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    summary = report["summary"]
    print("\nARCSPOT — DIAGNOSTIC CORRELATION")
    print("=" * 48)
    print(f"Benchmark run:             {report['source']['benchmark_run_id']}")
    print(f"Requests:                  {summary['requests_total']}")
    print(f"Matched:                   {summary['matched']}")
    print(f"Missing diagnostic ID:     {summary['missing_diagnostic_id']}")
    print(f"Diagnostic not found:      {summary['diagnostic_not_found']}")
    print(
        "Duplicate benchmark IDs:  "
        f"{summary['duplicate_benchmark_diagnostic_id']}"
    )
    print(
        "Duplicate log IDs:        "
        f"{summary['duplicate_log_diagnostic_id']}"
    )
    print(f"Malformed log entries:     {summary['malformed_log_entries']}")
    print_performance_summary(summary["performance"])
    print(f"\nReport saved: {output_path}")


if __name__ == "__main__":
    main()
