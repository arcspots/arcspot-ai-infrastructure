
import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# Configuration fields that must match for a fair comparison.
COMPARISON_FIELDS = [
    "engine",
    "model",
    "requests",
    "warmup_requests",
    "max_tokens",
    "timeout_seconds",
    "temperature",
    "streaming",
    "hardware_label",
    "prompt",
    "load_mode",
    "target_rps",
]

METRICS = {
    "requests_per_second": "Requests/s",
    "completion_tokens_per_second": "Tokens/s",
    "latency_p50": "Latency P50",
    "latency_p95": "Latency P95",
    "ttft_p50": "TTFT P50",
    "ttft_p95": "TTFT P95",
    "error_rate": "Error rate",
}



def parse_timestamp(value: str | None) -> datetime:
    """Converts an ISO-8601 timestamp into a timezone-aware datetime."""
    if not value:
        return datetime.min.replace(tzinfo=timezone.utc)

    if not isinstance(value, str):
        raise ValueError("timestamp_utc must be a string.")

    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Invalid timestamp: {value!r}") from exc

    if parsed.tzinfo is None:
        raise ValueError("timestamp_utc must include a timezone.")

    return parsed.astimezone(timezone.utc)

def _is_finite_number(value: Any, *, allow_none: bool = False) -> bool:
    if value is None:
        return allow_none

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False

    try:
        return math.isfinite(value)
    except (OverflowError, TypeError):
        return False


def load_report(path: Path) -> dict[str, Any]:
    """Loads and validates the basic benchmark structure."""
    with path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    if not isinstance(report, dict):
        raise ValueError("The report root must be a JSON object.")

    config = report.get("configuration")
    summary = report.get("summary")

    if not isinstance(config, dict) or not isinstance(summary, dict):
        raise ValueError("Report has no valid configuration or summary.")

    # Compatibility with reports created before open-loop support.
    config.setdefault("load_mode", "closed")
    config.setdefault("target_rps", None)

    load_mode = config.get("load_mode")
    target_rps = config.get("target_rps")

    if load_mode not in ("closed", "open"):
        raise ValueError("load_mode must be 'closed' or 'open'.")

    if load_mode == "closed" and target_rps is not None:
        raise ValueError(
            "target_rps must be None in closed mode."
        )

    if load_mode == "open":
        if not _is_finite_number(target_rps) or target_rps <= 0:
            raise ValueError(
                "target_rps must be a positive finite number in open mode."
            )

    concurrency = config.get("concurrency")
    requests = config.get("requests")

    if (
        not isinstance(concurrency, int)
        or isinstance(concurrency, bool)
        or concurrency <= 0
    ):
        raise ValueError("concurrency must be a positive integer.")

    if (
        not isinstance(requests, int)
        or isinstance(requests, bool)
        or requests <= 0
    ):
        raise ValueError("requests must be a positive integer.")

    for field in COMPARISON_FIELDS:
        if field not in config:
            raise ValueError(f"Missing required configuration: {field}.")

    parse_timestamp(report.get("timestamp_utc"))

    total = summary.get("requests_total")
    successful = summary.get("requests_successful")
    failed = summary.get("requests_failed")

    for field, value in (
        ("requests_total", total),
        ("requests_successful", successful),
        ("requests_failed", failed),
    ):
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < 0
        ):
            raise ValueError(f"{field} must be a non-negative integer.")

    if total != requests or successful + failed != total:
        raise ValueError("Inconsistent request counts.")

    for field in ("success_rate", "error_rate"):
        value = summary.get(field)
        if (
            not _is_finite_number(value)
            or not 0 <= value <= 1
        ):
            raise ValueError(f"{field} must be a number between 0 and 1.")

    expected_success_rate = successful / total
    expected_error_rate = failed / total

    if not math.isclose(
        summary["success_rate"], expected_success_rate, abs_tol=1e-6
    ):
        raise ValueError("success_rate does not match the counts.")

    if not math.isclose(
        summary["error_rate"], expected_error_rate, abs_tol=1e-6
    ):
        raise ValueError("error_rate does not match the counts.")

    for field in (
        "batch_duration_seconds",
        "requests_per_second",
        "completion_tokens_per_second",
        "token_usage_coverage",
    ):
        value = summary.get(field)
        if not _is_finite_number(value, allow_none=(field == "completion_tokens_per_second")):
            raise ValueError(f"Invalid metric: {field}.")

        if value is not None and value < 0:
            raise ValueError(f"Metric cannot be negative: {field}.")

    if summary["batch_duration_seconds"] <= 0:
        raise ValueError("batch_duration_seconds must be positive.")

    if not 0 <= summary["token_usage_coverage"] <= 1:
        raise ValueError("token_usage_coverage must be between 0 and 1.")

    for group_name in ("latency_seconds", "ttft_seconds"):
        group = summary.get(group_name)
        if not isinstance(group, dict):
            raise ValueError(f"{group_name} must be an object.")

        for percentile in ("p50", "p95"):
            value = group.get(percentile)
            if not _is_finite_number(value, allow_none=True):
                raise ValueError(
                    f"Invalid metric: {group_name}.{percentile}."
                )
            if value is not None and value < 0:
                raise ValueError(
                    f"Negative metric: {group_name}.{percentile}."
                )

    return report
def select_latest_reports(files: list[Path]) -> list[dict[str, Any]]:
    """Selects only the latest report for each concurrency level."""
    latest_by_concurrency = {}

    for path in files:
        try:
            report = load_report(path)
            config = report["configuration"]
            concurrency = config.get("concurrency")

            if concurrency is None:
                print(f"Skipped: missing concurrency in {path}")
                continue

            timestamp = parse_timestamp(report.get("timestamp_utc"))

            candidate = {
                "path": str(path),
                "timestamp": timestamp,
                "report": report,
            }

            current = latest_by_concurrency.get(concurrency)

            if current is None or timestamp > current["timestamp"]:
                latest_by_concurrency[concurrency] = candidate

        except (OSError, json.JSONDecodeError, ValueError) as error:
            print(f"Report skipped: {path} — {error}")

    return [
        latest_by_concurrency[key]
        for key in sorted(latest_by_concurrency)
    ]


def validate_comparability(
    selected: list[dict[str, Any]],
) -> list[str]:
    """Checks whether experiments have compatible configurations."""
    if not selected:
        return ["No experiments available."]

    baseline = selected[0]["report"]["configuration"]
    errors = []

    for item in selected[1:]:
        config = item["report"]["configuration"]
        differences = []

        for field in COMPARISON_FIELDS:
            if config.get(field) != baseline.get(field):
                differences.append(field)

        if differences:
            errors.append(
                f"C{config.get('concurrency')}: differences in "
                + ", ".join(differences)
            )

    return errors


def extract_resource_metrics(report: dict[str, Any]) -> dict[str, Any] | None:
    """Preserves ResourceMonitor statistics when available."""
    resources = report.get("resource_metrics")

    if not isinstance(resources, dict):
        return None

    system = resources.get("system", {})
    processes = resources.get("processes", {})

    if not isinstance(system, dict):
        system = {}

    if not isinstance(processes, dict):
        processes = {}

    normalized_processes = {}

    for label, process in processes.items():
        if not isinstance(process, dict):
            continue

        identity = process.get("identity", {})
        metrics = process.get("metrics", {})

        if not isinstance(identity, dict):
            identity = {}

        if not isinstance(metrics, dict):
            metrics = {}

        normalized_processes[label] = {
            "pid": identity.get("pid"),
            "name": identity.get("name"),
            "sample_status_counts": process.get(
                "sample_status_counts", {}
            ),
            "sampling_errors": process.get("sampling_errors", 0),
            "metrics": metrics,
        }

    return {
        "monitor": resources.get("monitor"),
        "schema_version": resources.get("schema_version"),
        "scope": resources.get("scope"),
        "sampling_interval_seconds": resources.get(
            "sampling_interval_seconds"
        ),
        "duration_seconds": resources.get("duration_seconds"),
        "sample_count": resources.get("sample_count", 0),
        "sampling_errors": resources.get("sampling_errors", 0),
        "summary_metrics": resources.get("metrics", {}),
        "system": system,
        "processes": normalized_processes,
    }


def extract_metrics(item: dict[str, Any]) -> dict[str, Any]:
    """Extracts performance and resource metrics from an experiment."""
    report = item["report"]
    config = report["configuration"]
    summary = report["summary"]

    latency = summary.get("latency_seconds", {})
    ttft = summary.get("ttft_seconds", {})

    return {
        "source_file": item["path"],
        "timestamp_utc": report.get("timestamp_utc"),
        "run_id": report.get("run_id"),
        "engine": config.get("engine"),
        "model": config.get("model"),
        "concurrency": config.get("concurrency"),
        "requests": config.get("requests"),
        "successful": summary.get("requests_successful", 0),
        "failed": summary.get("requests_failed", 0),
        "success_rate": summary.get("success_rate"),
        "error_rate": summary.get("error_rate"),
        "requests_per_second": summary.get("requests_per_second"),
        "completion_tokens_per_second": summary.get(
            "completion_tokens_per_second"
        ),
        "content_chunks_per_second": summary.get(
            "content_chunks_per_second"
        ),
        "latency_p50": latency.get("p50"),
        "latency_p95": latency.get("p95"),
        "ttft_p50": ttft.get("p50"),
        "ttft_p95": ttft.get("p95"),
        "token_usage_coverage": summary.get("token_usage_coverage"),
        "batch_duration_seconds": summary.get("batch_duration_seconds"),
        "resource_metrics": extract_resource_metrics(report),
    }


def percentage_change(
    current: float | None,
    baseline: float | None,
) -> float | None:
    """Calculates percentage change relative to the baseline scenario."""
    if current is None or baseline is None or baseline == 0:
        return None

    return ((current / baseline) - 1) * 100





def build_comparison(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compares performance and resources using C1 as the baseline."""
    if not rows:
        raise ValueError("No experiments to compare.")

    rows.sort(key=lambda row: row["concurrency"])

    concurrencies = [row["concurrency"] for row in rows]
    if len(concurrencies) != len(set(concurrencies)):
        raise ValueError("Duplicate concurrency levels in comparison.")

    baseline = next(
        (row for row in rows if row["concurrency"] == 1),
        rows[0],
    )

    comparisons = []

    for row in rows:
        changes = {
            metric: percentage_change(
                row.get(metric),
                baseline.get(metric),
            )
            for metric in METRICS
        }

        comparisons.append({
            **row,
            "change_vs_baseline_percent": changes,
        })

    valid_request_throughput = [
        row for row in rows
        if _is_finite_number(row.get("requests_per_second"))
    ]

    valid_token_throughput = [
        row for row in rows
        if _is_finite_number(
            row.get("completion_tokens_per_second")
        )
    ]

    valid_latency = [
        row for row in rows
        if _is_finite_number(row.get("latency_p95"))
    ]

    best_request_throughput = (
        max(
            valid_request_throughput,
            key=lambda row: row["requests_per_second"],
        )
        if valid_request_throughput else None
    )

    best_token_throughput = (
        max(
            valid_token_throughput,
            key=lambda row: row["completion_tokens_per_second"],
        )
        if valid_token_throughput else None
    )

    best_latency = (
        min(valid_latency, key=lambda row: row["latency_p95"])
        if valid_latency else None
    )

    return {
        "schema_version": "2.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": "ARCSPOT AI Infrastructure",
        "baseline_concurrency": baseline["concurrency"],
        "experiments": comparisons,
        "best_request_throughput_concurrency": (
            best_request_throughput["concurrency"]
            if best_request_throughput else None
        ),
        "best_token_throughput_concurrency": (
            best_token_throughput["concurrency"]
            if best_token_throughput else None
        ),
        # Compatibility: generic throughput now means requests per second.
        "best_throughput_concurrency": (
            best_request_throughput["concurrency"]
            if best_request_throughput else None
        ),
        "best_latency_concurrency": (
            best_latency["concurrency"] if best_latency else None
        ),
    }


def format_value(value: Any) -> str:
    if value is None:
        return "N/A"
    return f"{value:.3f}"


def format_percent(value: Any) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.1f}%"


def print_comparison(result: dict[str, Any]) -> None:
    """Displays performance and resource metric availability."""
    print("\\nARCSPOT AI INFRASTRUCTURE")
    print("BENCHMARK COMPARISON")
    print("=" * 100)

    print(
        f"{'Scenario':<10}"
        f"{'Req/s':>10}"
        f"{'Tokens/s':>12}"
        f"{'P50 (s)':>12}"
        f"{'P95 (s)':>12}"
        f"{'TTFT P50':>12}"
        f"{'Errors':>10}"
    )

    print("-" * 100)

    for row in result["experiments"]:
        print(
            f"C{row['concurrency']:<9}"
            f"{format_value(row['requests_per_second']):>10}"
            f"{format_value(row['completion_tokens_per_second']):>12}"
            f"{format_value(row['latency_p50']):>12}"
            f"{format_value(row['latency_p95']):>12}"
            f"{format_value(row['ttft_p50']):>12}"
            f"{format_percent(row['error_rate']):>10}"
        )

    print("-" * 100)
    print(
        "Highest request throughput: "
        f"C{result['best_request_throughput_concurrency']}"
    )
    token_concurrency = result["best_token_throughput_concurrency"]
    token_label = f"C{token_concurrency}" if token_concurrency is not None else "N/A"
    print("Highest token throughput: " + token_label)
    print(
        "Lowest P95 latency: "
        f"C{result['best_latency_concurrency']}"
    )

    print("\\nRESOURCE MONITOR")
    print("-" * 100)

    for row in result["experiments"]:
        resources = row.get("resource_metrics")
        if not resources:
            print(f"C{row['concurrency']}: resource metrics missing")
            continue

        print(
            f"C{row['concurrency']}: "
            f"samples={resources.get('sample_count', 0)}, "
            f"sampling_errors={resources.get('sampling_errors', 0)}"
        )

        for label, process in resources.get("processes", {}).items():
            metrics = process.get("metrics", {})
            cpu = metrics.get("cpu_percent", {})
            rss = metrics.get("rss_bytes", {})

            print(
                f"  {label}: "
                f"Mean CPU={format_value(cpu.get('mean'))}%, "
                f"Mean RSS={format_value(rss.get('mean'))} bytes"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare ARCSPOT benchmarks."
    )

    parser.add_argument(
        "--pattern",
        default="reports/arcspot_llamacpp_c*.json",
    )

    parser.add_argument(
        "--output",
        default=None,
    )

    args = parser.parse_args()

    files = list(Path(".").glob(args.pattern))

    if not files:
        raise SystemExit("No report found.")

    selected = select_latest_reports(files)

    if not selected:
        raise SystemExit("No valid report found.")

    print("\nSelected reports:")

    for item in selected:
        concurrency = item["report"]["configuration"]["concurrency"]
        print(f"C{concurrency}: {item['path']}")

    errors = validate_comparability(selected)

    if errors:
        print("\nCOMPARISON STOPPED")
        print("Experiments have incompatible configurations:")

        for error in errors:
            print(f"- {error}")

        raise SystemExit(
            "\nCorrect the configurations before comparing."
        )

    rows = [extract_metrics(item) for item in selected]

    result = build_comparison(rows)
    print_comparison(result)

    output_path = (
        Path(args.output)
        if args.output
        else Path("reports") / (
            "benchmark_comparison_"
            + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            + ".json"
        )
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    print(f"\nConsolidated report saved to: {output_path}")


if __name__ == "__main__":
    main()
