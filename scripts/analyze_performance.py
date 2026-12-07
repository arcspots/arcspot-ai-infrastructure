import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeGuard


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"


def load_json(path: Path) -> dict[str, Any]:
    """Loads and validates a JSON report."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Invalid format in {path}: expected a JSON object.")

    return data


def find_latest_comparison() -> Path:
    """Finds the latest consolidated report."""
    files = list(REPORTS_DIR.glob("benchmark_comparison_*.json"))

    if not files:
        raise FileNotFoundError(
            f"No report found in {REPORTS_DIR}"
        )

    def report_timestamp(path: Path) -> datetime:
        data = load_json(path)
        timestamp = data.get("generated_at_utc")

        if not timestamp:
            return datetime.fromtimestamp(
                path.stat().st_mtime,
                tz=timezone.utc,
            )

        return datetime.fromisoformat(timestamp.replace("Z", "+00:00"))

    return max(files, key=report_timestamp)


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
    """Accepts only finite real numbers, excluding booleans."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _validate_number(
    experiment: dict[str, Any],
    field: str,
    index: int,
    minimum: float | None = None,
    maximum: float | None = None,
    allow_none: bool = False,
) -> None:
    value = experiment[field]

    if value is None and allow_none:
        return

    if not _is_finite_number(value):
        raise ValueError(
            f"Invalid numeric value in {field}, experiment {index}."
        )

    if minimum is not None and value < minimum:
        raise ValueError(
            f"Value below minimum in {field}, experiment {index}."
        )

    if maximum is not None and value > maximum:
        raise ValueError(
            f"Value above maximum in {field}, experiment {index}."
        )


def _validate_integer(
    value: Any,
    field: str,
    index: int,
    minimum: int,
) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(
            f"Invalid integer value in {field}, experiment {index}."
        )

    if value < minimum:
        raise ValueError(
            f"Value below minimum in {field}, experiment {index}."
        )


def validate_report(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Validates metric structure, types and consistency."""
    if not isinstance(data, dict):
        raise ValueError("The report must be a JSON object.")

    experiments = data.get("experiments")

    if not isinstance(experiments, list) or not experiments:
        raise ValueError("The report contains no valid experiments.")

    required_fields = [
        "concurrency",
        "requests",
        "successful",
        "failed",
        "success_rate",
        "error_rate",
        "requests_per_second",
        "completion_tokens_per_second",
        "latency_p50",
        "latency_p95",
        "ttft_p50",
        "ttft_p95",
        "token_usage_coverage",
        "batch_duration_seconds",
    ]

    validated = []
    seen_concurrency = set()

    for index, experiment in enumerate(experiments):
        if not isinstance(experiment, dict):
            raise ValueError(
                f"Experiment {index} is not a JSON object."
            )

        missing = [
            field
            for field in required_fields
            if field not in experiment
        ]

        if missing:
            raise ValueError(
                f"Experiment {index} is missing required fields: {missing}"
            )

        _validate_integer(
            experiment["concurrency"], "concurrency", index, 1
        )
        _validate_integer(
            experiment["requests"], "requests", index, 1
        )
        _validate_integer(
            experiment["successful"], "successful", index, 0
        )
        _validate_integer(
            experiment["failed"], "failed", index, 0
        )

        concurrency = experiment["concurrency"]

        if concurrency in seen_concurrency:
            raise ValueError(
                f"Duplicate concurrency: C{concurrency}."
            )

        seen_concurrency.add(concurrency)

        requests = experiment["requests"]
        successful = experiment["successful"]
        failed = experiment["failed"]

        if successful + failed != requests:
            raise ValueError(
                f"Inconsistent request counts in experiment {index}."
            )

        numeric_fields = [
            ("success_rate", 0, 1, False),
            ("error_rate", 0, 1, False),
            ("requests_per_second", 0, None, False),
            ("completion_tokens_per_second", 0, None, True),
            ("latency_p50", 0, None, True),
            ("latency_p95", 0, None, True),
            ("ttft_p50", 0, None, True),
            ("ttft_p95", 0, None, True),
            ("token_usage_coverage", 0, 1, False),
            ("batch_duration_seconds", 0, None, False),
        ]

        for field, minimum, maximum, allow_none in numeric_fields:
            _validate_number(
                experiment,
                field,
                index,
                minimum=minimum,
                maximum=maximum,
                allow_none=allow_none,
            )

        if experiment["batch_duration_seconds"] <= 0:
            raise ValueError(
                f"Invalid benchmark duration in experiment {index}."
            )

        if (
            experiment["latency_p95"] is not None
            and experiment["latency_p95"] <= 0
        ):
            raise ValueError(
                f"Invalid P95 latency in experiment {index}."
            )

        expected_success_rate = successful / requests
        expected_error_rate = failed / requests

        if not math.isclose(
            experiment["success_rate"],
            expected_success_rate,
            rel_tol=1e-6,
            abs_tol=1e-9,
        ):
            raise ValueError(
                f"Inconsistent success rate in experiment {index}."
            )

        if not math.isclose(
            experiment["error_rate"],
            expected_error_rate,
            rel_tol=1e-6,
            abs_tol=1e-9,
        ):
            raise ValueError(
                f"Inconsistent error rate in experiment {index}."
            )

        coverage = experiment["token_usage_coverage"]
        token_rate = experiment["completion_tokens_per_second"]

        if coverage == 0 and token_rate is not None:
            raise ValueError(
                f"Token throughput without usage coverage in experiment {index}."
            )

        if coverage > 0 and token_rate is None:
            raise ValueError(
                f"Missing token throughput despite positive usage coverage in experiment {index}."
            )

        p50 = experiment["latency_p50"]
        p95 = experiment["latency_p95"]

        if p50 is not None and p95 is not None and p50 > p95:
            raise ValueError(
                f"Latency P50 exceeds P95 in experiment {index}."
            )

        ttft_p50 = experiment["ttft_p50"]
        ttft_p95 = experiment["ttft_p95"]

        if (
            ttft_p50 is not None
            and ttft_p95 is not None
            and ttft_p50 > ttft_p95
        ):
            raise ValueError(
                f"TTFT P50 exceeds P95 in experiment {index}."
            )

        validated.append(experiment)

    return sorted(
        validated,
        key=lambda item: item["concurrency"],
    )


def percentage_change(current: float, baseline: float) -> float | None:
    """Calculates percentage change relative to the baseline."""
    if baseline == 0:
        return None

    return ((current - baseline) / baseline) * 100


def rounded(value: float | None, digits: int = 3) -> float | None:
    if value is None:
        return None

    return round(value, digits)


def _validate_resource_stat(
    value: Any,
    field: str,
) -> dict[str, Any]:
    """Validates aggregated resource metric statistics."""
    if not isinstance(value, dict):
        raise ValueError(f"Invalid resource statistic: {field}.")

    count = value.get("count")

    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError(f"Invalid count in {field}.")

    result: dict[str, Any] = {"count": count}

    for key in ("min", "mean", "max"):
        number = value.get(key)

        if count == 0 and number is None:
            result[key] = None
            continue

        if (
            not isinstance(number, (int, float))
            or isinstance(number, bool)
            or not math.isfinite(number)
            or number < 0
        ):
            raise ValueError(f"Invalid value in {field}.{key}.")

        result[key] = number

    if count > 0 and not (
        result["min"] <= result["mean"] <= result["max"]
    ):
        raise ValueError(f"Inconsistent statistical ordering in {field}.")

    return result


def analyze_resource_metrics(
    experiments: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregates system and process resources without inferring bottlenecks."""
    available = [
        item for item in experiments
        if item.get("resource_metrics") is not None
    ]

    if not available:
        return {
            "available": False,
            "reason": "Reports contain no resource metrics.",
            "experiments": [],
            "missing_concurrencies": [],
            "warnings": [],
        }

    results = []
    warnings = []
    missing = [
        item["concurrency"]
        for item in experiments
        if item.get("resource_metrics") is None
    ]

    for experiment in available:
        concurrency = experiment["concurrency"]
        resource = experiment["resource_metrics"]

        if not isinstance(resource, dict):
            raise ValueError(
                f"Invalid resource_metrics in scenario C{concurrency}."
            )

        sample_count = resource.get("sample_count")
        sampling_errors = resource.get("sampling_errors")

        for field, value in (
            ("sample_count", sample_count),
            ("sampling_errors", sampling_errors),
        ):
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(
                    f"Invalid {field} in resource_metrics C{concurrency}."
                )

        interval = resource.get("sampling_interval_seconds")
        duration = resource.get("duration_seconds")

        for field, value in (
            ("sampling_interval_seconds", interval),
            ("duration_seconds", duration),
        ):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    f"Invalid {field} in resource_metrics C{concurrency}."
                )

        raw_system = resource.get("system")
        raw_processes = resource.get("processes")

        if not isinstance(raw_system, dict):
            raise ValueError(f"Missing or invalid system in C{concurrency}.")

        if not isinstance(raw_processes, dict):
            raise ValueError(f"Missing or invalid processes in C{concurrency}.")

        system = {
            key: _validate_resource_stat(
                raw_system.get(key),
                f"C{concurrency}.system.{key}",
            )
            for key in (
                "cpu_percent",
                "memory_percent",
                "memory_available_bytes",
                "memory_used_bytes",
            )
        }

        processes = {}

        for label, process in raw_processes.items():
            if not isinstance(label, str) or not isinstance(process, dict):
                raise ValueError(
                    f"Invalid process in resource_metrics C{concurrency}."
                )

            identity = {
                "pid": process.get("pid"),
                "name": process.get("name"),
            }

            pid = identity["pid"]
            if pid is not None and (
                not isinstance(pid, int)
                or isinstance(pid, bool)
                or pid <= 0
            ):
                raise ValueError(
                    f"Invalid PID for {label} in C{concurrency}."
                )

            process_errors = process.get("sampling_errors", 0)
            if (
                not isinstance(process_errors, int)
                or isinstance(process_errors, bool)
                or process_errors < 0
            ):
                raise ValueError(
                    f"Invalid sampling_errors for {label} in C{concurrency}."
                )

            status_counts = process.get("sample_status_counts", {})
            if not isinstance(status_counts, dict):
                raise ValueError(
                    f"Invalid sample_status_counts for {label} in C{concurrency}."
                )

            for status, count in status_counts.items():
                if (
                    not isinstance(status, str)
                    or not isinstance(count, int)
                    or isinstance(count, bool)
                    or count < 0
                ):
                    raise ValueError(
                        f"Invalid collection status for {label} in C{concurrency}."
                    )

            raw_metrics = process.get("metrics")
            if not isinstance(raw_metrics, dict):
                raise ValueError(
                    f"Missing metrics for {label} in C{concurrency}."
                )

            metrics = {
                metric: _validate_resource_stat(
                    stats,
                    f"C{concurrency}.processes.{label}.{metric}",
                )
                for metric, stats in raw_metrics.items()
            }

            processes[label] = {
                "identity": identity,
                "sample_status_counts": status_counts,
                "sampling_errors": process_errors,
                "metrics": metrics,
            }

            if process_errors:
                warnings.append(
                    f"C{concurrency}: {label} had "
                    f"{process_errors} collection error(s)."
                )

        if sampling_errors:
            warnings.append(
                f"C{concurrency}: monitor recorded "
                f"{sampling_errors} collection error(s)."
            )

        if sample_count == 0:
            warnings.append(
                f"C{concurrency}: no resource samples were collected."
            )

        results.append({
            "concurrency": concurrency,
            "sample_count": sample_count,
            "sampling_errors": sampling_errors,
            "sampling_interval_seconds": interval,
            "duration_seconds": duration,
            "scope": resource.get("scope"),
            "system": system,
            "processes": processes,
        })

    if missing:
        warnings.append(
            "Resource metrics missing for scenarios: "
            + ", ".join(f"C{value}" for value in missing)
            + "."
        )

    return {
        "available": True,
        "experiments": results,
        "missing_concurrencies": missing,
        "warnings": warnings,
    }


def analyze_experiments(
    experiments: list[dict[str, Any]],
    baseline_concurrency: int,
) -> dict[str, Any]:
    """Calculates scaling, latency and throughput from recorded data."""
    if (
        not isinstance(baseline_concurrency, int)
        or isinstance(baseline_concurrency, bool)
        or baseline_concurrency <= 0
    ):
        raise ValueError("Invalid concurrency baseline.")

    baseline = next(
        (
            item
            for item in experiments
            if item["concurrency"] == baseline_concurrency
        ),
        None,
    )

    if baseline is None:
        raise ValueError(
            f"Baseline concurrency C{baseline_concurrency} not found."
        )

    best_throughput = max(
        experiments,
        key=lambda item: (
            item["requests_per_second"],
            item["success_rate"],
            (
                -item["latency_p95"]
                if item["latency_p95"] is not None
                else float("-inf")
            ),
        ),
    )

    latency_candidates = [
        item for item in experiments
        if item["latency_p95"] is not None
    ]

    best_latency = (
        min(
            latency_candidates,
            key=lambda item: (
                -item["success_rate"],
                item["latency_p95"],
                item["concurrency"],
            ),
        )
        if latency_candidates
        else None
    )

    token_candidates = [
        item
        for item in experiments
        if item["completion_tokens_per_second"] is not None
    ]

    best_token_throughput = (
        max(
            token_candidates,
            key=lambda item: (
                item["completion_tokens_per_second"],
                item["success_rate"],
                (
                    -item["latency_p95"]
                    if item["latency_p95"] is not None
                    else float("-inf")
                ),
            ),
        )
        if token_candidates
        else None
    )

    scaling_results = []

    for experiment in experiments:
        concurrency = experiment["concurrency"]

        throughput_gain = percentage_change(
            experiment["requests_per_second"],
            baseline["requests_per_second"],
        )

        latency_penalty = (
            percentage_change(
                experiment["latency_p95"],
                baseline["latency_p95"],
            )
            if (
                experiment["latency_p95"] is not None
                and baseline["latency_p95"] is not None
            )
            else None
        )

        concurrency_multiplier = concurrency / baseline_concurrency

        throughput_multiplier = (
            experiment["requests_per_second"]
            / baseline["requests_per_second"]
            if baseline["requests_per_second"] > 0
            else None
        )

        scaling_efficiency = None

        if throughput_multiplier is not None:
            scaling_efficiency = (
                throughput_multiplier / concurrency_multiplier
            ) * 100

        scaling_results.append(
            {
                "concurrency": concurrency,
                "requests_per_second": rounded(
                    experiment["requests_per_second"]
                ),
                "completion_tokens_per_second": rounded(
                    experiment["completion_tokens_per_second"]
                ),
                "throughput_gain_vs_baseline_percent": rounded(
                    throughput_gain
                ),
                "latency_p95_penalty_vs_baseline_percent": rounded(
                    latency_penalty
                ),
                "concurrency_multiplier": rounded(
                    concurrency_multiplier
                ),
                "throughput_multiplier": rounded(
                    throughput_multiplier
                ),
                "scaling_efficiency_percent": rounded(
                    scaling_efficiency
                ),
                "success_rate": rounded(
                    experiment["success_rate"] * 100,
                    2,
                ),
                "error_rate": rounded(
                    experiment["error_rate"] * 100,
                    2,
                ),
                "token_usage_coverage": rounded(
                    experiment["token_usage_coverage"] * 100,
                    2,
                ),
            }
        )

    incremental_scaling = []

    for previous, current in zip(experiments, experiments[1:]):
        concurrency_growth = (
            current["concurrency"] / previous["concurrency"]
        )

        throughput_growth = (
            current["requests_per_second"]
            / previous["requests_per_second"]
            if previous["requests_per_second"] > 0
            else None
        )

        efficiency = None

        if throughput_growth is not None:
            efficiency = (
                throughput_growth / concurrency_growth
            ) * 100

        incremental_scaling.append(
            {
                "from_concurrency": previous["concurrency"],
                "to_concurrency": current["concurrency"],
                "throughput_gain_percent": rounded(
                    percentage_change(
                        current["requests_per_second"],
                        previous["requests_per_second"],
                    )
                ),
                "latency_p95_change_percent": rounded(
                    percentage_change(
                        current["latency_p95"],
                        previous["latency_p95"],
                    )
                    if (
                        current["latency_p95"] is not None
                        and previous["latency_p95"] is not None
                    )
                    else None
                ),
                "incremental_scaling_efficiency_percent": rounded(
                    efficiency
                ),
            }
        )

    recommendations = {
        "lowest_latency": (
            {
                "concurrency": best_latency["concurrency"],
                "reason": (
                    "Had the lowest P95 latency after prioritizing success rate."
                ),
            }
            if best_latency is not None
            else None
        ),
        "highest_request_throughput": {
            "concurrency": best_throughput["concurrency"],
            "reason": (
                "Had the highest request throughput per second."
            ),
        },
        "highest_token_throughput": (
            {
                "concurrency": best_token_throughput["concurrency"],
                "reason": (
                    "Had the highest aggregate generation throughput in tokens per second."
                ),
            }
            if best_token_throughput is not None
            else None
        ),
        "general_assessment": (
            "There is no universal winner. Choose the configuration based on "
            "latency, processing capacity, "
            "success rate and infrastructure limits."
        ),
    }

    warnings = []

    for experiment in experiments:
        concurrency = experiment["concurrency"]

        if experiment["failed"] > 0:
            warnings.append(
                f"C{concurrency}: {experiment['failed']} requests failed."
            )

        if experiment["token_usage_coverage"] < 1:
            warnings.append(
                f"C{concurrency}: token usage coverage below 100%."
            )

    for previous, current in zip(
        incremental_scaling,
        incremental_scaling[1:],
    ):
        previous_efficiency = previous[
            "incremental_scaling_efficiency_percent"
        ]
        current_efficiency = current[
            "incremental_scaling_efficiency_percent"
        ]

        if (
            previous_efficiency is not None
            and current_efficiency is not None
            and current_efficiency < previous_efficiency
        ):
            warnings.append(
                "Reduced scaling efficiency observed between "
                f"C{current['from_concurrency']} and "
                f"C{current['to_concurrency']}."
            )

    resource_analysis = analyze_resource_metrics(experiments)
    warnings.extend(resource_analysis["warnings"])

    return {
        "baseline_concurrency": baseline_concurrency,
        "resource_analysis": {
            key: value
            for key, value in resource_analysis.items()
            if key != "warnings"
        },
        "baseline_requests_per_second": rounded(
            baseline["requests_per_second"]
        ),
        "baseline_latency_p95_seconds": rounded(
            baseline["latency_p95"]
        ),
        "scaling_analysis": scaling_results,
        "incremental_scaling": incremental_scaling,
        "recommendations": recommendations,
        "warnings": warnings,
    }


def print_analysis(report: dict[str, Any]) -> None:
    """Displays results in the terminal."""
    analysis = report["analysis"]

    def fmt(value: Any, digits: int = 3) -> str:
        if value is None:
            return "N/A"
        return f"{value:.{digits}f}"

    print("\nARCSPOT AI INFRASTRUCTURE")
    print("AUTOMATED PERFORMANCE ANALYSIS")
    print("=" * 100)
    print(f"\nEngine: {report.get('engine', 'N/A')}")
    print(f"Model: {report.get('model', 'N/A')}")
    print(f"Baseline: C{analysis['baseline_concurrency']}")

    print("\nSCALING ANALYSIS")
    print("-" * 100)
    print(
        f"{'Scenario':<12}"
        f"{'Req/s':>12}"
        f"{'Tokens/s':>14}"
        f"{'Gain (%)':>13}"
        f"{'P95 penalty (%)':>17}"
        f"{'Efficiency (%)':>18}"
    )

    for item in analysis["scaling_analysis"]:
        print(
            f"C{item['concurrency']:<11}"
            f"{fmt(item['requests_per_second']):>12}"
            f"{fmt(item['completion_tokens_per_second']):>14}"
            f"{fmt(item['throughput_gain_vs_baseline_percent'], 2):>13}"
            f"{fmt(item['latency_p95_penalty_vs_baseline_percent'], 2):>17}"
            f"{fmt(item['scaling_efficiency_percent'], 2):>18}"
        )

    print("\nRECOMMENDATIONS")
    print("-" * 100)

    recommendations = analysis["recommendations"]

    for key, label in [
        ("lowest_latency", "Lowest latency"),
        ("highest_request_throughput", "Highest request throughput"),
        ("highest_token_throughput", "Highest token throughput"),
    ]:
        item = recommendations[key]

        if item is None:
            print(f"{label}: N/A (insufficient data)")
        else:
            print(
                f"{label}: C{item['concurrency']} - {item['reason']}"
            )

    print(f"\n{recommendations['general_assessment']}")
    resource_analysis = analysis.get("resource_analysis", {})

    print("\nRESOURCE ANALYSIS")
    print("-" * 100)

    if not resource_analysis.get("available"):
        print(resource_analysis.get(
            "reason",
            "Resource metrics unavailable.",
        ))
    else:
        for item in resource_analysis.get("experiments", []):
            concurrency = item["concurrency"]
            system = item["system"]

            cpu = system["cpu_percent"]["mean"]
            memory = system["memory_percent"]["mean"]
            available_mib = (
                system["memory_available_bytes"]["mean"] / (1024 ** 2)
            )

            print(
                f"\nC{concurrency} | "
                f"System CPU: {cpu:.2f}% | "
                f"System RAM: {memory:.2f}% | "
                f"Available RAM: {available_mib:.1f} MiB"
            )
            print(
                f"Samples: {item['sample_count']} | "
                f"Collection errors: {item['sampling_errors']}"
            )

            for label, process in item["processes"].items():
                metrics = process["metrics"]
                cpu_stats = metrics.get("cpu_percent")
                rss_stats = metrics.get("rss_bytes")

                process_cpu = (
                    f"{cpu_stats['mean']:.2f}%"
                    if cpu_stats and cpu_stats["mean"] is not None
                    else "N/A"
                )
                process_rss = (
                    f"{rss_stats['mean'] / (1024 ** 2):.1f} MiB"
                    if rss_stats and rss_stats["mean"] is not None
                    else "N/A"
                )

                print(
                    f"  {label:<20} "
                    f"CPU: {process_cpu:>10} | "
                    f"RSS: {process_rss:>12} | "
                    f"Errors: {process['sampling_errors']}"
                )

        print(
            "\nNote: process CPU may exceed 100% when using "
            "multiple cores. RSS is process resident memory; "
            "it does not represent VRAM."
        )

    print("\nWARNINGS")
    print("-" * 100)

    if analysis["warnings"]:
        for warning in analysis["warnings"]:
            print(f"- {warning}")
    else:
        print("No warnings identified.")

    print("=" * 100)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze ARCSPOT benchmark reports."
    )

    parser.add_argument(
        "--input",
        type=Path,
        help="Path to the consolidated report.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="Path to the analysis report.",
    )

    args = parser.parse_args()

    input_path = (
        args.input
        if args.input
        else find_latest_comparison()
    )

    source = load_json(input_path)
    experiments = validate_report(source)

    baseline_concurrency = source.get("baseline_concurrency")

    if (
        not isinstance(baseline_concurrency, int)
        or isinstance(baseline_concurrency, bool)
        or baseline_concurrency <= 0
    ):
        raise ValueError(
            "The report does not provide a valid baseline_concurrency."
        )

    analysis = analyze_experiments(
        experiments,
        baseline_concurrency,
    )

    report = {
        "schema_version": "2.0",
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "source_report": str(input_path),
        "benchmark": source.get("benchmark", "ARCSPOT AI Infrastructure"),
        "engine": experiments[0].get("engine", "N/A") if experiments else "N/A",
        "model": experiments[0].get("model", "N/A") if experiments else "N/A",
        "analysis": analysis,
    }

    output_path = args.output

    if output_path is None:
        timestamp = datetime.now(timezone.utc).strftime(
            "%Y%m%d_%H%M%S"
        )
        output_path = (
            REPORTS_DIR
            / f"performance_analysis_{timestamp}.json"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print_analysis(report)

    print(f"\nAnalysis report saved to: {output_path}")


if __name__ == "__main__":
    main()