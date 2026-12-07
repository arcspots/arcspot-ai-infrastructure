import math

import pytest

from scripts.analyze_performance import (
    analyze_experiments,
    validate_report,
)


def make_experiment(
    concurrency=1,
    requests_per_second=1.0,
    completion_tokens_per_second=10.0,
    latency_p95=1.0,
    success_rate=1.0,
    error_rate=0.0,
    token_usage_coverage=1.0,
    successful=10,
    failed=0,
):
    return {
        "concurrency": concurrency,
        "requests": 10,
        "successful": successful,
        "failed": failed,
        "success_rate": success_rate,
        "error_rate": error_rate,
        "requests_per_second": requests_per_second,
        "completion_tokens_per_second": completion_tokens_per_second,
        "latency_p50": latency_p95 * 0.8 if latency_p95 is not None else None,
        "latency_p95": latency_p95,
        "ttft_p50": 0.1,
        "ttft_p95": 0.2,
        "token_usage_coverage": token_usage_coverage,
        "batch_duration_seconds": 10.0,
    }


def make_report(*experiments):
    return {
        "baseline_concurrency": 1,
        "experiments": list(experiments),
    }


def test_validate_report_accepts_valid_experiments():
    experiments = validate_report(
        make_report(make_experiment())
    )

    assert len(experiments) == 1
    assert experiments[0]["concurrency"] == 1


@pytest.mark.parametrize("invalid_concurrency", [0, -1, True, 1.5, "2"])
def test_validate_report_rejects_invalid_concurrency(invalid_concurrency):
    experiment = make_experiment(concurrency=invalid_concurrency)

    with pytest.raises(ValueError):
        validate_report(make_report(experiment))


@pytest.mark.parametrize(
    "field,value",
    [
        ("requests_per_second", float("nan")),
        ("requests_per_second", float("inf")),
        ("latency_p95", float("nan")),
        ("success_rate", float("inf")),
        ("error_rate", -0.1),
        ("token_usage_coverage", 1.1),
        ("batch_duration_seconds", 0.0),
    ],
)
def test_validate_report_rejects_invalid_numeric_metrics(field, value):
    experiment = make_experiment()
    experiment[field] = value

    with pytest.raises(ValueError):
        validate_report(make_report(experiment))


def test_validate_report_rejects_inconsistent_request_counts():
    experiment = make_experiment()
    experiment["successful"] = 9
    experiment["failed"] = 0

    with pytest.raises(ValueError):
        validate_report(make_report(experiment))


def test_validate_report_rejects_inconsistent_success_rate():
    experiment = make_experiment()
    experiment["success_rate"] = 0.8

    with pytest.raises(ValueError):
        validate_report(make_report(experiment))


def test_validate_report_rejects_duplicate_concurrency():
    experiments = [
        make_experiment(concurrency=1),
        make_experiment(concurrency=1, requests_per_second=2.0),
    ]

    with pytest.raises(ValueError):
        validate_report(make_report(*experiments))


def test_validate_report_accepts_missing_token_throughput():
    experiment = make_experiment(
        completion_tokens_per_second=None,
        token_usage_coverage=0.0,
    )

    validated = validate_report(make_report(experiment))

    assert validated[0]["completion_tokens_per_second"] is None


def test_analyzer_handles_missing_token_throughput():
    experiments = [
        make_experiment(
            concurrency=1,
            completion_tokens_per_second=None,
            token_usage_coverage=0.0,
        ),
        make_experiment(
            concurrency=2,
            requests_per_second=1.5,
            completion_tokens_per_second=15.0,
            latency_p95=1.5,
        ),
    ]

    result = analyze_experiments(experiments, 1)

    assert result["recommendations"]["highest_token_throughput"]["concurrency"] == 2



def test_validate_report_accepts_missing_latency_percentiles():
    experiment = make_experiment(latency_p95=None)
    experiment["latency_p50"] = None

    validated = validate_report(make_report(experiment))

    assert validated[0]["latency_p50"] is None
    assert validated[0]["latency_p95"] is None


def test_analyzer_handles_missing_latency_p95_in_baseline():
    baseline = make_experiment(concurrency=1, latency_p95=None)
    second = make_experiment(
        concurrency=2,
        requests_per_second=1.5,
        latency_p95=1.5,
    )

    result = analyze_experiments([baseline, second], 1)

    assert result["baseline_latency_p95_seconds"] is None
    assert result["scaling_analysis"][0][
        "latency_p95_penalty_vs_baseline_percent"
    ] is None
    assert result["recommendations"]["lowest_latency"]["concurrency"] == 2


def test_analyzer_handles_missing_latency_p95_in_secondary_scenario():
    baseline = make_experiment(concurrency=1, latency_p95=1.0)
    second = make_experiment(
        concurrency=2,
        requests_per_second=1.5,
        latency_p95=None,
    )

    result = analyze_experiments([baseline, second], 1)

    assert result["recommendations"]["lowest_latency"]["concurrency"] == 1
    assert result["scaling_analysis"][1][
        "latency_p95_penalty_vs_baseline_percent"
    ] is None


def test_analyzer_handles_missing_latency_p95_in_all_scenarios():
    experiments = [
        make_experiment(concurrency=1, latency_p95=None),
        make_experiment(
            concurrency=2,
            requests_per_second=1.5,
            latency_p95=None,
        ),
    ]

    result = analyze_experiments(experiments, 1)

    assert result["baseline_latency_p95_seconds"] is None
    assert result["recommendations"]["lowest_latency"] is None
    assert all(
        item["latency_p95_penalty_vs_baseline_percent"] is None
        for item in result["scaling_analysis"]
    )


def test_analyzer_handles_zero_throughput_without_division_error():
    experiments = [
        make_experiment(
            concurrency=1,
            requests_per_second=0.0,
            completion_tokens_per_second=None,
            latency_p95=1.0,
        ),
        make_experiment(
            concurrency=2,
            requests_per_second=0.0,
            completion_tokens_per_second=None,
            latency_p95=2.0,
        ),
    ]

    result = analyze_experiments(experiments, 1)

    assert result["scaling_analysis"][0]["throughput_multiplier"] is None
    assert result["scaling_analysis"][1]["scaling_efficiency_percent"] is None


def test_analyzer_rejects_missing_baseline():
    experiments = [
        make_experiment(concurrency=2),
    ]

    with pytest.raises(ValueError):
        analyze_experiments(experiments, 1)



def make_resource_stat(mean, minimum=None, maximum=None, count=5):
    return {
        "count": count,
        "min": mean if minimum is None else minimum,
        "mean": mean,
        "max": mean if maximum is None else maximum,
    }


def make_resource_metrics(
    system_cpu=50.0,
    system_memory=75.0,
    process_cpu=200.0,
    process_rss=100 * 1024 * 1024,
    sampling_errors=0,
):
    return {
        "schema_version": "2.0",
        "scope": {
            "system": "host",
            "process": "monitored_processes",
        },
        "sampling_interval_seconds": 1.0,
        "duration_seconds": 5.0,
        "sample_count": 5,
        "sampling_errors": sampling_errors,
        "summary_metrics": {},
        "system": {
            "cpu_percent": make_resource_stat(system_cpu),
            "memory_percent": make_resource_stat(system_memory),
            "memory_available_bytes": make_resource_stat(2 * 1024 ** 3),
            "memory_used_bytes": make_resource_stat(6 * 1024 ** 3),
        },
        "processes": {
            "inference_engine": {
                "pid": 1234,
                "name": "llama.exe",
                "sample_status_counts": {"running": 5},
                "sampling_errors": 0,
                "metrics": {
                    "cpu_percent": make_resource_stat(process_cpu),
                    "rss_bytes": make_resource_stat(process_rss),
                    "memory_percent": make_resource_stat(5.0),
                    "threads": make_resource_stat(8),
                },
            }
        },
    }


def test_analyzer_includes_resource_metrics():
    baseline = make_experiment()
    baseline["resource_metrics"] = make_resource_metrics()

    result = analyze_experiments([baseline], 1)
    resources = result["resource_analysis"]

    assert resources["available"] is True
    assert resources["experiments"][0]["system"]["cpu_percent"]["mean"] == 50.0
    process = resources["experiments"][0]["processes"]["inference_engine"]
    assert process["metrics"]["cpu_percent"]["mean"] == 200.0
    assert process["metrics"]["rss_bytes"]["mean"] == 100 * 1024 * 1024


def test_analyzer_remains_compatible_without_resource_metrics():
    result = analyze_experiments([make_experiment()], 1)

    assert result["resource_analysis"]["available"] is False
    assert result["resource_analysis"]["experiments"] == []


def test_analyzer_warns_when_resource_collection_has_errors():
    experiment = make_experiment()
    experiment["resource_metrics"] = make_resource_metrics(
        sampling_errors=2,
    )

    result = analyze_experiments([experiment], 1)

    assert any(
        "2 collection error(s)" in warning
        for warning in result["warnings"]
    )


def test_analyzer_warns_when_resource_metrics_are_missing_for_a_scenario():
    first = make_experiment(concurrency=1)
    first["resource_metrics"] = make_resource_metrics()
    second = make_experiment(concurrency=2)

    result = analyze_experiments([first, second], 1)

    assert result["resource_analysis"]["missing_concurrencies"] == [2]
    assert any(
        "C2" in warning and "missing" in warning
        for warning in result["warnings"]
    )


def test_analyzer_rejects_malformed_resource_statistics():
    experiment = make_experiment()
    experiment["resource_metrics"] = make_resource_metrics()
    experiment["resource_metrics"]["system"]["cpu_percent"]["mean"] = float("nan")

    with pytest.raises(ValueError, match="system.cpu_percent.mean"):
        analyze_experiments([experiment], 1)


def test_analyzer_rejects_inconsistent_resource_statistics():
    experiment = make_experiment()
    experiment["resource_metrics"] = make_resource_metrics()
    experiment["resource_metrics"]["system"]["cpu_percent"]["min"] = 80.0

    with pytest.raises(ValueError, match="Inconsistent statistical ordering"):
        analyze_experiments([experiment], 1)
