import pytest

from scripts.compare_benchmarks import (
    build_comparison,
    extract_metrics,
)


def make_row(
    concurrency=1,
    requests_per_second=1.0,
    completion_tokens_per_second=None,
    latency_p95=1.0,
    resource_metrics=None,
):
    return {
        "concurrency": concurrency,
        "requests_per_second": requests_per_second,
        "completion_tokens_per_second": completion_tokens_per_second,
        "latency_p50": latency_p95 * 0.8,
        "latency_p95": latency_p95,
        "ttft_p50": 0.1,
        "ttft_p95": 0.2,
        "error_rate": 0.0,
        "resource_metrics": resource_metrics,
    }


def test_best_throughput_uses_requests_when_token_usage_is_missing():
    result = build_comparison([
        make_row(concurrency=1, requests_per_second=0.67),
        make_row(concurrency=2, requests_per_second=1.13),
        make_row(concurrency=4, requests_per_second=1.11),
    ])

    assert result["best_request_throughput_concurrency"] == 2
    assert result["best_token_throughput_concurrency"] is None
    assert result["best_throughput_concurrency"] == 2


def test_best_token_throughput_is_separate_from_request_throughput():
    result = build_comparison([
        make_row(
            concurrency=1,
            requests_per_second=0.7,
            completion_tokens_per_second=40.0,
        ),
        make_row(
            concurrency=2,
            requests_per_second=1.1,
            completion_tokens_per_second=60.0,
        ),
        make_row(
            concurrency=4,
            requests_per_second=1.0,
            completion_tokens_per_second=55.0,
        ),
    ])

    assert result["best_request_throughput_concurrency"] == 2
    assert result["best_token_throughput_concurrency"] == 2


def test_extract_metrics_preserves_resource_statistics():
    report = {
        "configuration": {
            "engine": "llama.cpp",
            "model": "test-model",
            "concurrency": 2,
            "requests": 20,
        },
        "summary": {
            "requests_successful": 20,
            "requests_failed": 0,
            "success_rate": 1.0,
            "error_rate": 0.0,
            "requests_per_second": 1.1,
            "completion_tokens_per_second": None,
            "content_chunks_per_second": 70.0,
            "latency_seconds": {"p50": 1.7, "p95": 1.8},
            "ttft_seconds": {"p50": 0.05, "p95": 0.06},
            "token_usage_coverage": 0.0,
            "batch_duration_seconds": 18.0,
        },
        "resource_metrics": {
            "monitor": "psutil",
            "schema_version": "2.0",
            "sample_count": 17,
            "sampling_errors": 0,
            "sampling_interval_seconds": 1.0,
            "duration_seconds": 18.0,
            "system": {
                "cpu_percent": {
                    "count": 17,
                    "min": 50.0,
                    "mean": 52.0,
                    "max": 60.0,
                }
            },
            "processes": {
                "inference_engine": {
                    "identity": {"pid": 1234, "name": "llama.exe"},
                    "sample_status_counts": {"running": 17},
                    "sampling_errors": 0,
                    "metrics": {
                        "cpu_percent": {
                            "count": 17,
                            "min": 390.0,
                            "mean": 400.0,
                            "max": 410.0,
                        }
                    },
                }
            },
        },
    }

    row = extract_metrics({"path": "report.json", "report": report})
    resources = row["resource_metrics"]

    assert resources["schema_version"] == "2.0"
    assert resources["sample_count"] == 17
    assert resources["system"]["cpu_percent"]["mean"] == 52.0
    assert resources["processes"]["inference_engine"]["pid"] == 1234
    assert (
        resources["processes"]["inference_engine"]["metrics"]
        ["cpu_percent"]["mean"] == 400.0
    )


def test_extract_metrics_accepts_legacy_report_without_resources():
    report = {
        "configuration": {
            "engine": "llama.cpp",
            "model": "test-model",
            "concurrency": 1,
            "requests": 10,
        },
        "summary": {
            "requests_successful": 10,
            "requests_failed": 0,
            "success_rate": 1.0,
            "error_rate": 0.0,
            "requests_per_second": 1.0,
            "completion_tokens_per_second": None,
            "latency_seconds": {"p50": 1.0, "p95": 1.1},
            "ttft_seconds": {"p50": 0.1, "p95": 0.2},
            "token_usage_coverage": 0.0,
            "batch_duration_seconds": 10.0,
        },
    }

    row = extract_metrics({"path": "legacy.json", "report": report})

    assert row["resource_metrics"] is None


def test_build_comparison_rejects_duplicate_concurrency():
    with pytest.raises(ValueError):
        build_comparison([
            make_row(concurrency=1),
            make_row(concurrency=1),
        ])


def test_build_comparison_rejects_empty_rows():
    with pytest.raises(ValueError):
        build_comparison([])
