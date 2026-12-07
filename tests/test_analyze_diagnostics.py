import json

import pytest

from scripts.analyze_diagnostics import (
    analyze_diagnostics,
    build_performance_breakdown,
    correlate_requests,
    load_diagnostic_events,
    print_performance_summary,
)


def make_request(number=1, diagnostic_id="diag-1"):
    return {
        "request_number": number,
        "request_id": f"request-{number}",
        "diagnostic_id": diagnostic_id,
        "status": "ok",
        "http_status": 200,
        "latency_seconds": 1.5,
        "ttft_seconds": 0.1,
        "generation_seconds": 1.4,
        "completion_tokens": 20,
        "error": None,
    }


def make_event(diagnostic_id="diag-1"):
    return {
        "diagnostic_id": diagnostic_id,
        "provider": "llama_cpp",
        "worker_id": "worker-a",
        "streaming": True,
        "outcome": "success",
        "admission_wait_ms": 0.5,
        "routing_ms": 0.8,
        "ttft_ms": 100.0,
        "generation_ms": 1400.0,
        "inference_ms": 1500.0,
        "total_ms": 1501.3,
    }


def test_correlates_request_by_diagnostic_id():
    result = correlate_requests(
        [make_request()],
        {"diag-1": [make_event()]},
    )

    assert result["matched"] == 1
    correlation = result["correlations"][0]
    assert correlation["status"] == "matched"
    assert correlation["diagnostic"]["provider"] == "llama_cpp"
    assert correlation["benchmark"]["latency_seconds"] == 1.5
    assert correlation["diagnostic"]["total_ms"] == 1501.3


def test_classifies_legacy_request_without_diagnostic_id():
    result = correlate_requests(
        [make_request(diagnostic_id=None)],
        {"diag-1": [make_event()]},
    )

    assert result["missing_diagnostic_id"] == 1
    assert result["matched"] == 0
    assert result["correlations"][0]["status"] == "missing_diagnostic_id"


def test_classifies_diagnostic_id_not_found():
    result = correlate_requests(
        [make_request(diagnostic_id="unknown")],
        {},
    )

    assert result["diagnostic_not_found"] == 1


def test_does_not_choose_between_duplicate_log_ids():
    result = correlate_requests(
        [make_request()],
        {"diag-1": [make_event(), make_event()]},
    )

    assert result["duplicate_log_diagnostic_id"] == 1
    assert result["correlations"][0]["diagnostic"] is None


def test_classifies_duplicate_benchmark_ids():
    result = correlate_requests(
        [make_request(1), make_request(2)],
        {"diag-1": [make_event()]},
    )

    assert result["duplicate_benchmark_diagnostic_id"] == 2
    assert result["matched"] == 0


def test_load_diagnostic_events_parses_gateway_log(tmp_path):
    log_path = tmp_path / "gateway.log"
    event = make_event()

    log_path.write_text(
        "unrelated log line\n"
        f"INFO inference_request_completed {json.dumps(event)}\n",
        encoding="utf-8",
    )

    events, malformed = load_diagnostic_events(log_path)

    assert events == {"diag-1": [event]}
    assert malformed == 0


def test_load_diagnostic_events_counts_malformed_entries(tmp_path):
    log_path = tmp_path / "gateway.log"
    log_path.write_text(
        "INFO inference_request_completed {invalid json}\n"
        "INFO inference_request_completed without-json\n"
        "unrelated log line\n",
        encoding="utf-8",
    )

    events, malformed = load_diagnostic_events(log_path)

    assert events == {}
    assert malformed == 2


def test_load_diagnostic_events_rejects_event_without_id(tmp_path):
    log_path = tmp_path / "gateway.log"
    log_path.write_text(
        "INFO inference_request_completed "
        '{"provider":"llama_cpp"}\n',
        encoding="utf-8",
    )

    events, malformed = load_diagnostic_events(log_path)

    assert events == {}
    assert malformed == 1


def test_analyze_diagnostics_preserves_units_and_metadata():
    benchmark = {
        "run_id": "run-123",
        "timestamp_utc": "2026-11-17T19:45:09+00:00",
        "requests": [make_request()],
    }

    report = analyze_diagnostics(
        benchmark,
        {"diag-1": [make_event()]},
        malformed_log_entries=2,
        benchmark_path="benchmark.json",
        log_path="gateway.log",
    )

    assert report["schema_version"] == "1.0"
    assert report["source"]["benchmark_run_id"] == "run-123"
    assert report["units"]["benchmark_timing"] == "seconds"
    assert report["units"]["gateway_diagnostic_timing"] == "milliseconds"
    assert report["summary"]["matched"] == 1
    assert report["summary"]["malformed_log_entries"] == 2



def test_analyze_diagnostics_aggregates_performance_statistics():
    requests = [
        make_request(1, "diag-1"),
        make_request(2, "diag-2"),
        make_request(3, "diag-3"),
    ]

    requests[0]["latency_seconds"] = 1.0
    requests[1]["latency_seconds"] = 2.0
    requests[2]["latency_seconds"] = 3.0

    requests[0]["ttft_seconds"] = 0.1
    requests[1]["ttft_seconds"] = 0.2
    requests[2]["ttft_seconds"] = None
    requests[2]["generation_seconds"] = None

    events = {
        "diag-1": [make_event("diag-1")],
        "diag-2": [make_event("diag-2")],
        "diag-3": [make_event("diag-3")],
    }

    events["diag-3"][0]["streaming"] = False
    events["diag-3"][0]["ttft_ms"] = None
    events["diag-3"][0]["generation_ms"] = None

    report = analyze_diagnostics(
        {"run_id": "aggregate-test", "requests": requests},
        events,
    )

    performance = report["summary"]["performance"]

    assert performance["matched_requests"] == 3
    assert performance["streaming_requests"] == 2
    assert performance["non_streaming_requests"] == 1

    latency = performance["metrics"]["client_latency"]
    assert latency["count"] == 3
    assert latency["mean_ms"] == pytest.approx(2000.0)
    assert latency["median_ms"] == pytest.approx(2000.0)
    assert latency["p95_ms"] == pytest.approx(3000.0)

    ttft = performance["metrics"]["client_ttft"]
    assert ttft["count"] == 2
    assert ttft["mean_ms"] == pytest.approx(150.0)
    assert ttft["p95_ms"] == pytest.approx(200.0)

    assert performance["quality"]["invalid_measurements"] == 0
    assert performance["quality"]["timing_inconsistent_requests"] == 0


def test_performance_aggregate_handles_no_matched_requests():
    report = analyze_diagnostics(
        {
            "run_id": "empty-aggregate",
            "requests": [make_request(diagnostic_id="unknown")],
        },
        {},
    )

    performance = report["summary"]["performance"]

    assert performance["matched_requests"] == 0
    assert performance["streaming_requests"] == 0
    assert performance["non_streaming_requests"] == 0

    latency = performance["metrics"]["client_latency"]
    assert latency["count"] == 0
    assert latency["mean_ms"] is None
    assert latency["median_ms"] is None
    assert latency["p95_ms"] is None


def test_rejects_non_object_benchmark_request():
    with pytest.raises(ValueError, match="JSON object"):
        correlate_requests(
            [None],
            {},
        )


def test_rejects_benchmark_without_requests_array():
    with pytest.raises(ValueError, match="requests"):
        analyze_diagnostics({}, {})



def test_performance_breakdown_streaming_complete_measurements():
    result = build_performance_breakdown(
        make_request(),
        make_event(),
    )

    assert result["measurement_mode"] == "streaming"
    assert result["client"]["latency_ms"] == 1500.0
    assert result["client"]["ttft_ms"] == 100.0
    assert result["client"]["generation_ms"] == 1400.0

    assert result["decomposition"]["pre_inference_ms"] == pytest.approx(1.3)
    assert result["decomposition"]["uninstrumented_pre_inference_ms"] == pytest.approx(0.0)

    assert result["boundary_deltas"]["latency_ms"] == pytest.approx(-1.3)
    assert result["boundary_deltas"]["ttft_ms"] == pytest.approx(0.0)
    assert result["boundary_deltas"]["generation_ms"] == pytest.approx(0.0)

    assert result["quality"]["invalid_measurements"] == []
    assert result["quality"]["timing_consistent"] is True


def test_performance_breakdown_non_streaming_does_not_invent_stream_metrics():
    benchmark = make_request()
    benchmark["ttft_seconds"] = None
    benchmark["generation_seconds"] = None

    diagnostic = make_event()
    diagnostic["streaming"] = False
    diagnostic["ttft_ms"] = None
    diagnostic["generation_ms"] = None

    result = build_performance_breakdown(benchmark, diagnostic)

    assert result["measurement_mode"] == "non_streaming"
    assert result["client"]["ttft_ms"] is None
    assert result["client"]["generation_ms"] is None
    assert result["gateway"]["ttft_ms"] is None
    assert result["gateway"]["generation_ms"] is None
    assert result["boundary_deltas"]["ttft_ms"] is None
    assert result["boundary_deltas"]["generation_ms"] is None
    assert result["boundary_deltas"]["latency_ms"] == pytest.approx(-1.3)


def test_performance_breakdown_marks_invalid_measurements():
    benchmark = make_request()
    benchmark["latency_seconds"] = float("nan")
    benchmark["ttft_seconds"] = True
    benchmark["generation_seconds"] = -1.0

    diagnostic = make_event()
    diagnostic["total_ms"] = float("inf")

    result = build_performance_breakdown(benchmark, diagnostic)

    assert result["client"]["latency_ms"] is None
    assert result["client"]["ttft_ms"] is None
    assert result["client"]["generation_ms"] is None
    assert result["gateway"]["total_ms"] is None

    assert set(result["quality"]["invalid_measurements"]) == {
        "client.latency_seconds",
        "client.ttft_seconds",
        "client.generation_seconds",
        "gateway.total_ms",
    }


def test_performance_breakdown_flags_negative_uninstrumented_residual():
    diagnostic = make_event()
    diagnostic["total_ms"] = 10.0
    diagnostic["inference_ms"] = 9.0
    diagnostic["admission_wait_ms"] = 0.8
    diagnostic["routing_ms"] = 0.8

    result = build_performance_breakdown(make_request(), diagnostic)

    assert result["decomposition"]["pre_inference_ms"] == pytest.approx(1.0)
    assert result["decomposition"]["uninstrumented_pre_inference_ms"] == pytest.approx(-0.6)
    assert result["quality"]["timing_consistent"] is False


def test_print_performance_summary_displays_available_metrics(capsys):
    performance = {
        "matched_requests": 3,
        "streaming_requests": 2,
        "non_streaming_requests": 1,
        "metrics": {
            "client_latency": {
                "count": 3,
                "mean_ms": 2000.0,
                "median_ms": 1800.0,
                "p95_ms": 3000.0,
            },
            "gateway_total": {
                "count": 3,
                "mean_ms": 1500.0,
                "median_ms": 1400.0,
                "p95_ms": 2200.0,
            },
        },
        "quality": {
            "invalid_measurements": 0,
            "timing_inconsistent_requests": 0,
        },
    }

    print_performance_summary(performance)
    output = capsys.readouterr().out

    assert "PERFORMANCE SUMMARY" in output
    assert "Matched requests:           3" in output
    assert "Streaming requests:         2" in output
    assert "Client latency" in output
    assert "2000.00 / 1800.00 / 3000.00 ms (n=3)" in output
    assert "Gateway total" in output
    assert "1500.00 / 1400.00 / 2200.00 ms (n=3)" in output
    assert "Invalid measurements:       0" in output


def test_print_performance_summary_displays_na_without_samples(capsys):
    performance = {
        "matched_requests": 1,
        "streaming_requests": 1,
        "non_streaming_requests": 0,
        "metrics": {
            "client_latency": {
                "count": 0,
                "mean_ms": None,
                "median_ms": None,
                "p95_ms": None,
            },
        },
        "quality": {
            "invalid_measurements": 0,
            "timing_inconsistent_requests": 0,
        },
    }

    print_performance_summary(performance)
    output = capsys.readouterr().out

    assert "Client latency" in output
    assert "N/A (n=0)" in output
    assert "Gateway total" in output
    assert "Invalid measurements:       0" in output

