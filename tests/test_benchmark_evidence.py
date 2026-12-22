"""Published benchmark data must be free of local paths and support the README."""
import csv
import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

import pytest

from scripts.finalize_stream_interruption import audit_saved_request
from scripts.profile_inflight_failover import verify_saved_request

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "benchmarks"
# The C++ benchmark keeps its source next to its results. Its string escapes
# look like network paths, and source is not evidence.
NOT_EVIDENCE = {".md", ".cpp", ".hpp"}
RAW_FILES = sorted(
    path for path in EVIDENCE.rglob("*") if path.is_file() and path.suffix not in NOT_EVIDENCE
)
LOCAL_PATH = re.compile(
    r"(?<![A-Za-z])[A-Za-z]:(?:\\|/(?!/))|\\\\[A-Za-z0-9]|/(?:home|Users)/",
)


@pytest.mark.parametrize(
    "text",
    [r"Z:\\project", "C:/Users/someone", r"\\\\host\\share", "/home/someone/x"],
)
def test_local_path_pattern_finds_paths(text):
    assert LOCAL_PATH.search(text)


def test_local_path_pattern_allows_urls():
    assert not LOCAL_PATH.search("http://127.0.0.1:8000/v1/models")


def _json(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8-sig"))


def _csv(name):
    with (EVIDENCE / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _strings(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)
    elif isinstance(node, str):
        yield node


def _percentile(values, p):
    ordered = sorted(values)
    return ordered[max(1, math.ceil(p / 100 * len(ordered))) - 1]


def _measure(report):
    """Recompute a benchmark report from its individual requests."""
    passed = [request for request in report["requests"] if request["status"] == "ok"]
    tokens = sum(request["completion_tokens"] for request in passed)
    return {
        "requests": len(report["requests"]),
        "passed": len(passed),
        "tokens": tokens,
        "tokens_s": tokens / report["summary"]["batch_duration_seconds"],
        "latency": [request["latency_seconds"] for request in passed],
        "ttft": [request["ttft_seconds"] for request in passed],
    }


def _report(folder):
    (path,) = (EVIDENCE / folder).glob("arcspot_*.json")
    return _measure(_json(path.relative_to(EVIDENCE)))


def test_raw_files_have_no_local_paths():
    assert RAW_FILES
    offenders = []
    for path in RAW_FILES:
        text = path.read_text(encoding="utf-8-sig")
        # Decode JSON first: escapes such as "\\\\n" look like a network path.
        values = _strings(json.loads(text)) if path.suffix == ".json" else [text]
        if any(LOCAL_PATH.search(value) for value in values):
            offenders.append(path.relative_to(ROOT).as_posix())
    assert offenders == []


def test_raw_data_folders_are_listed_in_the_index():
    index = (EVIDENCE / "README.md").read_text(encoding="utf-8")
    folders = {path.relative_to(EVIDENCE).parts[0] for path in RAW_FILES}
    assert [folder for folder in sorted(folders) if f"]({folder})" not in index] == []


def test_overload_run():
    report = _json("mock-overload/overload_c20.json")
    outcomes = Counter(request["http_status"] for request in report["requests"])
    assert outcomes == {200: 14, 503: 6}


@pytest.mark.parametrize(
    ("concurrency", "tokens_s", "latency_p50", "ttft_p50_ms"),
    [(1, 67.06, 0.440, 71), (2, 82.24, 0.755, 156), (4, 92.21, 1.293, 183)],
)
def test_single_worker_gateway_runs(concurrency, tokens_s, latency_p50, ttft_p50_ms):
    folders = sorted((EVIDENCE / "gateway-single-worker").glob(f"case-*-c{concurrency}-*"))
    runs = [_report(folder.relative_to(EVIDENCE)) for folder in folders]

    assert [(run["requests"], run["passed"]) for run in runs] == [(100, 100)] * 3
    assert round(median(run["tokens_s"] for run in runs), 2) == tokens_s
    assert round(median(_percentile(run["latency"], 50) for run in runs), 3) == latency_p50
    assert round(median(_percentile(run["ttft"], 50) for run in runs) * 1000) == ttft_p50_ms


@pytest.mark.parametrize(
    ("batch", "requests", "tokens_s", "latency_p95", "attempts"),
    [
        ("distribution", 40, 110.48, 2.444, ["20", "20"]),
        ("isolation", 20, 91.67, 1.714, ["20", "0"]),
        ("recovery", 40, 104.95, 2.522, ["20", "20"]),
    ],
)
def test_two_worker_batches(batch, requests, tokens_s, latency_p95, attempts):
    run = _report(f"two-worker/{batch}")
    workers = _csv(f"two-worker/{batch}/distribution.csv")

    assert (run["requests"], run["passed"], run["tokens"]) == (requests, requests, requests * 64)
    assert round(run["tokens_s"], 2) == tokens_s
    assert round(_percentile(run["latency"], 95), 3) == latency_p95
    assert [row["Worker"] for row in workers] == ["llama-9931", "llama-9932"]
    assert [row["Successful"] for row in workers] == attempts


def test_detection_and_recovery_times():
    isolation = _json("two-worker/isolation/isolation-result.json")
    recovery = _json("two-worker/recovery/recovery-result.json")
    detection = _json("two-worker/isolation/detection.json")["observations"]
    timeline = _json("two-worker/recovery/recovery-timeline.json")["observations"]

    assert round(isolation["observed_detection_seconds"], 2) == 7.18
    assert detection[-1]["seconds_since_stop"] == isolation["observed_detection_seconds"]
    assert round(recovery["gateway_recovery_seconds_observed"], 2) == 3.63
    assert (
        timeline[-1]["seconds_since_launch_request"]
        == recovery["gateway_recovery_seconds_observed"]
    )


def test_non_streaming_fault_was_retried():
    folder = EVIDENCE / "inflight-faults/non-streaming"
    proof = verify_saved_request(folder)
    response = _json("inflight-faults/non-streaming/client-response.json")

    assert proof["functional_failover_passed"] and proof["diagnostic_proof_passed"]
    assert proof["http_status"] == 200
    assert [
        (row["successful_executions"], row["failed_executions"])
        for row in proof["attempt_deltas"]
    ] == [(0, 1), (1, 0)]
    assert response["body"]["usage"]["completion_tokens"] == 128


def test_streaming_fault_was_reported_to_the_client():
    proof = audit_saved_request(EVIDENCE / "inflight-faults/streaming")
    trace = _json("inflight-faults/streaming/client-stream.json")
    first = datetime.fromisoformat(trace["events"][0]["received_at_utc"])
    started = datetime.fromisoformat(trace["started_at_utc"])

    assert proof["request_contract_passed"]
    assert proof["event_count"] == 84
    assert '"content"' in trace["events"][81]["data"]
    assert "inference_provider_error" in trace["events"][82]["data"]
    assert trace["events"][83]["data"] == "[DONE]"
    assert round((first - started).total_seconds() * 1000) == 192


def test_prefill_medians():
    experiment = _json("native-prefill/experiment.json")
    medians = {"off": [], "on": []}
    for case in experiment["cases"]:
        measured = [row for row in case["samples"] if row["phase"] == "measured"]
        if case["words"] != 256:
            continue
        assert len(measured) == 20
        medians[case["cache_mode"]].append(median(row["prefill_ms"] for row in measured))
        if case["cache_mode"] == "on":
            assert {row["cached_tokens"] for row in measured} == {267}

    assert [round(value) for value in sorted(medians["off"])] == [347, 349, 349]
    assert [round(value) for value in medians["on"]] == [13, 13, 13]


@pytest.mark.parametrize(
    ("index", "tokens_s", "client_p50"), [(0, 79.71, 1.603), (1, 153.04, 3.344)]
)
def test_fixed_output_decode(index, tokens_s, client_p50):
    case = _json("native-decode/experiment.json")["cases"][index]
    tokens = sum(row["generated_tokens"] for row in case["measured"])

    assert tokens == 12 * 128
    assert round(tokens / case["measured_duration_seconds"], 2) == tokens_s
    client = median(row["client_elapsed_ms"] for row in case["measured"])
    assert round(client / 1000, 3) == client_p50


def test_early_streaming_benchmark():
    run = _report("early-streaming")

    assert (run["requests"], run["passed"], run["tokens"]) == (20, 20, 640)
    assert round(run["tokens_s"], 1) == 74.7
    assert [round(_percentile(run["latency"], p), 3) for p in (50, 95, 99)] == [0.411, 0.440, 0.703]
    assert [round(_percentile(run["ttft"], p), 3) for p in (50, 95, 99)] == [0.021, 0.024, 0.106]
