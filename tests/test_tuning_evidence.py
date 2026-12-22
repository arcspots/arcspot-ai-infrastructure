"""The numbers in docs/performance/tuning.md, recomputed from single requests."""
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

import pytest

TUNING = Path(__file__).resolve().parents[1] / "benchmarks" / "tuning"
ROUNDS = (1, 2, 3)


def _json(name):
    return json.loads((TUNING / name).read_text(encoding="utf-8-sig"))


def _percentile(values, p):
    ordered = sorted(values)
    return ordered[max(1, math.ceil(p / 100 * len(ordered))) - 1]


def _load(name):
    """Recompute a benchmark.py report from its individual requests."""
    report = _json(name)
    passed = [row for row in report["requests"] if row["status"] == "ok"]
    return {
        "report": report,
        "outcome": (len(passed), len(report["requests"])),
        "requests_s": len(passed) / report["summary"]["batch_duration_seconds"],
        "latency": [row["latency_seconds"] for row in passed],
        "ttft": [row["ttft_seconds"] for row in passed],
        "errors": Counter(row["http_status"] for row in report["requests"] if row not in passed),
    }


def _native(name, field, cache_mode="off", words=256):
    """Median of the case medians in a profile_prefill.py experiment."""
    return median(
        median(row[field] for row in case["samples"] if row["phase"] == "measured")
        for case in _json(name)["cases"]
        if (case["cache_mode"], case["words"]) == (cache_mode, words)
    )


@pytest.mark.parametrize(
    ("name", "outcome", "requests_s", "p50", "p95", "ttft_p95_ms"),
    [
        ("rate-3", (120, 120), 2.99, 0.488, 0.517, 44),
        ("rate-3.5", (120, 120), 3.48, 0.539, 0.560, 44),
        ("rate-3.75", (120, 120), 3.63, 0.933, 1.380, 873),
        ("rate-4", (119, 120), 3.63, 1.804, 3.185, 2661),
        ("soak-rate-3.5", (720, 720), 3.50, 0.553, 0.599, 63),
    ],
)
def test_open_loop(name, outcome, requests_s, p50, p95, ttft_p95_ms):
    run = _load(f"open-loop/{name}.json")
    assert run["report"]["configuration"]["load_mode"] == "open"
    assert run["outcome"] == outcome
    assert round(run["requests_s"], 2) == requests_s
    assert round(_percentile(run["latency"], 50), 3) == p50
    assert round(_percentile(run["latency"], 95), 3) == p95
    assert round(_percentile(run["ttft"], 95) * 1000) == ttft_p95_ms


def test_soak_latency_does_not_drift():
    latency = _load("open-loop/soak-rate-3.5.json")["latency"]
    quarters = [_percentile(latency[i : i + 180], 95) for i in range(0, 720, 180)]
    assert [round(value * 1000) for value in quarters] == [590, 606, 587, 611]


def test_open_loop_errors():
    assert _load("open-loop/rate-4.json")["errors"] == {503: 1}
    limited = _load("open-loop/rate-limited-rate-4.json")
    assert limited["outcome"] == (88, 120)
    assert limited["errors"] == {429: 32}


@pytest.mark.parametrize(
    ("name", "concurrency", "outcome"),
    [
        ("ctx2048-c1", 1, (4, 4)),
        ("ctx2048-c2", 2, (12, 12)),
        ("ctx2048-c3", 3, (12, 12)),
        ("ctx2048-c4", 4, (0, 120)),
        ("ctx2048-c4-repeat", 4, (0, 8)),
        ("ctx2048-c4-shorter-prompt", 4, (12, 12)),
        ("ctx4096-c4-first", 4, (8, 8)),
        ("ctx4096-c4", 4, (120, 120)),
    ],
)
def test_kv_context(name, concurrency, outcome):
    run = _load(f"kv-context/{name}.json")
    assert run["report"]["configuration"]["concurrency"] == concurrency
    assert run["outcome"] == outcome
    for row in run["report"]["requests"]:
        if row["status"] != "ok":
            assert "Context size has been exceeded" in row["error"]


def test_kv_context_runs_send_the_same_prompt():
    names = ["ctx2048-c1", "ctx2048-c2", "ctx2048-c3", "ctx2048-c4", "ctx4096-c4"]
    prompts = {_json(f"kv-context/{name}.json")["configuration"]["prompt"] for name in names}
    assert len(prompts) == 1


@pytest.mark.parametrize(
    ("name", "requests_s", "p95", "ttft_p50_ms"),
    [
        ("disabled", 1.04, 3.885, 2235),
        ("cold", 1.00, 4.369, 2365),
        ("warm-1", 3.37, 1.213, 327),
        ("warm-2", 3.24, 1.261, 375),
        ("short-unique", 2.88, 1.469, 558),
        ("short-fixed", 3.75, 1.134, 235),
        ("medium-unique", 1.87, 2.226, 1324),
        ("medium-fixed", 3.59, 1.374, 245),
    ],
)
def test_prompt_cache(name, requests_s, p95, ttft_p50_ms):
    run = _load(f"prompt-cache/{name}.json")
    assert run["outcome"] == (120, 120)
    assert round(run["requests_s"], 2) == requests_s
    assert round(_percentile(run["latency"], 95), 3) == p95
    assert round(_percentile(run["ttft"], 50) * 1000) == ttft_p50_ms


def test_prompt_cache_gain():
    disabled = _load("prompt-cache/disabled.json")["requests_s"]
    warm = [_load(f"prompt-cache/warm-{index}.json")["requests_s"] for index in (1, 2)]
    assert [round(value / disabled, 1) for value in warm] == [3.2, 3.1]


def test_cpu_against_gpu():
    decode = {
        device: median(
            _native(f"cpu-gpu/decode/round-{index}-{device}.json", "generation_ms", "on")
            for index in ROUNDS
        )
        for device in ("cpu", "vulkan")
    }
    assert {device: round(value) for device, value in decode.items()} == {
        "cpu": 3114,
        "vulkan": 1594,
    }
    assert round(decode["cpu"] / decode["vulkan"], 2) == 1.95

    prefill_cpu = _native("cpu-gpu/prefill-cpu.json", "prefill_ms")
    prefill_gpu = _native("gpu-clocks/p0/experiment.json", "prefill_ms")
    assert (round(prefill_cpu), round(prefill_gpu)) == (1680, 356)
    assert round(prefill_cpu / prefill_gpu, 1) == 4.7


def test_gpu_clocks():
    clocks = {}
    for state in ("p3", "p0"):
        with (TUNING / f"gpu-clocks/{state}/gpu-state.csv").open(encoding="utf-8-sig") as handle:
            rows = [row for row in csv.DictReader(handle) if float(row["utilization.gpu [%]"]) >= 50]
        assert {row["pstate"] for row in rows} == {state.upper()}
        clocks[state] = [
            median(float(row[f"clocks.current.{part} [MHz]"]) for row in rows)
            for part in ("graphics", "memory")
        ]
    assert clocks == {"p3": [1303, 2504], "p0": [1708, 3504]}
    assert [round(fast / slow, 2) for slow, fast in zip(clocks["p3"], clocks["p0"])] == [1.31, 1.40]

    times = {
        field: [_native(f"gpu-clocks/{state}/experiment.json", field) for state in ("p3", "p0")]
        for field in ("prefill_ms", "generation_ms")
    }
    assert [round(value, 1) for value in times["prefill_ms"]] == [475.2, 356.1]
    assert [round(value, 1) for value in times["generation_ms"]] == [122.2, 87.8]
    assert round(times["prefill_ms"][0] / times["prefill_ms"][1], 2) == 1.33
    assert round(times["generation_ms"][0] / times["generation_ms"][1], 2) == 1.39


@pytest.mark.parametrize(
    ("ubatch", "words", "reference", "changed", "difference"),
    [
        (128, 96, 135.8, 136.7, 0.6),
        (128, 256, 360.5, 321.4, -10.9),
        (128, 768, 850.4, 894.3, 5.2),
        (256, 96, 135.7, 136.8, 0.8),
        (256, 256, 358.2, 309.1, -13.7),
        (256, 768, 845.9, 854.9, 1.1),
    ],
)
def test_ubatch(ubatch, words, reference, changed, difference):
    before, after = (
        median(
            _native(f"ubatch/{ubatch}/round-{index}-{name}.json", "prefill_ms", words=words)
            for index in ROUNDS
        )
        for name in ("reference", f"ubatch-{ubatch}")
    )
    assert (round(before, 1), round(after, 1)) == (reference, changed)
    assert round((after / before - 1) * 100, 1) == difference


@pytest.mark.parametrize(
    ("concurrency", "reference", "changed"),
    [(2, [1.73, 1.81, 1.82], [1.66, 1.73, 1.76]), (4, [1.52, 1.96, 1.99], [1.58, 1.93, 1.94])],
)
def test_ubatch_through_the_gateway(concurrency, reference, changed):
    for name, expected in (("reference", reference), ("ubatch-256", changed)):
        runs = [
            _load(f"ubatch/gateway/round-{index}-{name}-c{concurrency}.json") for index in ROUNDS
        ]
        assert [run["outcome"] for run in runs] == [(20, 20)] * 3
        assert sorted(round(run["requests_s"], 2) for run in runs) == expected


@pytest.mark.parametrize(
    ("name", "requests_s"),
    [
        ("off-first", 3.59),
        ("off-repeat", 3.78),
        ("off-120", 3.91),
        ("on-first", 3.77),
        ("on-repeat", 3.96),
        ("on-120", 3.83),
    ],
)
def test_continuous_batching(name, requests_s):
    run = _load(f"continuous-batching/{name}.json")
    assert run["outcome"][0] == run["outcome"][1]
    assert round(run["requests_s"], 2) == requests_s


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("baseline", {1: [79.8, 80.6, 80.8], 2: [112.2, 120.1, 120.3], 4: [144.7, 149.6, 150.9]}),
        ("threads-2", {1: [79.3, 79.7, 80.5], 2: [115.4, 116.7, 116.7], 4: [143.1, 144.1, 152.5]}),
    ],
)
def test_threads(name, expected):
    rates = {1: [], 2: [], 4: []}
    for case in _json(f"threads/{name}.json")["cases"]:
        tokens = sum(row["generated_tokens"] for row in case["measured"])
        assert tokens == 20 * 128
        rates[case["concurrency"]].append(round(tokens / case["measured_duration_seconds"], 1))
    assert {concurrency: sorted(values) for concurrency, values in rates.items()} == expected
