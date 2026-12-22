import json
import os
import re
import socket
import sys
from pathlib import Path

import httpx
import pytest

from scripts import benchmark_vllm as bench

FAKE_VLLM = Path(__file__).with_name("fake_vllm.py")
needs_posix = pytest.mark.skipif(os.name != "posix", reason="vLLM runs on Linux only")


def case(configuration, speed, concurrency=8, failed=0, **changes):
    return {
        "configuration": configuration,
        "gpus": bench.CONFIGURATIONS[configuration]["gpus"],
        "concurrency": concurrency,
        "model": "m",
        "revision": None,
        "prompt_tokens": 512,
        "output_tokens": 128,
        "summary": {
            "output_tokens_per_second": speed,
            "requests_failed": failed,
            "ttft_seconds": {"p50": 0.1, "p95": 0.2},
            "time_per_output_token_seconds": {"p50": 0.02},
        },
        **changes,
    }


def test_prompts_are_exact_repeatable_and_unique():
    prompt = bench.make_prompt(42, "c1/r1/0", 512)
    assert len(prompt) == 512
    assert prompt == bench.make_prompt(42, "c1/r1/0", 512)
    assert prompt[:16] != bench.make_prompt(42, "c1/r1/1", 512)[:16]


def test_only_tensor_parallel_splits_the_model(tmp_path):
    args = bench.parse_args(["--output", str(tmp_path), "--revision", "abc"])
    command = bench.server_command(args, [0, 1], 8101)
    assert command[:3] == ["vllm", "serve", "Qwen/Qwen2.5-7B-Instruct"]
    assert command[command.index("--tensor-parallel-size") + 1] == "2"
    assert command[command.index("--max-model-len") + 1] == "640"
    command = bench.server_command(args, [1], 8102)
    assert command[command.index("--tensor-parallel-size") + 1] == "1"


def test_comparison_uses_medians_and_the_one_gpu_baseline():
    cases = [case("one-gpu", speed) for speed in (90, 100, 500)]
    cases += [case("two-replicas", 190), case("two-replicas", 1, failed=1)]
    one, two = bench.compare(cases, gpu_price_per_hour=0.36)
    assert (one["output_tokens_per_second"], one["runs"], one["speedup"]) == (100, 3, 1)
    assert (two["runs"], two["speedup"]) == (1, 1.9)
    # US$0.36/hour is US$0.0001/second, for 100 tokens.
    assert one["cost_per_million_output_tokens"] == pytest.approx(1.0)
    assert two["cost_per_million_output_tokens"] == pytest.approx(2 / 1.9)
    assert "| 8 | two-replicas | 1 | 190 | 1.90x | 100 ms | 200 ms | 20.0 ms | 1.05 |" in (
        bench.markdown([two])
    )


def test_missing_baseline_is_shown_as_unavailable():
    (row,) = bench.compare([case("tensor-parallel", 100)])
    assert row["speedup"] is None
    assert "| 100 | n/a |" in bench.markdown([row])


def test_different_workloads_are_not_compared():
    with pytest.raises(ValueError, match="cannot be compared"):
        bench.compare([case("one-gpu", 1), case("two-replicas", 1, prompt_tokens=64)])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "message"),
    [
        ('data: {"choices": [{"text": "x"}]}\n\n', "without \\[DONE\\]"),
        ('data: {"error": {"message": "boom"}}\n\n', "boom"),
        (
            'data: {"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1}}\n\n'
            "data: [DONE]\n\n",
            "Expected 2 prompt and 4 output tokens",
        ),
    ],
)
async def test_broken_or_short_answers_count_as_errors(body, message):
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=body))
    async with httpx.AsyncClient(transport=transport) as client:
        result = await bench.one_request(client, "http://server", "m", [1, 2], 4)
    assert result["status"] == "error"
    assert re.search(message, result["error"])


@pytest.fixture
def fake_vllm(monkeypatch):
    original = bench.server_command
    extra: list[str] = []
    monkeypatch.setattr(
        bench,
        "server_command",
        lambda *a: [sys.executable, str(FAKE_VLLM), *original(*a)[1:], *extra],
    )
    monkeypatch.setattr(bench, "read_gpus", lambda: [{"gpu": 0, "memory_mib": 10}])
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        monkeypatch.setattr(bench, "BASE_PORT", probe.getsockname()[1])
    return extra


def arguments(output, *extra):
    return [
        "--output", str(output), "--concurrency", "1", "4", "--repetitions", "2",
        "--prompt-tokens", "8", "--output-tokens", "4", "--min-requests", "8", *extra,
    ]


def assert_no_server_left():
    for port in (bench.BASE_PORT, bench.BASE_PORT + 1):
        with socket.socket() as probe:
            assert probe.connect_ex(("127.0.0.1", port)) != 0


@needs_posix
def test_full_run_writes_raw_results_and_a_summary(fake_vllm, tmp_path):
    output = tmp_path / "results"
    assert bench.main(arguments(output, "--gpu-price-per-hour", "0.5")) == 0

    for name in bench.CONFIGURATIONS:
        assert len(list((output / name).glob("*.json"))) == 4
    report = json.loads((output / "two-replicas/c4-r1.json").read_text())
    assert report["summary"]["requests_total"] == 16
    assert {request["server"] for request in report["requests"]} == {0, 1}
    assert report["gpu_samples"]
    experiment = json.loads((output / "experiment.json").read_text())
    assert set(experiment["outcomes"].values()) == {"complete"}
    assert len(experiment["server_commands"]["two-replicas"]) == 2
    assert len((output / "summary.md").read_text().splitlines()) == 2 + 6
    assert_no_server_left()

    assert bench.main(arguments(output)) == 2  # never mixes two runs


@needs_posix
def test_one_failed_configuration_keeps_the_others(fake_vllm, tmp_path):
    fake_vllm.append("--fail-tensor-parallel")
    assert bench.main(arguments(tmp_path)) == 1
    outcomes = json.loads((tmp_path / "experiment.json").read_text())["outcomes"]
    assert outcomes["one-gpu"] == outcomes["two-replicas"] == "complete"
    assert "stopped while starting" in outcomes["tensor-parallel"]
    assert "NCCL error" in (tmp_path / "logs/tensor-parallel-0.log").read_text()


@needs_posix
def test_time_limit_stops_the_servers(fake_vllm, tmp_path):
    fake_vllm.extend(["--token-delay", "5"])
    limit = arguments(tmp_path, "--time-limit-minutes", "0.05")
    assert bench.main(limit) == 1
    outcomes = json.loads((tmp_path / "experiment.json").read_text())["outcomes"]
    assert all("Time limit" in outcome or "in time" in outcome for outcome in outcomes.values())
    assert_no_server_left()
