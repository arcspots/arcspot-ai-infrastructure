import copy
import json
from pathlib import Path

import pytest

from scripts.compare_native_gateway import compare, load, markdown

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/native/results"


def native_report(ttft=0.2):
    return {
        "cases": [
            {
                "configuration": {"prompt_tokens": 100, "gen_tokens": 11, "parallel": 2},
                "summary": {
                    "ttft_seconds": {"p50": ttft},
                    "inter_token_seconds": {"p50": 0.02},
                },
                "repetitions": [{"prefill_seconds": 0.8, "decode_seconds": 0.2}] * 3,
            }
        ]
    }


def http_report(ttft=0.3, prompt_tokens=100):
    request = {
        "status": "ok",
        "finish_reason": "length",
        "prompt_tokens": prompt_tokens,
        "ttft_seconds": ttft,
        "generation_seconds": 0.3,
    }
    return {
        "configuration": {"concurrency": 2, "max_tokens": 11},
        "summary": {"batch_duration_seconds": 2.0},
        "requests": [dict(request) for _ in range(4)],
    }


def test_layers_are_reduced_to_comparable_numbers():
    native, server, gateway = compare(
        [native_report()], [http_report(prompt_tokens=None)], [http_report(ttft=0.4)]
    )

    assert native["tokens_per_second"] == pytest.approx(22)
    assert server["tokens_per_second"] == gateway["tokens_per_second"] == pytest.approx(22)
    assert gateway["inter_token"] == pytest.approx(0.03)
    assert (server["ttft"], gateway["ttft"]) == (0.3, 0.4)
    assert "| 2 | gateway | 1 | 22.0 | 400 ms | 30.0 ms |" in markdown([gateway])


def test_repeated_runs_use_the_median():
    reports = [http_report(ttft=value) for value in (0.9, 0.3, 0.4)]
    rows = compare([native_report()], [], reports)
    assert [row["layer"] for row in rows] == ["in-process", "gateway"]
    assert rows[1]["ttft"] == 0.4
    assert rows[1]["runs"] == 3


def test_incomparable_reports_are_rejected():
    with pytest.raises(ValueError, match="prompt tokens"):
        compare([native_report()], [], [http_report(prompt_tokens=120)])

    short = http_report()
    short["requests"][0]["finish_reason"] = "stop"
    with pytest.raises(ValueError, match="max_tokens"):
        compare([native_report()], [], [short])

    other = copy.deepcopy(native_report())
    other["cases"][0]["configuration"]["parallel"] = 1
    with pytest.raises(ValueError, match="parallel=2"):
        compare([other], [], [http_report()])


def test_published_native_reports_match_their_raw_samples():
    reports = sorted(RESULTS.glob("*/native*.json"))
    assert reports

    for path in reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        assert report["schema_version"] == "1.0"
        assert "/" not in report["model"]["file"] and "\\" not in report["model"]["file"]
        for case in report["cases"]:
            config, repetitions = case["configuration"], case["repetitions"]
            assert len(repetitions) == report["settings"]["measured_repetitions"]

            tokens = config["parallel"] * (config["gen_tokens"] - 1)
            rates = sorted(tokens / r["decode_seconds"] for r in repetitions)
            median = rates[(len(rates) + 1) // 2 - 1]
            published = case["summary"]["generation_tokens_per_second"]["p50"]
            assert published == pytest.approx(median, rel=1e-6)
            assert all(len(r["step_seconds"]) == config["gen_tokens"] - 1 for r in repetitions)


@pytest.mark.parametrize("page", ["README.md", "benchmarks/native/README.md"])
def test_published_comparison_can_be_recomputed(page):
    run = RESULTS / "2026-12-22-xeon-4vcpu"
    native, server, gateway = (
        load(sorted(run.glob(pattern)))
        for pattern in ("native-layers-*.json", "server-*.json", "gateway-*.json")
    )
    assert markdown(compare(native, server, gateway)) in (ROOT / page).read_text(encoding="utf-8")
