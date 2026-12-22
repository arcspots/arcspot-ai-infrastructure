"""Compares the native C++ benchmark with the same load sent over HTTP.

Native reports come from benchmarks/native, HTTP reports from
scripts/benchmark.py. Several reports of one layer are treated as repeated
runs, and the median of the run-level values is shown.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

# Prompts of different length would make the layers incomparable.
PROMPT_TOLERANCE = 0.05


def native_run(report: dict[str, Any], concurrency: int, max_tokens: int) -> dict[str, float]:
    matches = [
        case
        for case in report["cases"]
        if case["configuration"]["parallel"] == concurrency
        and case["configuration"]["gen_tokens"] == max_tokens
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one native case with parallel={concurrency} and "
            f"gen_tokens={max_tokens}, found {len(matches)}."
        )

    case = matches[0]
    seconds = [r["prefill_seconds"] + r["decode_seconds"] for r in case["repetitions"]]
    return {
        "prompt_tokens": case["configuration"]["prompt_tokens"],
        "ttft": case["summary"]["ttft_seconds"]["p50"],
        "inter_token": case["summary"]["inter_token_seconds"]["p50"],
        "tokens_per_second": concurrency * max_tokens / statistics.median(seconds),
    }


def http_run(report: dict[str, Any]) -> dict[str, float | None]:
    max_tokens = report["configuration"]["max_tokens"]
    requests = report["requests"]
    # A shorter answer would lower the token count of this layer only. This
    # also gives the token count when the server reports no usage.
    if any(r["status"] != "ok" or r["finish_reason"] != "length" for r in requests):
        raise ValueError("Every HTTP request must succeed and reach max_tokens.")

    prompt_tokens = [r["prompt_tokens"] for r in requests if r["prompt_tokens"] is not None]
    return {
        "prompt_tokens": statistics.median(prompt_tokens) if prompt_tokens else None,
        "ttft": statistics.median(r["ttft_seconds"] for r in requests),
        "inter_token": statistics.median(
            r["generation_seconds"] / (max_tokens - 1) for r in requests
        ),
        "tokens_per_second": len(requests)
        * max_tokens
        / report["summary"]["batch_duration_seconds"],
    }


def median_run(runs: list[dict[str, float | None]]) -> dict[str, float | None]:
    merged: dict[str, float | None] = {}
    for key in runs[0]:
        values = [run[key] for run in runs if run[key] is not None]
        merged[key] = statistics.median(values) if values else None
    return merged


def compare(
    native: list[dict[str, Any]],
    server: list[dict[str, Any]],
    gateway: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Returns one row per layer and concurrency."""
    limits = {r["configuration"]["max_tokens"] for r in [*server, *gateway]}
    if len(limits) != 1:
        raise ValueError("All HTTP reports must use the same max_tokens.")
    max_tokens = limits.pop()

    rows = []
    for concurrency in sorted({r["configuration"]["concurrency"] for r in gateway}):
        layers = {"in-process": [native_run(r, concurrency, max_tokens) for r in native]}
        for name, reports in (("llama-server", server), ("gateway", gateway)):
            runs = [
                http_run(r) for r in reports if r["configuration"]["concurrency"] == concurrency
            ]
            if runs:
                layers[name] = runs

        merged = {name: median_run(runs) for name, runs in layers.items()}
        expected = merged["in-process"]["prompt_tokens"]
        for name, values in merged.items():
            actual = values["prompt_tokens"]
            if actual is not None and abs(actual - expected) > PROMPT_TOLERANCE * expected:
                raise ValueError(
                    f"{name} used {actual:g} prompt tokens, the native run {expected:g}."
                )
            rows.append(
                {"concurrency": concurrency, "layer": name, "runs": len(layers[name]), **values}
            )
    return rows


def markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Concurrency | Layer | Runs | Output tokens/s | TTFT P50 | Time per output token P50 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['concurrency']} | {row['layer']} | {row['runs']} "
            f"| {row['tokens_per_second']:.1f} | {row['ttft'] * 1000:.0f} ms "
            f"| {row['inter_token'] * 1000:.1f} ms |"
        )
    return "\n".join(lines)


def load(paths: list[Path]) -> list[dict[str, Any]]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, nargs="+", required=True)
    parser.add_argument("--server", type=Path, nargs="+", default=[])
    parser.add_argument("--gateway", type=Path, nargs="+", required=True)
    args = parser.parse_args()

    try:
        rows = compare(load(args.native), load(args.server), load(args.gateway))
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(markdown(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
