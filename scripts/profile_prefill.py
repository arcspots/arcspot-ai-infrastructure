"""Compare native llama.cpp prefill with prompt caching disabled and enabled."""

import argparse
import csv
import itertools
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from profile_inference import (
    NATIVE_COUNTERS,
    Telemetry,
    base_url,
    counter_changes,
    ratio,
    utc_now,
    write_json,
)

TIMING_FIELDS = {
    "prompt_n": "processed_tokens",
    "cache_n": "cached_tokens",
    "prompt_ms": "prefill_ms",
    "predicted_n": "generated_tokens",
    "predicted_ms": "generation_ms",
}


def post_json(url, payload, timeout, response_path):
    request = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except HTTPError as exc:
        response_path.write_bytes(exc.read())
        raise RuntimeError(f"HTTP {exc.code}; response saved in {response_path.name}") from exc
    try:
        decoded = json.loads(raw.decode("utf-8"))
        elapsed_ms = (time.perf_counter() - started) * 1000
    finally:
        response_path.write_bytes(raw)
    return decoded, elapsed_ms


def measurement(response, cache_mode, max_tokens, elapsed_ms):
    if not isinstance(response, dict) or response.get("error"):
        raise ValueError("The native response must be a successful JSON object")
    if response.get("truncated"):
        raise ValueError("Input was truncated; this measurement cannot describe the requested input")
    timings = response.get("timings") or {}
    result = {"client_elapsed_ms": elapsed_ms}
    for field, column in TIMING_FIELDS.items():
        value = timings.get(field)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"Missing or invalid native timing field: {field}")
        if field.endswith("_n") and not float(value).is_integer():
            raise ValueError(f"Token count must be an integer: {field}")
        result[column] = value
    if cache_mode == "off" and result["cached_tokens"] != 0:
        raise ValueError("Cache reuse was reported with cache_prompt=false")
    if result["generated_tokens"] > max_tokens:
        raise ValueError("The generated token count exceeded n_predict")
    result["total_input_tokens"] = result["processed_tokens"] + result["cached_tokens"]
    return result


def summarize_samples(samples):
    measured = [sample for sample in samples if sample["phase"] == "measured"]
    summary = {"count": len(measured)}
    for metric in (
        "processed_tokens", "cached_tokens", "total_input_tokens", "generated_tokens",
        "prefill_ms", "generation_ms", "client_elapsed_ms",
    ):
        values = [sample[metric] for sample in measured]
        summary[metric] = {
            "median": statistics.median(values) if values else None,
            "min": min(values) if values else None,
            "max": max(values) if values else None,
        }
    return summary


def snapshot(telemetry, native_url):
    return {
        "timestamp_utc": utc_now(),
        "native": telemetry.fetch(native_url + "/metrics"),
    }


def median(case, metric):
    return case.get("summary", {}).get(metric, {}).get("median")


def comparison_rows(manifest):
    rows = []
    for case in manifest["cases"]:
        row = {
            "case_number": case["case_number"],
            "repeat": case["repeat"],
            "words": case["words"],
            "cache_mode": case["cache_mode"],
            "status": case["status"],
            "measured_samples": case.get("summary", {}).get("count", 0),
        }
        for metric in (
            "total_input_tokens", "processed_tokens", "cached_tokens", "generated_tokens",
            "prefill_ms", "generation_ms", "client_elapsed_ms",
        ):
            row[metric + "_median"] = median(case, metric)
        rows.append(row)
    return rows


def save_outputs(root, manifest):
    write_json(root / "experiment.json", manifest)
    rows = comparison_rows(manifest)
    if not rows:
        return
    with (root / "comparison.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# ARCSPOT native prefill experiment", "",
        "| Repeat | Words | Cache | State | Samples | Input tokens | Reused tokens | Prefill median ms | Generation median ms | Client median ms |",
        "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        cells = []
        for column in (
            "repeat", "words", "cache_mode", "status", "measured_samples",
            "total_input_tokens_median", "cached_tokens_median",
            "prefill_ms_median", "generation_ms_median", "client_elapsed_ms_median",
        ):
            value = row[column]
            if isinstance(value, float):
                value = f"{value:.3f}"
            cells.append("N/A" if value is None else str(value))
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend([
        "", "## Paired comparisons", "",
        "| Repeat | Words | Prefill speedup off/on | Client time reduction % |",
        "|---:|---:|---:|---:|",
    ])
    pairs = {}
    for case in manifest["cases"]:
        if case["status"] == "passed":
            pairs.setdefault((case["repeat"], case["words"]), {})[case["cache_mode"]] = case
    for (repeat, words), pair in pairs.items():
        if "off" not in pair or "on" not in pair:
            continue
        speedup = ratio(median(pair["off"], "prefill_ms"), median(pair["on"], "prefill_ms"))
        client_ratio = ratio(median(pair["on"], "client_elapsed_ms"), median(pair["off"], "client_elapsed_ms"))
        speedup_text = f"{speedup:.2f}" if speedup is not None else "N/A"
        reduction_text = f"{100 * (1 - client_ratio):.2f}" if client_ratio is not None else "N/A"
        lines.append(f"| {repeat} | {words} | {speedup_text} | {reduction_text} |")
    lines.extend([
        "", "Measurements use the native /completion endpoint, sequential requests and one selected slot.",
        "", "Each case has its own warmup. Medians use measured samples only. Cache counters and server snapshots include the case warmup.",
        "", "Cache modes describe cache_prompt configuration. Actual processed and reused token counts are recorded per response. Generated token counts can be lower than n_predict.",
        "", "Native prefill and generation timings are distinct from client elapsed time. Shared-server traffic can affect resource contention and counter deltas.",
        "", "The prompt-cache experiment keeps the model loaded. CPU/GPU initialization, temperature and clock state can still vary between cases. Repetition order alternates cache modes.",
    ])
    (root / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_case(args, telemetry, root, case):
    directory = root / case["directory"]
    directory.mkdir()
    payload = {
        "prompt": case["prompt"], "n_predict": args.max_tokens,
        "cache_prompt": case["cache_mode"] == "on", "id_slot": args.slot,
        "stream": False, "temperature": 0, "seed": args.seed,
    }
    write_json(directory / "request.json", payload)
    before = snapshot(telemetry, args.native_url)
    write_json(directory / "before.json", before)
    case["samples"] = []
    try:
        for index in range(args.warmup + args.requests):
            phase = "warmup" if index < args.warmup else "measured"
            response_path = directory / f"response-{index + 1:03d}-{phase}.json"
            response, elapsed_ms = post_json(
                args.native_url + "/completion", payload, args.timeout, response_path,
            )
            record = measurement(response, case["cache_mode"], args.max_tokens, elapsed_ms)
            if record["total_input_tokens"] < case["tokenizer_text_tokens"]:
                raise ValueError("Effective input was shorter than the tokenized text")
            record.update({"index": index + 1, "phase": phase, "timestamp_utc": utc_now()})
            case["samples"].append(record)
        case["status"] = "passed"
    except KeyboardInterrupt:
        case["status"] = "interrupted"
        raise
    except Exception as exc:
        case["status"] = "failed"
        case["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        after = snapshot(telemetry, args.native_url)
        write_json(directory / "after.json", after)
        changes, issues = counter_changes(before["native"] or {}, after["native"] or {}, NATIVE_COUNTERS)
        start_before = (before["native"] or {}).get("process_start_time_seconds")
        start_after = (after["native"] or {}).get("process_start_time_seconds")
        if start_before is not None and start_after is not None and start_before != start_after:
            changes = {name: None for name in NATIVE_COUNTERS}
            issues.append("Native server restarted between snapshots")
        case["native_counter_deltas"] = changes
        case["telemetry_issues"] = issues
        case["telemetry_warnings"] = sorted(telemetry.errors)
        case["summary"] = summarize_samples(case["samples"])
        if case["cache_mode"] == "on" and median(case, "cached_tokens") == 0:
            case["telemetry_issues"].append("Cache enabled but no reuse observed in the median sample")
        if case["samples"]:
            with (directory / "samples.csv").open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=list(case["samples"][0]))
                writer.writeheader()
                writer.writerows(case["samples"])
        write_json(directory / "case.json", case)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-url", type=base_url, default="http://127.0.0.1:9931")
    parser.add_argument("--word-counts", type=int, nargs="+", default=[16, 96, 256])
    parser.add_argument("--cache-modes", choices=("off", "on"), nargs="+", default=["off", "on"])
    parser.add_argument("--requests", type=int, default=5, help="Measured requests per case")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup requests per case")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--slot", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--telemetry-timeout", type=float, default=5)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    if min(args.requests, args.repeats, args.max_tokens, *args.word_counts) < 1:
        parser.error("Requests, repeats, output budget and word counts must be positive")
    if args.warmup < 0 or args.slot < 0:
        parser.error("Warmup and slot must be nonnegative")
    for name in ("timeout", "telemetry_timeout"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if len(args.word_counts) != len(set(args.word_counts)) or len(args.cache_modes) != len(set(args.cache_modes)):
        parser.error("Word counts and cache modes must be unique")
    return args


def main(argv=None):
    args = parse_args(argv)
    root = args.output_dir.resolve() / ("prefill-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f"))
    root.mkdir(parents=True)
    telemetry_args = argparse.Namespace(no_gpu=True, telemetry_timeout=args.telemetry_timeout)
    telemetry = Telemetry(telemetry_args)
    configuration = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    manifest = {
        "schema_version": "1.0", "status": "running", "started_utc": utc_now(),
        "scope": "Native completion, sequential requests, raw text input, fixed slot",
        "configuration": configuration, "cases": [],
    }
    save_outputs(root, manifest)
    print(f"Experiment directory: {root}", flush=True)
    try:
        health = telemetry.fetch(args.native_url + "/health", as_json=True)
        if not isinstance(health, dict) or health.get("status") != "ok":
            raise RuntimeError("Native server health is unavailable or not ok")
        props = telemetry.fetch(args.native_url + "/props", as_json=True)
        if not isinstance(props, dict):
            raise RuntimeError("Native properties are unavailable")
        manifest["native_properties"] = {
            key: props.get(key) for key in ("total_slots", "model_path", "default_generation_settings")
        }
        slots = props.get("total_slots")
        if isinstance(slots, int) and args.slot >= slots:
            raise ValueError(f"Requested slot {args.slot} exceeds total_slots={slots}")
        prompts = {}
        for words in args.word_counts:
            prompt = "Read the following words. Reply with one short sentence.\n" + "alpha " * words
            tokenization, _ = post_json(
                args.native_url + "/tokenize", {"content": prompt, "add_special": False},
                args.timeout, root / f"tokenization-{words}.json",
            )
            if not isinstance(tokenization, dict) or not isinstance(tokenization.get("tokens"), list):
                raise ValueError("Tokenization response must contain a tokens array")
            token_count = len(tokenization["tokens"])
            context = (props.get("default_generation_settings") or {}).get("n_ctx")
            if isinstance(context, int) and token_count + args.max_tokens > context:
                raise ValueError(f"Input {token_count} plus output budget exceeds reported context {context}")
            prompts[words] = {"text": prompt, "text_tokens": token_count}
        manifest["prompts"] = prompts
        case_number = 0
        for repeat in range(1, args.repeats + 1):
            modes = args.cache_modes if repeat % 2 else list(reversed(args.cache_modes))
            for words, mode in itertools.product(args.word_counts, modes):
                case_number += 1
                case = {
                    "case_number": case_number, "repeat": repeat, "words": words,
                    "cache_mode": mode, "prompt": prompts[words]["text"],
                    "tokenizer_text_tokens": prompts[words]["text_tokens"],
                    "directory": f"case-{case_number:03d}-w{words}-cache-{mode}",
                    "status": "running",
                }
                manifest["cases"].append(case)
                save_outputs(root, manifest)
                telemetry.errors.clear()
                print(f"Running {case['directory']}", flush=True)
                try:
                    run_case(args, telemetry, root, case)
                finally:
                    save_outputs(root, manifest)
                print(
                    f"passed: samples={case['summary']['count']}, "
                    f"prefill median={median(case, 'prefill_ms'):.3f} ms, "
                    f"reused tokens={median(case, 'cached_tokens')}",
                    flush=True,
                )
        manifest["status"] = "completed"
        return 0
    except KeyboardInterrupt:
        manifest["status"] = "interrupted"
        return 130
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        print(manifest["error"], file=sys.stderr)
        return 1
    finally:
        manifest["finished_utc"] = utc_now()
        warnings = set(telemetry.errors)
        for case in manifest["cases"]:
            warnings.update(case.get("telemetry_warnings", []))
        manifest["telemetry_warnings"] = sorted(warnings)
        save_outputs(root, manifest)
        print(f"Reports saved in {root}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
