#!/usr/bin/env python3
"""Fixed-output native llama.cpp benchmark; Python standard library only.

Synthetic timing workload: ignore_eos=True, no text stop sequences, warm prompt
cache, one serial request stream per selected slot. No CPU/GPU sampler is added.
Native server rates and end-to-end batch throughput are separate measurements.
"""

import argparse
import concurrent.futures
import csv
import datetime as dt
import json
import math
import os
from pathlib import Path
import platform
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


VERSION = "1.0"
PROMPT = "Write a detailed technical explanation of how an inference server generates tokens."
COUNTERS = (
    "llamacpp:prompt_tokens_total", "llamacpp:prompt_tokens_cached_total",
    "llamacpp:prompt_seconds_total", "llamacpp:tokens_predicted_total",
    "llamacpp:tokens_predicted_seconds_total",
)


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = int(position)
    return values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (position - lower)


def distribution(values):
    return {"count": len(values), "p50": percentile(values, .5),
            "p95": percentile(values, .95), "p99": percentile(values, .99)}


def http(base, endpoint, timeout, payload=None, text=False):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(base + endpoint, data=data,
                                    headers={"Content-Type": "application/json"})
    # Local native endpoint: avoid routing localhost calls through proxy variables.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        body = response.read().decode("utf-8")
    return body if text else json.loads(body)


def metrics_snapshot(args):
    try:
        raw = http(args.native_url, "/metrics", args.timeout, text=True)
        values = {}
        for line in raw.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] in COUNTERS:
                value = float(parts[1])
                if math.isfinite(value):
                    values[parts[0]] = value
        return {"timestamp_utc": utc_now(), "counters": values, "error": None}
    except Exception as error:
        return {"timestamp_utc": utc_now(), "counters": {}, "error": str(error)}


def one_request(args, slot, index, phase):
    payload = {"prompt": args.prompt, "n_predict": args.tokens,
               "ignore_eos": True, "stop": [], "cache_prompt": True,
               "id_slot": slot, "temperature": 0, "seed": args.seed,
               "stream": False}
    row = {"index": index, "slot": slot, "phase": phase,
           "started_utc": utc_now(), "status": "failed", "error": None}
    start = time.perf_counter()
    try:
        response = http(args.native_url, "/completion", args.timeout, payload)
        row["client_elapsed_ms"] = (time.perf_counter() - start) * 1000
        row["response"] = response
        timings = response.get("timings", {})
        row.update({"generated_tokens": response.get("tokens_predicted"),
                    "stop_type": response.get("stop_type"),
                    "prefill_ms": timings.get("prompt_ms"),
                    "generation_ms": timings.get("predicted_ms"),
                    "server_generation_tokens_s": timings.get("predicted_per_second"),
                    "processed_tokens": timings.get("prompt_n"),
                    "cached_tokens": timings.get("cache_n", 0)})
        errors = []
        if row["generated_tokens"] != args.tokens or timings.get("predicted_n") != args.tokens:
            errors.append("generated token count differs from requested fixed length")
        if response.get("stop_type") != "limit":
            errors.append("stop_type is not limit")
        if response.get("truncated") is not False:
            errors.append("input truncation status is not explicitly false")
        if response.get("generation_settings", {}).get("ignore_eos") is not True:
            errors.append("server did not confirm ignore_eos=true")
        if response.get("id_slot") != slot:
            errors.append("response slot differs from assigned slot")
        for key in ("prefill_ms", "generation_ms", "server_generation_tokens_s"):
            value = row[key]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                errors.append("missing or invalid " + key)
        if errors:
            row["error"] = "; ".join(errors)
        else:
            row["status"] = "passed"
    except Exception as error:
        row["client_elapsed_ms"] = (time.perf_counter() - start) * 1000
        row["error"] = str(error)
        if isinstance(error, urllib.error.HTTPError):
            row["http_status"] = error.code
            row["error_body"] = error.read(4096).decode("utf-8", errors="replace")
    return row


def run_phase(args, concurrency, phase):
    stop = threading.Event()

    def worker(slot):
        indices = (range(1, args.warmup + 1) if phase == "warmup"
                   else range(slot + 1, args.requests + 1, concurrency))
        rows = []
        for index in indices:
            if stop.is_set():
                break
            row = one_request(args, slot, index, phase)
            rows.append(row)
            if row["status"] != "passed":
                stop.set()
        return rows

    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(worker, slot) for slot in range(concurrency)]
        rows = [row for future in futures for row in future.result()]
    duration = time.perf_counter() - start
    return sorted(rows, key=lambda row: (row["index"], row["slot"])), duration


def summarize(case):
    rows = [r for r in case.get("measured", []) if r["status"] == "passed"]
    duration = case.get("measured_duration_seconds", 0)
    return {"valid_requests": len(rows),
            "completion_tokens": sum(r["generated_tokens"] for r in rows),
            "batch_tokens_s": sum(r["generated_tokens"] for r in rows) / duration if duration else None,
            "client_elapsed_ms": distribution([r["client_elapsed_ms"] for r in rows]),
            "prefill_ms": distribution([r["prefill_ms"] for r in rows]),
            "generation_ms": distribution([r["generation_ms"] for r in rows]),
            "server_generation_tokens_s": distribution([r["server_generation_tokens_s"] for r in rows])}


def write_reports(directory, experiment):
    save_json(directory / "experiment.json", experiment)
    fields = ["case", "repeat", "concurrency", "status", "valid_requests",
              "completion_tokens", "batch_tokens_s", "client_p50_ms",
              "client_p95_ms", "generation_p50_ms", "server_generation_p50_tokens_s"]
    rows = []
    for case in experiment["cases"]:
        s = case.get("summary", summarize(case))
        rows.append(dict(zip(fields, [case["case_number"], case["repeat"], case["concurrency"],
            case["status"], s["valid_requests"], s["completion_tokens"], s["batch_tokens_s"],
            s["client_elapsed_ms"]["p50"], s["client_elapsed_ms"]["p95"],
            s["generation_ms"]["p50"], s["server_generation_tokens_s"]["p50"]])))
    with (directory / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# ARCSPOT fixed-output native decode", "",
             "| Case | C | Result | Valid requests | Batch tokens/s | Client P50 ms | Generation P50 ms |",
             "|---:|---:|---|---:|---:|---:|---:|"]
    for row in rows:
        def display(key):
            return "N/A" if row[key] is None else f"{row[key]:.3f}"
        lines.append(f"| {row['case']} | {row['concurrency']} | {row['status']} | {row['valid_requests']} | "
                     f"{display('batch_tokens_s')} | {display('client_p50_ms')} | {display('generation_p50_ms')} |")
    lines += ["", "Native /completion; fixed-length synthetic output with ignore_eos=true.",
              "Warmup runs per selected slot. Each slot receives a serial request stream.",
              "Batch duration excludes warmup, telemetry snapshots and result-file writes; it includes client scheduling and HTTP work.",
              "Per-request server generation rates differ from aggregate end-to-end batch throughput.",
              "Cache is enabled and warmed. Raw responses preserve actual processed/reused token counts.",
              "No CPU/GPU sampler is included. Native counter snapshots can include other clients.",
              "A failed case is incomplete and is not a valid performance comparison."]
    (directory / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-url", default="http://127.0.0.1:9931")
    parser.add_argument("--concurrencies", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--requests", type=int, default=20, help="Measured requests per case")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup requests per selected slot")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--output-dir", default="results/native_decode_fixed")
    args = parser.parse_args(argv)
    if (min(args.concurrencies) < 1 or args.requests < max(args.concurrencies)
            or args.warmup < 1 or args.repeats < 1 or args.tokens < 2
            or not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("Use positive counts, tokens >= 2, warmup >= 1, requests >= max concurrency, and a finite positive timeout")
    if len(set(args.concurrencies)) != len(args.concurrencies):
        parser.error("concurrency values must be distinct")
    parsed = urllib.parse.urlsplit(args.native_url)
    if (parsed.scheme not in ("http", "https") or not parsed.netloc
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment
            or parsed.username is not None or parsed.password is not None):
        parser.error("--native-url must be a base URL, e.g. http://127.0.0.1:9931")
    args.native_url = args.native_url.rstrip("/")
    return args


def main(argv=None):
    args = parse_args(argv)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("decode-%Y%m%d-%H%M%S-%f")
    directory = Path(args.output_dir).resolve() / stamp
    directory.mkdir(parents=True, exist_ok=False)
    experiment = {"schema_version": VERSION, "status": "running", "started_utc": utc_now(),
                  "configuration": vars(args), "cases": [],
                  "environment": {"platform": platform.platform(), "python": platform.python_version()},
                  "fixed_request_parameters": {"ignore_eos": True, "stop": [],
                                               "cache_prompt": True, "temperature": 0,
                                               "stream": False},
                  "scope": "Native fixed-output, warmed cache, fixed slot per serial worker; synthetic output"}
    print("Experiment directory:", directory, flush=True)
    code = 0
    try:
        props = http(args.native_url, "/props", args.timeout)
        experiment["native_properties"] = props
        if int(props.get("total_slots", 0)) < max(args.concurrencies):
            raise ValueError("Server reports fewer slots than the requested maximum concurrency")
        for repeat in range(1, args.repeats + 1):
            order = args.concurrencies if repeat % 2 else list(reversed(args.concurrencies))
            for concurrency in order:
                number = len(experiment["cases"]) + 1
                name = f"case-{number:03d}-c{concurrency}-t{args.tokens}"
                target = directory / name
                target.mkdir()
                case = {"case_number": number, "repeat": repeat, "concurrency": concurrency,
                        "directory": name, "status": "running"}
                experiment["cases"].append(case)
                write_reports(directory, experiment)
                print("Running", name, flush=True)
                case["warmup"], case["warmup_duration_seconds"] = run_phase(args, concurrency, "warmup")
                warmup_valid = (len(case["warmup"]) == args.warmup * concurrency
                                and all(r["status"] == "passed" for r in case["warmup"]))
                if warmup_valid:
                    case["before"] = metrics_snapshot(args)
                    case["measured"], case["measured_duration_seconds"] = run_phase(args, concurrency, "measured")
                    case["after"] = metrics_snapshot(args)
                    before, after = case["before"]["counters"], case["after"]["counters"]
                    case["native_counter_deltas"] = {k: after[k] - before[k] for k in before.keys() & after.keys()}
                    case["telemetry_warnings"] = [snapshot["error"] for snapshot in
                                                   (case["before"], case["after"]) if snapshot["error"]]
                    predicted_delta = case["native_counter_deltas"].get("llamacpp:tokens_predicted_total")
                    returned_tokens = sum(r.get("generated_tokens") or 0 for r in case["measured"])
                    if predicted_delta is None:
                        case["telemetry_warnings"].append("Native generated-token counter is unavailable")
                    elif predicted_delta != returned_tokens:
                        case["telemetry_warnings"].append(
                            "Native generated-token delta differs from returned counts; inspect shared-server traffic or counter resets")
                valid = (warmup_valid and len(case.get("measured", [])) == args.requests
                         and all(r["status"] == "passed" for r in case.get("measured", [])))
                case["status"] = "passed" if valid else "failed"
                case["summary"] = summarize(case)
                for phase in ("warmup", "measured"):
                    for row in case.get(phase, []):
                        save_json(target / f"{phase}-slot{row['slot']}-request{row['index']:03d}.json", row)
                save_json(target / "case.json", case)
                write_reports(directory, experiment)
                s = case["summary"]
                print(f"{case['status']}: valid={s['valid_requests']}/{args.requests}, "
                      f"fixed tokens={args.tokens}, batch tokens/s={s['batch_tokens_s']}, "
                      f"client P50 ms={s['client_elapsed_ms']['p50']}", flush=True)
                if not valid:
                    errors = [r.get("error") for phase in ("warmup", "measured")
                              for r in case.get(phase, []) if r["status"] != "passed"]
                    raise ValueError("Invalid or incomplete case; stopping: " + "; ".join(errors[:3]))
        experiment["status"] = "completed"
    except KeyboardInterrupt:
        experiment["status"] = "interrupted"
        code = 130
    except Exception as error:
        experiment["status"] = "failed"
        experiment["error"] = str(error)
        print("ERROR:", error, flush=True)
        code = 1
    finally:
        for case in experiment["cases"]:
            if case["status"] == "running":
                case["status"] = "interrupted" if code == 130 else "failed"
        experiment["finished_utc"] = utc_now()
        write_reports(directory, experiment)
        print("Reports saved in", directory, flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
