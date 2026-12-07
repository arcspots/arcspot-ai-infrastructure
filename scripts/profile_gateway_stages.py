"""Profile ARCSPOT using its existing benchmark and Prometheus counter deltas.

Run from the project root. Standard library only; the existing benchmark provides
the process CPU/RAM sampling. Gateway/provider metrics include warmup requests.
These are aggregate timing observations, not a distributed trace or GPU profiler.
"""

import argparse
import json
import math
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen


SAMPLE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{.*\})?\s+(\S+)')
TIMINGS = {
    "queue": "arcspot_inference_queue_wait_seconds",
    "routing": "arcspot_worker_routing_duration_seconds",
    "tokenization": "arcspot_tokenization_duration_seconds",
    "worker_inference": "arcspot_worker_inference_latency_seconds",
    "http": "arcspot_http_request_duration_seconds",
    "generation_after_first_content": "arcspot_generation_duration_seconds",
}
NATIVE_COUNTERS = (
    "llamacpp:prompt_tokens_total",
    "llamacpp:prompt_tokens_cached_total",
    "llamacpp:prompt_seconds_total",
    "llamacpp:tokens_predicted_total",
    "llamacpp:tokens_predicted_seconds_total",
    "llamacpp:n_decode_total",
)


def parse_metrics(raw):
    """Sum samples across labels, retaining raw text separately for auditing."""
    values = {}
    for line in raw.splitlines():
        match = SAMPLE.match(line)
        if match:
            name, number = match.groups()
            value = float(number)
            if math.isfinite(value):
                values[name] = values.get(name, 0.0) + value
    return values


def read_metrics(base):
    with urlopen(base.rstrip("/") + "/metrics", timeout=15) as response:
        raw = response.read().decode("utf-8")
    return raw, parse_metrics(raw)


def snapshot(gateway, llama, folder, name):
    result = {"utc": datetime.now(timezone.utc).isoformat()}
    for source, url in (("gateway", gateway), ("llama", llama)):
        raw, values = read_metrics(url)
        (folder / f"{name}_{source}.prom").write_text(raw, encoding="utf-8")
        result[source] = values
    return result


def delta(before, after, name):
    if name not in before or name not in after:
        return None
    change = after[name] - before[name]
    if change < -1e-9:
        raise RuntimeError(f"Counter decreased: {name}. Possible process restart.")
    return max(0.0, change)


def summarize(before, after):
    timings = {}
    for label, metric in TIMINGS.items():
        count = delta(before["gateway"], after["gateway"], metric + "_count")
        seconds = delta(before["gateway"], after["gateway"], metric + "_sum")
        timings[label] = {
            "observations": count,
            "sum_seconds": seconds,
            "mean_ms": 1000 * seconds / count
            if seconds is not None and count is not None and count > 0 else None,
        }
    native = {name: delta(before["llama"], after["llama"], name)
              for name in NATIVE_COUNTERS}
    return {
        "gateway_timings": timings,
        "llama_counter_deltas": native,
        "token_budget_rejections": delta(
            before["gateway"], after["gateway"],
            "arcspot_token_budget_rejections_total"),
    }


def wait_idle(gateway, llama):
    deadline = time.monotonic() + 15
    while True:
        _, gateway_values = read_metrics(gateway)
        _, llama_values = read_metrics(llama)
        busy = sum(gateway_values.get(name, 0) for name in (
            "arcspot_inference_active_requests", "arcspot_inference_waiting_requests",
            "arcspot_tokenization_active", "arcspot_worker_reserved_tokens"))
        busy += sum(llama_values.get(name, 0) for name in (
            "llamacpp:requests_processing", "llamacpp:requests_deferred"))
        if busy == 0:
            return gateway_values
        if time.monotonic() >= deadline:
            raise RuntimeError("Services still busy after 15 seconds; profile stopped.")
        time.sleep(0.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--gateway", default="http://127.0.0.1:8002")
    parser.add_argument("--llama", default="http://127.0.0.1:9931")
    parser.add_argument("--gateway-pid", type=int, required=True)
    parser.add_argument("--llama-pid", type=int, required=True)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--expected-token-capacity", type=int, default=2048)
    args = parser.parse_args()
    if min(args.concurrency + [args.requests, args.gateway_pid, args.llama_pid]) < 1:
        parser.error("Concurrency, requests and PIDs must be positive.")
    project = args.project.resolve()
    benchmark = project / "scripts" / "benchmark.py"
    if not benchmark.is_file():
        parser.error(f"Benchmark not found: {benchmark}")
    current = wait_idle(args.gateway, args.llama)
    if current.get("arcspot_worker_token_capacity") != args.expected_token_capacity:
        parser.error("Unexpected token capacity. Restore the tested gateway configuration.")
    if current.get("arcspot_worker_max_concurrency", 0) < max(args.concurrency):
        parser.error("Worker concurrency is smaller than the requested load.")

    folder = project / "results" / datetime.now().strftime("profile_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    notes = [
        "Gateway/provider counter deltas include 2 warmup requests plus the measured batch.",
        "CPU/RAM samples are collected by benchmark.py in its own report.",
        "Timing scopes overlap. Do not add means or subtract them to claim exclusive overhead.",
        "Native provider time counters may aggregate overlapping requests.",
        "Prompt cache is not cleared; inspect cached-token deltas between runs.",
        "PIDs must belong to the services for the whole run; avoid other inference traffic.",
        "No GPU utilization, VRAM measurement, or CUDA/Vulkan kernel tracing is performed.",
    ]
    session = {"notes": notes, "project": str(project), "runs": []}
    session_path = folder / "profile_summary.json"
    print(f"OUTPUT: {folder}", flush=True)
    print("Counter windows include 2 warmups. Timing scopes overlap.", flush=True)

    for index, concurrency in enumerate(args.concurrency, 1):
        case = folder / f"run{index}_c{concurrency}"
        case.mkdir()
        wait_idle(args.gateway, args.llama)
        before = snapshot(args.gateway, args.llama, case, "before")
        command = [sys.executable, str(benchmark),
                   "--url", args.gateway.rstrip("/"),
                   "--model", "arcspot-chat", "--engine", "llama_cpp",
                   "--hardware", "GTX1050-Vulkan", "--requests", str(args.requests),
                   "--concurrency", str(concurrency), "--warmup", "2",
                   "--max-tokens", "64", "--timeout", "180",
                   "--prompt", "Explain how an inference gateway manages incoming requests.",
                   "--prompt-mode", "unique", "--output-dir", str(case),
                   "--monitor-process", f"gateway={args.gateway_pid}",
                   "--monitor-process", f"llama={args.llama_pid}"]
        entry = {"concurrency": concurrency, "command": command, "before": before}
        session["runs"].append(entry)
        try:
            print(f"\n=== PROFILE C{concurrency} ===", flush=True)
            result = subprocess.run(command, cwd=project, check=False)
            entry["benchmark_exit_code"] = result.returncode
            wait_idle(args.gateway, args.llama)
            after = snapshot(args.gateway, args.llama, case, "after")
            entry["after"] = after
            entry.update(summarize(before, after))
            entry["benchmark_reports"] = [str(path) for path in case.glob("*.json")]
            print(f"\n=== INTERNAL METRICS C{concurrency} ===", flush=True)
            for label, timing in entry["gateway_timings"].items():
                mean = timing["mean_ms"]
                rendered = f"{mean:.3f} ms" if mean is not None else "unavailable"
                print(f"{label}: {rendered}; observations={timing['observations']}")
            print("Native counter deltas:")
            print(json.dumps(entry["llama_counter_deltas"], indent=2))
            print("Budget rejections:", entry["token_budget_rejections"])
            if result.returncode:
                raise RuntimeError(f"Benchmark exited with code {result.returncode}.")
        except Exception as error:
            entry["error"] = str(error)
            raise
        finally:
            session_path.write_text(json.dumps(session, indent=2, allow_nan=False),
                                    encoding="utf-8")
    print(f"\nPROFILE SUMMARY: {session_path}", flush=True)
    print("Benchmark reports in each run folder contain client latency and process CPU/RAM.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError) as error:
        print(f"PROFILE STOPPED: {error}", file=sys.stderr)
        sys.exit(1)
