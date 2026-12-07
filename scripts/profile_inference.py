"""Run the existing ARCSPOT benchmark with experiment telemetry and comparisons."""

import argparse
import csv
import itertools
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

import psutil

GATEWAY_COUNTERS = (
    "arcspot_inference_queue_wait_seconds_count",
    "arcspot_inference_queue_wait_seconds_sum",
    "arcspot_worker_routing_duration_seconds_count",
    "arcspot_worker_routing_duration_seconds_sum",
    "arcspot_rate_limit_rejected_total",
    "arcspot_inference_queue_rejected_total",
    "arcspot_inference_queue_timeouts_total",
)
NATIVE_COUNTERS = (
    "llamacpp:prompt_tokens_total",
    "llamacpp:prompt_tokens_cached_total",
    "llamacpp:prompt_seconds_total",
    "llamacpp:tokens_predicted_total",
    "llamacpp:tokens_predicted_seconds_total",
)
RESOURCE_NAMES = (
    "arcspot_system_cpu_usage_percent",
    "arcspot_system_memory_usage_percent",
    "arcspot_system_memory_used_bytes",
    "arcspot_system_memory_available_bytes",
    "arcspot_process_cpu_usage_percent",
    "arcspot_process_memory_rss_bytes",
    "arcspot_resource_monitor_up",
    "arcspot_inference_waiting_requests",
    "llamacpp:requests_processing",
    "llamacpp:requests_deferred",
    "llamacpp:n_busy_slots_per_decode",
)
SAMPLE_LINE = re.compile(
    r'^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)'
    r'(?P<labels>\{(?:[^"{}]|"(?:\\.|[^"\\])*")*\})?'
    r'\s+(?P<value>\S+)(?:\s+\S+)?\s*$'
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    """Replace a complete JSON document atomically within its directory."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def parse_metrics(text):
    values = {}
    selected = set(GATEWAY_COUNTERS + NATIVE_COUNTERS + RESOURCE_NAMES)
    selected.add("process_start_time_seconds")
    for line in text.splitlines():
        match = SAMPLE_LINE.fullmatch(line)
        if not match:
            continue
        name = match["name"]
        if name not in selected and not name.startswith((
            "arcspot_worker_max_concurrency", "arcspot_worker_health_status",
            "arcspot_worker_token_capacity",
        )):
            continue
        try:
            value = float(match["value"])
        except ValueError:
            continue
        if math.isfinite(value):
            values[name + (match["labels"] or "")] = value
    return values


def counter_changes(before, after, names):
    deltas, issues = {}, []
    for name in names:
        if name not in before or name not in after:
            deltas[name] = None
            issues.append(f"Counter unavailable: {name}")
        elif after[name] < before[name]:
            deltas[name] = None
            issues.append(f"Counter reset: {name}")
        else:
            deltas[name] = after[name] - before[name]
    return deltas, issues


def ratio(numerator, denominator):
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator


class Telemetry:
    def __init__(self, args):
        self.args = args
        self.gpu_executable = None if args.no_gpu else shutil.which("nvidia-smi")
        self.errors = set()
        if not args.no_gpu and not self.gpu_executable:
            self.errors.add("nvidia-smi unavailable")

    def fetch(self, url, as_json=False):
        try:
            with urlopen(url, timeout=self.args.telemetry_timeout) as response:
                text = response.read().decode("utf-8")
            return json.loads(text) if as_json else parse_metrics(text)
        except Exception as exc:
            # Exception messages can contain server payloads. Persist type and endpoint only.
            self.errors.add(f"{url}: {type(exc).__name__}")
            return None

    def snapshot(self):
        return {
            "timestamp_utc": utc_now(),
            "gateway": self.fetch(self.args.url + "/metrics"),
            "native": self.fetch(self.args.native_url + "/metrics"),
        }

    def gpu_sample(self):
        if not self.gpu_executable:
            return {}
        try:
            result = subprocess.run(
                [self.gpu_executable, "-i", str(self.args.gpu_index),
                 "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=self.args.telemetry_timeout,
                check=True,
            )
            rows = list(csv.reader(result.stdout.splitlines()))
            if len(rows) != 1 or len(rows[0]) != 4:
                raise ValueError("Unexpected GPU response")
            row = rows[0]
            sample = {"gpu_name": row[0].strip()}
            for key, raw in zip(("gpu_utilization_percent", "gpu_memory_used_mib", "gpu_memory_total_mib"), row[1:]):
                try:
                    value = float(raw.strip())
                    sample[key] = value if math.isfinite(value) else None
                except ValueError:
                    sample[key] = None
                    self.errors.add(f"GPU field unavailable: {key}")
            return sample
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            self.errors.add(f"GPU telemetry: {type(exc).__name__}")
            return {}

    def sample(self):
        started = time.monotonic()
        snapshot = self.snapshot()
        row = {"timestamp_utc": snapshot["timestamp_utc"]}
        for source in ("gateway", "native"):
            metrics = snapshot[source] or {}
            row.update({name: metrics[name] for name in RESOURCE_NAMES if name in metrics})
        row.update(self.gpu_sample())
        row["collection_duration_seconds"] = time.monotonic() - started
        return row


def validate_report(report, args):
    summary = report["summary"]
    if summary["requests_total"] != args.requests:
        return False
    return summary["requests_failed"] == 0 and summary["requests_successful"] == args.requests


def analyze_snapshots(before, after, expected_observations):
    gateway, gateway_issues = counter_changes(before["gateway"] or {}, after["gateway"] or {}, GATEWAY_COUNTERS)
    native, native_issues = counter_changes(before["native"] or {}, after["native"] or {}, NATIVE_COUNTERS)
    issues = gateway_issues + native_issues
    for source, label, deltas in (
        ("gateway", "Gateway", gateway),
        ("native", "Native server", native),
    ):
        start_before = (before[source] or {}).get("process_start_time_seconds")
        start_after = (after[source] or {}).get("process_start_time_seconds")
        if start_before is not None and start_after is not None and start_before != start_after:
            issues.append(f"{label} restarted between snapshots")
            for name in deltas:
                deltas[name] = None
    count = gateway["arcspot_inference_queue_wait_seconds_count"]
    if count is not None and count != expected_observations:
        issues.append(f"Queue observations {count} differ from expected {expected_observations}; check failures or shared traffic")
    processed = native["llamacpp:prompt_tokens_total"]
    cached = native["llamacpp:prompt_tokens_cached_total"]
    prompt_total = processed + cached if processed is not None and cached is not None else None
    return {
        "scope": "Warmup and measured requests; all traffic reaching the observed servers during the snapshots",
        "gateway_counter_deltas": gateway,
        "native_counter_deltas": native,
        "queue_wait_mean_seconds": ratio(gateway["arcspot_inference_queue_wait_seconds_sum"], count),
        "prompt_cache_reuse_ratio": ratio(cached, prompt_total),
        "issues": issues,
    }


def summarize_resources(samples):
    result = {}
    keys = sorted({key for sample in samples for key, value in sample.items() if type(value) in (float, int)})
    for key in keys:
        values = [sample[key] for sample in samples if type(sample.get(key)) in (float, int)]
        result[key] = {"samples": len(values), "mean": statistics.mean(values), "max": max(values)}
    return result


def save_samples(path, samples):
    columns = ["timestamp_utc"] + sorted({key for sample in samples for key in sample if key != "timestamp_utc"})
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(samples)



def stop_benchmark(process):
    """Stop the child and its descendants, including the Windows venv launcher."""
    if process is None or process.poll() is not None:
        return
    try:
        children = psutil.Process(process.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    for child in reversed(children):
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    process.terminate()
    _, remaining = psutil.wait_procs(children, timeout=5)
    for child in remaining:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()

def run_case(args, telemetry, directory, case):
    directory.mkdir()
    prompt = f"Experiment {args.experiment_nonce}-{case['case_number']:06d}. {args.prompt}"
    command = [
        sys.executable, str(args.benchmark), "--url", args.url,
        "--model", args.model, "--engine", args.engine,
        "--requests", str(args.requests), "--warmup", str(args.warmup),
        "--concurrency", str(case["concurrency"]), "--max-tokens", str(case["max_tokens"]),
        "--timeout", str(args.timeout), "--hardware", args.hardware,
        "--prompt-mode", case["prompt_mode"], "--prompt", prompt,
        "--output-dir", str(directory),
    ]
    for process in args.monitor_process:
        command.extend(("--monitor-process", process))
    if args.rate is not None:
        command.extend(("--rate", str(args.rate)))
    before = telemetry.snapshot()
    write_json(directory / "before.json", before)
    samples = []
    process = None
    execution_error = None
    try:
        with (directory / "benchmark.log").open("w", encoding="utf-8") as log:
            environment = os.environ.copy()
            environment["PYTHONIOENCODING"] = "utf-8"
            process = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, env=environment,
            )
            while process.poll() is None:
                started = time.monotonic()
                sample = telemetry.sample()
                sample["benchmark_running_at_sample_end"] = process.poll() is None
                samples.append(sample)
                remaining = max(0, args.interval - (time.monotonic() - started))
                # Poll the child while waiting so completion does not add a full interval.
                try:
                    process.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    pass
    except OSError as exc:
        execution_error = f"Cannot launch benchmark: {exc}"
    finally:
        try:
            stop_benchmark(process)
        finally:
            after = telemetry.snapshot()
            write_json(directory / "after.json", after)
            save_samples(directory / "resources.csv", samples)
    reports = list(directory.glob("arcspot_*.json"))
    report = None
    report_error = None
    try:
        if len(reports) == 1:
            report = json.loads(reports[0].read_text(encoding="utf-8"))
        else:
            report_error = f"Expected one benchmark JSON, found {len(reports)}"
        passed = (
            process is not None
            and process.returncode == 0
            and report is not None
            and validate_report(report, args)
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        passed = False
        report_error = f"Invalid benchmark report: {type(exc).__name__}"
    result = {
        **case, "status": "passed" if passed else "failed",
        "directory": directory.name, "command": command,
        "benchmark_exit_code": process.returncode if process is not None else None,
        "execution_error": execution_error,
        "benchmark_report": reports[0].name if len(reports) == 1 else None,
        "benchmark_summary": report.get("summary") if report else None,
        "benchmark_resource_metrics": report.get("resource_metrics") if report else None,
        "report_error": report_error,
        "telemetry": analyze_snapshots(before, after, args.requests + args.warmup),
        "resources": summarize_resources(samples), "resource_samples": len(samples),
        "telemetry_warnings": sorted(telemetry.errors),
        "gpu_status": "available" if any(
            sample.get("gpu_utilization_percent") is not None for sample in samples
        ) else "unavailable",
    }
    if args.no_gpu:
        result["gpu_status"] = "disabled"
    save_process_resources(directory / "processes.csv", result)
    write_json(directory / "profile.json", result)
    return result


def comparison_row(result):
    summary = result.get("benchmark_summary") or {}
    row = {name: result[name] for name in ("case_number", "repeat", "concurrency", "max_tokens", "prompt_mode", "status")}
    for name in ("requests_successful", "requests_failed", "completion_tokens_per_second", "token_usage_coverage"):
        row[name] = summary.get(name)
    for name in ("latency_seconds", "ttft_seconds", "generation_seconds"):
        for percentile in ("p50", "p95", "p99"):
            row[f"{name}_{percentile}"] = (summary.get(name) or {}).get(percentile)
    row["queue_wait_mean_seconds_including_warmup"] = result["telemetry"]["queue_wait_mean_seconds"]
    row["cache_reuse_ratio_including_warmup"] = result["telemetry"]["prompt_cache_reuse_ratio"]
    row["resource_samples"] = result["resource_samples"]
    row["gpu_status"] = result["gpu_status"]
    row["telemetry_issue_count"] = len(result["telemetry"]["issues"])
    row["telemetry_warning_count"] = len(result["telemetry_warnings"])
    for key in ("gpu_utilization_percent", "gpu_memory_used_mib", "arcspot_system_cpu_usage_percent", "arcspot_process_cpu_usage_percent"):
        for statistic in ("mean", "max"):
            row[f"{key}_{statistic}"] = result["resources"].get(key, {}).get(statistic)
    for process in process_rows(result):
        label = process["label"]
        for metric in ("cpu_percent_mean", "cpu_host_normalized_percent_mean", "rss_mib_mean"):
            row[f"process_{label}_{metric}"] = process[metric]
    return row


def process_rows(result):
    rows = []
    resource_metrics = result.get("benchmark_resource_metrics") or {}
    processes = resource_metrics.get("processes") or {}
    for label, process in processes.items():
        metrics = process.get("metrics") or {}
        cpu = metrics.get("cpu_percent") or {}
        rss = metrics.get("rss_bytes") or {}
        identity = process.get("identity") or {}
        logical_cpus = os.cpu_count()
        rows.append({
            "label": label,
            "pid": identity.get("pid"),
            "name": identity.get("name"),
            "cpu_samples": cpu.get("count"),
            "cpu_percent_mean": cpu.get("mean"),
            "cpu_percent_max": cpu.get("max"),
            "cpu_host_normalized_percent_mean": ratio(cpu.get("mean"), logical_cpus),
            "cpu_host_normalized_percent_max": ratio(cpu.get("max"), logical_cpus),
            "rss_mib_mean": ratio(rss.get("mean"), 1024 ** 2),
            "rss_mib_max": ratio(rss.get("max"), 1024 ** 2),
            "sampling_errors": process.get("sampling_errors"),
            "sample_status_counts": json.dumps(process.get("sample_status_counts", {})),
        })
    return rows


def save_process_resources(path, result):
    rows = process_rows(result)
    if rows:
        with path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def save_comparison(root, manifest):
    write_json(root / "experiment.json", manifest)
    rows = [comparison_row(result) for result in manifest["runs"]]
    if not rows:
        return
    with (root / "comparison.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# ARCSPOT inference experiment", "",
        "| Case | Mode | C | Max tokens | Result | Tokens/s | P50 ms | TTFT P50 ms | Cache % |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    def number(value, multiplier=1):
        return f"{value * multiplier:.2f}" if value is not None else "N/A"
    for row in rows:
        cells = (
            row["case_number"], row["prompt_mode"], row["concurrency"],
            row["max_tokens"], row["status"],
            number(row["completion_tokens_per_second"]),
            number(row["latency_seconds_p50"], 1000),
            number(row["ttft_seconds_p50"], 1000),
            number(row["cache_reuse_ratio_including_warmup"], 100),
        )
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    lines.extend([
        "", "Each row preserves the percentiles measured within its own run.",
        "", "Queue and cache deltas include warmup. Resource sampling also includes warmup and may overlap startup or completion. Missing telemetry is represented by N/A or null.",
        "", "GPU measurements describe the selected device. Gateway CPU comes from gateway metrics. Per-process backend CPU and memory come from the existing benchmark ResourceMonitor when --monitor-process is supplied and are exported to processes.csv. These process samples exclude warmup. CPU host-normalized values divide the original process percent by the logical CPU count.",
        "", "Resource collection adds monitoring work to the machine. The interval is a target; collection duration and timestamps record the actual cadence.",
        "", "Prompts include a per-case experiment identifier. Cache can still be reused and is measured explicitly. Native token counters can include traffic from other clients.",
        "", "Rate-limit settings in experiment.json are operator-supplied assumptions. Worker capacity is captured from metrics. Global admission capacity requires startup configuration verification.",
    ])
    (root / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def base_url(value):
    parsed = urlsplit(value)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.netloc
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
        or parsed.username
    ):
        raise argparse.ArgumentTypeError("Use a base URL such as http://127.0.0.1:8001")
    return value.rstrip("/")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", type=base_url, default="http://127.0.0.1:8001")
    parser.add_argument("--native-url", type=base_url, default="http://127.0.0.1:9931")
    parser.add_argument("--benchmark", type=Path, default=Path(__file__).with_name("benchmark.py"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--model", default="arcspot-chat")
    parser.add_argument("--engine", default="llama_cpp")
    parser.add_argument("--hardware", default="Not specified")
    parser.add_argument("--concurrencies", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--max-tokens", type=int, nargs="+", default=[32])
    parser.add_argument("--prompt-modes", choices=("fixed", "unique"), nargs="+", default=["unique"])
    parser.add_argument("--prompt", default="Explain AI inference in one short sentence.")
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--monitor-process", action="append", default=[], metavar="LABEL=PID",
                        help="Forward a process target to the existing ResourceMonitor, for example llama=11064")
    parser.add_argument("--expected-worker-capacity", type=int)
    parser.add_argument("--rate", type=float, help="Forward open-loop arrival rate to benchmark.py")
    parser.add_argument("--interval", type=float, default=1)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--telemetry-timeout", type=float, default=2)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("--rate-limit-capacity", type=int, default=60)
    parser.add_argument("--rate-limit-refill", type=float, default=1)
    parser.add_argument("--initial-wait", type=float, help="Override initial full-bucket recovery wait")
    parser.add_argument("--cooldown", type=float, help="Override automatic recovery wait between runs")
    args = parser.parse_args(argv)
    positive_counts = [
        args.requests, args.repeats, args.rate_limit_capacity,
        *args.concurrencies, *args.max_tokens,
    ]
    if min(positive_counts) < 1 or args.warmup < 0 or args.gpu_index < 0:
        parser.error("Counts and capacities must be positive; warmup and GPU index must be nonnegative")
    for name in ("interval", "timeout", "telemetry_timeout", "rate_limit_refill", "rate", "initial_wait", "cooldown"):
        value = getattr(args, name)
        if value is not None and (
            not math.isfinite(value)
            or value < 0
            or (value == 0 and name not in ("initial_wait", "cooldown"))
        ):
            parser.error(f"Invalid --{name.replace('_', '-')}")
    if args.expected_worker_capacity is not None and args.expected_worker_capacity < 1:
        parser.error("--expected-worker-capacity must be positive")
    labels = []
    for target in args.monitor_process:
        label, separator, pid = target.partition("=")
        if (
            not separator or not label.strip() or label.strip() == "benchmark_client"
            or not pid.isdecimal() or int(pid) < 1
        ):
            parser.error("--monitor-process requires a unique LABEL=PID; benchmark_client is reserved")
        labels.append(label.strip())
    if len(labels) != len(set(labels)):
        parser.error("--monitor-process labels must be unique")
    args.benchmark = args.benchmark.resolve()
    if not args.benchmark.is_file():
        parser.error(f"Benchmark file not found: {args.benchmark}")
    return args


def main(argv=None):
    args = parse_args(argv)
    telemetry = Telemetry(args)
    preflight = telemetry.snapshot()
    if not preflight["gateway"]:
        print("Gateway metrics unavailable. Check the server and --url.", file=sys.stderr)
        return 1
    capacities = {
        key: value for key, value in preflight["gateway"].items()
        if key.startswith("arcspot_worker_max_concurrency")
    }
    if args.expected_worker_capacity is not None and (
        not capacities or any(value != args.expected_worker_capacity for value in capacities.values())
    ):
        print(f"Worker capacity check failed: {capacities}", file=sys.stderr)
        return 1
    root = args.output_dir.resolve() / ("profile-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f"))
    root.mkdir(parents=True)
    args.experiment_nonce = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
    configuration = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    manifest = {
        "schema_version": "1.0", "status": "running", "started_utc": utc_now(),
        "configuration": configuration,
        "environment": {
            "platform": platform.platform(), "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
        },
        "preflight": preflight,
        "native_properties": telemetry.fetch(args.native_url + "/props", as_json=True),
        "runs": [],
    }
    # Persist only the provider settings needed to describe the experiment.
    props = manifest["native_properties"]
    if isinstance(props, dict):
        manifest["native_properties"] = {key: props.get(key) for key in ("total_slots", "model_path", "default_generation_settings")}
    save_comparison(root, manifest)
    print(f"Experiment directory: {root}", flush=True)
    initial_wait = args.initial_wait
    if initial_wait is None:
        initial_wait = args.rate_limit_capacity / args.rate_limit_refill + 1
    cooldown = args.cooldown
    if cooldown is None:
        refill_tokens = min(args.requests + args.warmup, args.rate_limit_capacity)
        cooldown = refill_tokens / args.rate_limit_refill + 1
    try:
        case_number = 0
        for repeat in range(1, args.repeats + 1):
            concurrencies = args.concurrencies if repeat % 2 else list(reversed(args.concurrencies))
            for mode, max_tokens, concurrency in itertools.product(args.prompt_modes, args.max_tokens, concurrencies):
                wait = initial_wait if case_number == 0 else cooldown
                print(f"Waiting {wait:.1f}s for rate-limit recovery", flush=True)
                time.sleep(wait)
                case_number += 1
                case = {
                    "case_number": case_number, "repeat": repeat,
                    "prompt_mode": mode, "max_tokens": max_tokens,
                    "concurrency": concurrency,
                }
                directory = root / f"case-{case_number:03d}-{mode}-c{concurrency}-t{max_tokens}"
                print(f"Running {directory.name}", flush=True)
                telemetry.errors.clear()
                if not args.no_gpu and not telemetry.gpu_executable:
                    telemetry.errors.add("nvidia-smi unavailable")
                result = run_case(args, telemetry, directory, case)
                manifest["runs"].append(result)
                save_comparison(root, manifest)
                row = comparison_row(result)
                print(
                    f"{result['status']}: tokens/s={row['completion_tokens_per_second']}, "
                    f"P50={row['latency_seconds_p50']}s, samples={result['resource_samples']}, "
                    f"telemetry issues={row['telemetry_issue_count']}",
                    flush=True,
                )
                if result["status"] != "passed":
                    manifest["status"] = "failed"
                    print((directory / "benchmark.log").read_text(encoding="utf-8", errors="replace")[-5000:], file=sys.stderr)
                    return 1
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
        save_comparison(root, manifest)
        print(f"Reports saved in {root}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
