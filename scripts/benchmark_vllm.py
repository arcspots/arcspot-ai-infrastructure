"""Compares three ways of serving one model with vLLM on a machine with two GPUs.

one-gpu          one server on one GPU
two-replicas     two independent servers, one per GPU, with the clients split evenly
tensor-parallel  one server whose weights are split over both GPUs

Every measured case is written to its own JSON file as soon as it ends. This file only
needs httpx and the `vllm` command, so it can be copied to a rented machine by itself.
"""

import argparse
import asyncio
import json
import math
import os
import platform
import random
import shlex
import signal
import statistics
import subprocess
import sys
import time

from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

BASE_PORT = 8101
CONFIGURATIONS = {
    "one-gpu": {"servers": [[0]], "gpus": 1},
    "two-replicas": {"servers": [[0], [1]], "gpus": 2},
    "tensor-parallel": {"servers": [[0, 1]], "gpus": 2},
}
# Ordinary vocabulary range of the Qwen2.5 tokenizer: no control tokens.
TOKEN_ID_RANGE = (1_000, 100_000)
GPU_FIELDS = ("index", "utilization.gpu", "memory.used", "power.draw")


class BenchmarkError(RuntimeError):
    """A server or a case that could not be measured."""


def percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile, as in scripts/benchmark.py."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(1, math.ceil(p / 100 * len(ordered))) - 1]


def make_prompt(seed: int, request_id: str, tokens: int) -> list[int]:
    """Random token IDs: exact length, repeatable, and no prefix shared between requests."""
    generator = random.Random(f"{seed}/{request_id}")
    return [generator.randrange(*TOKEN_ID_RANGE) for _ in range(tokens)]


def server_command(args: argparse.Namespace, gpus: list[int], port: int) -> list[str]:
    command = ["vllm", "serve", args.model]
    if args.revision:
        command += ["--revision", args.revision]
    return command + [
        "--host", "127.0.0.1",
        "--port", str(port),
        "--tensor-parallel-size", str(len(gpus)),
        "--max-model-len", str(args.prompt_tokens + args.output_tokens),
        "--max-num-seqs", str(max(args.concurrency)),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--generation-config", "vllm",
        "--no-enable-prefix-caching",
        "--seed", str(args.seed),
    ]


def run_text(command: list[str]) -> str | None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def describe_environment() -> dict[str, Any]:
    """Hardware and versions, without host names, addresses or GPU serial numbers."""
    fields = "name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max,power.limit"
    gpus = run_text(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"])
    return {
        "gpus": gpus.splitlines() if gpus else [],
        "gpu_topology": run_text(["nvidia-smi", "topo", "-m"]),
        "vllm_version": run_text(["vllm", "--version"]),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "nccl_variables": {
            key: value for key, value in sorted(os.environ.items()) if key.startswith("NCCL_")
        },
    }


def read_gpus() -> list[dict[str, float]]:
    output = run_text(
        ["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits"]
    )
    samples = []
    for line in (output or "").splitlines():
        try:
            values = [float(value) for value in line.split(",")]
        except ValueError:  # "[N/A]" on GPUs that do not report a field
            continue
        samples.append(dict(zip(("gpu", "utilization_percent", "memory_mib", "power_watts"), values)))
    return samples


class Server:
    """One `vllm serve` process and everything it starts."""

    def __init__(self, command: list[str], gpus: list[int], port: int, log_path: Path) -> None:
        self.url = f"http://127.0.0.1:{port}"
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus))}
        with log_path.open("w", encoding="utf-8") as log:
            # Its own session, so that stop() also reaches the GPU worker processes.
            self.process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
                start_new_session=True,
            )

    async def wait_until_ready(self, client: httpx.AsyncClient, deadline: float) -> None:
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise BenchmarkError(
                    f"vLLM stopped while starting (exit code {self.process.returncode}); "
                    f"see {self.log_path}"
                )
            try:
                if (await client.get(f"{self.url}/health", timeout=5)).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(1)
        raise BenchmarkError(f"vLLM was not ready in time; see {self.log_path}")

    def signal_group(self, number: int) -> None:
        try:
            os.killpg(self.process.pid, number)
        except ProcessLookupError:
            pass

    def stop(self) -> None:
        self.signal_group(signal.SIGTERM)
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        # Also ends GPU workers that outlived the main process and still hold memory.
        self.signal_group(signal.SIGKILL)
        self.process.wait()


async def wait_for_free_gpus(limit_mib: float = 1_500, timeout: float = 60) -> None:
    deadline = time.monotonic() + timeout
    while any(gpu["memory_mib"] > limit_mib for gpu in read_gpus()):
        if time.monotonic() > deadline:
            raise BenchmarkError("GPU memory is still in use by another process; see nvidia-smi")
        await asyncio.sleep(2)


async def one_request(
    client: httpx.AsyncClient, url: str, model: str, prompt: list[int], output_tokens: int
) -> dict[str, Any]:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": output_tokens,
        "ignore_eos": True,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    started = time.perf_counter()
    first = last = None
    usage: dict[str, Any] = {}
    done = False
    error = None

    try:
        async with client.stream("POST", f"{url}/v1/completions", json=payload) as response:
            if response.is_error:
                body = (await response.aread()).decode("utf-8", errors="replace")
                raise BenchmarkError(f"HTTP {response.status_code}: {body[:500]}")
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise BenchmarkError(f"Stream error: {event['error']}")
                if event.get("choices"):
                    last = time.perf_counter()
                    first = first or last
                usage = event.get("usage") or usage
        if not done:
            raise BenchmarkError("The stream ended without [DONE]")
        counted = (usage.get("prompt_tokens"), usage.get("completion_tokens"))
        if counted != (len(prompt), output_tokens):
            raise BenchmarkError(
                f"Expected {len(prompt)} prompt and {output_tokens} output tokens, got {counted}"
            )
    except (httpx.HTTPError, json.JSONDecodeError, BenchmarkError) as exc:
        error = f"{type(exc).__name__}: {exc}"

    latency = time.perf_counter() - started
    ok = error is None and first is not None and last is not None
    return {
        "status": "ok" if ok else "error",
        "error": error,
        "prompt_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "latency_seconds": latency,
        "ttft_seconds": first - started if first is not None else None,
        "time_per_output_token_seconds": (
            (last - first) / (output_tokens - 1) if ok and output_tokens > 1 else None
        ),
    }


async def sample_gpus(samples: list[dict[str, float]]) -> None:
    started = time.monotonic()
    while True:
        readings = await asyncio.to_thread(read_gpus)
        elapsed = round(time.monotonic() - started, 2)
        samples.extend({"elapsed_seconds": elapsed, **reading} for reading in readings)
        await asyncio.sleep(1)


async def run_load(
    client: httpx.AsyncClient,
    urls: list[str],
    model: str,
    prompts: list[list[int]],
    concurrency: int,
    output_tokens: int,
) -> list[dict[str, Any]]:
    """Closed loop. Each client keeps to one server, so replicas get equal concurrency."""
    results: list[dict[str, Any]] = []
    queue = iter(enumerate(prompts))

    async def worker(number: int) -> None:
        server = number % len(urls)
        for index, prompt in queue:
            result = await one_request(client, urls[server], model, prompt, output_tokens)
            results.append({"request": index, "server": server, **result})

    async with asyncio.TaskGroup() as group:
        for number in range(concurrency):
            group.create_task(worker(number))
    return sorted(results, key=lambda result: result["request"])


def summarize_case(requests: list[dict[str, Any]], duration: float) -> dict[str, Any]:
    good = [request for request in requests if request["status"] == "ok"]

    def distribution(field: str) -> dict[str, float | None]:
        values = [request[field] for request in good if request[field] is not None]
        return {f"p{p}": percentile(values, p) for p in (50, 95, 99)}

    return {
        "requests_total": len(requests),
        "requests_failed": len(requests) - len(good),
        "duration_seconds": duration,
        "output_tokens_per_second": sum(r["output_tokens"] for r in good) / duration,
        "requests_per_second": len(good) / duration,
        "ttft_seconds": distribution("ttft_seconds"),
        "time_per_output_token_seconds": distribution("time_per_output_token_seconds"),
        "latency_seconds": distribution("latency_seconds"),
    }


async def measure_case(
    args: argparse.Namespace,
    client: httpx.AsyncClient,
    urls: list[str],
    configuration: str,
    concurrency: int,
    repetition: int,
) -> dict[str, Any]:
    count = max(args.min_requests, concurrency * args.requests_per_client)
    # The configuration is not part of the seed: all three answer the same prompts.
    prompts = [
        make_prompt(args.seed, f"c{concurrency}/r{repetition}/{index}", args.prompt_tokens)
        for index in range(count)
    ]
    samples: list[dict[str, float]] = []
    sampler = asyncio.create_task(sample_gpus(samples))
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    try:
        requests = await run_load(
            client, urls, args.model, prompts, concurrency, args.output_tokens
        )
        duration = time.perf_counter() - started
    finally:
        sampler.cancel()
        await asyncio.gather(sampler, return_exceptions=True)

    return {
        "schema_version": "1.0",
        "timestamp_utc": started_at,
        "configuration": configuration,
        "gpus": CONFIGURATIONS[configuration]["gpus"],
        "servers": len(urls),
        "concurrency": concurrency,
        "repetition": repetition,
        "model": args.model,
        "revision": args.revision,
        "prompt_tokens": args.prompt_tokens,
        "output_tokens": args.output_tokens,
        "summary": summarize_case(requests, duration),
        "requests": requests,
        "gpu_samples": samples,
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")


async def run_configuration(
    args: argparse.Namespace,
    name: str,
    deadline: float,
    say: Callable[[str], None],
) -> None:
    servers: list[Server] = []
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    timeout = httpx.Timeout(args.request_timeout, connect=10)
    async with httpx.AsyncClient(limits=limits, timeout=timeout, trust_env=False) as client:
        try:
            await wait_for_free_gpus()
            for number, gpus in enumerate(CONFIGURATIONS[name]["servers"]):
                port = BASE_PORT + number
                say(f"{name}: starting vLLM on GPU {gpus} (can take a few minutes)")
                server = Server(
                    server_command(args, gpus, port),
                    gpus,
                    port,
                    args.output / "logs" / f"{name}-{number}.log",
                )
                servers.append(server)
                ready_by = min(deadline, time.monotonic() + args.startup_timeout)
                await server.wait_until_ready(client, ready_by)

            urls = [server.url for server in servers]
            say(f"{name}: warming up")
            warmup = [
                make_prompt(args.seed, f"warmup/{index}", args.prompt_tokens)
                for index in range(2 * max(args.concurrency))
            ]
            async with asyncio.timeout(max(0, deadline - time.monotonic())):
                results = await run_load(
                    client, urls, args.model, warmup, max(args.concurrency), args.output_tokens
                )
                failed = [result for result in results if result["status"] != "ok"]
                if failed:
                    raise BenchmarkError(f"Warmup failed: {failed[0]['error']}")

                # Repetitions are the outer loop: if time runs out, every load has some data.
                for repetition in range(1, args.repetitions + 1):
                    for concurrency in args.concurrency:
                        case = await measure_case(
                            args, client, urls, name, concurrency, repetition
                        )
                        write_json(args.output / name / f"c{concurrency}-r{repetition}.json", case)
                        summary = case["summary"]
                        say(
                            f"{name}: {concurrency} clients, run {repetition}: "
                            f"{summary['output_tokens_per_second']:.0f} output tokens/s, "
                            f"{summary['requests_failed']} failed"
                        )
                        if summary["requests_failed"]:
                            raise BenchmarkError(
                                f"{summary['requests_failed']} requests failed with "
                                f"{concurrency} clients in run {repetition}"
                            )
        except TimeoutError as exc:
            raise BenchmarkError("Time limit reached; finished cases were kept") from exc
        finally:
            for server in servers:
                server.stop()


def load_cases(directory: Path) -> list[dict[str, Any]]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for name in CONFIGURATIONS
        for path in sorted((directory / name).glob("c*-r*.json"))
    ]


def compare(
    cases: list[dict[str, Any]], gpu_price_per_hour: float | None = None
) -> list[dict[str, Any]]:
    """Median over repetitions, and speed relative to one GPU with the same clients."""
    settings = {
        (c["model"], c["revision"], c["prompt_tokens"], c["output_tokens"]) for c in cases
    }
    if len(settings) > 1:
        raise ValueError("The cases use different models or token counts and cannot be compared")

    groups: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for case in cases:
        if not case["summary"]["requests_failed"]:
            groups.setdefault((case["concurrency"], case["configuration"]), []).append(case)

    rows = []
    for concurrency in sorted({key[0] for key in groups}):
        baseline = None
        for name in CONFIGURATIONS:
            group = groups.get((concurrency, name))
            if not group:
                continue
            summaries = [case["summary"] for case in group]
            speed = statistics.median(s["output_tokens_per_second"] for s in summaries)
            if name == "one-gpu":
                baseline = speed
            cost = None
            if gpu_price_per_hour is not None:
                cost = gpu_price_per_hour * group[0]["gpus"] / (speed * 3600) * 1_000_000
            rows.append(
                {
                    "concurrency": concurrency,
                    "configuration": name,
                    "runs": len(group),
                    "output_tokens_per_second": speed,
                    "speedup": speed / baseline if baseline else None,
                    "ttft_p50": statistics.median(s["ttft_seconds"]["p50"] for s in summaries),
                    "ttft_p95": statistics.median(s["ttft_seconds"]["p95"] for s in summaries),
                    "time_per_output_token_p50": statistics.median(
                        s["time_per_output_token_seconds"]["p50"] for s in summaries
                    ),
                    "cost_per_million_output_tokens": cost,
                }
            )
    return rows


def markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Clients | Configuration | Runs | Output tokens/s | vs one GPU | TTFT P50 | TTFT P95 "
        "| Time per output token P50 | US$ per 1M output tokens |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        speedup = f"{row['speedup']:.2f}x" if row["speedup"] else "n/a"
        cost = row["cost_per_million_output_tokens"]
        lines.append(
            f"| {row['concurrency']} | {row['configuration']} | {row['runs']} "
            f"| {row['output_tokens_per_second']:.0f} | {speedup} "
            f"| {row['ttft_p50'] * 1000:.0f} ms | {row['ttft_p95'] * 1000:.0f} ms "
            f"| {row['time_per_output_token_p50'] * 1000:.1f} ms "
            f"| {f'{cost:.2f}' if cost is not None else 'n/a'} |"
        )
    return "\n".join(lines) + "\n"


def write_summary(directory: Path, gpu_price_per_hour: float | None) -> str:
    table = markdown(compare(load_cases(directory), gpu_price_per_hour))
    (directory / "summary.md").write_text(table, encoding="utf-8")
    return table


async def run(args: argparse.Namespace) -> int:
    started = time.monotonic()
    deadline = started + args.time_limit_minutes * 60
    experiment: dict[str, Any] = {
        "schema_version": "1.0",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "settings": {
            key: value for key, value in vars(args).items() if key not in ("output", "dry_run")
        },
        "environment": describe_environment(),
        "server_commands": {
            name: [
                shlex.join(server_command(args, gpus, BASE_PORT + number))
                for number, gpus in enumerate(CONFIGURATIONS[name]["servers"])
            ]
            for name in args.configurations
        },
        "outcomes": {},
    }

    write_json(args.output / "experiment.json", experiment)

    def say(message: str) -> None:
        minutes, seconds = divmod(int(time.monotonic() - started), 60)
        print(f"[{minutes:02d}:{seconds:02d}] {message}", flush=True)

    for position, name in enumerate(args.configurations):
        # Equal shares of the remaining time, so a slow start cannot starve the last one.
        remaining = deadline - time.monotonic()
        share = time.monotonic() + remaining / (len(args.configurations) - position)
        try:
            await run_configuration(args, name, share, say)
            outcome = "complete"
        except (BenchmarkError, OSError) as exc:
            outcome = f"incomplete: {exc}"
            say(f"{name}: {outcome}")
        experiment["outcomes"][name] = outcome
        experiment["elapsed_seconds"] = time.monotonic() - started
        write_json(args.output / "experiment.json", experiment)

    print("\n" + write_summary(args.output, args.gpu_price_per_hour))
    print(f"Results: {args.output}")
    return 0 if all(value == "complete" for value in experiment["outcomes"].values()) else 1


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True, help="Directory for the results")
    parser.add_argument("--summarize", action="store_true",
                        help="Only rebuild the table from the results in --output")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the vLLM commands and stop")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--revision", help="Model commit on Hugging Face")
    parser.add_argument("--configurations", nargs="+", choices=CONFIGURATIONS,
                        default=list(CONFIGURATIONS))
    parser.add_argument("--concurrency", nargs="+", type=positive_int, default=[1, 8, 32, 64])
    parser.add_argument("--repetitions", type=positive_int, default=3)
    parser.add_argument("--prompt-tokens", type=positive_int, default=512)
    parser.add_argument("--output-tokens", type=positive_int, default=128)
    parser.add_argument("--requests-per-client", type=positive_int, default=4)
    parser.add_argument("--min-requests", type=positive_int, default=16)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--request-timeout", type=float, default=180)
    parser.add_argument("--startup-timeout", type=float, default=600)
    parser.add_argument("--time-limit-minutes", type=float, default=60)
    parser.add_argument("--gpu-price-per-hour", type=float,
                        help="Price of ONE GPU in US$, to add the cost per million tokens")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.summarize:
        print(write_summary(args.output, args.gpu_price_per_hour))
        return 0
    if args.dry_run:
        for name in args.configurations:
            for number, gpus in enumerate(CONFIGURATIONS[name]["servers"]):
                command = shlex.join(server_command(args, gpus, BASE_PORT + number))
                print(f"# {name}\nCUDA_VISIBLE_DEVICES={','.join(map(str, gpus))} {command}")
        return 0
    if (args.output / "experiment.json").exists():
        print(f"{args.output} already has results; choose another --output", file=sys.stderr)
        return 2
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
