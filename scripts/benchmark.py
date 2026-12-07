import argparse
import asyncio
import json
import math
import platform
import statistics
import sys
import time
import uuid

from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Awaitable, Callable
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx

from app.resource_monitor import ResourceMonitor


def percentile(values: list[float], p: float) -> float | None:
    """Calculates a percentile using the nearest-rank method."""
    if not values:
        return None

    ordered = sorted(values)
    rank = max(1, math.ceil((p / 100) * len(ordered)))
    return ordered[rank - 1]


def average(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def summarize(values: list[float]) -> dict[str, float | None]:
    return {
        "count": len(values),
        "min": min(values) if values else None,
        "mean": average(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": max(values) if values else None,
    }


async def _run_open_loop_requests(
    request_count: int,
    concurrency: int,
    target_rps: float,
    request_factory: Callable[[int], Awaitable[dict[str, Any]]],
) -> list[dict[str, Any]]:
    if (
        not isinstance(request_count, int)
        or isinstance(request_count, bool)
        or request_count < 0
    ):
        raise ValueError("request_count must be a non-negative integer")

    if (
        not isinstance(concurrency, int)
        or isinstance(concurrency, bool)
        or concurrency < 1
    ):
        raise ValueError("concurrency must be a positive integer")

    if (
        not isinstance(target_rps, (int, float))
        or isinstance(target_rps, bool)
    ):
        raise ValueError("target_rps must be a finite positive number")

    try:
        if not math.isfinite(target_rps) or target_rps <= 0:
            raise ValueError(
                "target_rps must be a finite positive number"
            )
        interval = 1.0 / target_rps
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(
            "target_rps must produce a finite positive interval"
        ) from exc

    if not math.isfinite(interval) or interval <= 0:
        raise ValueError(
            "target_rps must produce a finite positive interval"
        )

    results: list[dict[str, Any]] = [{} for _ in range(request_count)]
    active: dict[asyncio.Task, int] = {}
    started_at = time.perf_counter()

    def collect_completed() -> None:
        completed = [
            task for task in active
            if task.done()
        ]

        for task in completed:
            index = active.pop(task)
            results[index] = task.result()

    try:
        for index in range(request_count):
            scheduled_at = started_at + index * interval
            delay = scheduled_at - time.perf_counter()

            if delay > 0:
                await asyncio.sleep(delay)

            collect_completed()

            if len(active) >= concurrency:
                results[index] = {
                    "request_number": index + 1,
                    "status": "dropped",
                    "http_status": None,
                    "error": "Client concurrency limit reached at scheduled arrival.",
                    "latency_seconds": None,
                    "ttft_seconds": None,
                    "generation_seconds": None,
                    "mean_chunk_interval_seconds": None,
                    "content_chunks": 0,
                    "content_characters": 0,
                    "completion_tokens": None,
                    "prompt_tokens": None,
                    "total_tokens": None,
                    "finish_reason": None,
                }
                continue

            active[asyncio.create_task(request_factory(index))] = index

        if active:
            completed_results = await asyncio.gather(*active)
            for (task, index), result in zip(
                list(active.items()),
                completed_results,
            ):
                results[index] = result

        return results

    except BaseException:
        pending = list(active)

        for task in pending:
            if not task.done():
                task.cancel()

        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

        raise


async def _run_bounded_requests(
    request_count: int,
    concurrency: int,
    request_factory: Callable[[int], Awaitable[dict[str, Any]]],
) -> list[dict[str, Any]]:
    if (
        not isinstance(request_count, int)
        or isinstance(request_count, bool)
        or request_count < 0
    ):
        raise ValueError("request_count must be a non-negative integer")

    if (
        not isinstance(concurrency, int)
        or isinstance(concurrency, bool)
        or concurrency < 1
    ):
        raise ValueError("concurrency must be a positive integer")

    results: list[dict[str, Any]] = [{} for _ in range(request_count)]
    next_index = 0

    async def worker() -> None:
        nonlocal next_index

        while next_index < request_count:
            index = next_index
            next_index += 1
            results[index] = await request_factory(index)

    workers = [
        asyncio.create_task(worker())
        for _ in range(min(request_count, concurrency))
    ]

    try:
        await asyncio.gather(*workers)
    except BaseException:
        for task in workers:
            if not task.done():
                task.cancel()

        await asyncio.gather(*workers, return_exceptions=True)
        raise

    return results


async def one_request(
    client: httpx.AsyncClient,
    url: str,
    request_number: int,
    model: str,
    prompt: str,
    max_tokens: int,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }

    started = time.perf_counter()
    first_content_at = None
    last_content_at = None
    chunk_intervals: list[float] = []

    content_chunks = 0
    content_characters = 0
    completion_tokens = None
    prompt_tokens = None
    total_tokens = None
    finish_reason = None
    http_status = None
    request_id = None
    diagnostic_id = None
    done_received = False

    try:
        async with client.stream(
            "POST",
            f"{url}/v1/chat/completions",
            json=payload,
        ) as response:
            http_status = response.status_code
            request_id = response.headers.get("x-request-id")
            diagnostic_id = response.headers.get("x-diagnostic-id")

            if response.is_error:
                body = (await response.aread()).decode(
                    "utf-8", errors="replace"
                )
                raise RuntimeError(
                    f"HTTP {response.status_code}: {body[:1000]}"
                )

            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue

                data = line[5:].strip()

                if not data:
                    continue

                if data == "[DONE]":
                    done_received = True
                    break

                try:
                    event = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"Invalid SSE JSON: {data[:300]}"
                    ) from exc

                if "error" in event:
                    raise RuntimeError(
                        f"Provider stream error: {event['error']}"
                    )

                usage = event.get("usage")
                if isinstance(usage, dict):
                    completion_tokens = usage.get("completion_tokens")
                    prompt_tokens = usage.get("prompt_tokens")
                    total_tokens = usage.get("total_tokens")

                for choice in event.get("choices", []):
                    finish_reason = (
                        choice.get("finish_reason") or finish_reason
                    )

                    delta = choice.get("delta") or {}
                    content = delta.get("content")

                    if not isinstance(content, str) or not content:
                        continue

                    now = time.perf_counter()

                    if first_content_at is None:
                        first_content_at = now
                    elif last_content_at is not None:
                        chunk_intervals.append(now - last_content_at)

                    last_content_at = now
                    content_chunks += 1
                    content_characters += len(content)

            if not done_received:
                raise RuntimeError(
                    "Incomplete SSE stream: missing [DONE] marker."
                )

            if not isinstance(finish_reason, str) or not finish_reason.strip():
                raise RuntimeError(
                    "Incomplete SSE stream: missing finish_reason."
                )

        finished = time.perf_counter()

        ttft = (
            first_content_at - started
            if first_content_at is not None
            else None
        )

        generation_duration = (
            finished - first_content_at
            if first_content_at is not None
            else None
        )

        return {
            "request_number": request_number,
            "status": "ok",
            "http_status": http_status,
            "request_id": request_id,
            "diagnostic_id": diagnostic_id,
            "latency_seconds": finished - started,
            "ttft_seconds": ttft,
            "generation_seconds": generation_duration,
            "mean_chunk_interval_seconds": average(chunk_intervals),
            "content_chunks": content_chunks,
            "content_characters": content_characters,
            "completion_tokens": completion_tokens,
            "prompt_tokens": prompt_tokens,
            "total_tokens": total_tokens,
            "finish_reason": finish_reason,
            "error": None,
        }

    except Exception as exc:
        finished = time.perf_counter()

        return {
            "request_number": request_number,
            "status": "error",
            "http_status": http_status,
            "request_id": request_id,
            "diagnostic_id": diagnostic_id,
            "latency_seconds": finished - started,
            "ttft_seconds": (
                first_content_at - started
                if first_content_at is not None
                else None
            ),
            "generation_seconds": (
                finished - first_content_at
                if first_content_at is not None
                else None
            ),
            "mean_chunk_interval_seconds": average(chunk_intervals),
            "content_chunks": content_chunks,
            "content_characters": content_characters,
            "completion_tokens": completion_tokens,
            "prompt_tokens": prompt_tokens,
            "total_tokens": total_tokens,
            "finish_reason": finish_reason,
            "error": str(exc),
        }


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    limits = httpx.Limits(
        max_connections=args.concurrency,
        max_keepalive_connections=args.concurrency,
    )

    timeout = httpx.Timeout(
        args.timeout,
        connect=10.0,
    )

    base_url = args.url.rstrip("/")

    def request_prompt(request_number: int) -> str:
        if getattr(args, "prompt_mode", "fixed") == "unique":
            return f"[Request {request_number:+08d}] {args.prompt}"
        return args.prompt

    async with httpx.AsyncClient(
        limits=limits,
        timeout=timeout,
    ) as client:

        # Sequential warmup is excluded from statistics.
        for index in range(args.warmup):
            warmup_result = await one_request(
                client=client,
                url=base_url,
                request_number=-(index + 1),
                model=args.model,
                prompt=request_prompt(-(index + 1)),
                max_tokens=args.max_tokens,
            )

            if warmup_result["status"] != "ok":
                raise RuntimeError(
                    "Warmup failed. Benchmark cancelled: "
                    f"{warmup_result['error']}"
                )

        async def request_factory(index: int) -> dict[str, Any]:
            return await one_request(
                client=client,
                url=base_url,
                request_number=index + 1,
                model=args.model,
                prompt=request_prompt(index + 1),
                max_tokens=args.max_tokens,
            )

        process_targets = dict(getattr(args, "monitor_process", []))
        resource_monitor = ResourceMonitor(
            interval_seconds=1.0,
            process_targets=process_targets,
        )
        await resource_monitor.start()

        target_rps = getattr(args, "rate", None)
        load_mode = "open" if target_rps is not None else "closed"

        batch_started = time.perf_counter()
        try:
            if target_rps is not None:
                results = await _run_open_loop_requests(
                    request_count=args.requests,
                    concurrency=args.concurrency,
                    target_rps=target_rps,
                    request_factory=request_factory,
                )
            else:
                results = await _run_bounded_requests(
                    request_count=args.requests,
                    concurrency=args.concurrency,
                    request_factory=request_factory,
                )
        finally:
            batch_duration = time.perf_counter() - batch_started
            resource_metrics = await resource_monitor.stop()

    successful = [item for item in results if item["status"] == "ok"]
    failed = [item for item in results if item["status"] == "error"]
    dropped = [item for item in results if item["status"] == "dropped"]

    latencies = [
        item["latency_seconds"]
        for item in successful
        if item["latency_seconds"] is not None
    ]

    ttfts = [
        item["ttft_seconds"]
        for item in successful
        if item["ttft_seconds"] is not None
    ]

    generation_times = [
        item["generation_seconds"]
        for item in successful
        if item["generation_seconds"] is not None
    ]

    chunk_intervals = [
        item["mean_chunk_interval_seconds"]
        for item in successful
        if item["mean_chunk_interval_seconds"] is not None
    ]

    chunks_total = sum(item["content_chunks"] for item in successful)

    token_results = [
        item for item in successful
        if isinstance(item["completion_tokens"], int)
    ]

    tokens_total = sum(
        item["completion_tokens"] for item in token_results
    )

    token_coverage = (
        len(token_results) / len(successful)
        if successful
        else 0.0
    )

    tokens_per_second = (
        tokens_total / batch_duration
        if token_results and batch_duration > 0
        else None
    )

    success_count = len(successful)
    gateway_failure_count = len(failed)
    dropped_count = len(dropped)
    failure_count = gateway_failure_count + dropped_count
    total_count = len(results)

    summary = {
        "requests_total": total_count,
        "requests_successful": success_count,
        "requests_failed": failure_count,
        "requests_gateway_failed": gateway_failure_count,
        "requests_dropped": dropped_count,
        "success_rate": (
            success_count / total_count if total_count else 0.0
        ),
        "error_rate": (
            failure_count / total_count if total_count else 0.0
        ),
        "gateway_error_rate": (
            gateway_failure_count / total_count if total_count else 0.0
        ),
        "drop_rate": (
            dropped_count / total_count if total_count else 0.0
        ),
        "batch_duration_seconds": batch_duration,
        "requests_per_second": (
            success_count / batch_duration
            if batch_duration > 0
            else 0.0
        ),
        "latency_seconds": summarize(latencies),
        "ttft_seconds": summarize(ttfts),
        "generation_seconds": summarize(generation_times),
        "mean_chunk_interval_seconds": summarize(chunk_intervals),
        "content_chunks_total": chunks_total,
        "content_chunks_per_second": (
            chunks_total / batch_duration
            if batch_duration > 0
            else 0.0
        ),
        "completion_tokens_total": (
            tokens_total if token_results else None
        ),
        "token_usage_coverage": token_coverage,
        "completion_tokens_per_second": tokens_per_second,
    }

    report = {
        "schema_version": "1.0",
        "run_id": str(uuid.uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": "ARCSPOT AI Infrastructure",
        "configuration": {
            "gateway_url": base_url,
            "engine": args.engine,
            "model": args.model,
            "requests": args.requests,
            "concurrency": args.concurrency,
            "load_mode": load_mode,
            "target_rps": target_rps,
            "warmup_requests": args.warmup,
            "max_tokens": args.max_tokens,
            "timeout_seconds": args.timeout,
            "temperature": 0.2,
            "streaming": True,
            "hardware_label": args.hardware,
            "prompt": args.prompt,
            "prompt_mode": getattr(args, "prompt_mode", "fixed"),
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or "unknown",
            "machine": platform.machine(),
        },
        "summary": summary,
        "resource_metrics": resource_metrics,
        "requests": results,
    }

    return report


def print_report(report: dict[str, Any]) -> None:
    config = report["configuration"]
    summary = report["summary"]

    def show(value: float | None) -> str:
        return f"{value:.4f} s" if value is not None else "N/A"

    print("\nARCSPOT AI INFRASTRUCTURE — BENCHMARK")
    print("=" * 54)
    print(f"Run ID:                {report['run_id']}")
    print(f"Engine:                {config['engine']}")
    print(f"Model:                 {config['model']}")
    print(f"Requests:              {config['requests']}")
    print(f"Concurrency:           {config['concurrency']}")
    print(f"Successful:            {summary['requests_successful']}")
    print(f"Failed:                {summary['requests_failed']}")
    print(f"Success rate:          {summary['success_rate'] * 100:.1f}%")
    print(f"Error rate:            {summary['error_rate'] * 100:.1f}%")
    print("-" * 54)

    for metric in ("latency_seconds", "ttft_seconds", "generation_seconds"):
        values = summary[metric]
        print(f"{metric}:")
        print(f"  P50: {show(values['p50'])}")
        print(f"  P95: {show(values['p95'])}")
        print(f"  P99: {show(values['p99'])}")

    print("-" * 54)
    print(f"Batch duration:        {show(summary['batch_duration_seconds'])}")
    print(f"Requests/sec:          {summary['requests_per_second']:.3f}")
    print(f"Content chunks:        {summary['content_chunks_total']}")
    print(f"Chunks/sec:            {summary['content_chunks_per_second']:.3f}")
    print(f"Completion tokens:     {summary['completion_tokens_total']}")
    print(f"Token usage coverage:  {summary['token_usage_coverage'] * 100:.1f}%")
    print(f"Completion tokens/sec: {summary['completion_tokens_per_second']}")
    print("\nNote: SSE chunks are not tokens. Tokens/s is shown only")
    print("when the server reports completion_tokens in the usage field.")


def parse_monitor_process(value: str) -> tuple[str, int]:
    """Converts LABEL=PID into monitoring configuration."""
    label, separator, raw_pid = value.partition("=")

    label = label.strip()
    raw_pid = raw_pid.strip()

    if not separator or not label or not raw_pid:
        raise argparse.ArgumentTypeError(
            "Expected LABEL=PID, for example gateway=11836"
        )

    if label == "benchmark_client":
        raise argparse.ArgumentTypeError(
            "'benchmark_client' is reserved"
        )

    try:
        pid = int(raw_pid)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "PID must be an integer"
        ) from exc

    if pid <= 0:
        raise argparse.ArgumentTypeError(
            "PID must be greater than zero"
        )

    return label, pid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ARCSPOT streaming inference benchmark"
    )

    parser.add_argument("--url", default="http://127.0.0.1:8001")
    parser.add_argument("--requests", type=int, default=6)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument(
        "--rate",
        type=float,
        default=None,
        help="Target request arrival rate in requests per second (open-loop mode).",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--engine", default="llama.cpp")
    parser.add_argument(
        "--model",
        default="Qwen2.5-0.5B-Instruct",
    )
    parser.add_argument(
        "--hardware",
        default="Not specified",
    )
    parser.add_argument(
        "--prompt",
        default=(
            "Explain how a distributed AI inference gateway handles "
            "request routing, streaming and performance monitoring."
        ),
    )
    parser.add_argument(
        "--prompt-mode",
        choices=("fixed", "unique"),
        default="fixed",
        help="Prompt reuse mode for prefill benchmarking.",
    )
    parser.add_argument(
        "--output-dir",
        default="reports",
    )
    parser.add_argument(
        "--monitor-process",
        action="append",
        type=parse_monitor_process,
        default=[],
        metavar="LABEL=PID",
        help=(
            "Process to monitor; repeat for multiple processes. "
            "Example: --monitor-process gateway=11836"
        ),
    )

    args = parser.parse_args()

    monitor_labels = [label for label, _ in args.monitor_process]
    if len(monitor_labels) != len(set(monitor_labels)):
        parser.error("--monitor-process labels must be unique")

    if args.requests < 1:
        parser.error("--requests must be at least 1")
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if args.warmup < 0:
        parser.error("--warmup cannot be negative")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be at least 1")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a finite number greater than zero")
    if args.rate is not None and (
        not math.isfinite(args.rate) or args.rate <= 0
    ):
        parser.error("--rate must be a finite number greater than zero")

    return args


async def main() -> None:
    args = parse_args()
    report = await run_benchmark(args)
    print_report(report)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = (
        f"arcspot_{args.engine.replace('.', '')}_"
        f"c{args.concurrency}_{timestamp}.json"
    )

    output_path = output_dir / filename
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nJSON report saved: {output_path}")


if __name__ == "__main__":
    asyncio.run(main())