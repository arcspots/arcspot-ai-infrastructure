"""Check that two gateways respect one worker's capacity together.

Starts a fake llama.cpp server that holds every request for a while and
records how many it serves at once, a Redis server, and two gateways that both
route to that worker. Each mode sends the same burst of concurrent requests,
half to each gateway, first with worker capacity per gateway and then shared
through Redis.

Needs `redis-server` on the PATH, or --redis-url. No model or GPU.

    python scripts/validate_shared_capacity.py --output results.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
WORKER_ID = "shared-llama"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class FakeLlamaCpp:
    """Answers chat completions after a delay and tracks concurrency."""

    def __init__(self, hold_seconds: float):
        self.hold_seconds = hold_seconds
        self.active = 0
        self.peak = 0
        self.served = 0
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self.peak = self.active
            self.served = 0

    def handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def send_json(self, status, payload):
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/health":
                    self.send_json(200, {"status": "ok"})
                else:
                    self.send_json(404, {"error": "not found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)

                with fake._lock:
                    fake.active += 1
                    fake.peak = max(fake.peak, fake.active)

                try:
                    time.sleep(fake.hold_seconds)
                finally:
                    with fake._lock:
                        fake.active -= 1
                        fake.served += 1

                self.send_json(200, {
                    "model": "fake",
                    "choices": [{
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1},
                })

        return Handler


@contextmanager
def fake_worker(hold_seconds: float):
    fake = FakeLlamaCpp(hold_seconds)
    server = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        yield fake, server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


@contextmanager
def process(command: list[str], env: dict[str, str] | None = None):
    child = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        yield child
    finally:
        child.terminate()
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def wait_for_port(port: int, child: subprocess.Popen, name: str) -> None:
    deadline = time.monotonic() + 30

    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise RuntimeError(f"{name} exited: {child.stderr.read()[-2000:]}")

        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                return

        time.sleep(0.1)

    raise RuntimeError(f"{name} did not open port {port}")


def gateway_env(worker_port: int, slots: int, redis_url: str, shared: bool):
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("ARCSPOT_", "LLAMA_CPP_", "OLLAMA_"))
    }
    env.update({
        "ARCSPOT_WORKERS_JSON": json.dumps([{
            "worker_id": WORKER_ID,
            "provider": "llama_cpp",
            "max_concurrency": slots,
            "provider_options": {
                "base_url": f"http://127.0.0.1:{worker_port}/v1",
                "model": "fake",
            },
        }]),
        "ARCSPOT_REDIS_URL": redis_url,
        "ARCSPOT_SHARE_WORKER_CAPACITY": "true" if shared else "false",
        # Only the worker limit is under test.
        "ARCSPOT_MAX_CONCURRENCY": "64",
        "ARCSPOT_MAX_QUEUE_SIZE": "64",
        "ARCSPOT_RATE_LIMIT_CAPACITY": "10000",
        "PYTHONUNBUFFERED": "1",
    })
    return env


async def burst(ports: list[int], requests: int) -> list[int]:
    body = {
        "model": "fake",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
    }

    async with httpx.AsyncClient(timeout=60) as client:
        async def send(index: int) -> int:
            port = ports[index % len(ports)]
            response = await client.post(
                f"http://127.0.0.1:{port}/v1/chat/completions", json=body
            )
            return response.status_code

        return await asyncio.gather(*(send(i) for i in range(requests)))


def run_mode(args, worker_port: int, fake: FakeLlamaCpp, redis_url: str, shared: bool):
    ports = [free_port(), free_port()]

    with ExitStack() as stack:
        for port in ports:
            child = stack.enter_context(process(
                [sys.executable, "-m", "uvicorn", "app.main:app",
                 "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
                gateway_env(worker_port, args.slots, redis_url, shared),
            ))
            wait_for_port(port, child, "gateway")

        # One request through each gateway, so that both see a healthy worker.
        warmup = asyncio.run(burst(ports, 2))
        if warmup != [200, 200]:
            raise RuntimeError(f"warm-up requests failed: {warmup}")

        fake.reset()
        started = time.perf_counter()
        statuses = asyncio.run(burst(ports, args.requests))
        elapsed = time.perf_counter() - started

    return {
        "mode": "shared through Redis" if shared else "per gateway",
        "requests": args.requests,
        "accepted": statuses.count(200),
        "rejected_503": statuses.count(503),
        "other_statuses": sorted(s for s in statuses if s not in (200, 503)),
        "worker_peak_concurrency": fake.peak,
        "worker_limit": args.slots,
        "seconds": round(elapsed, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slots", type=int, default=2, help="worker max_concurrency")
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--hold-seconds", type=float, default=1.0)
    parser.add_argument("--redis-url", help="use this Redis instead of starting one")
    parser.add_argument("--output", type=Path, help="also write the results as JSON")
    args = parser.parse_args()

    with ExitStack() as stack:
        redis_url = args.redis_url

        if redis_url is None:
            server = shutil.which("redis-server")
            if server is None:
                parser.error("redis-server is not on the PATH; give --redis-url")
            port = free_port()
            child = stack.enter_context(process(
                [server, "--port", str(port), "--save", "", "--appendonly", "no"]
            ))
            wait_for_port(port, child, "redis-server")
            redis_url = f"redis://127.0.0.1:{port}/0"

        fake, worker_port = stack.enter_context(fake_worker(args.hold_seconds))
        results = [
            run_mode(args, worker_port, fake, redis_url, shared)
            for shared in (False, True)
        ]

    print(f"{'Mode':<22} {'accepted':>8} {'503':>5} {'worker peak':>12} {'limit':>6}")
    for result in results:
        print(
            f"{result['mode']:<22} {result['accepted']:>8} {result['rejected_503']:>5} "
            f"{result['worker_peak_concurrency']:>12} {result['worker_limit']:>6}"
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    shared = results[1]
    return 0 if shared["worker_peak_concurrency"] <= shared["worker_limit"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
