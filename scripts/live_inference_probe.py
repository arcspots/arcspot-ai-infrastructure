from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from datetime import datetime


GATEWAY = "http://127.0.0.1:8001"
MODEL = "arcspot-chat"


def request_json(url: str, payload: dict | None = None, timeout: float = 120):
    data = None

    headers = {"Accept": "application/json"}

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST" if payload is not None else "GET",
    )

    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8")
        return response.status, json.loads(body) if body else {}


def main():
    parser = argparse.ArgumentParser(
        description="Generate real inference traffic to observe ARCSPOT in Grafana."
    )
    parser.add_argument("--duration", type=int, default=120)
    parser.add_argument("--interval", type=float, default=4.0)
    parser.add_argument("--max-tokens", type=int, default=40)
    args = parser.parse_args()

    if args.duration <= 0 or args.interval <= 0 or args.max_tokens <= 0:
        parser.error("duration, interval and max-tokens must be positive.")

    print("=" * 65)
    print("ARCSPOT - LIVE INFERENCE PROBE")
    print("=" * 65)
    print(f"Gateway:   {GATEWAY}")
    print(f"Model:    {MODEL}")
    print(f"Duration:   {args.duration}s")
    print(f"Interval: {args.interval}s")
    print(f"Max tokens:{args.max_tokens}")
    print("\nChecking Gateway...")

    try:
        status, health = request_json(f"{GATEWAY}/health", timeout=5)
        print(f"Gateway returned HTTP {status}: {health}")
    except Exception as exc:
        print(f"Gateway unavailable: {exc}")
        return 1

    print("\nStarting real inference. Press Ctrl+C to stop.\n")

    started = time.monotonic()
    next_request = started
    successful = 0
    failed = 0
    latencies = []

    try:
        while time.monotonic() - started < args.duration:
            now = time.monotonic()

            if now < next_request:
                time.sleep(next_request - now)

            if time.monotonic() - started >= args.duration:
                break

            sequence = successful + failed + 1
            timestamp = datetime.now().astimezone().strftime("%H:%M:%S")

            payload = {
                "model": MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Responda em portugues, de forma breve: "
                            "explique o que e uma infraestrutura de inferencia de IA."
                        ),
                    }
                ],
                "stream": False,
                "max_tokens": args.max_tokens,
                "temperature": 0,
            }

            request_started = time.monotonic()

            try:
                status, result = request_json(
                    f"{GATEWAY}/v1/chat/completions",
                    payload=payload,
                )

                latency = time.monotonic() - request_started
                usage = result.get("usage", {})

                prompt_tokens = usage.get("prompt_tokens", 0)
                completion_tokens = usage.get("completion_tokens", 0)
                total_tokens = usage.get("total_tokens", 0)

                successful += 1
                latencies.append(latency)

                print(
                    f"[{timestamp}] #{sequence:03d} "
                    f"HTTP {status} | "
                    f"{latency:.3f}s | "
                    f"prompt={prompt_tokens} | "
                    f"generated={completion_tokens} | "
                    f"total={total_tokens}"
                )

            except urllib.error.HTTPError as exc:
                failed += 1
                body = exc.read().decode("utf-8", errors="replace")
                print(
                    f"[{timestamp}] #{sequence:03d} "
                    f"HTTP {exc.code} | ERROR: {body[:300]}"
                )

            except Exception as exc:
                failed += 1
                print(
                    f"[{timestamp}] #{sequence:03d} "
                    f"FAILURE: {type(exc).__name__}: {exc}"
                )

            next_request = time.monotonic() + args.interval

    except KeyboardInterrupt:
        print("\nInterruption requested by the user.")

    elapsed = time.monotonic() - started

    print("\n" + "=" * 65)
    print("TEST SUMMARY")
    print("=" * 65)
    print(f"Actual duration:       {elapsed:.1f}s")
    print(f"Successful requests:     {successful}")
    print(f"Failed requests: {failed}")

    if latencies:
        average = sum(latencies) / len(latencies)
        print(f"Mean latency:     {average:.3f}s")
        print(f"Minimum latency:    {min(latencies):.3f}s")
        print(f"Maximum latency:    {max(latencies):.3f}s")

    print("\nTest finished. Check Grafana to analyze the metrics.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
