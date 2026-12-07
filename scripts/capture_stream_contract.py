"""Send one streaming request and save its client-visible SSE events.

The saved client-stream.json can be checked again with check_stream_capture.py.
No administrative credential or fault injection is required.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from check_stream_capture import classify


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def capture(base_url: str, model: str, max_tokens: int, timeout: int) -> dict:
    request_id = f"stream-check-{uuid4().hex}"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Count from one to ten using digits."}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "request_id": request_id,
    }
    request = Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    trace = {
        "started_at_utc": timestamp(),
        "client_post_calls": 1,
        "request_id": request_id,
        "events": [],
    }
    started = time.monotonic()
    try:
        # Local tests should never depend on the host's proxy settings.
        opener = build_opener(ProxyHandler({}))
        with opener.open(request, timeout=timeout) as response:
            trace["http_status"] = response.status
            trace["response_request_id"] = response.headers.get("X-Request-ID")
            trace["diagnostic_id"] = response.headers.get("X-Diagnostic-ID")
            for raw in response:
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line.startswith("data:"):
                    trace["events"].append({
                        "received_at_utc": timestamp(),
                        "data": line[5:].lstrip(" "),
                    })
    except HTTPError as exc:
        trace["http_status"] = exc.code
        trace["client_error"] = f"HTTP {exc.code}: {exc.read(300).decode('utf-8', 'replace')}"
    except (URLError, OSError, UnicodeError) as exc:
        trace["client_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        trace["elapsed_seconds"] = time.monotonic() - started
        trace["finished_at_utc"] = timestamp()
    return trace


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway", default="http://127.0.0.1:8002")
    parser.add_argument("--model", default="arcspot-chat")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--output-dir", type=Path, default=Path("results/stream_contract"))
    args = parser.parse_args()
    if not 1 <= args.max_tokens <= 512 or args.timeout < 1:
        parser.error("--max-tokens must be 1–512 and --timeout must be positive.")

    trace = capture(args.gateway, args.model, args.max_tokens, args.timeout)
    result, chunks, detail = classify(trace)
    folder = args.output_dir / f"capture-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "client-stream.json"
    path.write_text(json.dumps(trace, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Capture: {path.resolve()}")
    print(f"HTTP status: {trace.get('http_status', 'unavailable')}")
    print(f"Result: {result}")
    print(f"Content chunks: {chunks}")
    print(detail)
    if trace.get("client_error"):
        print(trace["client_error"])
    return {"complete": 0, "partial_error": 2, "invalid": 1}[result]


if __name__ == "__main__":
    raise SystemExit(main())
