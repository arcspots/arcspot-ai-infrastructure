"""Classify a saved ARCSPOT client SSE trace without contacting the gateway.

Usage: python scripts/check_stream_capture.py path/to/client-stream.json
The exit code is zero only for a complete response. A partial response with a
provider error exits with code 2. Invalid or truncated traces exit with code 1.
"""

import argparse
import json
from pathlib import Path


def classify(trace: dict) -> tuple[str, int, str]:
    if trace.get("http_status") != 200 or trace.get("client_error"):
        return "invalid", 0, "The client did not receive a complete HTTP stream."

    request_id = trace.get("response_request_id")
    if not isinstance(request_id, str) or not request_id:
        return "invalid", 0, "The response request ID is missing."

    events = trace.get("events")
    if not isinstance(events, list) or not events:
        return "invalid", 0, "The SSE events are missing."

    content_chunks = 0
    finished = False
    provider_error = False
    terminated = False

    for event in events:
        if not isinstance(event, dict) or not isinstance(event.get("data"), str):
            return "invalid", content_chunks, "An SSE event is malformed."
        data = event["data"]
        if terminated:
            return "invalid", content_chunks, "An SSE event followed [DONE]."
        if data == "[DONE]":
            terminated = True
            continue
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            return "invalid", content_chunks, "An SSE frame contains invalid JSON."
        if not isinstance(payload, dict):
            return "invalid", content_chunks, "An SSE frame has an invalid payload."
        if "error" in payload:
            if provider_error or finished or not content_chunks:
                return "invalid", content_chunks, "Provider error appeared in an invalid position."
            error = payload["error"]
            if not isinstance(error, dict) or error.get("type") != "inference_provider_error":
                return "invalid", content_chunks, "The SSE error type is unexpected."
            provider_error = True
            continue
        if provider_error or finished:
            return "invalid", content_chunks, "A normal chunk followed a terminal outcome."
        if payload.get("id") != "chatcmpl-" + request_id:
            return "invalid", content_chunks, "An SSE chunk has a different request ID."
        choices = payload.get("choices")
        if not isinstance(choices, list):
            return "invalid", content_chunks, "An SSE chunk has invalid choices."
        for choice in choices:
            if not isinstance(choice, dict):
                return "invalid", content_chunks, "An SSE choice is malformed."
            delta = choice.get("delta")
            if delta is not None and not isinstance(delta, dict):
                return "invalid", content_chunks, "An SSE delta is malformed."
            if delta and delta.get("content"):
                if not isinstance(delta["content"], str):
                    return "invalid", content_chunks, "SSE content must be text."
                content_chunks += 1
            if choice.get("finish_reason") is not None:
                finished = True

    if not terminated:
        return "invalid", content_chunks, "The stream ended without [DONE]."
    if provider_error:
        return "partial_error", content_chunks, "Generation failed after partial content."
    if finished:
        return "complete", content_chunks, "Generation finished successfully."
    return "invalid", content_chunks, "The stream has no final outcome."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Path to client-stream.json")
    args = parser.parse_args()
    try:
        trace = json.loads(args.trace.read_text(encoding="utf-8-sig"))
        if not isinstance(trace, dict):
            raise ValueError("Expected a JSON object.")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    result, chunks, detail = classify(trace)
    print(f"Result: {result}")
    print(f"Content chunks: {chunks}")
    print(detail)
    return {"complete": 0, "partial_error": 2, "invalid": 1}[result]


if __name__ == "__main__":
    raise SystemExit(main())
