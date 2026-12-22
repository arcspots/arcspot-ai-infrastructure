"""The offline checker must tell complete, interrupted and invalid streams apart."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.check_stream_capture import classify

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts" / "check_stream_capture.py"
EXAMPLES = ROOT / "examples" / "stream_capture"

DONE = "[DONE]"
ERROR = {"error": {"message": "Inference provider failed.", "type": "inference_provider_error"}}


def chunk(content=None, finish_reason=None, chunk_id="chatcmpl-req-1"):
    delta = {} if content is None else {"content": content}
    return {"id": chunk_id, "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}


STOP = chunk(finish_reason="stop")
USAGE = {"id": "chatcmpl-req-1", "choices": [], "usage": {"total_tokens": 3}}


def trace(*events, **overrides):
    encoded = [{"data": event if isinstance(event, str) else json.dumps(event)} for event in events]
    return {"http_status": 200, "response_request_id": "req-1", "events": encoded, **overrides}


def run_checker(path):
    return subprocess.run([sys.executable, str(CHECKER), str(path)],
                          capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("name, exit_code, output", [
    ("complete.json", 0,
     ["Result: complete", "Content chunks: 1", "Generation finished successfully."]),
    ("partial_error.json", 2,
     ["Result: partial_error", "Content chunks: 1", "Generation failed after partial content."]),
])
def test_bundled_example_gives_documented_output(name, exit_code, output):
    completed = run_checker(EXAMPLES / name)
    assert completed.returncode == exit_code, completed.stderr
    assert completed.stdout.splitlines() == output


def test_invalid_trace_exits_with_code_1(tmp_path):
    path = tmp_path / "truncated.json"
    path.write_text(json.dumps(trace(chunk("a"))), encoding="utf-8")
    completed = run_checker(path)
    assert completed.returncode == 1
    assert completed.stdout.splitlines()[0] == "Result: invalid"


def test_trace_saved_with_utf8_bom_is_accepted(tmp_path):
    path = tmp_path / "bom.json"
    path.write_text(json.dumps(trace(chunk("a"), STOP, DONE)), encoding="utf-8-sig")
    assert run_checker(path).returncode == 0


@pytest.mark.parametrize("events, result, chunks", [
    ((chunk("a"), chunk("b"), USAGE, STOP, DONE), "complete", 2),
    ((chunk("a"), chunk("b"), ERROR, DONE), "partial_error", 2),
])
def test_well_formed_streams(events, result, chunks):
    assert classify(trace(*events))[:2] == (result, chunks)


@pytest.mark.parametrize("events, detail", [
    ((chunk("a"), STOP), "The stream ended without [DONE]."),
    ((chunk("a"), ERROR), "The stream ended without [DONE]."),
    ((chunk("a"), DONE), "The stream has no final outcome."),
    ((chunk("a"), STOP, DONE, chunk("b")), "An SSE event followed [DONE]."),
    ((chunk("a"), STOP, DONE, DONE), "An SSE event followed [DONE]."),
    ((ERROR, DONE), "Provider error appeared in an invalid position."),
    ((chunk("a"), STOP, ERROR, DONE), "Provider error appeared in an invalid position."),
    ((chunk("a"), ERROR, ERROR, DONE), "Provider error appeared in an invalid position."),
    ((chunk("a"), ERROR, chunk("b"), DONE), "A normal chunk followed a terminal outcome."),
    ((chunk("a"), STOP, chunk("b"), DONE), "A normal chunk followed a terminal outcome."),
    ((chunk("a"), {"error": {"type": "other"}}, DONE), "The SSE error type is unexpected."),
    ((chunk("a"), {"error": "failed"}, DONE), "The SSE error type is unexpected."),
    ((chunk("a", chunk_id="chatcmpl-other"), STOP, DONE), "An SSE chunk has a different request ID."),
    (("{not json", DONE), "An SSE frame contains invalid JSON."),
    (("[]", DONE), "An SSE frame has an invalid payload."),
    (({"id": "chatcmpl-req-1"}, DONE), "An SSE chunk has invalid choices."),
    (({"id": "chatcmpl-req-1", "choices": ["a"]}, DONE), "An SSE choice is malformed."),
    (({"id": "chatcmpl-req-1", "choices": [{"delta": "a"}]}, DONE), "An SSE delta is malformed."),
    ((chunk(5), STOP, DONE), "SSE content must be text."),
])
def test_contract_violations_are_invalid(events, detail):
    result, _, actual = classify(trace(*events))
    assert (result, actual) == ("invalid", detail)


@pytest.mark.parametrize("overrides, detail", [
    ({"http_status": 503}, "The client did not receive a complete HTTP stream."),
    ({"client_error": "TimeoutError: timed out"}, "The client did not receive a complete HTTP stream."),
    ({"response_request_id": None}, "The response request ID is missing."),
    ({"response_request_id": ""}, "The response request ID is missing."),
    ({"events": []}, "The SSE events are missing."),
    ({"events": None}, "The SSE events are missing."),
    ({"events": ["data"]}, "An SSE event is malformed."),
    ({"events": [{"data": None}]}, "An SSE event is malformed."),
])
def test_incomplete_captures_are_invalid(overrides, detail):
    result, _, actual = classify(trace(chunk("a"), STOP, DONE, **overrides))
    assert (result, actual) == ("invalid", detail)
