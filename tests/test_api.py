import json
import logging
import os

from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from app.main import app


def outcome_count(outcome):
    return REGISTRY.get_sample_value(
        "arcspot_inference_outcomes_total",
        {"provider": "mock", "outcome": outcome},
    ) or 0


def diagnostic_events(caplog):
    prefix = "inference_request_completed "
    events = []

    for record in caplog.records:
        message = record.getMessage()
        if message.startswith(prefix):
            events.append(json.loads(message[len(prefix):]))

    return events


def assert_diagnostic_event(event, streaming):
    assert isinstance(event["diagnostic_id"], str)
    assert len(event["diagnostic_id"]) == 32
    assert event["provider"] == "mock"
    assert event["worker_id"]
    assert event["streaming"] is streaming
    assert event["outcome"] == "success"

    for field in (
        "admission_wait_ms",
        "routing_ms",
        "inference_ms",
        "total_ms",
    ):
        assert isinstance(event[field], (int, float))
        assert event[field] >= 0

    assert event["total_ms"] >= event["inference_ms"]

    if streaming:
        assert event["ttft_ms"] is not None
        assert event["generation_ms"] is not None
        assert event["ttft_ms"] >= 0
        assert event["generation_ms"] >= 0
    else:
        assert event["ttft_ms"] is None
        assert event["generation_ms"] is None


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["provider"] == "mock"


def test_non_streaming_chat_completion(caplog):
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    caplog.clear()

    with TestClient(app) as client:
        before = outcome_count("success")
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "arcspot-mock",
                "messages": [{"role": "user", "content": "hello world"}],
                "stream": False,
                "max_tokens": 3,
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert response.headers["x-request-id"] == body["id"].removeprefix("chatcmpl-")
    assert len(response.headers["x-diagnostic-id"]) == 32
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["usage"]["completion_tokens"] == 3
    assert body["usage"]["synthetic"] is True
    assert outcome_count("success") == before + 1

    events = diagnostic_events(caplog)
    assert len(events) == 1
    assert_diagnostic_event(events[0], streaming=False)
    assert response.headers["x-diagnostic-id"] == events[0]["diagnostic_id"]


def test_streaming_chat_completion(caplog):
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    caplog.clear()

    with TestClient(app) as client:
        before = outcome_count("success")
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "arcspot-mock",
                "messages": [{"role": "user", "content": "stream this"}],
                "stream": True,
                "max_tokens": 2,
            },
        )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert len(response.headers["x-request-id"]) == 32
    assert len(response.headers["x-diagnostic-id"]) == 32
    assert "data: [DONE]" in response.text
    assert outcome_count("success") == before + 1

    events = diagnostic_events(caplog)
    assert len(events) == 1
    assert_diagnostic_event(events[0], streaming=True)
    assert response.headers["x-diagnostic-id"] == events[0]["diagnostic_id"]


def test_metrics_endpoint():
    with TestClient(app) as client:
        response = client.get("/metrics")
    assert response.status_code == 200
    assert "arcspot_http_requests_total" in response.text
    assert "arcspot_stream_chunks_total" in response.text
    assert "arcspot_inference_outcomes_total" in response.text


def test_provider_selection_llama_cpp(monkeypatch):
    from app.main import create_provider
    from app.providers.llama_cpp import LlamaCppProvider

    monkeypatch.setenv("ARCSPOT_PROVIDER", "llama_cpp")
    monkeypatch.setenv("LLAMA_CPP_BASE_URL", "http://127.0.0.1:9931/v1")
    provider = create_provider()
    assert isinstance(provider, LlamaCppProvider)
    assert provider.base_url == "http://127.0.0.1:9931/v1"


def test_provider_selection_rejects_unknown(monkeypatch):
    from app.main import create_provider

    monkeypatch.setenv("ARCSPOT_PROVIDER", "unknown-engine")
    try:
        create_provider()
        assert False, "Expected unsupported provider to raise RuntimeError"
    except RuntimeError as exc:
        assert "Unsupported ARCSPOT_PROVIDER" in str(exc)


def test_non_streaming_provider_failure_increments_outcome(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")

    async def failing_complete(request):
        raise RuntimeError("simulated provider failure")

    with TestClient(app) as client:
        provider = app.state.provider
        monkeypatch.setattr(provider, "complete", failing_complete)

        before = outcome_count("failure")
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "arcspot-mock",
                "messages": [{"role": "user", "content": "trigger failure"}],
                "stream": False,
                "max_tokens": 2,
            },
        )

    assert response.status_code == 502
    assert "simulated provider failure" not in response.text
    assert response.json()["detail"] == "Inference provider failed."
    assert outcome_count("failure") == before + 1


def test_streaming_provider_failure_increments_outcome(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")

    async def failing_generate(request):
        yield "partial response"
        raise RuntimeError("simulated streaming failure")

    with TestClient(app) as client:
        provider = app.state.provider
        monkeypatch.setattr(provider, "generate", failing_generate)
        monkeypatch.setattr(
            provider,
            "generate_with_metadata",
            None,
            raising=False,
        )

        before = outcome_count("failure")
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "arcspot-mock",
                "messages": [{"role": "user", "content": "trigger stream failure"}],
                "stream": True,
                "max_tokens": 2,
            },
        )

    assert response.status_code == 200
    assert "inference_provider_error" in response.text
    assert "simulated streaming failure" not in response.text
    assert "Inference provider failed." in response.text
    assert "data: [DONE]" in response.text
    assert outcome_count("failure") == before + 1
