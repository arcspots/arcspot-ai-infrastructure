import os

from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from app.main import app


def outcome_count(outcome):
    return REGISTRY.get_sample_value(
        "arcspot_inference_outcomes_total",
        {"provider": "mock", "outcome": outcome},
    ) or 0


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["provider"] == "mock"


def test_non_streaming_chat_completion():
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
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["usage"]["completion_tokens"] == 3
    assert body["usage"]["synthetic"] is True
    assert outcome_count("success") == before + 1


def test_streaming_chat_completion():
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
    assert "data: [DONE]" in response.text
    assert outcome_count("success") == before + 1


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
    assert "data: [DONE]" in response.text
    assert outcome_count("failure") == before + 1
