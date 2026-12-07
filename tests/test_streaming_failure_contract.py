"""A committed SSE response must report an interrupted provider accurately."""
import json

from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from app.main import app
from app.providers.mock import MockProvider


def sample(name, labels):
    return REGISTRY.get_sample_value(name, labels) or 0


def events(response):
    return [line.removeprefix("data: ") for line in response.text.splitlines()
            if line.startswith("data: ")]


def test_failure_after_first_chunk_keeps_partial_content_and_releases_capacity(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_WORKER_ID", "stream-primary")
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("ARCSPOT_RATE_LIMIT_CAPACITY", "100")
    calls = {"primary": 0, "secondary": 0}

    async def interrupted(request):
        calls["primary"] += 1
        yield "partial answer"
        raise OSError("native connection interrupted after content")

    async def secondary_stream(request):
        calls["secondary"] += 1
        yield "secondary answer"

    async def register_secondary(provider):
        await app.state.worker_manager.register_worker(
            worker_id="stream-secondary", provider=provider, max_concurrency=1
        )

    with TestClient(app) as client:
        monkeypatch.setattr(app.state.provider, "generate", interrupted)
        secondary = MockProvider()
        monkeypatch.setattr(secondary, "generate", secondary_stream)
        client.portal.call(register_secondary, secondary)

        labels = {"provider": "mock", "worker_id": "stream-primary"}
        failed_before = sample("arcspot_worker_inference_attempts_total", dict(labels, outcome="failure"))
        errors_before = sample("arcspot_http_requests_total",
                               {"provider": "mock", "streaming": "true", "status": "stream_error"})
        response = client.post("/v1/chat/completions", json={
            "model": "arcspot-mock", "stream": True, "max_tokens": 8,
            "messages": [{"role": "user", "content": "Count to eight"}],
        })

        assert response.status_code == 200
        wire = events(response)
        parsed = [json.loads(line) for line in wire if line != "[DONE]"]
        chunks = [part for part in parsed if part.get("choices")]
        assert [part["choices"][0]["delta"].get("content") for part in chunks] == ["partial answer"]
        assert parsed[-1] == {"error": {"message": "Inference provider failed.",
                                        "type": "inference_provider_error"}}
        assert wire[-1] == "[DONE]"
        assert all(not part.get("choices") or part["choices"][0]["finish_reason"] is None
                   for part in parsed)
        assert calls == {"primary": 1, "secondary": 0}
        assert sample("arcspot_worker_inference_attempts_total", dict(labels, outcome="failure")) == failed_before + 1
        assert sample("arcspot_http_requests_total",
                      {"provider": "mock", "streaming": "true", "status": "stream_error"}) == errors_before + 1
        assert client.portal.call(app.state.worker_manager.snapshot)[0]["active_requests"] == 0
        assert app.state.admission_controller.active == 0
