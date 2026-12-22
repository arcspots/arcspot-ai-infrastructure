"""A committed SSE response must report an interrupted provider accurately."""
import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from prometheus_client import REGISTRY

from app.main import app
from app.providers.mock import MockProvider
from scripts.check_stream_capture import classify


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


PRIMARY, SECONDARY = "early-primary", "early-secondary"
PAYLOAD = {"model": "arcspot-mock", "stream": True, "max_tokens": 8,
           "messages": [{"role": "user", "content": "Count to eight"}]}


def attempts(worker_id, outcome):
    return sample("arcspot_worker_inference_attempts_total",
                  {"provider": "mock", "worker_id": worker_id, "outcome": outcome})


def outcomes(outcome):
    return sample("arcspot_inference_outcomes_total", {"provider": "mock", "outcome": outcome})


def failure_count(worker_id):
    snapshot = app.state.worker_performance_tracker.get_snapshot(worker_id, "mock")
    return snapshot.failed_executions if snapshot else 0


@pytest.fixture
def early_pool(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_WORKER_ID", PRIMARY)
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("ARCSPOT_RATE_LIMIT_CAPACITY", "100")


async def start_secondary(provider):
    await app.state.worker_manager.register_worker(
        worker_id=SECONDARY, provider=provider, max_concurrency=1
    )


async def assert_capacity_released():
    for worker in await app.state.worker_manager.snapshot():
        assert worker["active_requests"] == 0
    assert app.state.admission_controller.active == 0


def test_failure_before_content_is_retried_on_another_worker(monkeypatch, early_pool):
    async def fails_after_metadata(request):
        yield {"usage": {"completion_tokens": 99}, "finish_reason": "length"}
        raise OSError("connection lost before content")

    async def answers(request):
        yield "secondary "
        yield "answer"

    with TestClient(app) as client:
        monkeypatch.setattr(app.state.provider, "generate_with_metadata", fails_after_metadata, raising=False)
        secondary = MockProvider()
        monkeypatch.setattr(secondary, "generate", answers)
        client.portal.call(start_secondary, secondary)
        before = (attempts(PRIMARY, "failure"), attempts(SECONDARY, "success"), outcomes("success"), outcomes("failure"))

        response = client.post("/v1/chat/completions", json=PAYLOAD)

        wire = events(response)
        parsed = [json.loads(line) for line in wire[:-1]]
        assert classify({"http_status": response.status_code,
                         "response_request_id": response.headers["X-Request-ID"],
                         "events": [{"data": line} for line in wire]})[:2] == ("complete", 2)
        assert [part["choices"][0]["delta"].get("content") for part in parsed] == ["secondary ", "answer", None]
        # Metadata from the failed attempt must not leak into the answer.
        assert parsed[-1]["choices"][0]["finish_reason"] == "stop"
        assert (attempts(PRIMARY, "failure"), attempts(SECONDARY, "success"), outcomes("success"),
                outcomes("failure")) == (before[0] + 1, before[1] + 1, before[2] + 1, before[3])
        assert failure_count(PRIMARY) == 1
        assert failure_count(SECONDARY) == 0
        assert app.state.worker_manager.get_worker(PRIMARY).circuit_breaker.failure_count == 1
        client.portal.call(assert_capacity_released)


def test_error_without_content_when_every_worker_fails(monkeypatch, early_pool):
    async def fails(request):
        raise OSError("connection refused")
        yield

    with TestClient(app) as client:
        monkeypatch.setattr(app.state.provider, "generate", fails)
        secondary = MockProvider()
        monkeypatch.setattr(secondary, "generate", fails)
        client.portal.call(start_secondary, secondary)
        before = (attempts(PRIMARY, "failure"), attempts(SECONDARY, "failure"), outcomes("failure"))

        response = client.post("/v1/chat/completions", json=PAYLOAD)

        wire = events(response)
        assert response.status_code == 200
        assert [json.loads(line) for line in wire[:-1]] == [
            {"error": {"message": "Inference provider failed.", "type": "inference_provider_error"}}]
        assert wire[-1] == "[DONE]"
        # One request, one failed attempt per worker, nothing counted twice.
        assert (attempts(PRIMARY, "failure"), attempts(SECONDARY, "failure"), outcomes("failure")) == (
            before[0] + 1, before[1] + 1, before[2] + 1)
        assert failure_count(PRIMARY) == failure_count(SECONDARY) == 1
        client.portal.call(assert_capacity_released)


@pytest.mark.asyncio
async def test_cancellation_during_the_retry_releases_everything(monkeypatch, early_pool):
    retry_started = asyncio.Event()

    async def fails(request):
        raise OSError("connection refused")
        yield

    async def blocks(request):
        retry_started.set()
        await asyncio.Event().wait()
        yield "never sent"

    async with app.router.lifespan_context(app):
        monkeypatch.setattr(app.state.provider, "generate", fails)
        secondary = MockProvider()
        monkeypatch.setattr(secondary, "generate", blocks)
        await start_secondary(secondary)
        before = (attempts(PRIMARY, "failure"), attempts(PRIMARY, "cancelled"),
                  attempts(SECONDARY, "cancelled"), outcomes("cancelled"))

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            task = asyncio.create_task(client.post("/v1/chat/completions", json=PAYLOAD))
            await asyncio.wait_for(retry_started.wait(), timeout=3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=3)

        assert (attempts(PRIMARY, "failure"), attempts(PRIMARY, "cancelled"),
                attempts(SECONDARY, "cancelled"), outcomes("cancelled")) == (
            before[0] + 1, before[1], before[2] + 1, before[3] + 1)
        assert app.state.worker_manager.get_worker(SECONDARY).circuit_breaker.failure_count == 0
        await assert_capacity_released()
