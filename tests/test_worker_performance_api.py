import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


def make_payload(stream=False):
    return {
        "model": "arcspot-performance-test",
        "messages": [
            {"role": "user", "content": "Validate worker performance"}
        ],
        "stream": stream,
        "max_tokens": 2,
    }


def configure_worker(monkeypatch, worker_id):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_WORKER_ID", worker_id)
    monkeypatch.setenv("ARCSPOT_WORKER_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("ARCSPOT_WORKER_PERFORMANCE_EWMA_ALPHA", "0.2")


@pytest.mark.asyncio
async def test_performance_endpoint_starts_empty(monkeypatch):
    worker_id = "performance-empty-worker"
    configure_worker(monkeypatch, worker_id)

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            response = await client.get("/workers/performance")

        assert response.status_code == 200
        assert response.json() == {"workers": []}


@pytest.mark.asyncio
async def test_non_streaming_success_updates_worker_performance(monkeypatch):
    worker_id = "performance-nonstream-worker"
    configure_worker(monkeypatch, worker_id)

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json=make_payload(),
            )

            performance_response = await client.get("/workers/performance")

        assert response.status_code == 200
        assert performance_response.status_code == 200

        workers = performance_response.json()["workers"]
        assert len(workers) == 1

        snapshot = workers[0]

        assert snapshot["worker_id"] == worker_id
        assert snapshot["provider"] == "mock"
        assert snapshot["total_attempts"] == 1
        assert snapshot["successful_executions"] == 1
        assert snapshot["failed_executions"] == 0
        assert snapshot["consecutive_failures"] == 0
        assert snapshot["last_attempt_latency_seconds"] >= 0
        assert snapshot["last_success_latency_seconds"] >= 0
        assert snapshot["ewma_latency_seconds"] >= 0
        assert snapshot["last_success_at"] is not None


@pytest.mark.asyncio
async def test_streaming_success_updates_worker_performance(monkeypatch):
    worker_id = "performance-stream-worker"
    configure_worker(monkeypatch, worker_id)

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json=make_payload(stream=True),
            )

            performance_response = await client.get("/workers/performance")

        assert response.status_code == 200
        assert "data: [DONE]" in response.text
        assert performance_response.status_code == 200

        workers = performance_response.json()["workers"]
        assert len(workers) == 1

        snapshot = workers[0]

        assert snapshot["worker_id"] == worker_id
        assert snapshot["provider"] == "mock"
        assert snapshot["total_attempts"] == 1
        assert snapshot["successful_executions"] == 1
        assert snapshot["failed_executions"] == 0
        assert snapshot["ewma_latency_seconds"] >= 0


@pytest.mark.asyncio
async def test_provider_failure_updates_failure_statistics(monkeypatch):
    worker_id = "performance-failure-worker"
    configure_worker(monkeypatch, worker_id)

    async with app.router.lifespan_context(app):
        provider = app.state.provider

        async def failing_complete(request):
            raise RuntimeError("Simulated inference failure")

        monkeypatch.setattr(provider, "complete", failing_complete)

        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json=make_payload(),
            )

            performance_response = await client.get("/workers/performance")

        assert response.status_code == 502
        assert performance_response.status_code == 200

        workers = performance_response.json()["workers"]
        assert len(workers) == 1

        snapshot = workers[0]

        assert snapshot["worker_id"] == worker_id
        assert snapshot["total_attempts"] == 1
        assert snapshot["successful_executions"] == 0
        assert snapshot["failed_executions"] == 1
        assert snapshot["consecutive_failures"] == 1
        assert snapshot["last_attempt_latency_seconds"] >= 0
        assert snapshot["last_success_latency_seconds"] is None
        assert snapshot["ewma_latency_seconds"] is None
        assert snapshot["last_success_at"] is None
