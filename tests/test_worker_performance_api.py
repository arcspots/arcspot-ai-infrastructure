import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app

DIAGNOSTICS_HEADERS = {"Authorization": "Bearer arcspot-diagnostics-test-token-0123456789"}

@pytest.fixture(autouse=True)
def configure_diagnostics_auth(monkeypatch):
    monkeypatch.setenv("ARCSPOT_ADMIN_TOKEN", "arcspot-diagnostics-test-token-0123456789")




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
            response = await client.get("/workers/performance", headers=DIAGNOSTICS_HEADERS)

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

            performance_response = await client.get("/workers/performance", headers=DIAGNOSTICS_HEADERS)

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

            performance_response = await client.get("/workers/performance", headers=DIAGNOSTICS_HEADERS)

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
        assert snapshot["ewma_latency_seconds"] is not None
        assert isinstance(snapshot["ewma_latency_seconds"], (int, float))
        assert 0 <= snapshot["ewma_latency_seconds"] < float("inf")


@pytest.mark.asyncio
async def test_provider_failure_updates_failure_statistics(monkeypatch):
    worker_id = "performance-failure-worker"
    configure_worker(monkeypatch, worker_id)
    monkeypatch.setenv("ARCSPOT_ROUTER_FAILURE_WINDOW_SECONDS", "45")

    async with app.router.lifespan_context(app):
        tracker = app.state.worker_performance_tracker
        assert tracker.failure_window_seconds == 45.0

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

            performance_response = await client.get("/workers/performance", headers=DIAGNOSTICS_HEADERS)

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
        assert snapshot["recent_attempts"] == 1
        assert snapshot["recent_failures"] == 1


@pytest.mark.asyncio
async def test_response_construction_failure_does_not_corrupt_inference_health(
    monkeypatch,
):
    from app.chat import completion
    from app.circuit_breaker import CircuitState

    worker_id = "performance-response-construction-worker"
    configure_worker(monkeypatch, worker_id)

    async with app.router.lifespan_context(app):
        runtime = app.state.worker_manager.get_worker(worker_id)

        def fail_response_construction(**kwargs):
            raise RuntimeError("Simulated response construction failure")

        monkeypatch.setattr(
            completion,
            "ChatCompletionResponse",
            fail_response_construction,
        )

        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json=make_payload(),
            )

            performance_response = await client.get("/workers/performance", headers=DIAGNOSTICS_HEADERS)

        assert response.status_code == 502
        assert performance_response.status_code == 200

        workers = performance_response.json()["workers"]
        assert len(workers) == 1

        performance = workers[0]

        assert performance["worker_id"] == worker_id
        assert performance["total_attempts"] == 1
        assert performance["successful_executions"] == 1
        assert performance["failed_executions"] == 0
        assert performance["consecutive_failures"] == 0

        assert runtime.circuit_breaker.state == CircuitState.CLOSED
        assert runtime.circuit_breaker.failure_count == 0

        worker_snapshot = await app.state.worker_manager.snapshot()

        assert len(worker_snapshot) == 1
        assert worker_snapshot[0]["active_requests"] == 0
        assert app.state.admission_controller.active == 0
