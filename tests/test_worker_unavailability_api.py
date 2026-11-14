import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.providers.mock import MockProvider
from app.circuit_breaker import CircuitState


def make_payload():
    return {
        "model": "arcspot-unavailable-test",
        "messages": [
            {"role": "user", "content": "Validate total worker unavailability"}
        ],
        "stream": False,
        "max_tokens": 2,
    }


@pytest.mark.asyncio
async def test_gateway_returns_503_when_all_worker_circuits_are_open(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_WORKER_ID", "unavailable-primary")
    monkeypatch.setenv("ARCSPOT_WORKER_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_FAILURE_THRESHOLD", "1")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_RECOVERY_SECONDS", "30")

    async with app.router.lifespan_context(app):
        secondary_provider = MockProvider()

        await app.state.worker_manager.register_worker(
            worker_id="unavailable-secondary",
            provider=secondary_provider,
            max_concurrency=1,
            circuit_failure_threshold=1,
            circuit_recovery_seconds=30,
        )

        worker_ids = [
            "unavailable-primary",
            "unavailable-secondary",
        ]

        for worker_id in worker_ids:
            runtime = app.state.worker_manager.get_worker(worker_id)

            permit = await runtime.circuit_breaker.acquire()
            await permit.failure()

            assert runtime.circuit_breaker.state == CircuitState.OPEN

        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:

            response = await client.post(
                "/v1/chat/completions",
                json=make_payload(),
            )

        assert response.status_code == 503

        assert "Retry-After" in response.headers
        assert int(response.headers["Retry-After"]) >= 1

        body = response.json()

        assert (
            body["detail"]
            == "No healthy inference worker with available capacity is currently available."
        )

        snapshot = await app.state.worker_manager.snapshot()

        assert len(snapshot) == 2

        assert all(
            worker["active_requests"] == 0
            for worker in snapshot
        )

        assert app.state.admission_controller.active == 0
        assert app.state.admission_controller.waiting == 0
