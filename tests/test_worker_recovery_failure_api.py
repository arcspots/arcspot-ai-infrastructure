import asyncio

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.circuit_breaker import CircuitState


def make_payload():
    return {
        "model": "arcspot-recovery-failure-test",
        "messages": [
            {"role": "user", "content": "Validate failed recovery probe"}
        ],
        "stream": False,
        "max_tokens": 2,
    }


@pytest.mark.asyncio
async def test_gateway_reopens_circuit_after_failed_half_open_probe(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_WORKER_ID", "recovery-failure-primary")
    monkeypatch.setenv("ARCSPOT_WORKER_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_FAILURE_THRESHOLD", "1")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_RECOVERY_SECONDS", "0.05")

    calls = 0

    async with app.router.lifespan_context(app):
        provider = app.state.provider
        runtime = app.state.worker_manager.get_worker(
            "recovery-failure-primary"
        )

        async def failing_provider(request):
            nonlocal calls
            calls += 1
            raise RuntimeError("Worker is still unavailable")

        monkeypatch.setattr(provider, "complete", failing_provider)

        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:

            first_response = await client.post(
                "/v1/chat/completions",
                json=make_payload(),
            )

            assert first_response.status_code == 502
            assert runtime.circuit_breaker.state == CircuitState.OPEN
            assert calls == 1

            await asyncio.sleep(0.10)

            probe_response = await client.post(
                "/v1/chat/completions",
                json=make_payload(),
            )

            assert probe_response.status_code == 502
            assert runtime.circuit_breaker.state == CircuitState.OPEN
            assert calls == 2

            rejected_response = await client.post(
                "/v1/chat/completions",
                json=make_payload(),
            )

            assert rejected_response.status_code == 503
            assert runtime.circuit_breaker.state == CircuitState.OPEN
            assert calls == 2

        snapshot = await app.state.worker_manager.snapshot()

        assert snapshot[0]["active_requests"] == 0
        assert app.state.admission_controller.active == 0
        assert app.state.admission_controller.waiting == 0
