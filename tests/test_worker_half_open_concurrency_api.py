import asyncio

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.circuit_breaker import CircuitState


def make_payload():
    return {
        "model": "arcspot-half-open-concurrency-test",
        "messages": [
            {"role": "user", "content": "Validate concurrent recovery probes"}
        ],
        "stream": False,
        "max_tokens": 2,
    }


@pytest.mark.asyncio
async def test_only_one_concurrent_half_open_probe_reaches_worker(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_WORKER_ID", "half-open-concurrency-primary")
    monkeypatch.setenv("ARCSPOT_WORKER_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_FAILURE_THRESHOLD", "1")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_RECOVERY_SECONDS", "0.05")

    calls = 0
    probe_started = asyncio.Event()
    allow_probe_to_finish = asyncio.Event()

    async with app.router.lifespan_context(app):
        provider = app.state.provider
        runtime = app.state.worker_manager.get_worker(
            "half-open-concurrency-primary"
        )
        original_complete = provider.complete

        async def controlled_provider(request):
            nonlocal calls
            calls += 1

            if calls == 1:
                raise RuntimeError("Initial worker failure")

            if calls == 2:
                probe_started.set()
                await allow_probe_to_finish.wait()
                return await original_complete(request)

            raise AssertionError("A second recovery probe reached the provider")

        monkeypatch.setattr(provider, "complete", controlled_provider)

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

            probe_task = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    json=make_payload(),
                )
            )

            await asyncio.wait_for(probe_started.wait(), timeout=2)

            try:
                assert runtime.circuit_breaker.state == CircuitState.HALF_OPEN

                concurrent_response = await client.post(
                    "/v1/chat/completions",
                    json=make_payload(),
                )

                assert concurrent_response.status_code == 503
                assert runtime.circuit_breaker.state == CircuitState.HALF_OPEN
                assert calls == 2

            finally:
                allow_probe_to_finish.set()

            probe_response = await probe_task

            assert probe_response.status_code == 200
            assert runtime.circuit_breaker.state == CircuitState.CLOSED
            assert calls == 2

        snapshot = await app.state.worker_manager.snapshot()

        assert snapshot[0]["active_requests"] == 0
        assert app.state.admission_controller.active == 0
        assert app.state.admission_controller.waiting == 0
