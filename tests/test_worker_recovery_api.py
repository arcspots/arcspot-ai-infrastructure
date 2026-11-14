import asyncio

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.circuit_breaker import CircuitState


def make_payload():
    return {
        "model": "arcspot-recovery-test",
        "messages": [
            {"role": "user", "content": "Validate worker recovery"}
        ],
        "stream": False,
        "max_tokens": 2,
    }


@pytest.mark.asyncio
async def test_gateway_recovers_worker_after_successful_half_open_probe(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_WORKER_ID", "recovery-primary")
    monkeypatch.setenv("ARCSPOT_WORKER_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_FAILURE_THRESHOLD", "1")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_RECOVERY_SECONDS", "0.05")

    calls = 0

    async with app.router.lifespan_context(app):
        provider = app.state.provider
        runtime = app.state.worker_manager.get_worker("recovery-primary")

        async def recovering_provider(request):
            nonlocal calls
            calls += 1

            if calls == 1:
                raise RuntimeError("Simulated temporary worker failure")

            return {
                "content": "Worker recovered successfully",
                "model": request.model,
                "finish_reason": "stop",
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                    "synthetic": True,
                },
            }

        monkeypatch.setattr(provider, "complete", recovering_provider)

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

            second_response = await client.post(
                "/v1/chat/completions",
                json=make_payload(),
            )

            assert second_response.status_code == 200
            assert calls == 2

            assert (
                second_response.json()["choices"][0]["message"]["content"]
                == "Worker recovered successfully"
            )

            assert runtime.circuit_breaker.state == CircuitState.CLOSED
            assert runtime.circuit_breaker.failure_count == 0

        snapshot = await app.state.worker_manager.snapshot()

        assert len(snapshot) == 1
        assert snapshot[0]["active_requests"] == 0
        assert app.state.admission_controller.active == 0
