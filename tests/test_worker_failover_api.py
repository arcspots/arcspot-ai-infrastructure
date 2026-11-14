import os

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.providers.mock import MockProvider
from app.circuit_breaker import CircuitState
from prometheus_client import REGISTRY


def worker_attempts(worker_id, outcome):
    return REGISTRY.get_sample_value(
        "arcspot_worker_inference_attempts_total",
        {
            "provider": "mock",
            "worker_id": worker_id,
            "outcome": outcome,
        },
    ) or 0


def make_payload():
    return {
        "model": "arcspot-failover-test",
        "messages": [
            {"role": "user", "content": "Validate worker failover"}
        ],
        "stream": False,
        "max_tokens": 2,
    }


@pytest.mark.asyncio
async def test_gateway_fails_over_when_primary_circuit_is_open(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_WORKER_ID", "failover-primary")
    monkeypatch.setenv("ARCSPOT_WORKER_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_FAILURE_THRESHOLD", "1")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_RECOVERY_SECONDS", "30")

    primary_calls = 0
    secondary_calls = 0

    async with app.router.lifespan_context(app):
        primary_provider = app.state.provider

        async def failing_primary(request):
            nonlocal primary_calls
            primary_calls += 1
            raise RuntimeError("Simulated primary worker failure")

        monkeypatch.setattr(
            primary_provider,
            "complete",
            failing_primary,
        )

        secondary_provider = MockProvider()

        async def successful_secondary(request):
            nonlocal secondary_calls
            secondary_calls += 1

            return {
                "content": "response from failover-secondary",
                "model": request.model,
                "finish_reason": "stop",
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                    "synthetic": True,
                },
            }

        monkeypatch.setattr(
            secondary_provider,
            "complete",
            successful_secondary,
        )

        await app.state.worker_manager.register_worker(
            worker_id="failover-secondary",
            provider=secondary_provider,
            max_concurrency=1,
        )

        primary_runtime = app.state.worker_manager.get_worker(
            "failover-primary"
        )

        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:

            # Captura os contadores antes do failover.
            primary_failures_before = worker_attempts(
                "failover-primary", "failure"
            )
            secondary_successes_before = worker_attempts(
                "failover-secondary", "success"
            )

            # Primeira requisicao: primario falha, secundario atende.
            first_response = await client.post(
                "/v1/chat/completions",
                json=make_payload(),
            )

            assert first_response.status_code == 200
            assert primary_calls == 1
            assert secondary_calls == 1

            first_body = first_response.json()
            assert (
                first_body["choices"][0]["message"]["content"]
                == "response from failover-secondary"
            )

            assert primary_runtime.circuit_breaker.state == CircuitState.OPEN

            # Segunda requisicao: primario continua excluido.
            second_response = await client.post(
                "/v1/chat/completions",
                json=make_payload(),
            )

            assert second_response.status_code == 200
            assert secondary_calls == 2
            assert primary_calls == 1

            second_body = second_response.json()
            assert (
                second_body["choices"][0]["message"]["content"]
                == "response from failover-secondary"
            )

            # A falha do primario nao pode desaparecer das metricas.
            assert (
                worker_attempts("failover-primary", "failure")
                - primary_failures_before
                == 1
            )

            # O secundario atendeu as duas requisicoes.
            assert (
                worker_attempts("failover-secondary", "success")
                - secondary_successes_before
                == 2
            )

        snapshot = await app.state.worker_manager.snapshot()

        assert len(snapshot) == 2
        assert all(
            worker["active_requests"] == 0
            for worker in snapshot
        )

        assert app.state.admission_controller.active == 0


@pytest.mark.asyncio
async def test_gateway_returns_502_when_all_workers_fail(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_WORKER_ID", "failover-total-primary")
    monkeypatch.setenv("ARCSPOT_WORKER_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_FAILURE_THRESHOLD", "1")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_RECOVERY_SECONDS", "30")

    primary_calls = 0
    secondary_calls = 0

    async with app.router.lifespan_context(app):
        primary_provider = app.state.provider

        async def failing_primary(request):
            nonlocal primary_calls
            primary_calls += 1
            raise RuntimeError("Primary worker unavailable")

        monkeypatch.setattr(
            primary_provider,
            "complete",
            failing_primary,
        )

        secondary_provider = MockProvider()

        async def failing_secondary(request):
            nonlocal secondary_calls
            secondary_calls += 1
            raise RuntimeError("Secondary worker unavailable")

        monkeypatch.setattr(
            secondary_provider,
            "complete",
            failing_secondary,
        )

        await app.state.worker_manager.register_worker(
            worker_id="failover-total-secondary",
            provider=secondary_provider,
            max_concurrency=1,
            circuit_failure_threshold=1,
            circuit_recovery_seconds=30,
        )

        primary_runtime = app.state.worker_manager.get_worker(
            "failover-total-primary"
        )
        secondary_runtime = app.state.worker_manager.get_worker(
            "failover-total-secondary"
        )

        transport = ASGITransport(app=app)

        metric_labels = {
            "provider": "mock",
            "streaming": "false",
            "status": "502",
        }

        metric_before = (
            REGISTRY.get_sample_value(
                "arcspot_http_requests_total",
                metric_labels,
            ) or 0
        )

        primary_failures_before = worker_attempts(
            "failover-total-primary", "failure"
        )
        secondary_failures_before = worker_attempts(
            "failover-total-secondary", "failure"
        )

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json=make_payload(),
            )

        metric_after = (
            REGISTRY.get_sample_value(
                "arcspot_http_requests_total",
                metric_labels,
            ) or 0
        )

        assert response.status_code == 502
        assert metric_after - metric_before == 1

        assert (
            worker_attempts("failover-total-primary", "failure")
            - primary_failures_before
            == 1
        )
        assert (
            worker_attempts("failover-total-secondary", "failure")
            - secondary_failures_before
            == 1
        )

        assert primary_calls == 1
        assert secondary_calls == 1

        assert primary_runtime.circuit_breaker.state == CircuitState.OPEN
        assert secondary_runtime.circuit_breaker.state == CircuitState.OPEN

        snapshot = await app.state.worker_manager.snapshot()

        assert len(snapshot) == 2
        assert all(
            worker["active_requests"] == 0
            for worker in snapshot
        )

        assert app.state.admission_controller.active == 0
