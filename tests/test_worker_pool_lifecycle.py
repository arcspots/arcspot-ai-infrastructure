import json

import pytest

from app.main import app


@pytest.mark.asyncio
async def test_gateway_lifespan_starts_and_stops_multiple_workers(monkeypatch):
    worker_config = [
        {
            "worker_id": "pool-worker-a",
            "provider": "mock",
            "max_concurrency": 2,
        },
        {
            "worker_id": "pool-worker-b",
            "provider": "mock",
            "max_concurrency": 3,
        },
    ]

    monkeypatch.setenv(
        "ARCSPOT_WORKERS_JSON",
        json.dumps(worker_config),
    )
    monkeypatch.setenv(
        "ARCSPOT_WORKER_HEALTH_INTERVAL_SECONDS",
        "60",
    )

    async with app.router.lifespan_context(app):
        manager = app.state.worker_manager

        runtimes = manager.list_workers()

        assert len(runtimes) == 2

        first = manager.get_worker("pool-worker-a")
        second = manager.get_worker("pool-worker-b")

        assert first is not second
        assert first.provider is not second.provider
        assert first.health_monitor is not second.health_monitor
        assert first.circuit_breaker is not second.circuit_breaker

        assert first.provider.name == "mock"
        assert second.provider.name == "mock"

        assert first.state.value == "RUNNING"
        assert second.state.value == "RUNNING"

        assert app.state.provider is first.provider
        assert app.state.circuit_breaker is first.circuit_breaker
        assert app.state.worker_health_monitor is first.health_monitor

        snapshot = await manager.snapshot()

        assert len(snapshot) == 2

        workers_by_id = {
            worker["worker_id"]: worker
            for worker in snapshot
        }

        assert workers_by_id["pool-worker-a"]["max_concurrency"] == 2
        assert workers_by_id["pool-worker-b"]["max_concurrency"] == 3

        assert workers_by_id["pool-worker-a"]["health_status"] == "HEALTHY"
        assert workers_by_id["pool-worker-b"]["health_status"] == "HEALTHY"

    assert app.state.worker_manager.list_workers() == ()
