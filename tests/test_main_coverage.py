from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.main import (
    app,
    create_provider,
    model_availability,
    workers_health,
    workers_performance,
)


def test_mock_provider_rejects_provider_options():
    with pytest.raises(
        RuntimeError,
        match="MockProvider",
    ):
        create_provider(
            provider_name="mock",
            provider_options={"base_url": "http://localhost"},
        )


@pytest.mark.asyncio
async def test_workers_health_returns_503_without_manager(monkeypatch):
    monkeypatch.setattr(
        app.state,
        "worker_manager",
        None,
        raising=False,
    )

    with pytest.raises(HTTPException) as exc:
        await workers_health()

    assert exc.value.status_code == 503
    assert exc.value.detail == "Worker manager is not initialized."


@pytest.mark.asyncio
async def test_model_availability_returns_404_without_model_registry(monkeypatch):
    monkeypatch.setattr(
        app.state,
        "model_registry",
        None,
        raising=False,
    )

    with pytest.raises(HTTPException) as exc:
        await model_availability("arcspot-chat")

    assert exc.value.status_code == 404
    assert exc.value.detail == "Unknown model: arcspot-chat"


@pytest.mark.asyncio
async def test_workers_health_returns_unknown_without_registered_workers(
    monkeypatch,
):
    manager = SimpleNamespace(
        snapshot=lambda: _async_result([]),
        get_worker=lambda worker_id: None,
    )

    monkeypatch.setattr(
        app.state,
        "worker_manager",
        manager,
        raising=False,
    )

    result = await workers_health()

    assert result == {
        "status": "unknown",
        "workers": [],
    }


@pytest.mark.asyncio
async def test_workers_performance_returns_503_without_tracker(monkeypatch):
    monkeypatch.setattr(
        app.state,
        "worker_performance_tracker",
        None,
        raising=False,
    )

    with pytest.raises(HTTPException) as exc:
        await workers_performance()

    assert exc.value.status_code == 503
    assert exc.value.detail == (
        "Worker performance tracker is not initialized."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("worker_status", "expected_status"),
    [
        ("DEGRADED", "degraded"),
        ("STARTING", "unknown"),
    ],
)
async def test_workers_health_reports_degraded_and_unknown_states(
    monkeypatch,
    worker_status,
    expected_status,
):
    record = {
        "worker_id": "coverage-worker",
        "provider": "mock",
        "health_status": worker_status,
        "active_requests": 0,
        "max_concurrency": 2,
        "utilization": 0.0,
    }

    runtime = SimpleNamespace(
        health_monitor=SimpleNamespace(
            snapshot=lambda: {
                "status": worker_status,
                "last_error": None,
            }
        )
    )

    manager = SimpleNamespace(
        snapshot=lambda: _async_result([record]),
        get_worker=lambda worker_id: runtime,
    )

    monkeypatch.setattr(
        app.state,
        "worker_manager",
        manager,
        raising=False,
    )

    result = await workers_health()

    assert result["status"] == expected_status
    assert len(result["workers"]) == 1
    assert result["workers"][0]["status"] == worker_status


async def _async_result(value):
    return value
