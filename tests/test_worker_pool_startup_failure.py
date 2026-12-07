import json

import pytest

import app.main as main_module
from app.providers.mock import MockProvider
from app.worker_runtime import WorkerRuntime, WorkerRuntimeState


class TrackingProvider(MockProvider):
    def __init__(self, worker_id):
        super().__init__()
        self.worker_id = worker_id
        self.closed = False

    async def aclose(self):
        self.closed = True


@pytest.mark.asyncio
async def test_partial_startup_failure_cleans_up_all_workers(monkeypatch):
    worker_configs = [
        {
            "worker_id": "startup-worker-a",
            "provider": "mock",
            "max_concurrency": 1,
        },
        {
            "worker_id": "startup-worker-b",
            "provider": "mock",
            "max_concurrency": 1,
        },
    ]

    monkeypatch.setenv(
        "ARCSPOT_WORKERS_JSON",
        json.dumps(worker_configs),
    )
    monkeypatch.setenv(
        "ARCSPOT_WORKER_HEALTH_INTERVAL_SECONDS",
        "60",
    )

    providers = {}

    def tracking_factory(provider_name=None, provider_options=None):
        worker_id = (
            "startup-worker-a"
            if "startup-worker-a" not in providers
            else "startup-worker-b"
        )

        provider = TrackingProvider(worker_id)
        providers[worker_id] = provider
        return provider

    monkeypatch.setattr(
        main_module,
        "create_provider",
        tracking_factory,
    )

    original_start = WorkerRuntime.start

    async def failing_start(runtime):
        if runtime.worker_id == "startup-worker-b":
            raise RuntimeError("Simulated second worker startup failure")

        return await original_start(runtime)

    monkeypatch.setattr(WorkerRuntime, "start", failing_start)

    with pytest.raises(
        RuntimeError,
        match="Simulated second worker startup failure",
    ):
        async with main_module.app.router.lifespan_context(
            main_module.app
        ):
            pytest.fail("Lifespan must fail during startup.")

    manager = main_module.app.state.worker_manager
    registry = main_module.app.state.worker_registry

    assert set(providers) == {
        "startup-worker-a",
        "startup-worker-b",
    }

    assert providers["startup-worker-a"].closed is True
    assert providers["startup-worker-b"].closed is True

    assert manager.list_workers() == ()
    assert registry.list_workers() == ()

    assert await manager.snapshot() == []


@pytest.mark.parametrize(
    "invalid_value",
    ["nan", "inf", "-inf"],
)
@pytest.mark.asyncio
async def test_invalid_global_runtime_option_fails_before_provider_creation(
    monkeypatch,
    invalid_value,
):
    worker_configs = [
        {
            "worker_id": "invalid-runtime-worker",
            "provider": "mock",
            "max_concurrency": 1,
        },
    ]

    monkeypatch.setenv(
        "ARCSPOT_WORKERS_JSON",
        json.dumps(worker_configs),
    )
    monkeypatch.setenv(
        "ARCSPOT_WORKER_HEALTH_INTERVAL_SECONDS",
        invalid_value,
    )

    provider_creation = {"called": False}

    def unexpected_provider_creation(**kwargs):
        provider_creation["called"] = True
        raise AssertionError("Provider must not be created.")

    monkeypatch.setattr(
        main_module,
        "create_provider",
        unexpected_provider_creation,
    )

    with pytest.raises(
        ValueError,
        match="finito e maior que zero",
    ):
        async with main_module.app.router.lifespan_context(
            main_module.app
        ):
            pytest.fail("Lifespan must reject the configuration.")

    assert provider_creation["called"] is False
    assert main_module.app.state.worker_manager.list_workers() == ()
