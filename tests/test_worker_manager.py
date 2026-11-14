import asyncio

import pytest

from prometheus_client import REGISTRY

from app.orchestration import InferenceOrchestrator, WorkerRegistry
from app.providers.mock import MockProvider
from app.worker_manager import WorkerManager
from app.worker_performance import WorkerPerformanceTracker
from app.worker_runtime import WorkerRuntimeState


class TrackingProvider(MockProvider):
    def __init__(self):
        super().__init__()
        self.closed = False

    async def aclose(self):
        self.closed = True


def create_manager():
    registry = WorkerRegistry()
    orchestrator = InferenceOrchestrator(registry)
    return WorkerManager(orchestrator), orchestrator


def test_register_worker_starts_runtime_and_updates_registry():
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()

        runtime = await manager.register_worker("worker-a", provider)
        record = orchestrator.registry.get("worker-a")

        assert runtime.state == WorkerRuntimeState.RUNNING
        assert runtime.health_status == "HEALTHY"
        assert record.provider is provider
        assert record.health_status == "HEALTHY"
        assert manager.get_worker("worker-a") is runtime
        assert len(manager.list_workers()) == 1

        await manager.shutdown()

    asyncio.run(scenario())


def test_duplicate_worker_id_is_rejected():
    async def scenario():
        manager, _ = create_manager()
        first = TrackingProvider()
        second = TrackingProvider()

        await manager.register_worker("worker-a", first)

        with pytest.raises(ValueError, match="ja esta registrado"):
            await manager.register_worker("worker-a", second)

        assert not second.closed
        assert len(manager.list_workers()) == 1
        await manager.shutdown()

    asyncio.run(scenario())


def test_provider_instance_cannot_be_shared():
    async def scenario():
        manager, _ = create_manager()
        provider = TrackingProvider()

        await manager.register_worker("worker-a", provider)

        with pytest.raises(ValueError, match="compartilhada"):
            await manager.register_worker("worker-b", provider)

        assert len(manager.list_workers()) == 1
        await manager.shutdown()

    asyncio.run(scenario())


def test_unregister_worker_stops_and_removes_worker():
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()

        await manager.register_worker("worker-a", provider)
        await manager.unregister_worker("worker-a")

        assert provider.closed
        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()

        with pytest.raises(KeyError, match="nao encontrado"):
            manager.get_worker("worker-a")

    asyncio.run(scenario())


def test_unregister_refuses_worker_with_active_requests():
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()

        await manager.register_worker("worker-a", provider)
        lease = await orchestrator.acquire()

        with pytest.raises(RuntimeError, match="requisicao"):
            await manager.unregister_worker("worker-a")

        record = orchestrator.registry.get("worker-a")
        assert record.health_status == "HEALTHY"
        assert record.active_requests == 1
        assert not provider.closed

        await lease.release()
        await manager.unregister_worker("worker-a")

        assert provider.closed

    asyncio.run(scenario())


def test_shutdown_stops_all_workers():
    async def scenario():
        manager, orchestrator = create_manager()
        provider_a = TrackingProvider()
        provider_b = TrackingProvider()

        runtime_a = await manager.register_worker("worker-a", provider_a)
        runtime_b = await manager.register_worker("worker-b", provider_b)

        await manager.shutdown()

        assert provider_a.closed
        assert provider_b.closed
        assert runtime_a.state == WorkerRuntimeState.STOPPED
        assert runtime_b.state == WorkerRuntimeState.STOPPED
        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()

    asyncio.run(scenario())


def test_shutdown_refuses_active_requests_and_restores_health():
    async def scenario():
        manager, orchestrator = create_manager()
        provider_a = TrackingProvider()
        provider_b = TrackingProvider()

        await manager.register_worker("worker-a", provider_a)
        await manager.register_worker("worker-b", provider_b)

        lease = await orchestrator.acquire()

        with pytest.raises(RuntimeError, match="requisicoes ativas"):
            await manager.shutdown()

        assert not provider_a.closed
        assert not provider_b.closed
        assert manager.get_worker("worker-a").health_status == "HEALTHY"
        assert manager.get_worker("worker-b").health_status == "HEALTHY"

        await lease.release()
        await manager.shutdown()

        assert provider_a.closed
        assert provider_b.closed

    asyncio.run(scenario())


def test_shutdown_is_idempotent():
    async def scenario():
        manager, _ = create_manager()
        provider = TrackingProvider()

        await manager.register_worker("worker-a", provider)
        await manager.shutdown()
        await manager.shutdown()

        assert provider.closed
        assert manager.list_workers() == ()

    asyncio.run(scenario())


def test_invalid_runtime_configuration_does_not_register_worker():
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()

        with pytest.raises(ValueError):
            await manager.register_worker(
                "worker-invalid",
                provider,
                max_concurrency=0,
            )

        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()
        assert not provider.closed

    asyncio.run(scenario())


def test_unregister_cleans_health_and_performance_metrics():
    async def scenario():
        registry = WorkerRegistry()
        tracker = WorkerPerformanceTracker()
        orchestrator = InferenceOrchestrator(
            registry, performance_tracker=tracker
        )
        manager = WorkerManager(orchestrator)
        provider = TrackingProvider()
        worker_id = "worker-lifecycle-metrics"

        await manager.register_worker(worker_id, provider)
        tracker.record_success(worker_id, provider.name, 1.0)
        tracker.record_failure(worker_id, provider.name, 2.0)

        labels = {"worker": worker_id, "provider": provider.name}
        assert REGISTRY.get_sample_value(
            "arcspot_worker_health_status", labels
        ) is not None
        assert tracker.get_snapshot(worker_id, provider.name) is not None

        await manager.unregister_worker(worker_id)

        assert REGISTRY.get_sample_value(
            "arcspot_worker_health_status", labels
        ) is None
        assert REGISTRY.get_sample_value(
            "arcspot_worker_health_checks_total",
            {**labels, "result": "success"},
        ) is None
        assert REGISTRY.get_sample_value(
            "arcspot_worker_inference_executions_total",
            {**labels, "outcome": "success"},
        ) is None
        assert tracker.get_snapshot(worker_id, provider.name) is None

    asyncio.run(scenario())
