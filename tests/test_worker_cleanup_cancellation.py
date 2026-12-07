import asyncio

import pytest

from app.dynamic_worker_registrar import DynamicWorkerRegistrar
from app.model_registry import ModelRegistry, UnknownModelError
from app.providers.registry import provider_registry
from app.orchestration import InferenceOrchestrator, WorkerRegistry
from app.providers.mock import MockProvider
from app.worker_discovery import WorkerDiscovery, WorkerNotRegistered
from app.worker_discovery_monitor import WorkerDiscoveryReconciler
from app.worker_manager import WorkerManager
from app.worker_runtime import WorkerRuntime, WorkerRuntimeState


class FakeClock:
    def __init__(self):
        self.current = 100.0

    def __call__(self):
        return self.current

    def advance(self, seconds):
        self.current += seconds


class BlockingCloseProvider(MockProvider):
    def __init__(self):
        super().__init__()
        self.close_started = asyncio.Event()
        self.allow_close = asyncio.Event()
        self.close_calls = 0
        self.closed = False

    async def aclose(self):
        self.close_calls += 1
        self.close_started.set()
        await self.allow_close.wait()
        self.closed = True


def test_runtime_stop_can_recover_after_cancellation_during_provider_close():
    async def scenario():
        provider = BlockingCloseProvider()
        runtime = WorkerRuntime("cancel-close-worker", provider)

        await runtime.start()

        stop_task = asyncio.create_task(runtime.stop())

        await asyncio.wait_for(
            provider.close_started.wait(),
            timeout=2,
        )

        stop_task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await stop_task

        assert runtime.state == WorkerRuntimeState.STOPPING
        assert not provider.closed

        provider.allow_close.set()

        await runtime.stop()

        assert runtime.state == WorkerRuntimeState.STOPPED
        assert provider.closed
        assert provider.close_calls == 1

    asyncio.run(scenario())


def test_reconciler_finishes_discovery_removal_after_caller_cancellation():
    async def scenario():
        clock = FakeClock()

        registry = WorkerRegistry()
        orchestrator = InferenceOrchestrator(registry)
        manager = WorkerManager(orchestrator)

        discovery = WorkerDiscovery(
            default_lease_ttl_seconds=5,
            clock=clock,
        )

        reconciler = WorkerDiscoveryReconciler(
            discovery,
            manager,
            interval_seconds=0.1,
        )

        provider = MockProvider()

        await manager.register_worker(
            "remote-cancel-worker",
            provider,
            max_concurrency=1,
        )

        await discovery.register(
            worker_id="remote-cancel-worker",
            provider="llama_cpp",
            endpoint="http://localhost:9931/v1",
            max_concurrency=1,
            lease_ttl_seconds=5,
        )

        clock.advance(6)

        discovery_removal_started = asyncio.Event()
        allow_discovery_removal = asyncio.Event()

        original_unregister = discovery.unregister

        async def blocked_unregister(worker_id, generation):
            discovery_removal_started.set()
            await allow_discovery_removal.wait()
            return await original_unregister(worker_id, generation)

        discovery.unregister = blocked_unregister

        reconcile_task = asyncio.create_task(
            reconciler.reconcile_once()
        )

        await asyncio.wait_for(
            discovery_removal_started.wait(),
            timeout=2,
        )

        reconcile_task.cancel()
        await asyncio.sleep(0)

        cancellation_was_deferred = not reconcile_task.done()

        allow_discovery_removal.set()

        with pytest.raises(asyncio.CancelledError):
            await reconcile_task

        assert cancellation_was_deferred, (
            "The reconciler propagated cancellation before "
            "finishing discovery registration removal."
        )

        assert manager.list_workers() == ()

        with pytest.raises(WorkerNotRegistered):
            await discovery.get("remote-cancel-worker")

    asyncio.run(scenario())


def test_reconciler_finishes_dynamic_worker_cleanup_after_cancellation(
    monkeypatch,
):
    async def scenario():
        class TrackingProvider(MockProvider):
            def __init__(self):
                super().__init__()
                self.closed = False

            async def aclose(self):
                self.closed = True

        clock = FakeClock()
        registry = WorkerRegistry()
        orchestrator = InferenceOrchestrator(registry)
        model_registry = ModelRegistry()
        manager = WorkerManager(orchestrator, model_registry)
        discovery = WorkerDiscovery(
            default_lease_ttl_seconds=5,
            clock=clock,
        )
        provider = TrackingProvider()

        monkeypatch.setattr(
            provider_registry,
            "create",
            lambda name=None, options=None: provider,
        )

        registrar = DynamicWorkerRegistrar(
            discovery,
            provider_registry,
            manager,
        )

        config = {
            "worker_id": "dynamic-cancel-worker",
            "provider": "llama_cpp",
            "endpoint": "http://127.0.0.1:9931/v1",
            "max_concurrency": 2,
            "lease_ttl_seconds": 5,
            "provider_options": {"model": "test-model"},
            "runtime_options": {},
            "models": [
                {
                    "id": "arcspot-cancel-model",
                    "model_name": "test-model",
                    "capabilities": {"streaming": True},
                }
            ],
        }

        registration = await registrar.register(config)

        reconciler = WorkerDiscoveryReconciler(
            discovery=discovery,
            manager=manager,
            interval_seconds=0.1,
            registrar=registrar,
        )

        assert model_registry.resolve(
            "arcspot-cancel-model"
        )[0].worker_id == "dynamic-cancel-worker"

        clock.advance(6)

        discovery_removal_started = asyncio.Event()
        allow_discovery_removal = asyncio.Event()
        original_unregister = discovery.unregister

        async def blocked_unregister(worker_id, generation):
            discovery_removal_started.set()
            await allow_discovery_removal.wait()
            return await original_unregister(worker_id, generation)

        monkeypatch.setattr(
            discovery,
            "unregister",
            blocked_unregister,
        )

        reconcile_task = asyncio.create_task(
            reconciler.reconcile_once()
        )

        try:
            await asyncio.wait_for(
                discovery_removal_started.wait(),
                timeout=2,
            )

            reconcile_task.cancel()
            await asyncio.sleep(0)

            cancellation_was_deferred = not reconcile_task.done()

            assert cancellation_was_deferred, (
                "The reconciler propagated cancellation before "
                "finishing shielded cleanup."
            )

            assert provider.closed is True
            assert manager.list_workers() == ()
            assert orchestrator.registry.list_workers() == ()
            assert await registrar.list_registrations() == ()
            assert registrar._active == {}

            with pytest.raises(UnknownModelError):
                model_registry.resolve("arcspot-cancel-model")

            current_lease = await discovery.get("dynamic-cancel-worker")
            assert current_lease["generation"] == registration.generation

            allow_discovery_removal.set()

            with pytest.raises(asyncio.CancelledError):
                await reconcile_task

            with pytest.raises(WorkerNotRegistered):
                await discovery.get("dynamic-cancel-worker")

            assert provider.closed is True
            assert manager.list_workers() == ()
            assert orchestrator.registry.list_workers() == ()
            assert await registrar.list_registrations() == ()
            assert registrar._active == {}

        finally:
            allow_discovery_removal.set()

            if not reconcile_task.done():
                try:
                    await reconcile_task
                except BaseException:
                    pass

            await manager.shutdown()

    asyncio.run(scenario())


def test_runtime_stop_preserves_health_task_after_cancellation():
    async def scenario():
        provider = MockProvider()
        runtime = WorkerRuntime("cancel-monitor-worker", provider)

        await runtime.start()

        original_task = runtime._health_task
        original_task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await original_task

        monitor_started = asyncio.Event()
        allow_monitor_exit = asyncio.Event()

        async def blocked_monitor():
            monitor_started.set()
            await allow_monitor_exit.wait()

        controlled_task = asyncio.create_task(blocked_monitor())
        await monitor_started.wait()

        runtime._health_task = controlled_task

        stop_task = asyncio.create_task(runtime.stop())

        try:
            await asyncio.sleep(0)
            stop_task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await stop_task

            assert runtime._health_task is controlled_task, (
                "The runtime lost its health monitor reference "
                "after stop() was cancelled."
            )

        finally:
            allow_monitor_exit.set()
            await controlled_task

            if not stop_task.done():
                stop_task.cancel()
                await asyncio.gather(stop_task, return_exceptions=True)

            runtime._health_task = None
            await runtime.stop()

    asyncio.run(scenario())


def test_manager_unregister_recovers_after_cancellation_during_provider_close():
    async def scenario():
        registry = WorkerRegistry()
        orchestrator = InferenceOrchestrator(registry)
        manager = WorkerManager(orchestrator)

        provider = BlockingCloseProvider()

        await manager.register_worker(
            "manager-cancel-worker",
            provider,
            max_concurrency=1,
        )

        unregister_task = asyncio.create_task(
            manager.unregister_worker("manager-cancel-worker")
        )

        try:
            await asyncio.wait_for(
                provider.close_started.wait(),
                timeout=2,
            )

            unregister_task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await unregister_task

            # Cancellation must not partially remove the worker.
            runtime = manager.get_worker("manager-cancel-worker")
            record = registry.get("manager-cancel-worker")

            assert runtime.state == WorkerRuntimeState.STOPPING
            assert record.health_status == "UNHEALTHY"
            assert len(manager.list_workers()) == 1
            assert provider.closed is False

            # A retry must complete shutdown.
            provider.allow_close.set()

            await manager.unregister_worker("manager-cancel-worker")

            assert manager.list_workers() == ()
            assert provider.closed is True
            assert provider.close_calls == 1

        finally:
            provider.allow_close.set()

            if not unregister_task.done():
                unregister_task.cancel()
                await asyncio.gather(
                    unregister_task,
                    return_exceptions=True,
                )

            if manager.list_workers():
                await manager.unregister_worker("manager-cancel-worker")

    asyncio.run(scenario())
