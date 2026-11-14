import asyncio

import pytest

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
        assert provider.close_calls == 2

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
            "O reconciliador propagou o cancelamento antes de "
            "concluir a remoção do registro de descoberta."
        )

        assert manager.list_workers() == ()

        with pytest.raises(WorkerNotRegistered):
            await discovery.get("remote-cancel-worker")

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
                "O runtime perdeu a refer?ncia do health monitor "
                "ap?s o cancelamento de stop()."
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

            # O cancelamento n?o pode remover parcialmente o worker.
            runtime = manager.get_worker("manager-cancel-worker")
            record = registry.get("manager-cancel-worker")

            assert runtime.state == WorkerRuntimeState.STOPPING
            assert record.health_status == "UNHEALTHY"
            assert len(manager.list_workers()) == 1
            assert provider.closed is False

            # Uma nova tentativa deve concluir o encerramento.
            provider.allow_close.set()

            await manager.unregister_worker("manager-cancel-worker")

            assert manager.list_workers() == ()
            assert provider.closed is True
            assert provider.close_calls == 2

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
