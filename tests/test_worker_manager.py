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

def test_register_workers_independently_without_global_startup_blocking():
    async def scenario():
        manager, _ = create_manager()

        class BlockingHealthProvider(TrackingProvider):
            def __init__(self):
                super().__init__()
                self.health_check_started = asyncio.Event()
                self.allow_health_check = asyncio.Event()

            async def health_check(self):
                self.health_check_started.set()
                await self.allow_health_check.wait()
                return {
                    "status": "ok",
                    "provider": self.name,
                }

        provider_a = BlockingHealthProvider()
        provider_b = TrackingProvider()

        task_a = asyncio.create_task(
            manager.register_worker("worker-a", provider_a)
        )

        try:
            await asyncio.wait_for(
                provider_a.health_check_started.wait(),
                timeout=2,
            )

            task_b = asyncio.create_task(
                manager.register_worker("worker-b", provider_b)
            )

            done, _ = await asyncio.wait(
                {task_b},
                timeout=1,
            )

            assert task_b in done, (
                "O registro do worker B foi bloqueado pelo startup "
                "do worker A."
            )

            assert task_b.exception() is None
            assert manager.get_worker("worker-b").state == (
                WorkerRuntimeState.RUNNING
            )

        finally:
            provider_a.allow_health_check.set()

            await asyncio.gather(
                task_a,
                *( [task_b] if "task_b" in locals() else [] ),
                return_exceptions=True,
            )

            await manager.shutdown()

    asyncio.run(scenario())

def test_shutdown_waits_for_startup_and_rejects_new_registrations():
    async def scenario():
        manager, _ = create_manager()

        class BlockingHealthProvider(TrackingProvider):
            def __init__(self):
                super().__init__()
                self.health_check_started = asyncio.Event()
                self.allow_health_check = asyncio.Event()

            async def health_check(self):
                self.health_check_started.set()
                await self.allow_health_check.wait()
                return {
                    "status": "ok",
                    "provider": self.name,
                }

        provider_a = BlockingHealthProvider()
        provider_b = TrackingProvider()

        register_task = asyncio.create_task(
            manager.register_worker("worker-a", provider_a)
        )

        shutdown_task = None

        try:
            await asyncio.wait_for(
                provider_a.health_check_started.wait(),
                timeout=2,
            )

            shutdown_task = asyncio.create_task(manager.shutdown())

            await asyncio.sleep(0)

            assert not shutdown_task.done()
            assert not provider_a.closed

            with pytest.raises(RuntimeError):
                await manager.register_worker("worker-b", provider_b)

            assert not provider_b.closed

            provider_a.allow_health_check.set()

            runtime = await register_task
            await asyncio.wait_for(shutdown_task, timeout=2)

            assert runtime.state == WorkerRuntimeState.STOPPED
            assert provider_a.closed
            assert manager.list_workers() == ()

            with pytest.raises(RuntimeError):
                await manager.register_worker("worker-b", provider_b)

            assert not provider_b.closed

        finally:
            provider_a.allow_health_check.set()

            tasks = [register_task]
            if shutdown_task is not None:
                tasks.append(shutdown_task)

            await asyncio.gather(*tasks, return_exceptions=True)

            if manager.list_workers():
                await manager.shutdown()

    asyncio.run(scenario())

def test_concurrent_unregister_serializes_provider_cleanup():
    async def scenario():
        manager, _ = create_manager()

        class BlockingCloseProvider(TrackingProvider):
            def __init__(self):
                super().__init__()
                self.close_started = asyncio.Event()
                self.allow_close = asyncio.Event()
                self.close_calls = 0

            async def aclose(self):
                self.close_calls += 1
                self.close_started.set()
                await self.allow_close.wait()
                self.closed = True

        provider = BlockingCloseProvider()

        await manager.register_worker("worker-a", provider)

        first_task = asyncio.create_task(
            manager.unregister_worker("worker-a")
        )

        second_task = None

        try:
            await asyncio.wait_for(
                provider.close_started.wait(),
                timeout=2,
            )

            second_task = asyncio.create_task(
                manager.unregister_worker("worker-a")
            )

            await asyncio.sleep(0)

            assert not second_task.done()
            assert provider.close_calls == 1
            assert not provider.closed

            provider.allow_close.set()

            await asyncio.wait_for(first_task, timeout=2)

            with pytest.raises(KeyError):
                await asyncio.wait_for(second_task, timeout=2)

            assert provider.close_calls == 1
            assert provider.closed
            assert manager.list_workers() == ()

        finally:
            provider.allow_close.set()

            tasks = [first_task]
            if second_task is not None:
                tasks.append(second_task)

            await asyncio.gather(*tasks, return_exceptions=True)

            if manager.list_workers():
                await manager.shutdown()

    asyncio.run(scenario())

def test_cancelled_shutdown_releases_barrier_after_waiting_for_startup():
    async def scenario():
        manager, _ = create_manager()

        class BlockingHealthProvider(TrackingProvider):
            def __init__(self):
                super().__init__()
                self.health_check_started = asyncio.Event()
                self.allow_health_check = asyncio.Event()

            async def health_check(self):
                self.health_check_started.set()
                await self.allow_health_check.wait()
                return {
                    "status": "ok",
                    "provider": self.name,
                }

        provider_a = BlockingHealthProvider()
        provider_b = TrackingProvider()

        register_task = asyncio.create_task(
            manager.register_worker("worker-a", provider_a)
        )

        shutdown_task = None

        try:
            await asyncio.wait_for(
                provider_a.health_check_started.wait(),
                timeout=2,
            )

            shutdown_task = asyncio.create_task(manager.shutdown())

            await asyncio.sleep(0)

            assert not shutdown_task.done()

            shutdown_task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await shutdown_task

            provider_a.allow_health_check.set()

            await asyncio.wait_for(register_task, timeout=2)

            # O cancelamento do shutdown deve liberar a barreira.
            runtime_b = await asyncio.wait_for(
                manager.register_worker("worker-b", provider_b),
                timeout=2,
            )

            assert runtime_b.state == WorkerRuntimeState.RUNNING
            assert len(manager.list_workers()) == 2

        finally:
            provider_a.allow_health_check.set()

            tasks = [register_task]
            if shutdown_task is not None:
                tasks.append(shutdown_task)

            await asyncio.gather(*tasks, return_exceptions=True)

            if manager.list_workers():
                await manager.shutdown()

    asyncio.run(scenario())

def test_startup_failure_preserves_worker_when_cleanup_fails():
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()


        from app.worker_runtime import WorkerRuntime

        original_start = WorkerRuntime.start
        original_stop = WorkerRuntime.stop

        async def failing_start(runtime):
            raise RuntimeError("simulated startup failure")

        async def failing_stop(runtime):
            raise RuntimeError("simulated cleanup failure")

        WorkerRuntime.start = failing_start
        WorkerRuntime.stop = failing_stop

        try:
            with pytest.raises(
                RuntimeError,
                match="simulated startup failure",
            ):
                await manager.register_worker("worker-a", provider)

            runtime = manager.get_worker("worker-a")
            record = orchestrator.registry.get("worker-a")

            assert runtime.provider is provider
            assert record.provider is provider
            assert record.health_status == "UNHEALTHY"
            assert len(manager.list_workers()) == 1
            assert orchestrator.registry.list_workers() == (
                record,
            )
            assert provider.closed is False

            with pytest.raises(
                ValueError,
                match="compartilhada",
            ):
                await manager.register_worker("worker-b", provider)

        finally:
            WorkerRuntime.start = original_start
            WorkerRuntime.stop = original_stop

            # Libera o worker preservado para não deixar recursos
            # artificiais pendurados no teste.
            await manager.shutdown()

        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()

    asyncio.run(scenario())

def test_shutdown_continues_cleanup_after_worker_failure():
    async def scenario():
        manager, orchestrator = create_manager()

        provider_a = TrackingProvider()
        provider_b = TrackingProvider()

        await manager.register_worker("worker-a", provider_a)
        await manager.register_worker("worker-b", provider_b)

        runtime_a = manager.get_worker("worker-a")
        original_stop = runtime_a.stop

        async def failing_stop():
            raise RuntimeError("simulated worker shutdown failure")

        runtime_a.stop = failing_stop

        try:
            with pytest.raises(
                RuntimeError,
                match="worker-a",
            ):
                await manager.shutdown()

            # O worker A permanece registrado para recuperação.
            assert manager.get_worker("worker-a") is runtime_a
            assert provider_a.closed is False

            # O worker B precisa ter sido encerrado normalmente.
            assert provider_b.closed is True

            with pytest.raises(KeyError):
                manager.get_worker("worker-b")

            assert set(
                record.worker_id
                for record in orchestrator.registry.list_workers()
            ) == {"worker-a"}

        finally:
            runtime_a.stop = original_stop

            if manager.list_workers():
                await manager.shutdown()

        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()
        assert provider_a.closed is True
        assert provider_b.closed is True

    asyncio.run(scenario())

def test_startup_cleanup_failure_preserves_worker_if_health_update_fails():
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()

        from app.worker_runtime import WorkerRuntime

        original_start = WorkerRuntime.start
        original_stop = WorkerRuntime.stop
        original_set_health = orchestrator.set_health_status

        async def failing_start(runtime):
            raise RuntimeError("simulated startup failure")

        async def failing_stop(runtime):
            raise RuntimeError("simulated cleanup failure")

        async def failing_health_update(worker_id, status):
            raise RuntimeError("simulated health update failure")

        WorkerRuntime.start = failing_start
        WorkerRuntime.stop = failing_stop
        orchestrator.set_health_status = failing_health_update

        try:
            with pytest.raises(
                RuntimeError,
                match="simulated startup failure",
            ):
                await manager.register_worker("worker-a", provider)

            runtime = manager.get_worker("worker-a")
            record = orchestrator.registry.get("worker-a")

            assert runtime.provider is provider
            assert manager.list_workers() == (runtime,)
            assert record.provider is provider
            assert provider.closed is False


        finally:
            WorkerRuntime.start = original_start
            WorkerRuntime.stop = original_stop
            orchestrator.set_health_status = original_set_health

            await manager.shutdown()

        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()

    asyncio.run(scenario())

def test_startup_cleanup_preserves_stopped_worker_when_unregister_fails():
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()

        from app.worker_runtime import WorkerRuntime

        original_start = WorkerRuntime.start
        original_unregister = orchestrator.unregister_worker

        async def failing_start(runtime):
            raise RuntimeError("simulated startup failure")

        async def failing_unregister(worker_id):
            raise RuntimeError("simulated unregister failure")

        WorkerRuntime.start = failing_start
        orchestrator.unregister_worker = failing_unregister

        try:
            with pytest.raises(
                RuntimeError,
                match="simulated startup failure",
            ):
                await manager.register_worker("worker-a", provider)

            runtime = manager.get_worker("worker-a")
            record = orchestrator.registry.get("worker-a")

            assert runtime.state == WorkerRuntimeState.STOPPED
            assert provider.closed is True
            assert record.health_status == "UNHEALTHY"
            assert manager.list_workers() == (runtime,)

        finally:
            WorkerRuntime.start = original_start
            orchestrator.unregister_worker = original_unregister

        await manager.shutdown()

        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()

    asyncio.run(scenario())

def test_startup_failure_cleanup_serializes_concurrent_unregister():
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()

        from app.worker_runtime import WorkerRuntime

        original_start = WorkerRuntime.start
        original_unregister = orchestrator.unregister_worker

        startup_entered = asyncio.Event()
        fail_startup = asyncio.Event()
        unregister_waiting = asyncio.Event()
        first_unregister_entered = asyncio.Event()
        allow_unregister = asyncio.Event()

        unregister_calls = 0

        async def failing_start(runtime):
            startup_entered.set()
            await fail_startup.wait()
            raise RuntimeError("simulated startup failure")

        class ObservedLock:
            def __init__(self, lock):
                self.lock = lock

            async def __aenter__(self):
                unregister_waiting.set()
                await self.lock.acquire()
                return self

            async def __aexit__(self, exc_type, exc, tb):
                self.lock.release()

        async def tracked_unregister(worker_id):
            nonlocal unregister_calls
            unregister_calls += 1

            if unregister_calls == 1:
                first_unregister_entered.set()
                await allow_unregister.wait()

            return await original_unregister(worker_id)

        WorkerRuntime.start = failing_start
        orchestrator.unregister_worker = tracked_unregister

        register_task = None
        unregister_task = None

        try:
            register_task = asyncio.create_task(
                manager.register_worker("worker-race", provider)
            )

            await asyncio.wait_for(startup_entered.wait(), timeout=3)

            original_worker_lock = manager._worker_locks["worker-race"]

            manager._worker_locks["worker-race"] = ObservedLock(
                original_worker_lock
            )

            unregister_task = asyncio.create_task(
                manager.unregister_worker("worker-race")
            )

            await asyncio.wait_for(unregister_waiting.wait(), timeout=3)

            fail_startup.set()

            await asyncio.wait_for(
                first_unregister_entered.wait(),
                timeout=3,
            )

            allow_unregister.set()

            register_result, unregister_result = await asyncio.gather(
                register_task,
                unregister_task,
                return_exceptions=True,
            )

            assert isinstance(register_result, RuntimeError)
            assert "simulated startup failure" in str(register_result)

            assert isinstance(unregister_result, KeyError)

            assert unregister_calls == 1, (
                "O cleanup tentou remover o mesmo registro mais de uma vez."
            )

            assert manager.list_workers() == ()
            assert orchestrator.registry.list_workers() == ()
            assert provider.closed is True

        finally:
            fail_startup.set()
            allow_unregister.set()

            tasks = [
                task
                for task in (register_task, unregister_task)
                if task is not None
            ]

            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

            WorkerRuntime.start = original_start
            orchestrator.unregister_worker = original_unregister

            if manager.list_workers():
                await manager.shutdown()

    asyncio.run(scenario())
