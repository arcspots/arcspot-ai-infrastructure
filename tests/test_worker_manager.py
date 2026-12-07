import asyncio

from typing import NoReturn, cast

import pytest

from prometheus_client import REGISTRY

from app.orchestration import (
    InferenceOrchestrator,
    NoAvailableWorker,
    WorkerRegistry,
)
from app.model_registry import (
    ModelCapabilities,
    ModelDeployment,
    ModelRegistry,
)
from app.providers.mock import MockProvider
from app.worker_manager import WorkerManager
from app.worker_performance import WorkerPerformanceTracker
import app.worker_performance as performance_module
from app.worker_runtime import WorkerRuntime, WorkerRuntimeState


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


def create_manager_with_models():
    registry = WorkerRegistry()
    orchestrator = InferenceOrchestrator(registry)
    model_registry = ModelRegistry()

    return (
        WorkerManager(orchestrator, model_registry),
        orchestrator,
        model_registry,
    )



def test_register_worker_rejects_provider_outside_inference_contract():
    async def scenario():
        manager, orchestrator = create_manager()
        callback_state = {"called": False}

        def on_provider_accepted(runtime):
            callback_state["called"] = True

        with pytest.raises(TypeError, match="InferenceProvider"):
            await manager.register_worker(
                "worker-invalid-provider",
                object(),
                on_provider_accepted=on_provider_accepted,
            )

        assert manager._runtimes == {}
        assert manager._reserved_providers == {}
        assert manager._worker_locks == {}
        assert manager._active_operations == 0
        assert orchestrator.registry.list_workers() == ()
        assert callback_state["called"] is False

    asyncio.run(scenario())


def test_register_worker_rejects_deployments_without_model_registry():
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()
        deployment = ModelDeployment(
            model_id="arcspot-chat",
            worker_id="worker-a",
            model_name="qwen2.5:0.5b",
            capabilities=ModelCapabilities(streaming=True),
        )

        with pytest.raises(RuntimeError, match="ModelRegistry"):
            await manager.register_worker(
                "worker-a",
                provider,
                model_deployments=(deployment,),
            )

        assert manager._runtimes == {}
        assert manager._reserved_providers == {}
        assert manager._worker_locks == {}
        assert manager._active_operations == 0
        assert orchestrator.registry.list_workers() == ()
        assert provider.closed is False

    asyncio.run(scenario())


def test_register_worker_rejects_invalid_model_deployment_type():
    async def scenario():
        manager, orchestrator, model_registry = create_manager_with_models()
        provider = TrackingProvider()

        with pytest.raises(TypeError, match="ModelDeployment"):
            await manager.register_worker(
                "worker-a",
                provider,
                model_deployments=(cast(ModelDeployment, "invalid-deployment"),),
            )

        assert manager._runtimes == {}
        assert manager._reserved_providers == {}
        assert manager._worker_locks == {}
        assert manager._active_operations == 0
        assert orchestrator.registry.list_workers() == ()
        assert model_registry.list_deployments() == ()
        assert provider.closed is False

    asyncio.run(scenario())


def test_register_worker_rejects_deployment_for_another_worker():
    async def scenario():
        manager, orchestrator, model_registry = create_manager_with_models()
        provider = TrackingProvider()
        deployment = ModelDeployment(
            model_id="arcspot-chat",
            worker_id="worker-b",
            model_name="qwen2.5:0.5b",
            capabilities=ModelCapabilities(streaming=True),
        )

        with pytest.raises(ValueError, match="worker informado"):
            await manager.register_worker(
                "worker-a",
                provider,
                model_deployments=(deployment,),
            )

        assert manager._runtimes == {}
        assert manager._reserved_providers == {}
        assert manager._worker_locks == {}
        assert manager._active_operations == 0
        assert orchestrator.registry.list_workers() == ()
        assert model_registry.list_deployments() == ()
        assert provider.closed is False

    asyncio.run(scenario())



def test_register_worker_rolls_back_when_provider_acceptance_callback_fails():
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()

        def failing_callback(runtime):
            raise RuntimeError("provider acceptance failed")

        with pytest.raises(
            RuntimeError,
            match="provider acceptance failed",
        ):
            await manager.register_worker(
                "worker-callback-failure",
                provider,
                on_provider_accepted=failing_callback,
            )

        assert manager._runtimes == {}
        assert manager._reserved_providers == {}
        assert manager._worker_locks == {}
        assert manager._active_operations == 0
        assert manager._stopping_workers == set()

        assert orchestrator.registry.list_workers() == ()
        assert provider.closed is False

        await asyncio.wait_for(manager.shutdown(), timeout=2)

        assert manager._shutdown_complete is True

    asyncio.run(scenario())


def test_register_worker_publishes_multiple_model_deployments():
    async def scenario():
        manager, orchestrator, model_registry = create_manager_with_models()
        provider = TrackingProvider()

        deployments = (
            ModelDeployment(
                model_id="arcspot-chat",
                worker_id="worker-a",
                model_name="qwen2.5:0.5b",
                capabilities=ModelCapabilities(streaming=True),
            ),
            ModelDeployment(
                model_id="arcspot-fast",
                worker_id="worker-a",
                model_name="qwen2.5:0.5b",
                capabilities=ModelCapabilities(streaming=True),
            ),
        )

        await manager.register_worker(
            "worker-a",
            provider,
            model_deployments=deployments,
        )

        assert model_registry.resolve("arcspot-chat") == (deployments[0],)
        assert model_registry.resolve("arcspot-fast") == (deployments[1],)
        assert model_registry.eligible_worker_ids(
            "arcspot-chat",
            ModelCapabilities(streaming=True),
        ) == ("worker-a",)
        assert orchestrator.registry.get("worker-a").health_status == "HEALTHY"

        await manager.shutdown()

        assert model_registry.list_models() == ()
        assert model_registry.list_deployments() == ()

    asyncio.run(scenario())



def test_deployment_conflict_preserves_existing_deployment_and_cleans_worker():
    async def scenario():
        manager, orchestrator, model_registry = create_manager_with_models()
        provider = TrackingProvider()

        existing = ModelDeployment(
            model_id="arcspot-chat",
            worker_id="worker-a",
            model_name="existing-model",
            capabilities=ModelCapabilities(streaming=True),
        )
        model_registry.register_deployment(existing)

        deployments = (
            ModelDeployment(
                model_id="arcspot-fast",
                worker_id="worker-a",
                model_name="new-model",
                capabilities=ModelCapabilities(streaming=True),
            ),
            ModelDeployment(
                model_id="arcspot-chat",
                worker_id="worker-a",
                model_name="conflicting-model",
                capabilities=ModelCapabilities(streaming=True),
            ),
        )

        try:
            with pytest.raises(ValueError, match="j? oferece"):
                await manager.register_worker(
                    "worker-a",
                    provider,
                    model_deployments=deployments,
                )

            assert model_registry.resolve("arcspot-chat") == (existing,)
            assert model_registry.list_deployments() == (existing,)
            assert model_registry.list_models() == ("arcspot-chat",)

            assert manager.list_workers() == ()
            assert manager._runtimes == {}
            assert manager._reserved_providers == {}
            assert manager._worker_locks == {}
            assert manager._active_operations == 0

            assert orchestrator.registry.list_workers() == ()
            assert provider.closed is True

        finally:
            if manager.list_workers():
                await manager.shutdown()

    asyncio.run(scenario())

def test_startup_failure_does_not_publish_model_deployments():
    async def scenario():
        manager, _, model_registry = create_manager_with_models()
        provider = TrackingProvider()

        from app.worker_runtime import WorkerRuntime

        original_start = WorkerRuntime.start

        async def failing_start(self: WorkerRuntime) -> NoReturn:
            raise RuntimeError("simulated model worker startup failure")

        setattr(WorkerRuntime, "start", failing_start)

        deployment = ModelDeployment(
            model_id="arcspot-chat",
            worker_id="worker-a",
            model_name="qwen2.5:0.5b",
            capabilities=ModelCapabilities(streaming=True),
        )

        try:
            with pytest.raises(
                RuntimeError,
                match="simulated model worker startup failure",
            ):
                await manager.register_worker(
                    "worker-a",
                    provider,
                    model_deployments=(deployment,),
                )

            assert model_registry.list_models() == ()
            assert model_registry.list_deployments() == ()
            assert manager.list_workers() == ()
            assert provider.closed is True

        finally:
            setattr(WorkerRuntime, "start", original_start)

            if manager.list_workers():
                await manager.shutdown()

    asyncio.run(scenario())


def test_unregister_worker_removes_its_model_deployments():
    async def scenario():
        manager, _, model_registry = create_manager_with_models()

        provider_a = TrackingProvider()
        provider_b = TrackingProvider()

        deployment_a = ModelDeployment(
            model_id="arcspot-chat",
            worker_id="worker-a",
            model_name="qwen2.5:0.5b",
            capabilities=ModelCapabilities(streaming=True),
        )
        deployment_b = ModelDeployment(
            model_id="arcspot-chat",
            worker_id="worker-b",
            model_name="llama-model",
            capabilities=ModelCapabilities(streaming=True),
        )

        await manager.register_worker(
            "worker-a",
            provider_a,
            model_deployments=(deployment_a,),
        )
        await manager.register_worker(
            "worker-b",
            provider_b,
            model_deployments=(deployment_b,),
        )

        await manager.unregister_worker("worker-a")

        assert model_registry.resolve("arcspot-chat") == (deployment_b,)
        assert model_registry.eligible_worker_ids("arcspot-chat") == (
            "worker-b",
        )
        assert provider_a.closed is True
        assert provider_b.closed is False

        await manager.shutdown()

        assert model_registry.list_deployments() == ()

    asyncio.run(scenario())


def test_shutdown_removes_successful_workers_but_preserves_failed_deployments():
    async def scenario():
        manager, orchestrator, model_registry = create_manager_with_models()

        provider_a = TrackingProvider()
        provider_b = TrackingProvider()

        deployment_a = ModelDeployment(
            model_id="arcspot-chat",
            worker_id="worker-a",
            model_name="qwen2.5:0.5b",
            capabilities=ModelCapabilities(streaming=True),
        )
        deployment_b = ModelDeployment(
            model_id="arcspot-chat",
            worker_id="worker-b",
            model_name="llama-model",
            capabilities=ModelCapabilities(streaming=True),
        )

        await manager.register_worker(
            "worker-a",
            provider_a,
            model_deployments=(deployment_a,),
        )
        await manager.register_worker(
            "worker-b",
            provider_b,
            model_deployments=(deployment_b,),
        )

        runtime_a = manager.get_worker("worker-a")
        original_stop = runtime_a.stop

        async def failing_stop():
            raise RuntimeError("simulated model worker shutdown failure")

        runtime_a.stop = failing_stop

        try:
            with pytest.raises(RuntimeError, match="worker-a"):
                await manager.shutdown()

            assert model_registry.resolve("arcspot-chat") == (deployment_a,)

            eligible_ids = set(
                model_registry.eligible_worker_ids("arcspot-chat")
            )
            assert eligible_ids == {"worker-a"}

            with pytest.raises(NoAvailableWorker):
                await orchestrator.acquire(
                    eligible_worker_ids=eligible_ids
                )

            assert orchestrator.registry.get(
                "worker-a"
            ).health_status == "UNHEALTHY"

            with pytest.raises(KeyError):
                orchestrator.registry.get("worker-b")

            assert provider_a.closed is False
            assert provider_b.closed is True

        finally:
            runtime_a.stop = original_stop

            if manager.list_workers():
                await manager.shutdown()

        assert model_registry.list_deployments() == ()

    asyncio.run(scenario())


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


def test_shutdown_reconciles_runtime_missing_from_worker_registry():
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()

        runtime = await manager.register_worker("worker-orphan", provider)

        removed_record = orchestrator.registry.unregister("worker-orphan")

        assert removed_record.worker_id == "worker-orphan"
        assert manager.get_worker("worker-orphan") is runtime
        assert manager._reserved_providers[id(provider)] is provider
        assert "worker-orphan" in manager._worker_locks

        await manager.shutdown()

        assert provider.closed is True
        assert runtime.state == WorkerRuntimeState.STOPPED
        assert manager.list_workers() == ()
        assert manager._runtimes == {}
        assert manager._reserved_providers == {}
        assert manager._worker_locks == {}
        assert manager._stopping_workers == set()
        assert manager._active_operations == 0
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


def test_shutdown_restores_health_when_preparation_fails(monkeypatch):
    async def scenario():
        manager, orchestrator = create_manager()
        provider_a = TrackingProvider()
        provider_b = TrackingProvider()

        await manager.register_worker("worker-a", provider_a)
        await manager.register_worker("worker-b", provider_b)

        original_set_health = orchestrator.set_health_status
        calls = 0

        async def fail_second_health_update(worker_id, status):
            nonlocal calls
            calls += 1

            if calls == 2:
                raise RuntimeError("simulated shutdown preparation failure")

            await original_set_health(worker_id, status)

        monkeypatch.setattr(
            orchestrator,
            "set_health_status",
            fail_second_health_update,
        )

        with pytest.raises(
            RuntimeError,
            match="simulated shutdown preparation failure",
        ):
            await manager.shutdown()

        assert orchestrator.registry.get("worker-a").health_status == "HEALTHY"
        assert orchestrator.registry.get("worker-b").health_status == "HEALTHY"
        assert not provider_a.closed
        assert not provider_b.closed

        monkeypatch.setattr(
            orchestrator,
            "set_health_status",
            original_set_health,
        )

        await manager.shutdown()

        assert manager.list_workers() == ()
        assert provider_a.closed
        assert provider_b.closed

    asyncio.run(scenario())




def test_remove_worker_runtime_completes_cleanup_after_repeated_cancellation(monkeypatch):
    async def scenario():
        manager, _ = create_manager()
        provider = TrackingProvider()

        runtime = await manager.register_worker("worker-cleanup-cancel", provider)

        condition_held = asyncio.Event()
        release_condition = asyncio.Event()
        cleanup_started = asyncio.Event()
        cleanup_task_ref = None

        original_create_task = asyncio.create_task

        def observed_create_task(coro, *args, **kwargs):
            nonlocal cleanup_task_ref
            if getattr(coro, "__name__", None) == "remove_maps":
                cleanup_task_ref = original_create_task(
                    coro,
                    *args,
                    **kwargs,
                )
                cleanup_started.set()
                return cleanup_task_ref

            return original_create_task(coro, *args, **kwargs)

        async def hold_condition():
            async with manager._condition:
                condition_held.set()
                await release_condition.wait()

        holder_task = asyncio.create_task(hold_condition())

        cleanup_task = None

        try:
            await asyncio.wait_for(condition_held.wait(), timeout=2)

            monkeypatch.setattr(asyncio, "create_task", observed_create_task)

            cleanup_task = asyncio.create_task(
                manager._remove_worker_runtime(
                    "worker-cleanup-cancel",
                    runtime,
                )
            )
            await asyncio.wait_for(cleanup_started.wait(), timeout=2)
            assert cleanup_task_ref is not None
            assert not cleanup_task_ref.done()

            assert not cleanup_task.done()

            cleanup_task.cancel()
            await asyncio.wait_for(cleanup_started.wait(), timeout=2)
            assert cleanup_task_ref is not None
            assert not cleanup_task_ref.done()

            assert not cleanup_task.done()

            cleanup_task.cancel()
            await asyncio.wait_for(cleanup_started.wait(), timeout=2)
            assert cleanup_task_ref is not None
            assert not cleanup_task_ref.done()

            assert not cleanup_task.done()

            release_condition.set()
            await holder_task

            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(cleanup_task, timeout=2)

            assert manager._runtimes == {}
            assert manager._reserved_providers == {}
            assert manager._worker_locks == {}
            assert manager._stopping_workers == set()
            assert manager._active_operations == 0

        finally:
            release_condition.set()

            if not holder_task.done():
                await asyncio.gather(holder_task, return_exceptions=True)

            if cleanup_task is not None and not cleanup_task.done():
                cleanup_task.cancel()
                await asyncio.gather(cleanup_task, return_exceptions=True)

            if manager.list_workers():
                await manager.shutdown()

    asyncio.run(scenario())


def test_unregister_releases_stopping_barrier_when_health_update_fails(
    monkeypatch,
):
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()

        worker_id = "worker-unregister-health-failure"
        runtime = await manager.register_worker(worker_id, provider)

        original_set_health = orchestrator.set_health_status

        async def failing_health_update(target_worker_id, status):
            if target_worker_id == worker_id and status == "UNHEALTHY":
                raise RuntimeError("simulated unregister health failure")

            await original_set_health(target_worker_id, status)

        monkeypatch.setattr(
            orchestrator,
            "set_health_status",
            failing_health_update,
        )

        with pytest.raises(
            RuntimeError,
            match="simulated unregister health failure",
        ):
            await manager.unregister_worker(worker_id)

        assert worker_id not in manager._stopping_workers
        assert manager.get_worker(worker_id) is runtime
        assert runtime.state == WorkerRuntimeState.RUNNING
        assert orchestrator.registry.get(worker_id).health_status == "HEALTHY"
        assert manager._active_operations == 0
        assert provider.closed is False

        monkeypatch.setattr(
            orchestrator,
            "set_health_status",
            original_set_health,
        )

        await manager.shutdown()

        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()
        assert provider.closed is True

    asyncio.run(scenario())


def test_unregister_is_rejected_during_shutdown():
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()
        worker_id = "worker-unregister-during-shutdown"

        await manager.register_worker(worker_id, provider)

        health_update_entered = asyncio.Event()
        allow_health_update = asyncio.Event()
        original_set_health = orchestrator.set_health_status

        async def delayed_health_update(target_worker_id, status):
            if target_worker_id == worker_id and status == "UNHEALTHY":
                health_update_entered.set()
                await allow_health_update.wait()

            await original_set_health(target_worker_id, status)

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(
            orchestrator,
            "set_health_status",
            delayed_health_update,
        )

        shutdown_task = asyncio.create_task(manager.shutdown())

        try:
            await asyncio.wait_for(health_update_entered.wait(), timeout=3)

            assert manager._shutting_down is True

            with pytest.raises(RuntimeError, match="encerrando"):
                await manager.unregister_worker(worker_id)

            assert manager.get_worker(worker_id) is not None
            assert provider.closed is False

        finally:
            allow_health_update.set()
            await asyncio.gather(shutdown_task, return_exceptions=True)
            monkeypatch.undo()

        assert shutdown_task.exception() is None
        assert manager._shutdown_complete is True
        assert manager.list_workers() == ()
        assert provider.closed is True

    asyncio.run(scenario())


def test_unregister_is_rejected_after_shutdown_completed():
    async def scenario():
        manager, _ = create_manager()
        provider = TrackingProvider()
        worker_id = "worker-unregister-after-shutdown"

        await manager.register_worker(worker_id, provider)
        await manager.shutdown()

        assert manager._shutdown_complete is True
        assert manager.list_workers() == ()

        with pytest.raises(RuntimeError, match="encerrando"):
            await manager.unregister_worker(worker_id)

        assert provider.closed is True
        assert manager.list_workers() == ()

    asyncio.run(scenario())


def test_shutdown_preserves_barrier_when_health_rollback_fails(monkeypatch):
    async def scenario():
        manager, orchestrator = create_manager()
        provider_a = TrackingProvider()
        provider_b = TrackingProvider()

        await manager.register_worker("worker-a", provider_a)
        await manager.register_worker("worker-b", provider_b)

        original_set_health = orchestrator.set_health_status

        async def fail_preparation_and_rollback(worker_id, status):
            if worker_id == "worker-b" and status == "UNHEALTHY":
                raise RuntimeError("simulated shutdown preparation failure")

            if worker_id == "worker-a" and status == "HEALTHY":
                raise RuntimeError("simulated health rollback failure")

            await original_set_health(worker_id, status)

        monkeypatch.setattr(
            orchestrator,
            "set_health_status",
            fail_preparation_and_rollback,
        )

        with pytest.raises(
            RuntimeError,
            match="simulated shutdown preparation failure",
        ):
            await manager.shutdown()

        assert orchestrator.registry.get("worker-a").health_status == "UNHEALTHY"
        assert orchestrator.registry.get("worker-b").health_status == "HEALTHY"

        assert "worker-a" in manager._stopping_workers
        assert "worker-b" not in manager._stopping_workers

        assert manager.get_worker("worker-a") is not None
        assert manager.get_worker("worker-b") is not None

        assert provider_a.closed is False
        assert provider_b.closed is False
        assert manager._shutting_down is False

        monkeypatch.setattr(
            orchestrator,
            "set_health_status",
            original_set_health,
        )

        await manager.shutdown()

        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()
        assert manager._stopping_workers == set()
        assert provider_a.closed is True
        assert provider_b.closed is True

    asyncio.run(scenario())


def test_cancelled_shutdown_during_preparation_rollback_releases_barrier(monkeypatch):
    async def scenario():
        manager, orchestrator = create_manager()
        provider_a = TrackingProvider()
        provider_b = TrackingProvider()

        await manager.register_worker("worker-a", provider_a)
        await manager.register_worker("worker-b", provider_b)

        restore_entered = asyncio.Event()
        allow_restore = asyncio.Event()
        original_set_health = orchestrator.set_health_status

        async def fail_preparation_and_delay_rollback(worker_id, status):
            if worker_id == "worker-b" and status == "UNHEALTHY":
                raise RuntimeError("simulated preparation failure")

            if worker_id == "worker-a" and status == "HEALTHY":
                restore_entered.set()

                try:
                    await allow_restore.wait()
                except asyncio.CancelledError:
                    await allow_restore.wait()
                    await original_set_health(worker_id, status)
                    raise

            await original_set_health(worker_id, status)

        monkeypatch.setattr(
            orchestrator,
            "set_health_status",
            fail_preparation_and_delay_rollback,
        )

        shutdown_task = None
        second_shield_entered = asyncio.Event()
        shield_calls = 0
        original_shield = asyncio.shield

        def tracked_shield(awaitable):
            nonlocal shield_calls

            if asyncio.current_task() is shutdown_task:
                shield_calls += 1
                if shield_calls >= 2:
                    second_shield_entered.set()

            return original_shield(awaitable)

        monkeypatch.setattr(asyncio, "shield", tracked_shield)

        shutdown_task = asyncio.create_task(manager.shutdown())

        try:
            await asyncio.wait_for(restore_entered.wait(), timeout=3)

            assert "worker-a" in manager._stopping_workers

            shutdown_task.cancel()
            await asyncio.wait_for(second_shield_entered.wait(), timeout=3)
            shutdown_task.cancel()
            allow_restore.set()

            with pytest.raises(asyncio.CancelledError):
                await shutdown_task

            assert orchestrator.registry.get("worker-a").health_status == "HEALTHY"
            assert "worker-a" not in manager._stopping_workers
            assert "worker-b" not in manager._stopping_workers

        finally:
            allow_restore.set()

            if not shutdown_task.done():
                shutdown_task.cancel()

            await asyncio.gather(shutdown_task, return_exceptions=True)

            monkeypatch.setattr(
                orchestrator,
                "set_health_status",
                original_set_health,
            )

            if manager.list_workers():
                await manager.shutdown()

        assert manager.list_workers() == ()
        assert provider_a.closed is True
        assert provider_b.closed is True

    asyncio.run(scenario())

def test_shutdown_preserves_barrier_when_active_request_health_restore_fails(
    monkeypatch,
):
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()
        worker_id = "worker-active-restore-failure"

        await manager.register_worker(worker_id, provider)
        lease = await orchestrator.acquire()

        original_set_health = orchestrator.set_health_status

        async def fail_health_restore(target_worker_id, status):
            if target_worker_id == worker_id and status == "HEALTHY":
                raise RuntimeError("simulated active request health restore failure")

            await original_set_health(target_worker_id, status)

        monkeypatch.setattr(
            orchestrator,
            "set_health_status",
            fail_health_restore,
        )

        try:
            with pytest.raises(
                RuntimeError,
                match="Falha ao restaurar a saude dos workers",
            ):
                await manager.shutdown()

            record = orchestrator.registry.get(worker_id)

            assert record.active_requests == 1
            assert record.health_status == "UNHEALTHY"
            assert worker_id in manager._stopping_workers
            assert manager.get_worker(worker_id) is not None
            assert provider.closed is False
            assert manager._shutting_down is False

        finally:
            monkeypatch.setattr(
                orchestrator,
                "set_health_status",
                original_set_health,
            )

            if not lease._released:
                await lease.release()

        await manager.shutdown()

        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()
        assert manager._stopping_workers == set()
        assert provider.closed is True

    asyncio.run(scenario())


def test_cancelled_shutdown_during_health_restore_releases_stopping_barrier(monkeypatch):
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()
        worker_id = "worker-cancelled-health-restore"

        await manager.register_worker(worker_id, provider)
        lease = await orchestrator.acquire()

        restore_entered = asyncio.Event()
        allow_restore = asyncio.Event()
        original_set_health = orchestrator.set_health_status

        async def delayed_health_restore(worker_id: str, status: str) -> None:
            if worker_id == worker_id and status == "HEALTHY":
                restore_entered.set()

                try:
                    await allow_restore.wait()
                except asyncio.CancelledError:
                    await allow_restore.wait()
                    await original_set_health(worker_id, status)
                    raise

            await original_set_health(worker_id, status)

        orchestrator.set_health_status = delayed_health_restore

        shutdown_task = None
        second_shield_entered = asyncio.Event()
        shield_calls = 0
        original_shield = asyncio.shield

        def tracked_shield(awaitable):
            nonlocal shield_calls

            if asyncio.current_task() is shutdown_task:
                shield_calls += 1
                if shield_calls >= 2:
                    second_shield_entered.set()

            return original_shield(awaitable)

        monkeypatch.setattr(asyncio, "shield", tracked_shield)

        shutdown_task = asyncio.create_task(manager.shutdown())

        try:
            await asyncio.wait_for(restore_entered.wait(), timeout=3)

            assert worker_id in manager._stopping_workers

            shutdown_task.cancel()
            await asyncio.wait_for(second_shield_entered.wait(), timeout=3)
            shutdown_task.cancel()
            allow_restore.set()

            with pytest.raises(asyncio.CancelledError):
                await shutdown_task

            assert orchestrator.registry.get(worker_id).health_status == "HEALTHY"
            assert worker_id not in manager._stopping_workers

        finally:
            allow_restore.set()

            if not shutdown_task.done():
                shutdown_task.cancel()

            await asyncio.gather(shutdown_task, return_exceptions=True)

            orchestrator.set_health_status = original_set_health

            if not lease._released:
                await lease.release()

            if manager.list_workers():
                await manager.shutdown()

        assert manager.list_workers() == ()
        assert provider.closed is True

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


@pytest.mark.parametrize(
    "max_concurrency",
    [
        0,
        True,
        1.5,
    ],
)
def test_invalid_runtime_configuration_does_not_register_worker(
    max_concurrency,
):
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()

        with pytest.raises(ValueError):
            await manager.register_worker(
                "worker-invalid",
                provider,
                max_concurrency=max_concurrency,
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

        register_task: asyncio.Task[WorkerRuntime] = asyncio.create_task(
            manager.register_worker("worker-a", provider_a)
        )

        shutdown_task: asyncio.Task[None] | None = None

        try:
            await asyncio.wait_for(
                provider_a.health_check_started.wait(),
                timeout=2,
            )

            shutdown_waiting = asyncio.Event()
            original_wait_for = manager._condition.wait_for

            async def observed_wait_for(predicate):
                shutdown_waiting.set()
                return await original_wait_for(predicate)

            manager._condition.wait_for = observed_wait_for

            shutdown_task = asyncio.create_task(manager.shutdown())

            await asyncio.wait_for(
                shutdown_waiting.wait(),
                timeout=2,
            )

            assert manager._shutting_down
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

            await asyncio.gather(register_task, return_exceptions=True)

            if shutdown_task is not None:
                await asyncio.gather(shutdown_task, return_exceptions=True)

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

        class ObservedLock:
            def __init__(self, lock):
                self._lock = lock
                self.second_waiting = asyncio.Event()
                self.acquisition_count = 0

            async def acquire(self):
                self.acquisition_count += 1

                if self._lock.locked():
                    self.second_waiting.set()

                return await self._lock.acquire()

            def release(self):
                self._lock.release()

            def locked(self):
                return self._lock.locked()

            async def __aenter__(self):
                await self.acquire()
                return self

            async def __aexit__(self, exc_type, exc, tb):
                self.release()

        provider = BlockingCloseProvider()

        await manager.register_worker("worker-a", provider)

        observed_lock = ObservedLock(
            manager._worker_locks["worker-a"]
        )
        manager._worker_locks["worker-a"] = cast(asyncio.Lock, observed_lock)

        first_task = asyncio.create_task(
            manager.unregister_worker("worker-a")
        )

        second_task = None

        try:
            await asyncio.wait_for(
                provider.close_started.wait(),
                timeout=2,
            )

            assert observed_lock.locked()
            assert observed_lock.acquisition_count == 1

            second_task = asyncio.create_task(
                manager.unregister_worker("worker-a")
            )

            await asyncio.wait_for(
                observed_lock.second_waiting.wait(),
                timeout=2,
            )

            assert observed_lock.acquisition_count == 2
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

        register_task: asyncio.Task[WorkerRuntime] = asyncio.create_task(
            manager.register_worker("worker-a", provider_a)
        )

        shutdown_task: asyncio.Task[None] | None = None

        try:
            await asyncio.wait_for(
                provider_a.health_check_started.wait(),
                timeout=2,
            )

            shutdown_waiting = asyncio.Event()
            original_wait_for = manager._condition.wait_for

            async def observed_wait_for(predicate):
                shutdown_waiting.set()
                return await original_wait_for(predicate)

            manager._condition.wait_for = observed_wait_for

            shutdown_task = asyncio.create_task(manager.shutdown())

            await asyncio.wait_for(
                shutdown_waiting.wait(),
                timeout=2,
            )

            assert manager._shutting_down
            assert not shutdown_task.done()

            shutdown_task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await shutdown_task

            provider_a.allow_health_check.set()

            await asyncio.wait_for(register_task, timeout=2)

            # Shutdown cancellation must release the barrier.
            runtime_b = await asyncio.wait_for(
                manager.register_worker("worker-b", provider_b),
                timeout=2,
            )

            assert runtime_b.state == WorkerRuntimeState.RUNNING
            assert len(manager.list_workers()) == 2

        finally:
            provider_a.allow_health_check.set()

            await asyncio.gather(register_task, return_exceptions=True)

            if shutdown_task is not None:
                await asyncio.gather(shutdown_task, return_exceptions=True)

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

        async def failing_start(self: WorkerRuntime) -> NoReturn:
            raise RuntimeError("simulated startup failure")

        async def failing_stop(self: WorkerRuntime) -> NoReturn:
            raise RuntimeError("simulated failure during cleanup")

        setattr(WorkerRuntime, "start", failing_start)
        setattr(WorkerRuntime, "stop", failing_stop)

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
            setattr(WorkerRuntime, "start", original_start)
            setattr(WorkerRuntime, "stop", original_stop)

            # Release the preserved worker to avoid leaving resources
            # from test fixtures behind.
            await manager.shutdown()

        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()

    asyncio.run(scenario())

def test_shutdown_continues_cleanup_after_worker_failure(caplog):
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

            # Worker A remains registered for recovery.
            assert manager.get_worker("worker-a") is runtime_a
            assert provider_a.closed is False

            # Worker B must have stopped normally.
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

    records = [r for r in caplog.records if r.name == "app.worker_manager" and r.levelname == "ERROR"]
    assert len(records) == 1
    assert all(r.exc_info is None for r in records)
    assert all("RuntimeError" in r.getMessage() for r in records)
    assert all("worker-a" in r.getMessage() for r in records)
    assert "simulated worker shutdown failure" not in caplog.text

def test_startup_cleanup_failure_preserves_worker_if_health_update_fails(caplog):
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()

        from app.worker_runtime import WorkerRuntime

        original_start = WorkerRuntime.start
        original_stop = WorkerRuntime.stop
        original_set_health = orchestrator.set_health_status

        async def failing_start(self: WorkerRuntime) -> NoReturn:
            raise RuntimeError("simulated startup failure")

        async def failing_stop(self: WorkerRuntime) -> NoReturn:
            raise RuntimeError("simulated failure during cleanup")

        async def failing_health_update(worker_id, status):
            raise RuntimeError("simulated health update failure")

        setattr(WorkerRuntime, "start", failing_start)
        setattr(WorkerRuntime, "stop", failing_stop)
        setattr(orchestrator, "set_health_status", failing_health_update)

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
            setattr(WorkerRuntime, "start", original_start)
            setattr(WorkerRuntime, "stop", original_stop)
            setattr(orchestrator, "set_health_status", original_set_health)

            await manager.shutdown()

        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()

    asyncio.run(scenario())

    records = [r for r in caplog.records if r.name == "app.worker_manager" and r.levelname == "ERROR"]
    assert len(records) == 2
    assert all(r.exc_info is None for r in records)
    assert all("RuntimeError" in r.getMessage() for r in records)
    assert all("worker-a" in r.getMessage() for r in records)
    assert "simulated startup failure" not in caplog.text
    assert "simulated failure during cleanup" not in caplog.text
    assert "simulated health update failure" not in caplog.text

def test_startup_cleanup_preserves_stopped_worker_when_unregister_fails():
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()

        from app.worker_runtime import WorkerRuntime

        original_start = WorkerRuntime.start
        original_unregister = orchestrator.unregister_worker

        async def failing_start(self: WorkerRuntime) -> NoReturn:
            raise RuntimeError("simulated startup failure")

        async def failing_unregister(worker_id):
            raise RuntimeError("simulated unregister failure")

        setattr(WorkerRuntime, "start", failing_start)
        setattr(orchestrator, "unregister_worker", failing_unregister)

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
            setattr(WorkerRuntime, "start", original_start)
            setattr(orchestrator, "unregister_worker", original_unregister)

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

        async def failing_start(self: WorkerRuntime) -> NoReturn:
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

        setattr(WorkerRuntime, "start", failing_start)
        setattr(orchestrator, "unregister_worker", tracked_unregister)

        register_task: asyncio.Task[WorkerRuntime] | None = None
        unregister_task: asyncio.Task[bool] | None = None

        try:
            register_task = asyncio.create_task(
                manager.register_worker("worker-race", provider)
            )

            await asyncio.wait_for(startup_entered.wait(), timeout=3)

            original_worker_lock = manager._worker_locks["worker-race"]

            manager._worker_locks["worker-race"] = cast(
                asyncio.Lock,
                ObservedLock(original_worker_lock),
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
                "Cleanup tried to remove the same registration more than once."
            )

            assert manager.list_workers() == ()
            assert orchestrator.registry.list_workers() == ()
            assert provider.closed is True

        finally:
            fail_startup.set()
            allow_unregister.set()

            if register_task is not None:
                await asyncio.gather(register_task, return_exceptions=True)

            if unregister_task is not None:
                await asyncio.gather(unregister_task, return_exceptions=True)

            setattr(WorkerRuntime, "start", original_start)
            setattr(orchestrator, "unregister_worker", original_unregister)

            if manager.list_workers():
                await manager.shutdown()

    asyncio.run(scenario())

def test_unregister_recovers_after_partial_tracker_cleanup(monkeypatch):
    async def scenario():
        registry = WorkerRegistry()
        tracker = WorkerPerformanceTracker()
        orchestrator = InferenceOrchestrator(registry, tracker)
        manager = WorkerManager(orchestrator)

        worker_id = "manager-partial-tracker-cleanup-worker"
        provider = TrackingProvider()
        labels = {"worker": worker_id, "provider": "mock"}

        await manager.register_worker(worker_id, provider)

        tracker.record_success(worker_id, "mock", 1.25)
        tracker.record_failure(worker_id, "mock", 2.5)

        runtime = manager.get_worker(worker_id)
        original_remove = performance_module.INFERENCE_LATENCY.remove
        calls = 0

        def fail_second_removal(*metric_labels):
            nonlocal calls
            calls += 1

            if calls == 2:
                raise RuntimeError("failure during the second histogram removal")

            return original_remove(*metric_labels)

        monkeypatch.setattr(
            performance_module.INFERENCE_LATENCY,
            "remove",
            fail_second_removal,
        )

        with pytest.raises(RuntimeError, match="second histogram removal"):
            await manager.unregister_worker(worker_id)

        assert manager.get_worker(worker_id) is runtime
        assert runtime.state == WorkerRuntimeState.STOPPED
        assert provider.closed is True
        assert orchestrator.registry.get(worker_id).health_status == "UNHEALTHY"
        assert tracker.get_snapshot(worker_id, "mock") is not None

        assert REGISTRY.get_sample_value(
            "arcspot_worker_inference_latency_seconds_count",
            {**labels, "outcome": "success"},
        ) is None

        assert REGISTRY.get_sample_value(
            "arcspot_worker_inference_latency_seconds_count",
            {**labels, "outcome": "failure"},
        ) == 1.0

        await manager.unregister_worker(worker_id)

        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()
        assert tracker.get_snapshot(worker_id, "mock") is None
        assert provider.closed is True

        assert REGISTRY.get_sample_value(
            "arcspot_worker_inference_latency_seconds_count",
            {**labels, "outcome": "failure"},
        ) is None

    asyncio.run(scenario())


def test_unregister_recovers_after_model_registry_removal_failure():
    async def scenario():
        manager, orchestrator, model_registry = create_manager_with_models()
        provider = TrackingProvider()

        deployment = ModelDeployment(
            model_id="arcspot-chat",
            worker_id="worker-a",
            model_name="qwen2.5:0.5b",
            capabilities=ModelCapabilities(streaming=True),
        )

        await manager.register_worker(
            "worker-a",
            provider,
            model_deployments=(deployment,),
        )

        original_unregister = model_registry.unregister_worker
        calls = 0

        def fail_once(worker_id):
            nonlocal calls
            calls += 1

            if calls == 1:
                raise RuntimeError("simulated model registry removal failure")

            return original_unregister(worker_id)

        model_registry.unregister_worker = fail_once

        try:
            with pytest.raises(
                RuntimeError,
                match="simulated model registry removal failure",
            ):
                await manager.unregister_worker("worker-a")

            runtime = manager.get_worker("worker-a")

            assert runtime.state == WorkerRuntimeState.STOPPED
            assert provider.closed is True
            assert model_registry.resolve("arcspot-chat") == (deployment,)

            # The second attempt must complete removal.
            await manager.unregister_worker("worker-a")

            assert manager.list_workers() == ()
            assert orchestrator.registry.list_workers() == ()
            assert model_registry.list_deployments() == ()

        finally:
            model_registry.unregister_worker = original_unregister

            if manager.list_workers():
                await manager.shutdown()

    asyncio.run(scenario())

def test_shutdown_recovers_after_model_registry_removal_failure():
    async def scenario():
        manager, orchestrator, model_registry = create_manager_with_models()
        provider = TrackingProvider()

        deployment = ModelDeployment(
            model_id="arcspot-chat",
            worker_id="worker-a",
            model_name="qwen2.5:0.5b",
            capabilities=ModelCapabilities(streaming=True),
        )

        await manager.register_worker(
            "worker-a",
            provider,
            model_deployments=(deployment,),
        )

        original_unregister = model_registry.unregister_worker
        calls = 0

        def fail_once(worker_id):
            nonlocal calls
            calls += 1

            if calls == 1:
                raise RuntimeError("simulated model registry removal failure")

            return original_unregister(worker_id)

        model_registry.unregister_worker = fail_once

        try:
            with pytest.raises(RuntimeError, match="worker-a"):
                await manager.shutdown()

            assert manager.list_workers()
            assert orchestrator.registry.get("worker-a").health_status == (
                "UNHEALTHY"
            )
            assert model_registry.resolve("arcspot-chat") == (deployment,)
            assert provider.closed is True

            # The second shutdown must complete cleanup.
            await manager.shutdown()

            assert manager.list_workers() == ()
            assert orchestrator.registry.list_workers() == ()
            assert model_registry.list_deployments() == ()

        finally:
            model_registry.unregister_worker = original_unregister

            if manager.list_workers():
                await manager.shutdown()

    asyncio.run(scenario())

def test_unregister_failure_preserves_public_model_deployment(monkeypatch):
    async def scenario():
        manager, orchestrator, model_registry = create_manager_with_models()
        provider = TrackingProvider()
        deployment = ModelDeployment(
            model_id="arcspot-chat",
            worker_id="worker-a",
            model_name="qwen2.5:0.5b",
            capabilities=ModelCapabilities(streaming=True),
        )

        await manager.register_worker(
            "worker-a",
            provider,
            model_deployments=(deployment,),
        )

        original_unregister = orchestrator.unregister_worker

        async def failing_unregister(worker_id):
            raise RuntimeError("simulated orchestration removal failure")

        monkeypatch.setattr(
            orchestrator,
            "unregister_worker",
            failing_unregister,
        )

        try:
            with pytest.raises(
                RuntimeError,
                match="simulated orchestration removal failure",
            ):
                await manager.unregister_worker("worker-a")

            assert model_registry.resolve("arcspot-chat") == (deployment,)
            assert manager.get_worker("worker-a").state.value == "STOPPED"
            assert orchestrator.registry.get("worker-a").health_status == "UNHEALTHY"
            assert provider.closed is True

        finally:
            monkeypatch.setattr(
                orchestrator,
                "unregister_worker",
                original_unregister,
            )
            if manager.list_workers():
                await manager.shutdown()

        assert model_registry.list_deployments() == ()

    asyncio.run(scenario())

def test_shutdown_failure_preserves_public_model_deployment(monkeypatch):
    async def scenario():
        manager, orchestrator, model_registry = create_manager_with_models()
        provider = TrackingProvider()

        deployment = ModelDeployment(
            model_id="arcspot-chat",
            worker_id="worker-a",
            model_name="qwen2.5:0.5b",
            capabilities=ModelCapabilities(streaming=True),
        )

        await manager.register_worker(
            "worker-a",
            provider,
            model_deployments=(deployment,),
        )

        original_unregister = orchestrator.unregister_worker
        failed_unregister_attempts = 0
        successful_unregister_attempts = 0

        async def failing_unregister(worker_id):
            nonlocal failed_unregister_attempts
            failed_unregister_attempts += 1
            raise RuntimeError(
                "simulated shutdown orchestration removal failure"
            )

        async def tracking_unregister(worker_id):
            nonlocal successful_unregister_attempts
            successful_unregister_attempts += 1
            return await original_unregister(worker_id)

        monkeypatch.setattr(
            orchestrator,
            "unregister_worker",
            failing_unregister,
        )

        try:
            with pytest.raises(
                RuntimeError,
                match="worker-a",
            ):
                await manager.shutdown()

            assert failed_unregister_attempts == 1
            assert successful_unregister_attempts == 0

            assert model_registry.resolve("arcspot-chat") == (deployment,)
            assert manager.get_worker("worker-a").state == (
                WorkerRuntimeState.STOPPED
            )
            assert (
                orchestrator.registry.get("worker-a").health_status
                == "UNHEALTHY"
            )
            assert provider.closed is True

        finally:
            monkeypatch.setattr(
                orchestrator,
                "unregister_worker",
                tracking_unregister,
            )

            if manager.list_workers():
                await manager.shutdown()

        assert successful_unregister_attempts == 1
        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()
        assert model_registry.list_deployments() == ()

    asyncio.run(scenario())
def test_shutdown_recovers_after_cancellation_during_provider_close():
    async def scenario():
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

        manager, orchestrator, model_registry = create_manager_with_models()
        provider = BlockingCloseProvider()

        deployment = ModelDeployment(
            model_id="arcspot-chat",
            worker_id="worker-a",
            model_name="qwen2.5:0.5b",
            capabilities=ModelCapabilities(streaming=True),
        )

        await manager.register_worker(
            "worker-a",
            provider,
            model_deployments=(deployment,),
        )

        shutdown_task = asyncio.create_task(manager.shutdown())

        try:
            await asyncio.wait_for(
                provider.close_started.wait(),
                timeout=2,
            )

            shutdown_task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await shutdown_task

            runtime = manager.get_worker("worker-a")

            assert runtime.state == WorkerRuntimeState.STOPPING
            assert provider.closed is False
            assert provider.close_calls == 1
            assert "worker-a" in manager._stopping_workers
            assert orchestrator.registry.get("worker-a").health_status == (
                "UNHEALTHY"
            )
            assert model_registry.resolve("arcspot-chat") == (deployment,)

            provider.allow_close.set()

            await asyncio.wait_for(manager.shutdown(), timeout=2)

            assert provider.closed is True
            assert provider.close_calls == 1
            assert manager.list_workers() == ()
            assert manager._runtimes == {}
            assert manager._reserved_providers == {}
            assert manager._worker_locks == {}
            assert manager._stopping_workers == set()
            assert manager._active_operations == 0
            assert orchestrator.registry.list_workers() == ()
            assert model_registry.list_deployments() == ()

        finally:
            provider.allow_close.set()

            if not shutdown_task.done():
                shutdown_task.cancel()

            await asyncio.gather(
                shutdown_task,
                return_exceptions=True,
            )

            if manager.list_workers():
                await manager.shutdown()

    asyncio.run(scenario())


def test_unregister_cancellation_after_record_removal_cleans_manager_maps(
    monkeypatch,
):
    async def scenario():
        manager, orchestrator, model_registry = create_manager_with_models()
        provider = TrackingProvider()

        deployment = ModelDeployment(
            model_id="arcspot-chat",
            worker_id="worker-a",
            model_name="qwen2.5:0.5b",
            capabilities=ModelCapabilities(streaming=True),
        )

        await manager.register_worker(
            "worker-a",
            provider,
            model_deployments=(deployment,),
        )

        original_unregister = manager._unregister_worker_records
        records_removed = asyncio.Event()
        allow_return = asyncio.Event()
        condition_held = asyncio.Event()
        release_condition = asyncio.Event()
        cleanup_waiting_for_condition = asyncio.Event()
        original_condition_acquire = manager._condition.acquire

        async def observed_condition_acquire():
            if manager._condition.locked():
                cleanup_waiting_for_condition.set()
            return await original_condition_acquire()

        monkeypatch.setattr(
            manager._condition,
            "acquire",
            observed_condition_acquire,
        )

        async def pause_after_records_removed(worker_id):
            await original_unregister(worker_id)
            records_removed.set()
            await allow_return.wait()

        async def hold_condition():
            async with manager._condition:
                condition_held.set()
                await release_condition.wait()

        monkeypatch.setattr(
            manager,
            "_unregister_worker_records",
            pause_after_records_removed,
        )

        unregister_task = asyncio.create_task(
            manager.unregister_worker("worker-a")
        )
        holder_task = None

        try:
            await asyncio.wait_for(records_removed.wait(), timeout=2)

            holder_task = asyncio.create_task(hold_condition())
            await asyncio.wait_for(condition_held.wait(), timeout=2)

            allow_return.set()

            # Allow unregister_worker to reach the blocked acquisition.
            # Confirm that cleanup tried to acquire the blocked condition.
            await asyncio.wait_for(
                cleanup_waiting_for_condition.wait(),
                timeout=2,
            )

            unregister_task.cancel()
            release_condition.set()

            await holder_task

            with pytest.raises(asyncio.CancelledError):
                await unregister_task

            assert orchestrator.registry.list_workers() == ()
            assert model_registry.list_deployments() == ()
            assert provider.closed is True

            # Cancellation must not leave an orphan runtime in internal maps.
            assert manager.list_workers() == ()
            assert manager._active_operations == 0

        finally:
            allow_return.set()
            release_condition.set()

            if holder_task is not None and not holder_task.done():
                await asyncio.gather(holder_task, return_exceptions=True)

            if not unregister_task.done():
                unregister_task.cancel()

            await asyncio.gather(
                unregister_task,
                return_exceptions=True,
            )


    asyncio.run(scenario())

@pytest.mark.parametrize(
    "first_operation",
    ["acquire", "unregister"],
)
def test_worker_acquisition_and_unregistration_are_serialized(
    first_operation,
):
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()

        await manager.register_worker("worker-a", provider)

        class ObservedLock:
            def __init__(self, lock):
                self._lock = lock
                self.blocked_acquisitions = 0
                self.waiters = (
                    asyncio.Event(),
                    asyncio.Event(),
                )

            async def acquire(self):
                if self._lock.locked():
                    self.blocked_acquisitions += 1
                    index = self.blocked_acquisitions - 1

                    if index < len(self.waiters):
                        self.waiters[index].set()

                return await self._lock.acquire()

            def release(self):
                self._lock.release()

            def locked(self):
                return self._lock.locked()

            async def __aenter__(self):
                await self.acquire()
                return self

            async def __aexit__(self, exc_type, exc, tb):
                self.release()

        observed_lock = ObservedLock(orchestrator._lock)
        orchestrator._lock = cast(asyncio.Lock, observed_lock)

        await observed_lock.acquire()

        acquisition_task = None
        unregister_task = None
        lease = None
        lock_held = True

        try:
            if first_operation == "acquire":
                acquisition_task = asyncio.create_task(
                    orchestrator.acquire()
                )

                await asyncio.wait_for(
                    observed_lock.waiters[0].wait(),
                    timeout=2,
                )

                unregister_task = asyncio.create_task(
                    manager.unregister_worker("worker-a")
                )
            else:
                unregister_task = asyncio.create_task(
                    manager.unregister_worker("worker-a")
                )

                await asyncio.wait_for(
                    observed_lock.waiters[0].wait(),
                    timeout=2,
                )

                acquisition_task = asyncio.create_task(
                    orchestrator.acquire()
                )

            await asyncio.wait_for(
                observed_lock.waiters[1].wait(),
                timeout=2,
            )

            observed_lock.release()
            lock_held = False

            if first_operation == "acquire":
                lease = await asyncio.wait_for(
                    acquisition_task,
                    timeout=2,
                )

                with pytest.raises(RuntimeError, match="requisicao"):
                    await asyncio.wait_for(
                        unregister_task,
                        timeout=2,
                    )

                record = orchestrator.registry.get("worker-a")

                assert record.health_status == "HEALTHY"
                assert record.active_requests == 1
                assert not provider.closed

                await lease.release()
                lease = None

                await manager.unregister_worker("worker-a")

                assert provider.closed
                assert manager.list_workers() == ()

            else:
                await asyncio.wait_for(
                    unregister_task,
                    timeout=2,
                )

                with pytest.raises(NoAvailableWorker):
                    await asyncio.wait_for(
                        acquisition_task,
                        timeout=2,
                    )

                assert provider.closed
                assert manager.list_workers() == ()

        finally:
            if lock_held:
                observed_lock.release()

            if lease is not None and not lease._released:
                await lease.release()

            tasks: list[asyncio.Task[object]] = [
                task
                for task in (acquisition_task, unregister_task)
                if task is not None
            ]

            for task in tasks:
                if not task.done():
                    task.cancel()

            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

            if manager.list_workers():
                await manager.shutdown()

    asyncio.run(scenario())

def test_late_health_update_cannot_restore_worker_during_stop():
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()

        close_entered = asyncio.Event()
        allow_close = asyncio.Event()

        original_close = provider.aclose

        async def blocked_close():
            close_entered.set()
            await allow_close.wait()
            await original_close()

        provider.aclose = blocked_close

        await manager.register_worker("worker-health-race", provider)

        unregister_task = asyncio.create_task(
            manager.unregister_worker("worker-health-race")
        )

        try:
            await asyncio.wait_for(close_entered.wait(), timeout=3)

            runtime = manager.get_worker("worker-health-race")
            record = orchestrator.registry.get("worker-health-race")

            assert runtime.state == WorkerRuntimeState.STOPPING
            assert record.health_status == "UNHEALTHY"

            # Simulate a health check started before STOPPING,
            # whose callback arrives only after shutdown begins.
            await manager._on_health_update(
                "worker-health-race",
                {"status": "HEALTHY"},
            )

            assert record.health_status == "UNHEALTHY"

            with pytest.raises(NoAvailableWorker):
                await orchestrator.acquire()

        finally:
            allow_close.set()
            await asyncio.wait_for(unregister_task, timeout=3)

        assert provider.closed is True
        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()

    asyncio.run(scenario())

def test_late_health_update_cannot_restore_worker_during_shutdown():
    async def scenario():
        manager, orchestrator = create_manager()
        provider_a = TrackingProvider()
        provider_b = TrackingProvider()

        close_entered = asyncio.Event()
        allow_close = asyncio.Event()

        original_close = provider_a.aclose

        async def blocked_close():
            close_entered.set()
            await allow_close.wait()
            await original_close()

        provider_a.aclose = blocked_close

        await manager.register_worker("worker-shutdown-a", provider_a)
        await manager.register_worker("worker-shutdown-b", provider_b)

        shutdown_task = asyncio.create_task(manager.shutdown())

        try:
            await asyncio.wait_for(close_entered.wait(), timeout=3)

            runtime_a = manager.get_worker("worker-shutdown-a")
            record_a = orchestrator.registry.get("worker-shutdown-a")
            record_b = orchestrator.registry.get("worker-shutdown-b")

            assert runtime_a.state == WorkerRuntimeState.STOPPING
            assert record_a.health_status == "UNHEALTHY"
            assert record_b.health_status == "UNHEALTHY"

            await manager._on_health_update(
                "worker-shutdown-b",
                {"status": "HEALTHY"},
            )

            assert record_b.health_status == "UNHEALTHY"

            with pytest.raises(NoAvailableWorker):
                await orchestrator.acquire()

        finally:
            allow_close.set()
            await asyncio.wait_for(shutdown_task, timeout=3)

        assert provider_a.closed is True
        assert provider_b.closed is True
        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()

    asyncio.run(scenario())

def test_shutdown_recovers_after_provider_close_failure():
    async def scenario():
        class FailOnceCloseProvider(TrackingProvider):
            def __init__(self):
                super().__init__()
                self.close_calls = 0

            async def aclose(self):
                self.close_calls += 1

                if self.close_calls == 1:
                    raise RuntimeError("simulated provider close failure")

                self.closed = True

        manager, orchestrator = create_manager()

        provider_a = FailOnceCloseProvider()
        provider_b = TrackingProvider()

        await manager.register_worker("worker-a", provider_a)
        await manager.register_worker("worker-b", provider_b)

        runtime_a = manager.get_worker("worker-a")

        with pytest.raises(RuntimeError, match="worker-a"):
            await manager.shutdown()

        # A close failure must preserve the worker for recovery.
        assert manager.get_worker("worker-a") is runtime_a
        assert provider_a.close_calls == 1
        assert provider_a.closed is False
        assert runtime_a.state == WorkerRuntimeState.FAILED

        # The first provider's failure must not prevent the second shutdown.
        assert provider_b.closed is True
        with pytest.raises(KeyError):
            manager.get_worker("worker-b")

        remaining_workers = manager.list_workers()
        assert len(remaining_workers) == 1
        assert remaining_workers[0] is runtime_a
        assert "worker-a" in manager._stopping_workers

        assert {
            record.worker_id
            for record in orchestrator.registry.list_workers()
        } == {"worker-a"}

        # The second attempt must recover the provider and clear registrations.
        await manager.shutdown()

        assert provider_a.close_calls == 2
        assert provider_a.closed is True
        assert manager.list_workers() == ()
        assert manager._runtimes == {}
        assert manager._reserved_providers == {}
        assert manager._worker_locks == {}
        assert manager._stopping_workers == set()
        assert manager._active_operations == 0
        assert orchestrator.registry.list_workers() == ()

    asyncio.run(scenario())

def test_shutdown_does_not_restore_deployments_after_worker_was_removed(
    monkeypatch,
):
    async def scenario():
        manager, orchestrator, model_registry = create_manager_with_models()
        provider = TrackingProvider()

        deployment = ModelDeployment(
            model_id="arcspot-chat",
            worker_id="worker-a",
            model_name="qwen2.5:0.5b",
            capabilities=ModelCapabilities(streaming=True),
        )

        await manager.register_worker(
            "worker-a",
            provider,
            model_deployments=(deployment,),
        )

        original_unregister = orchestrator.unregister_worker

        async def remove_then_fail(worker_id):
            await original_unregister(worker_id)
            raise RuntimeError("simulated failure after worker removal")

        monkeypatch.setattr(
            orchestrator,
            "unregister_worker",
            remove_then_fail,
        )

        await manager.shutdown()

        assert orchestrator.registry.list_workers() == ()
        assert model_registry.list_deployments() == ()
        assert manager.list_workers() == ()
        assert manager._runtimes == {}
        assert manager._reserved_providers == {}
        assert manager._worker_locks == {}
        assert manager._stopping_workers == set()
        assert provider.closed is True

    asyncio.run(scenario())


def test_unregister_does_not_restore_deployments_after_worker_was_removed(
    monkeypatch,
):
    async def scenario():
        manager, orchestrator, model_registry = create_manager_with_models()
        provider = TrackingProvider()

        deployment = ModelDeployment(
            model_id="arcspot-chat",
            worker_id="worker-a",
            model_name="qwen2.5:0.5b",
            capabilities=ModelCapabilities(streaming=True),
        )

        await manager.register_worker(
            "worker-a",
            provider,
            model_deployments=(deployment,),
        )

        original_unregister = orchestrator.unregister_worker

        async def remove_then_fail(worker_id):
            await original_unregister(worker_id)
            raise RuntimeError("simulated failure after worker removal")

        monkeypatch.setattr(
            orchestrator,
            "unregister_worker",
            remove_then_fail,
        )

        with pytest.raises(
            RuntimeError,
            match="simulated failure after worker removal",
        ):
            await manager.unregister_worker("worker-a")

        assert orchestrator.registry.list_workers() == ()
        assert model_registry.list_deployments() == ()
        assert manager.list_workers() == ()
        assert provider.closed is True

    asyncio.run(scenario())


def test_unregister_preserves_original_error_when_deployment_restore_fails(monkeypatch, caplog):
    async def scenario():
        manager, orchestrator, model_registry = create_manager_with_models()
        provider = TrackingProvider()

        deployment = ModelDeployment(
            model_id="arcspot-chat",
            worker_id="worker-a",
            model_name="qwen2.5:0.5b",
            capabilities=ModelCapabilities(streaming=True),
        )

        await manager.register_worker(
            "worker-a",
            provider,
            model_deployments=(deployment,),
        )

        original_register = model_registry.register_deployments
        original_unregister = orchestrator.unregister_worker

        def fail_restore(deployments):
            raise RuntimeError("simulated deployment restoration failure")

        async def fail_orchestration_removal(worker_id):
            raise RuntimeError("original orchestration failure")

        monkeypatch.setattr(
            model_registry,
            "register_deployments",
            fail_restore,
        )
        monkeypatch.setattr(
            orchestrator,
            "unregister_worker",
            fail_orchestration_removal,
        )

        try:
            with pytest.raises(
                RuntimeError,
                match="original orchestration failure",
            ):
                await manager.unregister_worker("worker-a")

            assert model_registry.list_deployments() == ()
            assert orchestrator.registry.get("worker-a").health_status == (
                "UNHEALTHY"
            )
            assert manager.get_worker("worker-a").state == (
                WorkerRuntimeState.STOPPED
            )
            assert provider.closed is True

        finally:
            monkeypatch.setattr(
                model_registry,
                "register_deployments",
                original_register,
            )
            monkeypatch.setattr(
                orchestrator,
                "unregister_worker",
                original_unregister,
            )

            if manager.list_workers():
                await manager.shutdown()

        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()
        assert model_registry.list_deployments() == ()

    asyncio.run(scenario())

    records = [r for r in caplog.records if r.name == "app.worker_manager" and r.levelname == "ERROR"]
    assert len(records) == 1
    assert all(r.exc_info is None for r in records)
    assert all("RuntimeError" in r.getMessage() for r in records)
    assert all("worker-a" in r.getMessage() for r in records)
    assert "simulated deployment restoration failure" not in caplog.text
    assert "original orchestration failure" not in caplog.text


def test_begin_worker_draining_releases_new_barrier_when_health_update_fails(
    monkeypatch,
):
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()
        worker_id = "worker-draining-new-barrier-failure"

        runtime = await manager.register_worker(worker_id, provider)
        original_set_health = orchestrator.set_health_status

        async def failing_health_update(target_worker_id, status):
            if target_worker_id == worker_id and status == "UNHEALTHY":
                raise RuntimeError("simulated draining health failure")

            await original_set_health(target_worker_id, status)

        monkeypatch.setattr(
            orchestrator,
            "set_health_status",
            failing_health_update,
        )

        with pytest.raises(
            RuntimeError,
            match="simulated draining health failure",
        ):
            await manager.begin_worker_draining(worker_id)

        assert worker_id not in manager._stopping_workers
        assert manager.get_worker(worker_id) is runtime
        assert orchestrator.registry.get(worker_id).health_status == "HEALTHY"

        monkeypatch.setattr(
            orchestrator,
            "set_health_status",
            original_set_health,
        )

        await manager.shutdown()

    asyncio.run(scenario())


def test_begin_worker_draining_preserves_existing_barrier_when_health_update_fails(
    monkeypatch,
):
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()
        worker_id = "worker-draining-existing-barrier-failure"

        runtime = await manager.register_worker(worker_id, provider)
        manager._stopping_workers.add(worker_id)

        original_set_health = orchestrator.set_health_status

        async def failing_health_update(target_worker_id, status):
            if target_worker_id == worker_id and status == "UNHEALTHY":
                raise RuntimeError("simulated draining health failure")

            await original_set_health(target_worker_id, status)

        monkeypatch.setattr(
            orchestrator,
            "set_health_status",
            failing_health_update,
        )

        with pytest.raises(
            RuntimeError,
            match="simulated draining health failure",
        ):
            await manager.begin_worker_draining(worker_id)

        assert worker_id in manager._stopping_workers
        assert manager.get_worker(worker_id) is runtime
        assert orchestrator.registry.get(worker_id).health_status == "HEALTHY"

        monkeypatch.setattr(
            orchestrator,
            "set_health_status",
            original_set_health,
        )

        await manager.shutdown()

    asyncio.run(scenario())


def test_begin_worker_draining_rejects_unknown_worker_without_mutation():
    async def scenario():
        manager, orchestrator = create_manager()

        with pytest.raises(KeyError, match="nao encontrado"):
            await manager.begin_worker_draining("missing-worker")

        assert manager.list_workers() == ()
        assert manager._stopping_workers == set()
        assert manager._active_operations == 0
        assert orchestrator.registry.list_workers() == ()

        await manager.shutdown()

    asyncio.run(scenario())


def test_begin_worker_draining_is_rejected_after_shutdown():
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()

        worker_id = "worker-draining-after-shutdown"
        await manager.register_worker(worker_id, provider)

        await manager.shutdown()

        with pytest.raises(RuntimeError, match="encerrando"):
            await manager.begin_worker_draining(worker_id)

        assert manager._shutdown_complete is True
        assert manager._shutting_down is True
        assert manager._stopping_workers == set()
        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()
        assert provider.closed is True

    asyncio.run(scenario())


def test_unregister_preserves_existing_stopping_barrier_when_health_update_fails(
    monkeypatch,
):
    async def scenario():
        manager, orchestrator = create_manager()
        provider = TrackingProvider()

        worker_id = "worker-unregister-existing-barrier-failure"
        runtime = await manager.register_worker(worker_id, provider)

        manager._stopping_workers.add(worker_id)
        original_set_health = orchestrator.set_health_status

        async def failing_health_update(target_worker_id, status):
            if target_worker_id == worker_id and status == "UNHEALTHY":
                raise RuntimeError("simulated existing barrier health failure")

            await original_set_health(target_worker_id, status)

        monkeypatch.setattr(
            orchestrator,
            "set_health_status",
            failing_health_update,
        )

        try:
            with pytest.raises(
                RuntimeError,
                match="simulated existing barrier health failure",
            ):
                await manager.unregister_worker(worker_id)

            assert worker_id in manager._stopping_workers
            assert manager.get_worker(worker_id) is runtime
            assert runtime.state == WorkerRuntimeState.RUNNING
            assert orchestrator.registry.get(worker_id).health_status == "HEALTHY"
            assert manager._active_operations == 0
            assert provider.closed is False

        finally:
            monkeypatch.setattr(
                orchestrator,
                "set_health_status",
                original_set_health,
            )

            if manager.list_workers():
                await manager.shutdown()

        assert manager.list_workers() == ()
        assert manager._stopping_workers == set()
        assert orchestrator.registry.list_workers() == ()
        assert provider.closed is True

    asyncio.run(scenario())



def test_shutdown_recovers_after_cancellation_between_workers():
    async def scenario():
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

        manager, orchestrator, model_registry = create_manager_with_models()

        provider_a = TrackingProvider()
        provider_b = BlockingCloseProvider()

        deployment_a = ModelDeployment(
            model_id="arcspot-worker-a",
            worker_id="worker-a",
            model_name="qwen2.5:0.5b",
            capabilities=ModelCapabilities(streaming=True),
        )
        deployment_b = ModelDeployment(
            model_id="arcspot-worker-b",
            worker_id="worker-b",
            model_name="qwen2.5:0.5b",
            capabilities=ModelCapabilities(streaming=True),
        )

        await manager.register_worker(
            "worker-a",
            provider_a,
            model_deployments=(deployment_a,),
        )
        await manager.register_worker(
            "worker-b",
            provider_b,
            model_deployments=(deployment_b,),
        )

        shutdown_task = asyncio.create_task(manager.shutdown())

        try:
            await asyncio.wait_for(
                provider_b.close_started.wait(),
                timeout=2,
            )

            # The first worker has already been fully removed.
            assert provider_a.closed is True
            assert manager.list_workers() == (manager.get_worker("worker-b"),)
            assert manager._runtimes.keys() == {"worker-b"}

            with pytest.raises(KeyError):
                orchestrator.registry.get("worker-a")

            assert model_registry.list_deployments() == (deployment_b,)

            # The second worker is still closing.
            runtime_b = manager.get_worker("worker-b")
            assert runtime_b.state == WorkerRuntimeState.STOPPING
            assert provider_b.closed is False
            assert provider_b.close_calls == 1
            assert "worker-b" in manager._stopping_workers

            shutdown_task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(shutdown_task, timeout=2)

            # Cancellation must not undo completed progress.
            assert manager.list_workers() == (manager.get_worker("worker-b"),)
            assert manager.get_worker("worker-b") is runtime_b
            assert manager._shutting_down is False
            assert manager._shutdown_complete is False
            assert manager._active_operations == 0

            with pytest.raises(KeyError):
                orchestrator.registry.get("worker-a")

            assert model_registry.list_deployments() == (deployment_b,)

            # Unblock pending closure and retry.
            provider_b.allow_close.set()

            await asyncio.wait_for(manager.shutdown(), timeout=2)

            assert provider_a.closed is True
            assert provider_b.closed is True
            assert provider_b.close_calls == 1

            assert manager.list_workers() == ()
            assert manager._runtimes == {}
            assert manager._reserved_providers == {}
            assert manager._worker_locks == {}
            assert manager._stopping_workers == set()
            assert manager._active_operations == 0
            assert manager._shutting_down is True
            assert manager._shutdown_complete is True

            assert orchestrator.registry.list_workers() == ()
            assert model_registry.list_deployments() == ()

        finally:
            provider_b.allow_close.set()

            if not shutdown_task.done():
                shutdown_task.cancel()

            await asyncio.gather(
                shutdown_task,
                return_exceptions=True,
            )

            if manager.list_workers():
                await manager.shutdown()

    asyncio.run(scenario())

def test_shutdown_cancellation_after_record_removal_cleans_runtime(monkeypatch):
    async def scenario():
        manager, orchestrator, model_registry = create_manager_with_models()
        provider = TrackingProvider()

        deployment = ModelDeployment(
            model_id="arcspot-chat",
            worker_id="worker-a",
            model_name="qwen2.5:0.5b",
            capabilities=ModelCapabilities(streaming=True),
        )

        await manager.register_worker(
            "worker-a",
            provider,
            model_deployments=(deployment,),
        )

        original_unregister = manager._unregister_worker_records
        records_removed = asyncio.Event()
        allow_return = asyncio.Event()

        async def pause_after_records_removed(worker_id):
            await original_unregister(worker_id)
            records_removed.set()
            await allow_return.wait()

        monkeypatch.setattr(
            manager,
            "_unregister_worker_records",
            pause_after_records_removed,
        )

        shutdown_task = asyncio.create_task(manager.shutdown())

        try:
            await asyncio.wait_for(records_removed.wait(), timeout=2)

            assert orchestrator.registry.list_workers() == ()
            assert model_registry.list_deployments() == ()

            shutdown_task.cancel()
            allow_return.set()

            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(shutdown_task, timeout=2)

            assert manager.list_workers() == ()
            assert manager._runtimes == {}
            assert manager._reserved_providers == {}
            assert manager._worker_locks == {}
            assert manager._stopping_workers == set()
            assert manager._shutting_down is False
            assert manager._shutdown_complete is False
            assert manager._active_operations == 0
            assert provider.closed is True

            await asyncio.wait_for(manager.shutdown(), timeout=2)

            assert manager._shutdown_complete is True
            assert manager.list_workers() == ()
            assert orchestrator.registry.list_workers() == ()
            assert model_registry.list_deployments() == ()

        finally:
            allow_return.set()

            if not shutdown_task.done():
                shutdown_task.cancel()

            await asyncio.gather(
                shutdown_task,
                return_exceptions=True,
            )

            if manager.list_workers():
                await manager.shutdown()

    asyncio.run(scenario())



def test_finish_operation_releases_counter_after_repeated_cancellation():
    async def scenario():
        manager, _ = create_manager()
        manager._active_operations = 1

        condition_held = asyncio.Event()
        release_condition = asyncio.Event()
        finish_started = asyncio.Event()

        original_finish = manager._finish_operation

        async def observed_finish():
            finish_started.set()
            await original_finish()

        manager._finish_operation = observed_finish

        async def hold_condition():
            async with manager._condition:
                condition_held.set()
                await release_condition.wait()

        async def active_operation():
            try:
                await asyncio.Event().wait()
            finally:
                await manager._finish_operation()

        holder_task = asyncio.create_task(hold_condition())
        operation_task = None

        try:
            await asyncio.wait_for(condition_held.wait(), timeout=2)

            operation_task = asyncio.create_task(active_operation())
            await asyncio.sleep(0)

            operation_task.cancel()
            await asyncio.wait_for(finish_started.wait(), timeout=2)

            # Allow finalization to block on the Condition.
            await asyncio.sleep(0)
            assert not operation_task.done()

            operation_task.cancel()

            # Release the Condition so the shielded task can finish.
            release_condition.set()
            await asyncio.wait_for(holder_task, timeout=2)

            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(operation_task, timeout=2)

            assert manager._active_operations == 0

        finally:
            release_condition.set()

            if not holder_task.done():
                await asyncio.gather(holder_task, return_exceptions=True)

            if operation_task is not None and not operation_task.done():
                operation_task.cancel()
                await asyncio.gather(operation_task, return_exceptions=True)

    asyncio.run(scenario())


def test_shutdown_releases_barrier_after_repeated_cancellation_in_finalizer():
    async def scenario():
        manager, _ = create_manager()
        manager._active_operations = 1

        shutdown_waiting = asyncio.Event()
        finalizer_waiting = asyncio.Event()
        release_finalizer = asyncio.Event()

        original_wait_for = manager._condition.wait_for
        original_acquire = manager._condition.acquire
        shutdown_task = None
        shutdown_acquire_calls = 0

        async def observed_wait_for(predicate):
            shutdown_waiting.set()
            return await original_wait_for(predicate)

        async def observed_acquire():
            nonlocal shutdown_acquire_calls

            shutdown_acquire_calls += 1

            # The third acquisition corresponds to the shutdown finally block:
            # 1. initial entry into the Condition;
            # 2. reacquisition after the first cancellation;
            # 3. entry into the Condition during finalization.
            if shutdown_acquire_calls == 3:
                finalizer_waiting.set()
                await release_finalizer.wait()

            return await original_acquire()

        manager._condition.wait_for = observed_wait_for
        manager._condition.acquire = observed_acquire

        try:
            shutdown_task = asyncio.create_task(manager.shutdown())

            await asyncio.wait_for(shutdown_waiting.wait(), timeout=2)

            assert manager._shutting_down
            assert not shutdown_task.done()

            # First cancellation: interrupt the wait for active operations.
            shutdown_task.cancel()

            # Wait for finalization to block while reacquiring the Condition.
            await asyncio.wait_for(finalizer_waiting.wait(), timeout=2)

            assert not shutdown_task.done()
            assert manager._shutting_down

            # Second cancellation: try to interrupt the finally block itself.
            shutdown_task.cancel()
            release_finalizer.set()

            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(shutdown_task, timeout=2)

            assert manager._shutting_down is False

        finally:
            release_finalizer.set()

            if shutdown_task is not None and not shutdown_task.done():
                shutdown_task.cancel()
                await asyncio.gather(shutdown_task, return_exceptions=True)

            manager._condition.wait_for = original_wait_for
            manager._condition.acquire = original_acquire

            async with manager._condition:
                manager._active_operations = 0
                manager._shutting_down = False
                manager._condition.notify_all()

    asyncio.run(scenario())



# ============================================================
# TOKEN-AWARE WORKER MANAGEMENT
# ============================================================

@pytest.mark.asyncio
async def test_manager_propagates_token_capacity():
    manager, orchestrator = create_manager()
    provider = TrackingProvider()

    try:
        runtime = await manager.register_worker(
            "token-worker",
            provider,
            max_concurrency=4,
            token_capacity=2048,
        )

        record = orchestrator.registry.get("token-worker")

        assert manager.get_worker("token-worker") is runtime
        assert record.token_capacity == 2048
        assert record.token_budget.capacity == 2048
        assert record.token_budget.reserved == 0
        assert record.token_budget.available == 2048
        assert record.max_concurrency == 4
    finally:
        await manager.shutdown()

    assert provider.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "capacity",
    [0, -1, True, False, 1.5, "2048", [], {}],
)
async def test_manager_rejects_invalid_token_capacity(capacity):
    manager, orchestrator = create_manager()
    provider = TrackingProvider()
    accepted = []

    try:
        with pytest.raises(ValueError, match="token_capacity"):
            await manager.register_worker(
                "invalid-token-worker",
                provider,
                token_capacity=capacity,
                on_provider_accepted=accepted.append,
            )

        assert manager._runtimes == {}
        assert manager._reserved_providers == {}
        assert manager._worker_locks == {}
        assert manager._active_operations == 0
        assert orchestrator.registry.list_workers() == ()
        assert accepted == []
        assert provider.closed is False
    finally:
        await manager.shutdown()
        await provider.aclose()


@pytest.mark.asyncio
async def test_manager_preserves_unbudgeted_workers():
    manager, orchestrator = create_manager()

    try:
        await manager.register_worker(
            "legacy-token-worker",
            TrackingProvider(),
        )

        record = orchestrator.registry.get("legacy-token-worker")

        assert record.token_capacity is None
        assert record.token_budget is None
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_manager_worker_token_budgets_are_independent():
    manager, orchestrator = create_manager()
    leases = []

    try:
        await manager.register_worker(
            "token-worker-a",
            TrackingProvider(),
            max_concurrency=4,
            token_capacity=2048,
        )

        await manager.register_worker(
            "token-worker-b",
            TrackingProvider(),
            max_concurrency=4,
            token_capacity=4096,
        )

        await orchestrator.set_health_status(
            "token-worker-a", "HEALTHY"
        )

        await orchestrator.set_health_status(
            "token-worker-b", "HEALTHY"
        )

        first = orchestrator.registry.get("token-worker-a")
        second = orchestrator.registry.get("token-worker-b")

        assert first.token_budget is not second.token_budget

        leases.append(await orchestrator.acquire(
            eligible_worker_ids={"token-worker-a"},
            token_count=700,
        ))

        leases.append(await orchestrator.acquire(
            eligible_worker_ids={"token-worker-b"},
            token_count=1500,
        ))

        assert first.token_budget.reserved == 700
        assert first.token_budget.available == 1348

        assert second.token_budget.reserved == 1500
        assert second.token_budget.available == 2596

        await leases[0].release()

        assert first.token_budget.reserved == 0
        assert second.token_budget.reserved == 1500
    finally:
        for lease in leases:
            await lease.release()

        await manager.shutdown()


@pytest.mark.asyncio
async def test_manager_token_budget_registration_rollback():
    manager, orchestrator = create_manager()
    provider = TrackingProvider()

    def failing_callback(runtime):
        raise RuntimeError("Token worker acceptance failed")

    try:
        with pytest.raises(
            RuntimeError,
            match="Token worker acceptance failed",
        ):
            await manager.register_worker(
                "token-rollback-worker",
                provider,
                token_capacity=2048,
                on_provider_accepted=failing_callback,
            )

        assert manager._runtimes == {}
        assert manager._reserved_providers == {}
        assert manager._worker_locks == {}
        assert manager._active_operations == 0
        assert orchestrator.registry.list_workers() == ()
        assert provider.closed is False

        await manager.register_worker(
            "token-rollback-worker",
            provider,
            token_capacity=4096,
        )

        record = orchestrator.registry.get(
            "token-rollback-worker"
        )

        assert record.token_budget.capacity == 4096
        assert record.token_budget.reserved == 0
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_manager_registered_token_worker_protects_active_reservation():
    manager, orchestrator = create_manager()
    lease = None

    try:
        await manager.register_worker(
            "token-active-worker",
            TrackingProvider(),
            max_concurrency=4,
            token_capacity=2048,
        )

        await orchestrator.set_health_status(
            "token-active-worker", "HEALTHY"
        )

        lease = await orchestrator.acquire(
            eligible_worker_ids={"token-active-worker"},
            token_count=700,
        )

        record = orchestrator.registry.get("token-active-worker")

        with pytest.raises(RuntimeError):
            await orchestrator.unregister_worker(
                "token-active-worker"
            )

        assert record.active_requests == 1
        assert record.token_budget.reserved == 700

        assert orchestrator.registry.get(
            "token-active-worker"
        ) is record

        await lease.release()

        assert record.active_requests == 0
        assert record.token_budget.reserved == 0

        removed = await manager.unregister_worker(
            "token-active-worker"
        )

        assert removed is True
        assert orchestrator.registry.list_workers() == ()
    finally:
        if lease is not None:
            await lease.release()

        await manager.shutdown()
