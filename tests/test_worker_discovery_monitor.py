import asyncio

import pytest

from app.orchestration import InferenceOrchestrator, WorkerRegistry
from app.providers.mock import MockProvider
from app.worker_discovery import (
    WorkerDiscovery,
    WorkerNotRegistered,
)
from app.worker_discovery_monitor import WorkerDiscoveryReconciler
from app.worker_manager import WorkerManager


class FakeClock:
    def __init__(self, initial=100.0):
        self.current = initial

    def __call__(self):
        return self.current

    def advance(self, seconds):
        self.current += seconds


class TrackingProvider(MockProvider):
    def __init__(self):
        super().__init__()
        self.closed = False

    async def aclose(self):
        self.closed = True


def create_components(clock):
    registry = WorkerRegistry()
    orchestrator = InferenceOrchestrator(registry)
    manager = WorkerManager(orchestrator)
    discovery = WorkerDiscovery(
        default_lease_ttl_seconds=5,
        clock=clock,
    )
    reconciler = WorkerDiscoveryReconciler(
        discovery=discovery,
        manager=manager,
        interval_seconds=0.1,
    )

    return manager, orchestrator, discovery, reconciler


async def register_remote(manager, discovery, worker_id="remote-a"):
    provider = TrackingProvider()

    await manager.register_worker(
        worker_id,
        provider,
        max_concurrency=2,
    )

    registration = await discovery.register(
        worker_id=worker_id,
        provider="llama_cpp",
        endpoint="http://localhost:9931/v1",
        max_concurrency=2,
        lease_ttl_seconds=5,
    )

    return provider, registration


def test_expired_idle_worker_is_safely_removed():
    async def scenario():
        clock = FakeClock()
        manager, orchestrator, discovery, reconciler = (
            create_components(clock)
        )

        provider, registration = await register_remote(
            manager,
            discovery,
        )

        clock.advance(6)

        result = await reconciler.reconcile_once()

        assert result == {
            "expired": 1,
            "removed": ["remote-a"],
            "draining": [],
            "failed": [],
        }

        assert provider.closed
        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()

        with pytest.raises(WorkerNotRegistered):
            await discovery.get("remote-a")

    asyncio.run(scenario())


def test_expired_worker_with_active_request_is_drained_before_removal():
    async def scenario():
        clock = FakeClock()
        manager, orchestrator, discovery, reconciler = (
            create_components(clock)
        )

        provider, registration = await register_remote(
            manager,
            discovery,
        )

        lease = await orchestrator.acquire()
        assert lease.worker.worker_id == "remote-a"

        clock.advance(6)

        first_result = await reconciler.reconcile_once()

        assert first_result == {
            "expired": 1,
            "removed": [],
            "draining": ["remote-a"],
            "failed": [],
        }

        record = orchestrator.registry.get("remote-a")

        assert record.health_status == "UNHEALTHY"
        assert record.active_requests == 1
        assert not provider.closed
        assert manager.get_worker("remote-a") is not None

        # O worker isolado não pode receber novas requisições.
        from app.orchestration import NoAvailableWorker

        with pytest.raises(NoAvailableWorker):
            await orchestrator.acquire()

        # Após liberar a requisição, a próxima reconciliação remove o worker.
        await lease.release()

        second_result = await reconciler.reconcile_once()

        assert second_result == {
            "expired": 1,
            "removed": ["remote-a"],
            "draining": [],
            "failed": [],
        }

        assert provider.closed
        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()

        with pytest.raises(WorkerNotRegistered):
            await discovery.get("remote-a")

    asyncio.run(scenario())


def test_failed_provider_shutdown_keeps_worker_registered_and_unhealthy():
    async def scenario():
        clock = FakeClock()
        manager, orchestrator, discovery, reconciler = (
            create_components(clock)
        )

        provider, registration = await register_remote(
            manager,
            discovery,
        )

        async def failing_close():
            raise RuntimeError("simulated close failure")

        provider.aclose = failing_close

        clock.advance(6)

        result = await reconciler.reconcile_once()

        assert result["removed"] == []
        assert result["failed"] == ["remote-a"]

        record = orchestrator.registry.get("remote-a")
        assert record.health_status == "UNHEALTHY"
        assert manager.get_worker("remote-a") is not None

        # O registro permanece para permitir diagnóstico e nova tentativa.
        current = await discovery.get("remote-a")
        assert current["expired"] is True

    asyncio.run(scenario())


def test_reconciler_start_and_stop_are_idempotent():
    async def scenario():
        clock = FakeClock()
        manager, _, _, reconciler = create_components(clock)

        await reconciler.start()
        first_task = reconciler._task

        await reconciler.start()
        assert reconciler._task is first_task

        await reconciler.stop()
        assert reconciler._task is None

        await reconciler.stop()

        await manager.shutdown()

    asyncio.run(scenario())


def test_invalid_reconciliation_interval_is_rejected():
    registry = WorkerRegistry()
    manager = WorkerManager(InferenceOrchestrator(registry))
    discovery = WorkerDiscovery()

    with pytest.raises(ValueError):
        WorkerDiscoveryReconciler(
            discovery,
            manager,
            interval_seconds=0,
        )

# ============================================================
# TESTES ADICIONAIS — WORKER DISCOVERY RECONCILER
# ============================================================

def test_expired_registration_without_runtime_is_reported_as_failed():
    async def scenario():
        clock = FakeClock()
        manager, _, discovery, reconciler = create_components(clock)

        await discovery.register(
            worker_id="orphan-worker",
            provider="llama_cpp",
            endpoint="http://localhost:9931/v1",
            max_concurrency=2,
            lease_ttl_seconds=5,
        )

        clock.advance(6)

        result = await reconciler.reconcile_once()

        assert result == {
            "expired": 1,
            "removed": [],
            "draining": [],
            "failed": ["orphan-worker"],
        }

        assert manager.list_workers() == ()

    asyncio.run(scenario())


def test_reconciler_defers_cancellation_until_cleanup_finishes():
    async def scenario():
        clock = FakeClock()
        manager, _, discovery, reconciler = create_components(clock)

        provider, registration = await register_remote(
            manager,
            discovery,
            "cancel-success-worker",
        )

        clock.advance(6)

        removal_started = asyncio.Event()
        allow_removal = asyncio.Event()
        original_unregister = discovery.unregister

        async def blocked_unregister(worker_id, generation):
            removal_started.set()
            await allow_removal.wait()
            return await original_unregister(worker_id, generation)

        discovery.unregister = blocked_unregister

        task = asyncio.create_task(reconciler.reconcile_once())

        await asyncio.wait_for(removal_started.wait(), timeout=2)

        task.cancel()
        await asyncio.sleep(0)

        assert not task.done()

        allow_removal.set()

        with pytest.raises(asyncio.CancelledError):
            await task

        assert provider.closed
        assert manager.list_workers() == ()

        with pytest.raises(WorkerNotRegistered):
            await discovery.get("cancel-success-worker")

    asyncio.run(scenario())


def test_reconciler_logs_cleanup_failure_after_cancellation(caplog):
    async def scenario():
        clock = FakeClock()
        manager, _, discovery, reconciler = create_components(clock)

        await register_remote(
            manager,
            discovery,
            "cancel-failure-worker",
        )

        clock.advance(6)

        removal_started = asyncio.Event()
        allow_failure = asyncio.Event()

        async def failing_unregister(worker_id, generation):
            removal_started.set()
            await allow_failure.wait()
            raise RuntimeError("simulated discovery removal failure")

        discovery.unregister = failing_unregister

        task = asyncio.create_task(reconciler.reconcile_once())

        await asyncio.wait_for(removal_started.wait(), timeout=2)

        task.cancel()
        await asyncio.sleep(0)

        allow_failure.set()

        with pytest.raises(asyncio.CancelledError):
            await task

        assert manager.list_workers() == ()

        # O runtime foi encerrado, mas a descoberta permaneceu
        # registrada porque a remoção falhou.
        current = await discovery.get("cancel-failure-worker")
        assert current["expired"] is True

        assert "Falha na limpeza protegida" in caplog.text

    asyncio.run(scenario())


def test_reconciler_run_recovers_after_cycle_exception():
    async def scenario():
        clock = FakeClock()
        _, _, _, reconciler = create_components(clock)

        reconciler._stop_event = asyncio.Event()
        calls = 0

        async def failing_then_successful_reconcile():
            nonlocal calls
            calls += 1

            if calls == 1:
                raise RuntimeError("simulated reconciliation failure")

            reconciler._stop_event.set()

        reconciler.reconcile_once = failing_then_successful_reconcile

        await reconciler._run()

        assert calls == 2

    asyncio.run(scenario())


def test_reconciler_run_returns_when_stop_event_is_missing():
    async def scenario():
        clock = FakeClock()
        _, _, _, reconciler = create_components(clock)

        reconciler._stop_event = None

        await reconciler._run()

        assert reconciler._stop_event is None

    asyncio.run(scenario())


def test_reconciler_stop_handles_missing_stop_event():
    async def scenario():
        clock = FakeClock()
        _, _, _, reconciler = create_components(clock)

        task = asyncio.create_task(asyncio.sleep(0))
        await task

        reconciler._task = task
        reconciler._stop_event = None

        await reconciler.stop()

        assert reconciler._task is None
        assert reconciler._stop_event is None

    asyncio.run(scenario())


def test_reconciler_stop_raises_when_task_does_not_finish(monkeypatch):
    async def scenario():
        clock = FakeClock()
        _, _, _, reconciler = create_components(clock)

        blocker = asyncio.Event()
        task = asyncio.create_task(blocker.wait())

        reconciler._task = task
        reconciler._stop_event = asyncio.Event()

        async def fake_wait(tasks, timeout=None, **kwargs):
            return set(), set(tasks)

        with monkeypatch.context() as patch:
            patch.setattr(
                "app.worker_discovery_monitor.asyncio.wait",
                fake_wait,
            )

            with pytest.raises(RuntimeError, match="tempo limite"):
                await reconciler.stop()

        assert reconciler._task is task
        assert not task.done()

        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_reconciler_retries_discovery_cleanup_after_transient_failure():
    async def scenario():
        clock = FakeClock()
        manager, orchestrator, discovery, reconciler = create_components(clock)

        provider, registration = await register_remote(
            manager,
            discovery,
            "retry-cleanup-worker",
        )

        clock.advance(6)

        original_unregister = discovery.unregister
        attempts = 0

        async def fail_once(worker_id, generation):
            nonlocal attempts
            attempts += 1

            if attempts == 1:
                raise RuntimeError("simulated transient discovery failure")

            return await original_unregister(worker_id, generation)

        discovery.unregister = fail_once

        first_result = await reconciler.reconcile_once()

        assert first_result == {
            "expired": 1,
            "removed": [],
            "draining": [],
            "failed": ["retry-cleanup-worker"],
        }

        assert provider.closed
        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()

        current = await discovery.get("retry-cleanup-worker")
        assert current["expired"] is True

        second_result = await reconciler.reconcile_once()

        assert second_result == {
            "expired": 1,
            "removed": ["retry-cleanup-worker"],
            "draining": [],
            "failed": [],
        }

        assert attempts == 2
        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()

        with pytest.raises(WorkerNotRegistered):
            await discovery.get("retry-cleanup-worker")

    asyncio.run(scenario())


def test_old_cleanup_generation_does_not_interfere_with_new_registration():
    async def scenario():
        clock = FakeClock()
        manager, orchestrator, discovery, reconciler = create_components(clock)

        old_provider, old_registration = await register_remote(
            manager,
            discovery,
            "generation-fencing-worker",
        )

        clock.advance(6)

        original_unregister = discovery.unregister
        attempts = 0

        async def fail_once(worker_id, generation):
            nonlocal attempts
            attempts += 1

            if attempts == 1:
                raise RuntimeError("simulated transient discovery failure")

            return await original_unregister(worker_id, generation)

        discovery.unregister = fail_once

        first_result = await reconciler.reconcile_once()

        assert first_result == {
            "expired": 1,
            "removed": [],
            "draining": [],
            "failed": ["generation-fencing-worker"],
        }

        assert old_provider.closed
        assert manager.list_workers() == ()
        assert old_registration["generation"] == (
            reconciler._pending_discovery_cleanup[
                "generation-fencing-worker"
            ]
        )

        # Outro agente conclui a remocao do lease antigo.
        # Isso libera o identificador para uma nova geracao.
        await original_unregister(
            "generation-fencing-worker",
            old_registration["generation"],
        )

        new_provider, new_registration = await register_remote(
            manager,
            discovery,
            "generation-fencing-worker",
        )

        assert new_registration["generation"] != old_registration["generation"]

        current = await discovery.get("generation-fencing-worker")
        assert current["generation"] == new_registration["generation"]
        assert current["expired"] is False

        clock.advance(6)

        second_result = await reconciler.reconcile_once()

        assert second_result == {
            "expired": 1,
            "removed": ["generation-fencing-worker"],
            "draining": [],
            "failed": [],
        }

        assert new_provider.closed
        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()

        assert "generation-fencing-worker" not in (
            reconciler._pending_discovery_cleanup
        )

        assert attempts == 2

        with pytest.raises(WorkerNotRegistered):
            await discovery.get("generation-fencing-worker")

    asyncio.run(scenario())
