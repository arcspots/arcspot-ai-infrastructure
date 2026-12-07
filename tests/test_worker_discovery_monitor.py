import asyncio

import pytest

from app.model_registry import ModelRegistry, UnknownModelError
from app.providers.registry import provider_registry
from app.dynamic_worker_registrar import DynamicWorkerRegistrar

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

        # A late update must not re-enable a worker
        # whose lease has expired and which is waiting to drain.
        await manager._on_health_update(
            "remote-a",
            {"status": "HEALTHY"},
        )

        assert record.health_status == "UNHEALTHY"
        assert manager.get_worker("remote-a") is not None

        # The isolated worker must not receive new requests.
        from app.orchestration import NoAvailableWorker

        with pytest.raises(NoAvailableWorker):
            await orchestrator.acquire()

        # After releasing the request, the next reconciliation removes the worker.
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

        # Keep the registration for diagnostics and retry.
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
# ADDITIONAL TESTS — WORKER DISCOVERY RECONCILER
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

        # First cancellation: cleanup must remain shielded.
        task.cancel()
        await asyncio.sleep(0)

        assert not task.done()

        # Second cancellation while cleanup is still blocked.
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

        # The runtime stopped, but discovery remained
        # registered because removal failed.
        current = await discovery.get("cancel-failure-worker")
        assert current["expired"] is True

        assert "Falha na limpeza protegida" in caplog.text
        assert "simulated discovery removal failure" not in caplog.text
        records = [r for r in caplog.records if "Falha na limpeza protegida" in r.getMessage()]
        assert len(records) == 1
        assert records[0].levelname == "ERROR"
        assert records[0].exc_info is None
        assert "RuntimeError" in records[0].getMessage()

    asyncio.run(scenario())


def test_reconciler_run_recovers_after_cycle_exception(caplog):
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
        assert "simulated reconciliation failure" not in caplog.text
        records = [r for r in caplog.records if "Falha inesperada no ciclo" in r.getMessage()]
        assert len(records) == 1
        assert records[0].levelname == "ERROR"
        assert records[0].exc_info is None
        assert "RuntimeError" in records[0].getMessage()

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



def test_reconciler_stop_recovers_after_cancellation_during_wait(monkeypatch):
    async def scenario():
        clock = FakeClock()
        _, _, _, reconciler = create_components(clock)

        blocker = asyncio.Event()
        task = asyncio.create_task(blocker.wait())
        stop_event = asyncio.Event()

        reconciler._task = task
        reconciler._stop_event = stop_event

        wait_started = asyncio.Event()
        original_wait = asyncio.wait

        async def controlled_wait(tasks, timeout=None, **kwargs):
            wait_started.set()
            return await original_wait(
                tasks,
                timeout=timeout,
                **kwargs,
            )

        with monkeypatch.context() as patch:
            patch.setattr(
                "app.worker_discovery_monitor.asyncio.wait",
                controlled_wait,
            )

            stop_task = asyncio.create_task(reconciler.stop())

            await asyncio.wait_for(wait_started.wait(), timeout=2)

            stop_task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await stop_task

        assert stop_event.is_set()
        assert reconciler._task is task
        assert reconciler._stop_event is stop_event
        assert not task.done()
        assert not task.cancelled()

        blocker.set()

        await reconciler.stop()

        assert task.done()
        assert reconciler._task is None
        assert reconciler._stop_event is None

    asyncio.run(scenario())


def test_reconciler_stop_propagates_task_error_and_clears_state():
    async def scenario():
        clock = FakeClock()
        _, _, _, reconciler = create_components(clock)

        failure = RuntimeError("simulated task failure")

        async def failing_task():
            raise failure

        task = asyncio.create_task(failing_task())
        await asyncio.sleep(0)

        stop_event = asyncio.Event()
        reconciler._task = task
        reconciler._stop_event = stop_event

        with pytest.raises(RuntimeError) as exc_info:
            await reconciler.stop()

        assert exc_info.value is failure
        assert stop_event.is_set()
        assert task.done()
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
        assert "retry-cleanup-worker" not in reconciler._pending_discovery_cleanup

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

        # Another actor finishes removing the old lease.
        # This releases the identifier for a new generation.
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

        # Reconciliation must discard the stale pending entry while
        # the new generation is still active, without touching the new runtime.
        active_result = await reconciler.reconcile_once()

        assert active_result == {
            "expired": 0,
            "removed": [],
            "draining": [],
            "failed": [],
        }
        assert "generation-fencing-worker" not in (
            reconciler._pending_discovery_cleanup
        )
        assert new_provider.closed is False
        assert manager.get_worker("generation-fencing-worker").provider is new_provider
        assert attempts == 1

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

@pytest.mark.parametrize(
    "interval_seconds",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_reconciliation_interval_must_be_finite(interval_seconds):
    registry = WorkerRegistry()
    manager = WorkerManager(InferenceOrchestrator(registry))
    discovery = WorkerDiscovery()

    with pytest.raises(ValueError):
        WorkerDiscoveryReconciler(
            discovery,
            manager,
            interval_seconds=interval_seconds,
        )

@pytest.mark.parametrize(
    "interval_seconds",
    [
        pytest.param(True, id="boolean"),
        pytest.param("5", id="string"),
        pytest.param(None, id="none"),
        pytest.param(10**10000, id="oversized-integer"),
    ],
)
def test_reconciliation_interval_rejects_invalid_types_and_overflow(
    interval_seconds,
):
    registry = WorkerRegistry()
    manager = WorkerManager(InferenceOrchestrator(registry))
    discovery = WorkerDiscovery()

    with pytest.raises(ValueError):
        WorkerDiscoveryReconciler(
            discovery,
            manager,
            interval_seconds=interval_seconds,
        )


def test_reconciler_recovers_runtime_after_registrar_rollback_failure(
    monkeypatch,
):
    async def scenario():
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

        reconciler = WorkerDiscoveryReconciler(
            discovery=discovery,
            manager=manager,
            interval_seconds=0.1,
            registrar=registrar,
        )

        config = {
            "worker_id": "recovery-worker",
            "provider": "llama_cpp",
            "endpoint": "http://127.0.0.1:9931/v1",
            "max_concurrency": 2,
            "lease_ttl_seconds": 5,
            "provider_options": {"model": "test-model"},
            "runtime_options": {},
            "models": [
                {
                    "id": "arcspot-recovery",
                    "model_name": "test-model",
                    "capabilities": {"streaming": True},
                }
            ],
        }

        original_get = discovery.get
        original_unregister = manager.unregister_worker

        async def fail_registration_validation(worker_id):
            raise RuntimeError("simulated post-startup validation failure")

        async def fail_runtime_cleanup(*args, **kwargs):
            raise RuntimeError("simulated rollback cleanup failure")

        monkeypatch.setattr(
            discovery,
            "get",
            fail_registration_validation,
        )
        monkeypatch.setattr(
            manager,
            "unregister_worker",
            fail_runtime_cleanup,
        )

        try:
            with pytest.raises(
                RuntimeError,
                match="post-startup validation failure",
            ) as exc_info:
                await registrar.register(config)

            assert any(
                "simulated rollback cleanup failure" in note
                for note in getattr(exc_info.value, "__notes__", ())
            )

            runtime = manager.get_worker("recovery-worker")
            assert runtime.provider is provider
            assert provider.closed is False
            assert registrar._active == {}
            assert registrar._in_progress == set()

            lease = await original_get("recovery-worker")
            assert lease["expired"] is False

            # Restore the real operations before expiration and reconciliation.
            monkeypatch.setattr(discovery, "get", original_get)
            monkeypatch.setattr(
                manager,
                "unregister_worker",
                original_unregister,
            )

            clock.advance(6)
            result = await reconciler.reconcile_once()

            assert result == {
                "expired": 1,
                "removed": ["recovery-worker"],
                "draining": [],
                "failed": [],
            }

            assert provider.closed is True
            assert manager.list_workers() == ()
            assert orchestrator.registry.list_workers() == ()
            assert await registrar.list_registrations() == ()

            with pytest.raises(UnknownModelError):
                model_registry.resolve("arcspot-recovery")

            with pytest.raises(WorkerNotRegistered):
                await discovery.get("recovery-worker")

        finally:
            monkeypatch.setattr(
                manager,
                "unregister_worker",
                original_unregister,
            )
            monkeypatch.setattr(discovery, "get", original_get)

            if manager.list_workers():
                await manager.shutdown()

    asyncio.run(scenario())


def test_expired_dynamic_worker_is_removed_through_registrar(monkeypatch):
    async def scenario():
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
            "worker_id": "dynamic-worker",
            "provider": "llama_cpp",
            "endpoint": "http://127.0.0.1:9931/v1",
            "max_concurrency": 2,
            "lease_ttl_seconds": 5,
            "provider_options": {"model": "test-model"},
            "runtime_options": {},
            "models": [
                {
                    "id": "arcspot-test",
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

        assert registration.generation
        assert model_registry.resolve("arcspot-test")[0].worker_id == (
            "dynamic-worker"
        )
        assert manager.get_worker("dynamic-worker").provider is provider

        clock.advance(6)

        result = await reconciler.reconcile_once()

        assert result == {
            "expired": 1,
            "removed": ["dynamic-worker"],
            "draining": [],
            "failed": [],
        }

        assert provider.closed is True
        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()
        assert await registrar.list_registrations() == ()

        with pytest.raises(UnknownModelError):
            model_registry.resolve("arcspot-test")

        with pytest.raises(WorkerNotRegistered):
            await discovery.get("dynamic-worker")

    asyncio.run(scenario())



def test_reconciler_recovers_when_orchestrator_removes_worker_then_raises(
    monkeypatch,
):
    async def scenario():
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
            "worker_id": "partial-removal-worker",
            "provider": "llama_cpp",
            "endpoint": "http://127.0.0.1:9931/v1",
            "max_concurrency": 2,
            "lease_ttl_seconds": 5,
            "provider_options": {"model": "test-model"},
            "runtime_options": {},
            "models": [
                {
                    "id": "arcspot-partial-removal",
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

        original_unregister = orchestrator.unregister_worker
        attempts = 0

        async def remove_then_fail(worker_id):
            nonlocal attempts
            attempts += 1
            await original_unregister(worker_id)
            raise RuntimeError("failure after orchestrator removal")

        monkeypatch.setattr(
            orchestrator,
            "unregister_worker",
            remove_then_fail,
        )

        clock.advance(6)

        first_result = await reconciler.reconcile_once()

        assert first_result == {
            "expired": 1,
            "removed": [],
            "draining": [],
            "failed": ["partial-removal-worker"],
        }

        assert attempts == 1
        assert provider.closed is True
        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()

        # The second reconciliation must recover from partial removal,
        # clear dynamic cache and remove only the expected lease.
        second_result = await reconciler.reconcile_once()

        assert second_result == {
            "expired": 1,
            "removed": ["partial-removal-worker"],
            "draining": [],
            "failed": [],
        }

        assert attempts == 1
        assert manager.list_workers() == ()
        assert orchestrator.registry.list_workers() == ()
        assert await registrar.list_registrations() == ()
        assert registrar._active == {}

        with pytest.raises(WorkerNotRegistered):
            await discovery.get("partial-removal-worker")

        await manager.shutdown()

    asyncio.run(scenario())

def test_expired_lease_during_dynamic_startup_is_deferred_and_rolled_back(
    monkeypatch,
):
    async def scenario():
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
            "worker_id": "dynamic-worker",
            "provider": "llama_cpp",
            "endpoint": "http://127.0.0.1:9931/v1",
            "max_concurrency": 2,
            "lease_ttl_seconds": 5,
            "provider_options": {"model": "test-model"},
            "runtime_options": {},
            "models": [
                {
                    "id": "arcspot-test",
                    "model_name": "test-model",
                    "capabilities": {"streaming": True},
                }
            ],
        }

        runtime_ready = asyncio.Event()
        allow_register_return = asyncio.Event()
        original_register_worker = manager.register_worker

        async def delayed_register_worker(worker_id, worker_provider, **kwargs):
            runtime = await original_register_worker(
                worker_id,
                worker_provider,
                **kwargs,
            )
            runtime_ready.set()
            await allow_register_return.wait()
            return runtime

        monkeypatch.setattr(
            manager,
            "register_worker",
            delayed_register_worker,
        )

        reconciler = WorkerDiscoveryReconciler(
            discovery=discovery,
            manager=manager,
            interval_seconds=0.1,
            registrar=registrar,
        )

        registration_task = asyncio.create_task(
            registrar.register(config)
        )

        try:
            await asyncio.wait_for(runtime_ready.wait(), timeout=2)

            assert await registrar.is_registering("dynamic-worker")
            assert manager.get_worker("dynamic-worker").provider is provider
            assert model_registry.resolve("arcspot-test")[0].worker_id == (
                "dynamic-worker"
            )

            clock.advance(6)

            result = await reconciler.reconcile_once()

            assert result == {
                "expired": 1,
                "removed": [],
                "draining": [],
                "failed": [],
            }

            # The reconciler must not remove a runtime whose startup
            # is still being coordinated by the Registrar.
            assert manager.get_worker("dynamic-worker").provider is provider
            assert provider.closed is False
            assert await registrar.is_registering("dynamic-worker")
            assert model_registry.resolve("arcspot-test")

            allow_register_return.set()

            with pytest.raises(
                RuntimeError,
                match="expirou durante o startup",
            ):
                await registration_task

            assert provider.closed is True
            assert manager.list_workers() == ()
            assert orchestrator.registry.list_workers() == ()
            assert registrar._active == {}
            assert await registrar.is_registering("dynamic-worker") is False

            with pytest.raises(UnknownModelError):
                model_registry.resolve("arcspot-test")

            with pytest.raises(WorkerNotRegistered):
                await discovery.get("dynamic-worker")

        finally:
            allow_register_return.set()

            if not registration_task.done():
                try:
                    await registration_task
                except BaseException:
                    pass

    asyncio.run(scenario())
