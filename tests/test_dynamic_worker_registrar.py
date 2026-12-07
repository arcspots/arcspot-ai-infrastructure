import asyncio

import pytest

from app.model_registry import ModelRegistry, UnknownModelError
from app.orchestration import InferenceOrchestrator, WorkerRegistry
from app.providers.mock import MockProvider
from app.providers.registry import provider_registry
from app.worker_discovery import WorkerDiscovery
from app.worker_manager import WorkerManager
from app.dynamic_worker_registrar import (
    DynamicWorkerRegistrar,
    DynamicWorkerState,
)


class TrackingProvider(MockProvider):
    def __init__(self):
        super().__init__()
        self.closed = False

    async def aclose(self):
        self.closed = True


def create_registrar(monkeypatch, provider=None, discovery=None):
    registry = WorkerRegistry()
    orchestrator = InferenceOrchestrator(registry)
    model_registry = ModelRegistry()
    manager = WorkerManager(orchestrator, model_registry)

    discovery = discovery or WorkerDiscovery()
    provider = provider or TrackingProvider()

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
    return registrar, manager, model_registry, discovery, provider


def valid_config(worker_id="dynamic-worker"):
    return {
        "worker_id": worker_id,
        "provider": "llama_cpp",
        "endpoint": "http://127.0.0.1:9931/v1",
        "max_concurrency": 2,
        "lease_ttl_seconds": 30,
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


@pytest.mark.parametrize(
    "ttl",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        10**10000,
    ],
    ids=["nan", "positive-inf", "negative-inf", "oversized-int"],
)
def test_invalid_ttl_is_rejected_before_discovery(monkeypatch, ttl):
    async def scenario():
        registrar, manager, _, discovery, _ = create_registrar(monkeypatch)
        config = valid_config()
        config["lease_ttl_seconds"] = ttl

        with pytest.raises(ValueError, match="lease_ttl_seconds"):
            await registrar.register(config)

        assert await discovery.list_registrations() == ()
        await manager.shutdown()

    asyncio.run(scenario())


def test_dynamic_registration_success(monkeypatch):
    async def scenario():
        registrar, manager, model_registry, discovery, provider = (
            create_registrar(monkeypatch)
        )

        result = await registrar.register(valid_config())

        assert result.state is DynamicWorkerState.ACTIVE
        assert result.worker_id == "dynamic-worker"
        assert result.generation
        assert len(result.deployments) == 1
        assert model_registry.resolve("arcspot-test")[0].worker_id == (
            "dynamic-worker"
        )
        assert (await discovery.get("dynamic-worker"))["expired"] is False
        assert manager.get_worker("dynamic-worker").state.value == "RUNNING"
        assert provider.closed is False

        await manager.shutdown()

    asyncio.run(scenario())



def test_unregister_runtime_removes_manager_state_and_registrar_cache(
    monkeypatch,
):
    async def scenario():
        registrar, manager, model_registry, discovery, provider = (
            create_registrar(monkeypatch)
        )

        registration = await registrar.register(valid_config())

        removed = await registrar.unregister_runtime(
            "dynamic-worker",
            expected_generation=registration.generation,
        )

        assert removed is True

        with pytest.raises(KeyError):
            manager.get_worker("dynamic-worker")

        with pytest.raises(UnknownModelError):
            model_registry.resolve("arcspot-test")
        assert registrar._active == {}
        assert provider.closed is True

        # The lease remains the Reconciler's responsibility.
        current_lease = await discovery.get("dynamic-worker")
        assert current_lease["generation"] == registration.generation

        with pytest.raises(KeyError):
            await registrar.get_registration("dynamic-worker")

        await manager.shutdown()

    asyncio.run(scenario())

def test_unregister_runtime_racing_with_manager_shutdown(monkeypatch):
    async def scenario():
        registrar, manager, model_registry, _, provider = (
            create_registrar(monkeypatch)
        )

        registration = await registrar.register(valid_config())
        original_unregister = manager.unregister_worker

        entered_manager = asyncio.Event()
        allow_manager_call = asyncio.Event()

        async def delayed_unregister(
            worker_id,
            *,
            expected_runtime=None,
        ):
            entered_manager.set()
            await allow_manager_call.wait()
            return await original_unregister(
                worker_id,
                expected_runtime=expected_runtime,
            )

        monkeypatch.setattr(
            manager,
            "unregister_worker",
            delayed_unregister,
        )

        unregister_task = asyncio.create_task(
            registrar.unregister_runtime(
                "dynamic-worker",
                expected_generation=registration.generation,
            )
        )

        await asyncio.wait_for(entered_manager.wait(), timeout=2)

        assert "dynamic-worker" in registrar._removing
        assert "dynamic-worker" in registrar._active

        await manager.shutdown()

        with pytest.raises(KeyError):
            manager.get_worker("dynamic-worker")

        with pytest.raises(UnknownModelError):
            model_registry.resolve("arcspot-test")

        with pytest.raises(KeyError):
            manager.orchestrator.registry.get("dynamic-worker")

        assert provider.closed is True

        allow_manager_call.set()

        removed = await asyncio.wait_for(unregister_task, timeout=2)

        assert removed is True
        assert registrar._removing == set()
        assert registrar._active == {}

    asyncio.run(scenario())



def test_cancellation_after_manager_removal_cleans_registrar_cache(
    monkeypatch,
):
    async def scenario():
        registrar, manager, model_registry, discovery, _ = (
            create_registrar(monkeypatch)
        )

        registration = await registrar.register(valid_config())
        original_unregister = manager.unregister_worker

        async def cancel_after_removal(
            worker_id,
            *,
            expected_runtime=None,
        ):
            await original_unregister(
                worker_id,
                expected_runtime=expected_runtime,
            )
            raise asyncio.CancelledError

        monkeypatch.setattr(
            manager,
            "unregister_worker",
            cancel_after_removal,
        )

        with pytest.raises(asyncio.CancelledError):
            await registrar.unregister_runtime(
                "dynamic-worker",
                expected_generation=registration.generation,
            )

        with pytest.raises(KeyError):
            manager.get_worker("dynamic-worker")

        with pytest.raises(KeyError):
            manager.orchestrator.registry.get("dynamic-worker")

        with pytest.raises(UnknownModelError):
            model_registry.resolve("arcspot-test")

        assert registrar._active == {}
        assert registrar._removing == set()

        lease = await discovery.get("dynamic-worker")
        assert lease["generation"] == registration.generation

        await manager.shutdown()

    asyncio.run(scenario())


def test_cancellation_after_registry_removal_preserves_registrar_cache(
    monkeypatch,
):
    async def scenario():
        registrar, manager, _, discovery, _ = create_registrar(monkeypatch)

        registration = await registrar.register(valid_config())
        registry = manager.orchestrator.registry
        worker_record = registry.get("dynamic-worker")

        async def cancel_after_registry_removal(
            worker_id,
            *,
            expected_runtime=None,
        ):
            registry.unregister(worker_id)
            raise asyncio.CancelledError

        monkeypatch.setattr(
            manager,
            "unregister_worker",
            cancel_after_registry_removal,
        )

        with pytest.raises(asyncio.CancelledError):
            await registrar.unregister_runtime(
                "dynamic-worker",
                expected_generation=registration.generation,
            )

        with pytest.raises(KeyError):
            registry.get("dynamic-worker")

        assert manager.get_worker("dynamic-worker") is not None
        assert registrar._active["dynamic-worker"] == registration
        assert registrar._removing == set()

        lease = await discovery.get("dynamic-worker")
        assert lease["generation"] == registration.generation

        registry.register(worker_record)
        await manager.shutdown()

    asyncio.run(scenario())


def test_invalid_provider_options_fail_before_discovery(monkeypatch):
    async def scenario():
        registrar, manager, _, discovery, _ = create_registrar(monkeypatch)
        config = valid_config()
        config["provider_options"]["unknown_option"] = True

        with pytest.raises(ValueError, match="invalidas"):
            await registrar.register(config)

        assert await discovery.list_registrations() == ()
        assert registrar._in_progress == set()
        await manager.shutdown()

    asyncio.run(scenario())


def test_missing_models_fail_before_discovery(monkeypatch):
    async def scenario():
        registrar, manager, _, discovery, _ = create_registrar(monkeypatch)
        config = valid_config()
        config["models"] = []

        with pytest.raises(ValueError, match="models"):
            await registrar.register(config)

        assert await discovery.list_registrations() == ()
        await manager.shutdown()

    asyncio.run(scenario())


def test_endpoint_mismatch_fails_before_discovery(monkeypatch):
    async def scenario():
        registrar, manager, _, discovery, _ = create_registrar(monkeypatch)
        config = valid_config()
        config["provider_options"]["base_url"] = (
            "http://127.0.0.1:9999/v1"
        )

        with pytest.raises(ValueError, match="corresponder"):
            await registrar.register(config)

        assert await discovery.list_registrations() == ()
        await manager.shutdown()

    asyncio.run(scenario())


def test_provider_creation_failure_rolls_back_discovery(monkeypatch):
    async def scenario():
        registrar, manager, _, discovery, _ = create_registrar(monkeypatch)

        def fail_create(name=None, options=None):
            raise RuntimeError("provider factory failed")

        monkeypatch.setattr(provider_registry, "create", fail_create)

        with pytest.raises(RuntimeError, match="provider factory failed"):
            await registrar.register(valid_config())

        assert await discovery.list_registrations() == ()
        assert registrar._active == {}
        await manager.shutdown()

    asyncio.run(scenario())


def test_duplicate_registration_is_rejected(monkeypatch):
    async def scenario():
        registrar, manager, _, _, _ = create_registrar(monkeypatch)

        first = await registrar.register(valid_config())

        with pytest.raises(RuntimeError, match="já está registrado"):
            await registrar.register(valid_config())

        assert (await registrar.get_registration(
            "dynamic-worker"
        )).generation == first.generation

        await manager.shutdown()

    asyncio.run(scenario())


def test_startup_failure_rolls_back_discovery_and_provider(
    monkeypatch,
):
    async def scenario():
        registrar, manager, model_registry, discovery, provider = (
            create_registrar(monkeypatch)
        )

        from app.worker_runtime import WorkerRuntime

        async def failing_start(self):
            raise RuntimeError("simulated dynamic startup failure")

        monkeypatch.setattr(WorkerRuntime, "start", failing_start)

        with pytest.raises(
            RuntimeError,
            match="simulated dynamic startup failure",
        ):
            await registrar.register(valid_config())

        assert await discovery.list_registrations() == ()
        assert manager.list_workers() == ()
        assert model_registry.list_deployments() == ()
        assert provider.closed is True
        assert registrar._active == {}
        assert registrar._in_progress == set()

        await manager.shutdown()

    asyncio.run(scenario())


def test_rollback_preserves_lease_when_runtime_cleanup_fails(
    monkeypatch,
):
    async def scenario():
        registrar, manager, _, discovery, provider = (
            create_registrar(monkeypatch)
        )

        original_unregister = manager.unregister_worker
        original_get = discovery.get

        async def fail_discovery_validation(worker_id):
            raise RuntimeError("post-startup validation failure")

        async def fail_runtime_cleanup(*args, **kwargs):
            raise RuntimeError("simulated runtime cleanup failure")

        monkeypatch.setattr(
            discovery,
            "get",
            fail_discovery_validation,
        )
        monkeypatch.setattr(
            manager,
            "unregister_worker",
            fail_runtime_cleanup,
        )

        with pytest.raises(
            RuntimeError,
            match="post-startup validation failure",
        ) as exc_info:
            await registrar.register(valid_config())

        runtime = manager.get_worker("dynamic-worker")
        lease = await original_get("dynamic-worker")

        assert runtime is not None
        assert lease["expired"] is False
        assert lease["generation"]
        assert manager.list_workers() == (runtime,)
        assert registrar._active == {}
        assert registrar._in_progress == set()
        assert provider.closed is False
        assert any(
            "simulated runtime cleanup failure" in note
            for note in getattr(exc_info.value, "__notes__", ())
        )

        # Restore cleanup so the test does not leave a live runtime behind.
        monkeypatch.setattr(
            manager,
            "unregister_worker",
            original_unregister,
        )
        await manager.shutdown()

    asyncio.run(scenario())


def test_generation_fencing_preserves_replacement_registration(
    monkeypatch,
):
    async def scenario():
        registrar, manager, _, discovery, provider = (
            create_registrar(monkeypatch)
        )

        original_register = manager.register_worker
        replacement = {}

        async def replace_generation_after_startup(
            worker_id,
            worker_provider,
            **kwargs,
        ):
            runtime = await original_register(
                worker_id,
                worker_provider,
                **kwargs,
            )

            original = await discovery.get(worker_id)

            await discovery.unregister(
                worker_id,
                original["generation"],
            )

            replacement.update(
                await discovery.register(
                    worker_id=worker_id,
                    provider="llama_cpp",
                    endpoint="http://127.0.0.1:9931/v1",
                    max_concurrency=2,
                    lease_ttl_seconds=30,
                )
            )

            return runtime

        monkeypatch.setattr(
            manager,
            "register_worker",
            replace_generation_after_startup,
        )

        with pytest.raises(RuntimeError, match="Lease do worker"):
            await registrar.register(valid_config())

        current = await discovery.get("dynamic-worker")

        assert current["generation"] == replacement["generation"]
        assert current["expired"] is False
        assert manager.list_workers() == ()
        assert provider.closed is True
        assert registrar._active == {}
        assert registrar._in_progress == set()

        await discovery.unregister(
            "dynamic-worker",
            replacement["generation"],
        )
        await manager.shutdown()

    asyncio.run(scenario())


def test_registration_cancellation_during_active_publication_rolls_back_resources(
    monkeypatch,
):
    async def scenario():
        class CountingProvider(TrackingProvider):
            def __init__(self):
                super().__init__()
                self.close_calls = 0

            async def aclose(self):
                self.close_calls += 1
                await super().aclose()

        provider = CountingProvider()
        registrar, manager, model_registry, discovery, _ = (
            create_registrar(monkeypatch, provider=provider)
        )

        original_register_worker = manager.register_worker
        original_get = discovery.get
        original_unregister = discovery.unregister

        registrar_lock_acquired = asyncio.Event()
        validation_completed = asyncio.Event()
        lease_removed = asyncio.Event()

        registration_task = None
        lock_held = False

        async def register_worker_then_hold_registrar_lock(
            *args,
            **kwargs,
        ):
            runtime = await original_register_worker(*args, **kwargs)

            await registrar._lock.acquire()
            registrar_lock_acquired.set()

            return runtime

        async def observed_discovery_get(worker_id):
            result = await original_get(worker_id)
            validation_completed.set()
            return result

        async def observed_discovery_unregister(worker_id, generation):
            result = await original_unregister(worker_id, generation)
            lease_removed.set()
            return result

        monkeypatch.setattr(
            manager,
            "register_worker",
            register_worker_then_hold_registrar_lock,
        )
        monkeypatch.setattr(
            discovery,
            "get",
            observed_discovery_get,
        )
        monkeypatch.setattr(
            discovery,
            "unregister",
            observed_discovery_unregister,
        )

        try:
            registration_task = asyncio.create_task(
                registrar.register(valid_config())
            )

            await asyncio.wait_for(
                registrar_lock_acquired.wait(),
                timeout=5,
            )
            lock_held = True

            await asyncio.wait_for(
                validation_completed.wait(),
                timeout=5,
            )

            # The registration has reached final publication and is
            # waiting for the Registrar lock.
            await asyncio.sleep(0)
            assert not registration_task.done()

            registration_task.cancel()

            # Rollback runs independently of the caller cancellation.
            await asyncio.wait_for(
                lease_removed.wait(),
                timeout=5,
            )

            # Cleanup is complete, but register() is still waiting
            # to clear _in_progress in its finally block.
            assert not registration_task.done()
            with pytest.raises(KeyError):
                manager.get_worker("dynamic-worker")
            assert manager.list_workers() == ()
            assert model_registry.list_deployments() == ()
            assert provider.closed is True
            assert provider.close_calls == 1
            assert registrar._active == {}
            assert registrar._in_progress == {"dynamic-worker"}

            assert await discovery.list_registrations() == ()

            registrar._lock.release()
            lock_held = False

            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(registration_task, timeout=5)

            assert registrar._active == {}
            assert registrar._in_progress == set()
            assert provider.close_calls == 1

        finally:
            if lock_held:
                registrar._lock.release()

            if registration_task is not None and not registration_task.done():
                registration_task.cancel()
                try:
                    await registration_task
                except asyncio.CancelledError:
                    pass

            await manager.shutdown()

    asyncio.run(scenario())

def test_concurrent_duplicate_registration_is_rejected(monkeypatch):
    async def scenario():
        registrar, manager, _, discovery, _ = create_registrar(monkeypatch)

        original_register = discovery.register
        registration_started = asyncio.Event()
        allow_registration = asyncio.Event()

        async def blocking_register(**kwargs):
            registration_started.set()
            await allow_registration.wait()
            return await original_register(**kwargs)

        monkeypatch.setattr(discovery, "register", blocking_register)

        first_task = asyncio.create_task(
            registrar.register(valid_config())
        )

        await asyncio.wait_for(registration_started.wait(), timeout=2)

        with pytest.raises(RuntimeError, match="já está registrado"):
            await registrar.register(valid_config())

        assert not first_task.done()

        allow_registration.set()
        result = await asyncio.wait_for(first_task, timeout=5)

        assert result.state is DynamicWorkerState.ACTIVE
        assert len(await registrar.list_registrations()) == 1
        assert registrar._in_progress == set()

        await manager.shutdown()

    asyncio.run(scenario())

def test_cancellation_while_waiting_for_discovery_lock(
    monkeypatch,
):
    async def scenario():
        registrar, manager, _, discovery, _ = create_registrar(monkeypatch)

        async with discovery._lock:
            task = asyncio.create_task(
                registrar.register(valid_config())
            )

            await asyncio.sleep(0)

            task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await task

        assert await discovery.list_registrations() == ()
        assert registrar._in_progress == set()
        assert registrar._active == {}

        await manager.shutdown()

    asyncio.run(scenario())

def test_duplicate_manager_worker_preserves_existing_runtime(
    monkeypatch,
):
    async def scenario():
        new_provider = TrackingProvider()

        registrar, manager, _, discovery, _ = create_registrar(
            monkeypatch,
            provider=new_provider,
        )

        old_provider = TrackingProvider()

        await manager.register_worker(
            "dynamic-worker",
            old_provider,
            max_concurrency=2,
        )

        original_runtime = manager.get_worker("dynamic-worker")

        with pytest.raises(ValueError, match="ja esta registrado"):
            await registrar.register(valid_config())

        assert manager.get_worker("dynamic-worker") is original_runtime
        assert old_provider.closed is False
        assert new_provider.closed is True
        assert await discovery.list_registrations() == ()
        assert registrar._active == {}
        assert registrar._in_progress == set()

        await manager.shutdown()

        assert old_provider.closed is True

    asyncio.run(scenario())



def test_recover_orphaned_registration_releases_removing_after_cancellation(
    monkeypatch,
):
    async def scenario():
        class FakeClock:
            def __init__(self):
                self.current = 100.0

            def __call__(self):
                return self.current

            def advance(self, seconds):
                self.current += seconds

        clock = FakeClock()
        discovery = WorkerDiscovery(clock=clock)

        registrar, manager, _, _, provider = create_registrar(
            monkeypatch,
            discovery=discovery,
        )

        task = None
        allow_second_get = asyncio.Event()
        second_get_started = asyncio.Event()

        try:
            registration = await registrar.register(valid_config())
            generation = registration.generation

            clock.advance(31)

            lease = await discovery.get("dynamic-worker")
            assert lease["expired"] is True
            assert lease["generation"] == generation

            removed = await manager.unregister_worker("dynamic-worker")

            assert removed is True
            assert provider.closed is True

            with pytest.raises(KeyError):
                manager.get_worker("dynamic-worker")

            with pytest.raises(KeyError):
                manager.orchestrator.registry.get("dynamic-worker")

            assert registrar._active["dynamic-worker"].generation == generation

            original_get = discovery.get
            calls = 0

            async def controlled_get(worker_id):
                nonlocal calls
                calls += 1

                if calls == 2:
                    second_get_started.set()
                    await allow_second_get.wait()

                return await original_get(worker_id)

            monkeypatch.setattr(discovery, "get", controlled_get)

            task = asyncio.create_task(
                registrar.recover_orphaned_registration(
                    "dynamic-worker",
                    expected_generation=generation,
                )
            )

            await asyncio.wait_for(second_get_started.wait(), timeout=2)

            assert "dynamic-worker" in registrar._removing
            assert registrar._active["dynamic-worker"].generation == generation

            task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await task

            task = None

            assert registrar._removing == set()
            assert registrar._active["dynamic-worker"].generation == generation

            lease = await original_get("dynamic-worker")
            assert lease["expired"] is True
            assert lease["generation"] == generation

            monkeypatch.setattr(discovery, "get", original_get)

            recovered = await registrar.recover_orphaned_registration(
                "dynamic-worker",
                expected_generation=generation,
            )

            assert recovered is True
            assert registrar._removing == set()
            assert "dynamic-worker" not in registrar._active

        finally:
            allow_second_get.set()

            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

            await manager.shutdown()

    asyncio.run(scenario())

def test_shutdown_retries_after_cancellation_while_registration_is_active(
    monkeypatch,
):
    async def scenario():
        registrar, manager, _, _, _ = create_registrar(monkeypatch)

        entered_manager = asyncio.Event()
        allow_manager_call = asyncio.Event()
        original_register = manager.register_worker

        async def delayed_register(*args, **kwargs):
            entered_manager.set()
            await allow_manager_call.wait()
            return await original_register(*args, **kwargs)

        monkeypatch.setattr(manager, "register_worker", delayed_register)

        registration_task = None
        shutdown_task = None

        try:
            registration_task = asyncio.create_task(
                registrar.register(valid_config())
            )

            await asyncio.wait_for(entered_manager.wait(), timeout=2)

            shutdown_task = asyncio.create_task(registrar.shutdown())
            await asyncio.sleep(0)

            assert registrar._closing is True
            assert registrar._operations_idle.is_set() is False

            shutdown_task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await shutdown_task

            allow_manager_call.set()

            registration = await asyncio.wait_for(
                registration_task,
                timeout=2,
            )

            assert registration.generation
            assert "dynamic-worker" in registrar._heartbeat_tasks

            heartbeat_task = registrar._heartbeat_tasks["dynamic-worker"][2]
            assert heartbeat_task.done() is False

            await asyncio.wait_for(registrar.shutdown(), timeout=2)

            assert registrar._heartbeat_tasks == {}
            assert heartbeat_task.done() is True
            assert registrar._closing is True

        finally:
            allow_manager_call.set()

            if shutdown_task is not None and not shutdown_task.done():
                shutdown_task.cancel()
                await asyncio.gather(shutdown_task, return_exceptions=True)

            if registration_task is not None:
                await asyncio.gather(registration_task, return_exceptions=True)

            await registrar.shutdown()
            await manager.shutdown()

    asyncio.run(scenario())


def test_dynamic_worker_heartbeat_renews_lease(monkeypatch):
    async def scenario():
        registrar, manager, _, discovery, _ = create_registrar(monkeypatch)
        original_heartbeat = discovery.heartbeat
        heartbeat_called = asyncio.Event()

        async def tracked_heartbeat(worker_id, generation):
            result = await original_heartbeat(worker_id, generation)
            heartbeat_called.set()
            return result

        monkeypatch.setattr(discovery, "heartbeat", tracked_heartbeat)

        config = valid_config()
        config["lease_ttl_seconds"] = 0.3

        try:
            registration = await registrar.register(config)
            task = registrar._heartbeat_tasks["dynamic-worker"][2]

            await asyncio.wait_for(heartbeat_called.wait(), timeout=2)

            lease = await discovery.get("dynamic-worker")

            assert lease["generation"] == registration.generation
            assert lease["expired"] is False
            assert lease["last_heartbeat_age_seconds"] < 0.2
            assert task.done() is False
        finally:
            await registrar.shutdown()
            await manager.shutdown()

    asyncio.run(scenario())


def test_unregister_runtime_stops_worker_heartbeat(monkeypatch):
    async def scenario():
        registrar, manager, _, _, _ = create_registrar(monkeypatch)

        try:
            registration = await registrar.register(valid_config())
            entry = registrar._heartbeat_tasks["dynamic-worker"]
            heartbeat_task = entry[2]

            removed = await registrar.unregister_runtime(
                "dynamic-worker",
                expected_generation=registration.generation,
            )

            assert removed is True
            assert heartbeat_task.done() is True
            assert "dynamic-worker" not in registrar._heartbeat_tasks
        finally:
            await registrar.shutdown()
            await manager.shutdown()

    asyncio.run(scenario())


def test_registrar_shutdown_stops_all_worker_heartbeats(monkeypatch):
    async def scenario():
        registrar, manager, _, _, _ = create_registrar(monkeypatch)

        monkeypatch.setattr(
            registrar.provider_registry,
            "create",
            lambda name=None, options=None: TrackingProvider(),
        )

        try:
            await registrar.register(valid_config("worker-one"))
            await registrar.register(valid_config("worker-two"))

            heartbeat_tasks = {
                worker_id: entry[2]
                for worker_id, entry in registrar._heartbeat_tasks.items()
            }

            assert set(heartbeat_tasks) == {"worker-one", "worker-two"}

            await registrar.shutdown()

            assert registrar._heartbeat_tasks == {}
            assert all(task.done() for task in heartbeat_tasks.values())
            assert registrar._closing is True
        finally:
            await registrar.shutdown()
            await manager.shutdown()

    asyncio.run(scenario())

def test_terminal_heartbeat_failure_removes_task_entry(monkeypatch):
    async def scenario():
        from app.worker_discovery import WorkerNotRegistered

        registrar, manager, _, discovery, _ = create_registrar(monkeypatch)
        heartbeat_called = asyncio.Event()

        async def fail_heartbeat(worker_id, generation):
            heartbeat_called.set()
            raise WorkerNotRegistered(worker_id)

        monkeypatch.setattr(discovery, "heartbeat", fail_heartbeat)

        config = valid_config()
        config["lease_ttl_seconds"] = 0.3

        try:
            await registrar.register(config)

            entry = registrar._heartbeat_tasks["dynamic-worker"]
            heartbeat_task = entry[2]

            await asyncio.wait_for(heartbeat_called.wait(), timeout=2)
            await asyncio.wait_for(heartbeat_task, timeout=2)

            assert heartbeat_task.done() is True
            assert "dynamic-worker" not in registrar._heartbeat_tasks

        finally:
            await registrar.shutdown()
            await manager.shutdown()

    asyncio.run(scenario())


def test_registrar_shutdown_waits_for_active_unregister_runtime(monkeypatch):
    async def scenario():
        registrar, manager, _, _, provider = create_registrar(monkeypatch)

        registration = await registrar.register(valid_config())
        original_unregister = manager.unregister_worker

        entered_manager = asyncio.Event()
        allow_manager = asyncio.Event()

        heartbeat_task = registrar._heartbeat_tasks["dynamic-worker"][2]

        async def delayed_unregister(worker_id, *args, **kwargs):
            entered_manager.set()
            await allow_manager.wait()
            return await original_unregister(worker_id, *args, **kwargs)

        monkeypatch.setattr(manager, "unregister_worker", delayed_unregister)

        unregister_task = asyncio.create_task(
            registrar.unregister_runtime(
                "dynamic-worker",
                expected_generation=registration.generation,
            )
        )
        shutdown_task = None

        try:
            await asyncio.wait_for(entered_manager.wait(), timeout=2)

            assert "dynamic-worker" in registrar._removing
            assert not registrar._operations_idle.is_set()
            assert not heartbeat_task.done()

            shutdown_task = asyncio.create_task(registrar.shutdown())
            await asyncio.sleep(0)

            assert registrar._closing is True
            assert shutdown_task.done() is False
            assert not registrar._operations_idle.is_set()

            allow_manager.set()

            removed = await asyncio.wait_for(unregister_task, timeout=2)
            await asyncio.wait_for(shutdown_task, timeout=2)

            assert removed is True

            with pytest.raises(KeyError):
                manager.get_worker("dynamic-worker")

            assert registrar._active == {}
            assert registrar._removing == set()
            assert registrar._operations_idle.is_set()
            assert registrar._heartbeat_tasks == {}
            assert heartbeat_task.done()
            assert provider.closed is True

        finally:
            allow_manager.set()

            pending = [unregister_task]
            if shutdown_task is not None:
                pending.append(shutdown_task)

            await asyncio.gather(*pending, return_exceptions=True)
            await registrar.shutdown()
            await manager.shutdown()

    asyncio.run(scenario())


def test_concurrent_shutdown_calls_wait_for_the_same_heartbeat_tasks(monkeypatch):
    async def scenario():
        registrar, manager, _, _, _ = create_registrar(monkeypatch)

        release_heartbeat = asyncio.Event()
        stop_event = asyncio.Event()

        async def blocked_heartbeat():
            await release_heartbeat.wait()

        heartbeat_task = asyncio.create_task(blocked_heartbeat())

        async with registrar._lock:
            registrar._heartbeat_tasks["shutdown-probe"] = (
                "generation-1",
                stop_event,
                heartbeat_task,
            )

        first_shutdown = asyncio.create_task(registrar.shutdown())
        second_shutdown = None

        try:
            await asyncio.wait_for(stop_event.wait(), timeout=2)

            second_shutdown = asyncio.create_task(registrar.shutdown())
            await asyncio.sleep(0)

            assert first_shutdown.done() is False
            assert second_shutdown.done() is False
            assert heartbeat_task.done() is False

            release_heartbeat.set()

            await asyncio.wait_for(
                asyncio.gather(first_shutdown, second_shutdown),
                timeout=2,
            )

            assert heartbeat_task.done()
            assert registrar._heartbeat_tasks == {}
            assert registrar._closing is True

        finally:
            release_heartbeat.set()
            pending = [first_shutdown]
            if second_shutdown is not None:
                pending.append(second_shutdown)
            await asyncio.gather(*pending, return_exceptions=True)
            if not heartbeat_task.done():
                await asyncio.gather(heartbeat_task, return_exceptions=True)
            await manager.shutdown()

    asyncio.run(scenario())


def test_cancelling_one_shutdown_waiter_preserves_other_waiter(monkeypatch):
    async def scenario():
        registrar, manager, _, _, _ = create_registrar(monkeypatch)

        release_heartbeat = asyncio.Event()
        stop_event = asyncio.Event()

        async def blocked_heartbeat():
            await release_heartbeat.wait()

        heartbeat_task = asyncio.create_task(blocked_heartbeat())

        async with registrar._lock:
            registrar._heartbeat_tasks["shutdown-probe"] = (
                "generation-1",
                stop_event,
                heartbeat_task,
            )

        first_shutdown = asyncio.create_task(registrar.shutdown())
        second_shutdown = None

        try:
            await asyncio.wait_for(stop_event.wait(), timeout=2)

            second_shutdown = asyncio.create_task(registrar.shutdown())

            for _ in range(10):
                async with registrar._lock:
                    if registrar._shutdown_waiters == 2:
                        break
                await asyncio.sleep(0)

            assert registrar._shutdown_waiters == 2

            first_shutdown.cancel()

            with pytest.raises(asyncio.CancelledError):
                await first_shutdown

            assert second_shutdown.done() is False
            assert heartbeat_task.done() is False
            assert registrar._shutdown_waiters == 1

            release_heartbeat.set()
            await asyncio.wait_for(second_shutdown, timeout=2)

            assert heartbeat_task.done()
            assert registrar._heartbeat_tasks == {}

        finally:
            release_heartbeat.set()
            pending = [first_shutdown]
            if second_shutdown is not None:
                pending.append(second_shutdown)
            await asyncio.gather(*pending, return_exceptions=True)
            if not heartbeat_task.done():
                await asyncio.gather(heartbeat_task, return_exceptions=True)
            await manager.shutdown()

    asyncio.run(scenario())



def test_stale_admin_draining_rejects_re_registered_worker(monkeypatch):
    async def scenario():
        registrar, manager, models, discovery, old_provider = create_registrar(monkeypatch)
        old = await registrar.register(valid_config())
        old_runtime = manager.get_worker(old.worker_id)

        assert await registrar.unregister_runtime(
            old.worker_id,
            expected_generation=old.generation,
            expected_runtime=old_runtime,
        ) is True
        await discovery.unregister(old.worker_id, old.generation)
        assert old_provider.closed is True

        replacement_provider = TrackingProvider()
        monkeypatch.setattr(
            provider_registry, "create",
            lambda name=None, options=None: replacement_provider,
        )
        current = await registrar.register(valid_config())
        current_runtime = manager.get_worker(current.worker_id)

        assert current.generation != old.generation
        assert current_runtime is not old_runtime
        assert await registrar.begin_admin_draining(
            current.worker_id,
            expected_generation=old.generation,
            expected_runtime=current_runtime,
        ) is False
        assert await registrar.begin_admin_draining(
            current.worker_id,
            expected_generation=current.generation,
            expected_runtime=old_runtime,
        ) is False

        assert manager.get_worker(current.worker_id) is current_runtime
        assert manager.orchestrator.registry.get(current.worker_id).health_status == "HEALTHY"
        assert (await discovery.get(current.worker_id))["expired"] is False
        assert models.resolve("arcspot-test")[0].worker_id == current.worker_id

        assert await registrar.unregister_runtime(
            current.worker_id,
            expected_generation=current.generation,
            expected_runtime=current_runtime,
        ) is True
        await discovery.unregister(current.worker_id, current.generation)
        await manager.shutdown()

    asyncio.run(scenario())



@pytest.mark.asyncio
@pytest.mark.parametrize("capacity", [None, 2048, 4096])
async def test_dynamic_worker_token_capacity(monkeypatch, capacity):
    registrar, manager, model_registry, discovery, provider = (
        create_registrar(monkeypatch)
    )

    registration = None
    lease = None

    try:
        config = valid_config()
        config["token_capacity"] = capacity

        registration = await registrar.register(config)

        assert registration.state is DynamicWorkerState.ACTIVE

        orchestrator = manager.orchestrator
        record = orchestrator.registry.get(config["worker_id"])

        assert record.token_capacity == capacity

        if capacity is None:
            assert record.token_budget is None
        else:
            assert record.token_budget.capacity == capacity
            assert record.token_budget.reserved == 0

        await orchestrator.set_health_status(
            record.worker_id,
            "HEALTHY",
        )

        lease = await orchestrator.acquire(
            eligible_worker_ids={record.worker_id},
            token_count=700,
        )

        assert lease.worker is record
        assert record.active_requests == 1

        if capacity is not None:
            assert record.token_budget.reserved == 700
            assert record.token_budget.available == capacity - 700

        await lease.release()

        assert record.active_requests == 0

        if capacity is not None:
            assert record.token_budget.reserved == 0
            assert record.token_budget.available == capacity

    finally:
        try:
            if lease is not None:
                await lease.release()

            if registration is not None:
                await registrar.unregister_runtime(
                    registration.worker_id,
                    expected_generation=registration.generation,
                )
        finally:
            await manager.shutdown()

    assert provider.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "capacity",
    [0, -1, True, False, 1.5, "2048", [], {}],
)
async def test_dynamic_invalid_token_capacity(monkeypatch, capacity):
    registrar, manager, model_registry, discovery, provider = (
        create_registrar(monkeypatch)
    )

    try:
        config = valid_config()
        config["token_capacity"] = capacity

        with pytest.raises(ValueError, match="token_capacity"):
            await registrar.register(config)

        assert await discovery.list_registrations() == ()
        assert manager.orchestrator.registry.list_workers() == ()
        assert model_registry.list_deployments() == ()
        assert manager._runtimes == {}
        assert manager._reserved_providers == {}
        assert registrar._active == {}
        assert provider.closed is False

    finally:
        await manager.shutdown()
        await provider.aclose()
