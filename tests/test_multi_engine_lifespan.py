import asyncio
import json

import httpx
import pytest

import app.main as main_module
import app.worker_health as health_module
import app.providers.registry as registry_module
import app.providers.llama_cpp as llama_module
import app.providers.ollama as ollama_module
from app.orchestration import NoAvailableWorker
from app.model_registry import ModelCapabilities


class TrackingMockProvider(registry_module.MockProvider):
    def __init__(self):
        super().__init__()
        self.closed = False

    async def aclose(self):
        self.closed = True


class FakeResourceMonitor:
    def __init__(self, interval_seconds=1.0):
        self.interval_seconds = interval_seconds
        self.started = False
        self.stopped = False

    async def start(self):
        self.started = True

    async def stop(self):
        self.stopped = True
        return {}

    def latest_sample(self):
        return None


@pytest.mark.asyncio
async def test_lifespan_supports_multiple_independent_engines(monkeypatch):
    worker_configs = [
        {
            "worker_id": "mock-worker",
            "provider": "mock",
            "max_concurrency": 1,
        },
        {
            "worker_id": "llama-worker",
            "provider": "llama_cpp",
            "max_concurrency": 3,
            "provider_options": {
                "base_url": "http://llama-test:8080/v1",
                "model": "model-test",
                "timeout": 12.0,
            },
            "models": [
                {
                    "id": "arcspot-chat",
                    "model_name": "model-test",
                    "capabilities": {
                        "streaming": True,
                        "tool_calling": False,
                        "max_context_tokens": 8192,
                        "max_output_tokens": 1024,
                    },
                },
            ],
        },
        {
            "worker_id": "ollama-worker",
            "provider": "ollama",
            "max_concurrency": 2,
            "provider_options": {
                "base_url": "http://ollama-test:11434",
                "model": "qwen2.5:0.5b",
                "timeout": 15.0,
            },
            "models": [
                {
                    "id": "arcspot-chat",
                    "model_name": "qwen2.5:0.5b",
                    "capabilities": {
                        "streaming": True,
                        "tool_calling": True,
                        "max_context_tokens": 4096,
                        "max_output_tokens": 512,
                    },
                },
            ],
            "runtime_options": {
                "health_interval_seconds": 0.02,
                "health_timeout_seconds": 0.2,
                "health_failure_threshold": 2,
            },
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
    monkeypatch.setenv(
        "ARCSPOT_WORKER_HEALTH_TIMEOUT_SECONDS",
        "2",
    )

    monkeypatch.setattr(
        registry_module,
        "MockProvider",
        TrackingMockProvider,
    )

    clients = []
    health_state = {"ollama_available": True}

    def health_handler(request):
        assert request.method == "GET"

        if request.url.host == "llama-test":
            assert request.url.path == "/health"
            return httpx.Response(
                200,
                json={"status": "ok", "engine": "llama.cpp"},
            )

        if request.url.host == "ollama-test":
            assert request.url.path == "/api/tags"

            if not health_state["ollama_available"]:
                return httpx.Response(
                    503,
                    json={"error": "Ollama temporarily unavailable"},
                    request=request,
                )

            return httpx.Response(
                200,
                json={"models": [{"name": "qwen2.5:0.5b"}]},
                request=request,
            )

        raise AssertionError(
            f"Host inesperado no health check: {request.url.host}"
        )

    original_async_client = httpx.AsyncClient

    def build_mock_client(*args, **kwargs):
        client = original_async_client(
            *args,
            transport=httpx.MockTransport(health_handler),
            **kwargs,
        )
        clients.append(client)
        return client

    monkeypatch.setattr(
        llama_module.httpx,
        "AsyncClient",
        build_mock_client,
    )

    monitors = []

    class TrackingResourceMonitor(FakeResourceMonitor):
        def __init__(self, interval_seconds=1.0):
            super().__init__(interval_seconds)
            monitors.append(self)

    async def idle_metrics_publisher(monitor):
        await asyncio.Event().wait()

    async def wait_for_health_status(record, expected_status):
        async def poll():
            while record.health_status != expected_status:
                await asyncio.sleep(0.01)

        await asyncio.wait_for(poll(), timeout=2.0)

    monkeypatch.setattr(
        main_module,
        "ResourceMonitor",
        TrackingResourceMonitor,
    )
    monkeypatch.setattr(
        main_module,
        "_publish_resource_metrics",
        idle_metrics_publisher,
    )

    async with main_module.app.router.lifespan_context(
        main_module.app
    ):
        manager = main_module.app.state.worker_manager
        registry = main_module.app.state.worker_registry
        model_registry = main_module.app.state.model_registry

        deployments = model_registry.resolve("arcspot-chat")
        deployments_by_worker = {
            deployment.worker_id: deployment
            for deployment in deployments
        }

        assert set(deployments_by_worker) == {
            "llama-worker",
            "ollama-worker",
        }

        assert (
            deployments_by_worker["llama-worker"].model_name
            == "model-test"
        )
        assert (
            deployments_by_worker["ollama-worker"].model_name
            == "qwen2.5:0.5b"
        )

        assert set(model_registry.list_models()) == {"arcspot-chat"}
        assert len(model_registry.list_deployments()) == 2

        assert set(
            model_registry.eligible_worker_ids(
                "arcspot-chat",
                ModelCapabilities(tool_calling=True),
            )
        ) == {"ollama-worker"}

        assert set(
            model_registry.eligible_worker_ids(
                "arcspot-chat",
                ModelCapabilities(max_context_tokens=8192),
            )
        ) == {"llama-worker"}

        mock_runtime = manager.get_worker("mock-worker")
        llama_runtime = manager.get_worker("llama-worker")
        ollama_runtime = manager.get_worker("ollama-worker")

        mock_provider = mock_runtime.provider
        llama_provider = llama_runtime.provider
        ollama_provider = ollama_runtime.provider

        assert isinstance(mock_provider, TrackingMockProvider)
        assert isinstance(llama_provider, llama_module.LlamaCppProvider)
        assert isinstance(ollama_provider, ollama_module.OllamaProvider)

        assert len({id(mock_provider), id(llama_provider), id(ollama_provider)}) == 3

        assert llama_provider.base_url == (
            "http://llama-test:8080/v1"
        )
        assert llama_provider.model == "model-test"

        assert ollama_provider.base_url == "http://ollama-test:11434"
        assert ollama_provider.model == "qwen2.5:0.5b"

        assert main_module.app.state.provider is mock_provider

        assert {
            runtime.worker_id
            for runtime in manager.list_workers()
        } == {
            "mock-worker",
            "llama-worker",
            "ollama-worker",
        }

        records = {
            record.worker_id: record
            for record in registry.list_workers()
        }

        assert set(records) == {
            "mock-worker",
            "llama-worker",
            "ollama-worker",
        }

        assert records["mock-worker"].max_concurrency == 1
        assert records["llama-worker"].max_concurrency == 3
        assert records["ollama-worker"].max_concurrency == 2

        assert records["mock-worker"].health_status == "HEALTHY"
        assert records["llama-worker"].health_status == "HEALTHY"
        assert records["ollama-worker"].health_status == "HEALTHY"

        snapshot = await manager.snapshot()

        assert len(snapshot) == 3

        snapshot_by_id = {
            item["worker_id"]: item
            for item in snapshot
        }

        assert snapshot_by_id["mock-worker"]["provider"] == "mock"
        assert snapshot_by_id["llama-worker"]["provider"] == "llama_cpp"
        assert snapshot_by_id["ollama-worker"]["provider"] == "ollama"

        assert len(clients) == 2
        assert len(monitors) == 1
        assert monitors[0].started is True
        assert monitors[0].stopped is False

        assert await llama_provider.health_check() == {
            "status": "ok",
            "provider": "llama_cpp",
            "http_status": 200,
            "details": {
                "status": "ok",
                "engine": "llama.cpp",
            },
        }

        assert await ollama_provider.health_check() == {
            "status": "ok",
            "provider": "ollama",
            "http_status": 200,
            "details": {
                "models": [{"name": "qwen2.5:0.5b"}],
            },
        }

        # An unavailable engine must not affect the others.
        health_state["ollama_available"] = False

        await wait_for_health_status(
            records["ollama-worker"],
            "UNHEALTHY",
        )

        assert records["mock-worker"].health_status == "HEALTHY"
        assert records["llama-worker"].health_status == "HEALTHY"

        with pytest.raises(NoAvailableWorker):
            await main_module.app.state.orchestrator.acquire(
                exclude_worker_ids={"mock-worker", "llama-worker"}
            )

        # llama.cpp remains eligible even when Ollama is unavailable.
        llama_lease = await main_module.app.state.orchestrator.acquire(
            exclude_worker_ids={"mock-worker", "ollama-worker"}
        )
        try:
            assert llama_lease.worker.worker_id == "llama-worker"
        finally:
            await llama_lease.release()

        # Engine recovery and restored eligibility.
        health_state["ollama_available"] = True

        await wait_for_health_status(
            records["ollama-worker"],
            "HEALTHY",
        )

        ollama_lease = await main_module.app.state.orchestrator.acquire(
            exclude_worker_ids={"mock-worker", "llama-worker"}
        )
        try:
            assert ollama_lease.worker.worker_id == "ollama-worker"
        finally:
            await ollama_lease.release()

    manager = main_module.app.state.worker_manager
    registry = main_module.app.state.worker_registry

    assert mock_provider.closed is True
    assert len(clients) == 2
    assert all(client.is_closed for client in clients)

    assert monitors[0].stopped is True

    assert manager.list_workers() == ()
    assert registry.list_workers() == ()
    assert await manager.snapshot() == []
    assert len(model_registry.list_deployments()) == 0
    assert len(model_registry.list_models()) == 0
@pytest.mark.asyncio
async def test_lifespan_cleans_up_first_worker_when_second_provider_creation_fails(
    monkeypatch,
):
    worker_configs = [
        {
            "worker_id": "first-worker",
            "provider": "mock",
            "provider_options": {},
            "max_concurrency": 1,
            "runtime_options": {},
        },
        {
            "worker_id": "second-worker",
            "provider": "mock",
            "provider_options": {},
            "max_concurrency": 1,
            "runtime_options": {},
        },
    ]

    monkeypatch.setattr(
        main_module,
        "load_worker_configs",
        lambda: worker_configs,
    )
    monkeypatch.setattr(
        registry_module,
        "MockProvider",
        TrackingMockProvider,
    )

    created_providers = []
    original_create_provider = main_module.create_provider

    def create_provider_with_failure(provider_name=None, provider_options=None):
        if len(created_providers) == 1:
            raise RuntimeError(
                "simulated second provider creation failure"
            )

        provider = original_create_provider(
            provider_name=provider_name,
            provider_options=provider_options,
        )
        created_providers.append(provider)
        return provider

    monkeypatch.setattr(
        main_module,
        "create_provider",
        create_provider_with_failure,
    )

    with pytest.raises(
        RuntimeError,
        match="simulated second provider creation failure",
    ):
        async with main_module.lifespan(main_module.app):
            pytest.fail("Lifespan startup must not complete.")

    manager = main_module.app.state.worker_manager
    registry = main_module.app.state.worker_registry
    model_registry = main_module.app.state.model_registry

    assert len(created_providers) == 1
    assert created_providers[0].closed is True

    assert manager.list_workers() == ()
    assert registry.list_workers() == ()
    assert await manager.snapshot() == []

    assert model_registry.list_deployments() == ()
    assert model_registry.list_models() == ()

@pytest.mark.asyncio
async def test_lifespan_cleans_up_all_workers_when_second_initial_health_check_crashes(
    monkeypatch,
):
    worker_configs = [
        {
            "worker_id": "first-worker",
            "provider": "mock",
            "provider_options": {},
            "max_concurrency": 1,
            "runtime_options": {},
        },
        {
            "worker_id": "second-worker",
            "provider": "mock",
            "provider_options": {},
            "max_concurrency": 1,
            "runtime_options": {},
        },
    ]

    monkeypatch.setattr(
        main_module,
        "load_worker_configs",
        lambda: worker_configs,
    )
    monkeypatch.setattr(
        registry_module,
        "MockProvider",
        TrackingMockProvider,
    )

    created_providers = []
    original_create_provider = main_module.create_provider

    def track_provider_creation(provider_name=None, provider_options=None):
        provider = original_create_provider(
            provider_name=provider_name,
            provider_options=provider_options,
        )
        created_providers.append(provider)
        return provider

    monkeypatch.setattr(
        main_module,
        "create_provider",
        track_provider_creation,
    )

    original_check_once = health_module.WorkerHealthMonitor.check_once

    async def fail_second_worker_health_check(self):
        if self.worker_name == "second-worker":
            raise RuntimeError("simulated second worker health monitor crash")

        return await original_check_once(self)

    monkeypatch.setattr(
        health_module.WorkerHealthMonitor,
        "check_once",
        fail_second_worker_health_check,
    )

    with pytest.raises(
        RuntimeError,
        match="simulated second worker health monitor crash",
    ):
        async with main_module.lifespan(main_module.app):
            pytest.fail("Lifespan startup must not complete.")

    manager = main_module.app.state.worker_manager
    registry = main_module.app.state.worker_registry
    model_registry = main_module.app.state.model_registry

    assert len(created_providers) == 2
    assert all(provider.closed is True for provider in created_providers)

    assert manager.list_workers() == ()
    assert registry.list_workers() == ()
    assert await manager.snapshot() == []

    assert model_registry.list_deployments() == ()
    assert model_registry.list_models() == ()

@pytest.mark.asyncio
async def test_lifespan_waits_for_reconciler_cancellation_before_manager_shutdown(
    monkeypatch,
):
    worker_configs = [
        {
            "worker_id": "shutdown-order-worker",
            "provider": "mock",
            "provider_options": {},
            "max_concurrency": 1,
            "runtime_options": {},
        },
    ]

    monkeypatch.setattr(
        main_module,
        "load_worker_configs",
        lambda: worker_configs,
    )
    monkeypatch.setattr(
        main_module,
        "ResourceMonitor",
        FakeResourceMonitor,
    )

    async def idle_metrics_publisher(monitor):
        await asyncio.Event().wait()

    monkeypatch.setattr(
        main_module,
        "_publish_resource_metrics",
        idle_metrics_publisher,
    )

    reconcile_started = asyncio.Event()
    cancellation_received = asyncio.Event()
    allow_reconcile_to_finish = asyncio.Event()
    shutdown_started = asyncio.Event()
    events = []

    async def blocked_reconcile_once(self):
        reconcile_started.set()

        try:
            await allow_reconcile_to_finish.wait()
        except asyncio.CancelledError:
            events.append("reconcile_cancelled")
            cancellation_received.set()
            await allow_reconcile_to_finish.wait()

        events.append("reconcile_finished")
        raise asyncio.CancelledError

    async def simulate_stop_timeout(self):
        if self._stop_event is not None:
            self._stop_event.set()

        raise main_module.ReconcilerStopTimeoutError(
            "simulated reconciler stop timeout"
        )

    original_registrar_shutdown = (
        main_module.DynamicWorkerRegistrar.shutdown
    )
    original_shutdown = main_module.WorkerManager.shutdown

    async def tracked_registrar_shutdown(self):
        events.append("registrar_shutdown")
        await original_registrar_shutdown(self)

    async def tracked_shutdown(self):
        events.append("manager_shutdown")
        shutdown_started.set()
        await original_shutdown(self)

    monkeypatch.setattr(
        main_module.WorkerDiscoveryReconciler,
        "reconcile_once",
        blocked_reconcile_once,
    )
    monkeypatch.setattr(
        main_module.WorkerDiscoveryReconciler,
        "stop",
        simulate_stop_timeout,
    )
    monkeypatch.setattr(
        main_module.DynamicWorkerRegistrar,
        "shutdown",
        tracked_registrar_shutdown,
    )
    monkeypatch.setattr(
        main_module.WorkerManager,
        "shutdown",
        tracked_shutdown,
    )

    async def release_reconciler_after_cancellation():
        try:
            await asyncio.wait_for(
                cancellation_received.wait(),
                timeout=2.0,
            )
            assert not shutdown_started.is_set()
        finally:
            allow_reconcile_to_finish.set()

    release_task = asyncio.create_task(
        release_reconciler_after_cancellation()
    )

    try:
        async with main_module.lifespan(main_module.app):
            await asyncio.wait_for(
                reconcile_started.wait(),
                timeout=2.0,
            )
    finally:
        allow_reconcile_to_finish.set()
        await asyncio.gather(
            release_task,
            return_exceptions=True,
        )

    assert events == [
        "reconcile_cancelled",
        "reconcile_finished",
        "registrar_shutdown",
        "manager_shutdown",
    ]
    assert shutdown_started.is_set()

@pytest.mark.asyncio
async def test_lifespan_continues_cleanup_after_repeated_cancellation_during_resource_monitor_stop(
    monkeypatch,
):
    worker_configs = [
        {
            "worker_id": "resource-stop-worker",
            "provider": "mock",
            "provider_options": {},
            "max_concurrency": 1,
            "runtime_options": {},
        },
    ]

    monkeypatch.setattr(
        main_module,
        "load_worker_configs",
        lambda: worker_configs,
    )

    stop_started = asyncio.Event()
    stop_cancelled = asyncio.Event()
    shutdown_events = []
    entered = asyncio.Event()
    keep_lifespan_open = asyncio.Event()

    class BlockingResourceMonitor(FakeResourceMonitor):
        async def stop(self):
            self.stopped = True
            stop_started.set()

            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                stop_cancelled.set()
                raise

    monkeypatch.setattr(
        main_module,
        "ResourceMonitor",
        BlockingResourceMonitor,
    )

    async def idle_metrics_publisher(monitor):
        await asyncio.Event().wait()

    monkeypatch.setattr(
        main_module,
        "_publish_resource_metrics",
        idle_metrics_publisher,
    )

    original_registrar_shutdown = (
        main_module.DynamicWorkerRegistrar.shutdown
    )
    original_manager_shutdown = main_module.WorkerManager.shutdown

    async def tracked_registrar_shutdown(self):
        shutdown_events.append("registrar")
        await original_registrar_shutdown(self)

    async def tracked_manager_shutdown(self):
        shutdown_events.append("manager")
        await original_manager_shutdown(self)

    monkeypatch.setattr(
        main_module.DynamicWorkerRegistrar,
        "shutdown",
        tracked_registrar_shutdown,
    )
    monkeypatch.setattr(
        main_module.WorkerManager,
        "shutdown",
        tracked_manager_shutdown,
    )

    async def run_lifespan():
        async with main_module.lifespan(main_module.app):
            entered.set()
            await keep_lifespan_open.wait()

    lifespan_task = asyncio.create_task(run_lifespan())

    try:
        await asyncio.wait_for(entered.wait(), timeout=2.0)

        lifespan_task.cancel()

        await asyncio.wait_for(stop_started.wait(), timeout=2.0)

        lifespan_task.cancel()

        await asyncio.wait_for(stop_cancelled.wait(), timeout=2.0)

        result = await asyncio.gather(
            lifespan_task,
            return_exceptions=True,
        )

        assert isinstance(result[0], asyncio.CancelledError)
        assert shutdown_events == ["registrar", "manager"]

    finally:
        keep_lifespan_open.set()

        if not lifespan_task.done():
            lifespan_task.cancel()

        await asyncio.gather(
            lifespan_task,
            return_exceptions=True,
        )
