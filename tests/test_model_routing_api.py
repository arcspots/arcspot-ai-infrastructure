import asyncio
import json

import pytest
from httpx import ASGITransport, AsyncClient

import app.main as main_module
import app.providers.registry as registry_module
from app.orchestration import NoAvailableWorker


class FakeResourceMonitor:
    def __init__(self, interval_seconds=1.0):
        self.interval_seconds = interval_seconds

    async def start(self):
        pass

    async def stop(self):
        return {}

    def latest_sample(self):
        return None


def worker_config(worker_id, model_name):
    return {
        "worker_id": worker_id,
        "provider": "mock",
        "max_concurrency": 1,
        "models": [
            {
                "id": "arcspot-chat",
                "model_name": model_name,
                "capabilities": {
                    "streaming": True,
                    "tool_calling": False,
                    "max_context_tokens": 4096,
                    "max_output_tokens": 128,
                },
            }
        ],
    }


async def idle_metrics_publisher(monitor):
    await asyncio.Event().wait()


def configure_test_environment(monkeypatch, workers):
    monkeypatch.setenv("ARCSPOT_WORKERS_JSON", json.dumps(workers))
    monkeypatch.setenv("ARCSPOT_WORKER_HEALTH_INTERVAL_SECONDS", "60")
    monkeypatch.setenv("ARCSPOT_WORKER_HEALTH_TIMEOUT_SECONDS", "2")
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "4")
    monkeypatch.setenv("ARCSPOT_RATE_LIMIT_CAPACITY", "100")

    monkeypatch.setattr(
        main_module,
        "ResourceMonitor",
        FakeResourceMonitor,
    )
    monkeypatch.setattr(
        main_module,
        "_publish_resource_metrics",
        idle_metrics_publisher,
    )


@pytest.mark.asyncio
async def test_chat_completion_routes_public_alias_to_internal_model(monkeypatch):
    configure_test_environment(
        monkeypatch,
        [worker_config("worker-a", "internal-a")],
    )

    calls = []

    async with main_module.app.router.lifespan_context(main_module.app):
        provider = main_module.app.state.worker_manager.get_worker(
            "worker-a"
        ).provider

        async def recording_complete(request):
            calls.append(request.model)
            return {
                "content": "response from internal-a",
                "model": request.model,
                "finish_reason": "stop",
                "usage": {"completion_tokens": 1},
            }

        monkeypatch.setattr(provider, "complete", recording_complete)

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "arcspot-chat",
                    "messages": [
                        {"role": "user", "content": "Hello"}
                    ],
                    "stream": False,
                    "max_tokens": 2,
                },
            )

        assert response.status_code == 200
        assert calls == ["internal-a"]
        assert response.json()["model"] == "arcspot-chat"
        assert (
            response.json()["choices"][0]["message"]["content"]
            == "response from internal-a"
        )

        snapshot = await main_module.app.state.worker_manager.snapshot()
        assert all(item["active_requests"] == 0 for item in snapshot)
        assert main_module.app.state.admission_controller.active == 0


@pytest.mark.asyncio
async def test_chat_completion_failover_uses_next_deployment_internal_model(
    monkeypatch,
):
    configure_test_environment(
        monkeypatch,
        [
            worker_config("worker-a", "internal-a"),
            worker_config("worker-b", "internal-b"),
        ],
    )

    primary_calls = []
    secondary_calls = []

    async with main_module.app.router.lifespan_context(main_module.app):
        manager = main_module.app.state.worker_manager
        primary_provider = manager.get_worker("worker-a").provider
        secondary_provider = manager.get_worker("worker-b").provider

        async def failing_primary(request):
            primary_calls.append(request.model)
            raise RuntimeError("Simulated worker-a failure")

        async def successful_secondary(request):
            secondary_calls.append(request.model)
            return {
                "content": "response from worker-b",
                "model": request.model,
                "finish_reason": "stop",
                "usage": {"completion_tokens": 1},
            }

        monkeypatch.setattr(
            primary_provider,
            "complete",
            failing_primary,
        )
        monkeypatch.setattr(
            secondary_provider,
            "complete",
            successful_secondary,
        )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "arcspot-chat",
                    "messages": [
                        {"role": "user", "content": "Test failover"}
                    ],
                    "stream": False,
                    "max_tokens": 2,
                },
            )

        assert response.status_code == 200
        assert primary_calls == ["internal-a"]
        assert secondary_calls == ["internal-b"]
        assert response.json()["model"] == "arcspot-chat"
        assert (
            response.json()["choices"][0]["message"]["content"]
            == "response from worker-b"
        )

        snapshot = await manager.snapshot()
        assert all(item["active_requests"] == 0 for item in snapshot)
        assert main_module.app.state.admission_controller.active == 0
@pytest.mark.asyncio
async def test_streaming_routes_internal_model_and_preserves_public_alias(
    monkeypatch,
):
    configure_test_environment(
        monkeypatch,
        [worker_config("worker-a", "internal-a")],
    )

    received_models = []

    async with main_module.app.router.lifespan_context(main_module.app):
        provider = main_module.app.state.worker_manager.get_worker(
            "worker-a"
        ).provider

        async def recording_stream(request):
            received_models.append(request.model)
            yield {
                "content": "stream response",
                "usage": {"completion_tokens": 2},
                "finish_reason": "stop",
            }

        monkeypatch.setattr(
            provider,
            "generate_with_metadata",
            recording_stream,
            raising=False,
        )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "arcspot-chat",
                    "messages": [
                        {"role": "user", "content": "Stream test"}
                    ],
                    "stream": True,
                    "max_tokens": 2,
                },
            )

        assert response.status_code == 200
        assert received_models == ["internal-a"]
        assert "text/event-stream" in response.headers["content-type"]

        events = [
            json.loads(line.removeprefix("data: "))
            for line in response.text.splitlines()
            if line.startswith("data: ")
            and line != "data: [DONE]"
        ]

        assert events
        assert all(event["model"] == "arcspot-chat" for event in events)
        assert any(
            event.get("choices")
            and event["choices"][0].get("delta", {}).get("content")
            == "stream response"
            for event in events
        )
        assert any(event.get("usage") for event in events)
        assert "data: [DONE]" in response.text

        snapshot = await main_module.app.state.worker_manager.snapshot()
        assert all(item["active_requests"] == 0 for item in snapshot)
        assert main_module.app.state.admission_controller.active == 0


@pytest.mark.asyncio
async def test_unknown_public_model_returns_404(monkeypatch):
    configure_test_environment(
        monkeypatch,
        [worker_config("worker-a", "internal-a")],
    )

    async with main_module.app.router.lifespan_context(main_module.app):
        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "unknown-public-model",
                    "messages": [
                        {"role": "user", "content": "Hello"}
                    ],
                    "stream": False,
                    "max_tokens": 2,
                },
            )

        assert response.status_code == 404
        assert "Unknown model" in response.json()["detail"]
        assert main_module.app.state.admission_controller.active == 0

        snapshot = await main_module.app.state.worker_manager.snapshot()
        assert all(item["active_requests"] == 0 for item in snapshot)


@pytest.mark.asyncio
async def test_model_without_compatible_deployment_returns_503(monkeypatch):
    config = worker_config("worker-a", "internal-a")
    config["models"][0]["capabilities"]["max_output_tokens"] = 1

    configure_test_environment(monkeypatch, [config])

    async with main_module.app.router.lifespan_context(main_module.app):
        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "arcspot-chat",
                    "messages": [
                        {"role": "user", "content": "Need two tokens"}
                    ],
                    "stream": False,
                    "max_tokens": 2,
                },
            )

        assert response.status_code == 503
        assert "supports the requested capabilities" in response.json()["detail"]
        assert main_module.app.state.admission_controller.active == 0

        snapshot = await main_module.app.state.worker_manager.snapshot()
        assert all(item["active_requests"] == 0 for item in snapshot)


@pytest.mark.asyncio
async def test_no_healthy_eligible_worker_releases_admission_lease(
    monkeypatch,
):
    configure_test_environment(
        monkeypatch,
        [worker_config("worker-a", "internal-a")],
    )

    async with main_module.app.router.lifespan_context(main_module.app):
        async def unavailable_acquire(
            exclude_worker_ids=None,
            eligible_worker_ids=None,
        ):
            raise NoAvailableWorker()

        monkeypatch.setattr(
            main_module.app.state.orchestrator,
            "acquire",
            unavailable_acquire,
        )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "arcspot-chat",
                    "messages": [
                        {"role": "user", "content": "Hello"}
                    ],
                    "stream": False,
                    "max_tokens": 2,
                },
            )

        assert response.status_code == 503
        assert "No healthy inference worker" in response.json()["detail"]
        assert main_module.app.state.admission_controller.active == 0

        snapshot = await main_module.app.state.worker_manager.snapshot()
        assert all(item["active_requests"] == 0 for item in snapshot)



@pytest.mark.asyncio
async def test_list_models_returns_unique_public_aliases(monkeypatch):
    configure_test_environment(
        monkeypatch,
        [
            worker_config("worker-a", "internal-a"),
            worker_config("worker-b", "internal-b"),
        ],
    )

    async with main_module.app.router.lifespan_context(main_module.app):
        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await client.get("/v1/models")

        assert response.status_code == 200
        assert response.json() == {
            "object": "list",
            "data": [
                {
                    "id": "arcspot-chat",
                    "object": "model",
                    "created": 0,
                    "owned_by": "arcspot",
                }
            ],
        }


@pytest.mark.asyncio
async def test_list_models_returns_empty_catalog_for_legacy_workers(
    monkeypatch,
):
    configure_test_environment(
        monkeypatch,
        [
            {
                "worker_id": "legacy-worker",
                "provider": "mock",
                "max_concurrency": 1,
            }
        ],
    )

    async with main_module.app.router.lifespan_context(main_module.app):
        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await client.get("/v1/models")

        assert response.status_code == 200
        assert response.json() == {
            "object": "list",
            "data": [],
        }


@pytest.mark.asyncio
async def test_model_availability_reflects_orchestrator_routing_status(
    monkeypatch,
):
    configure_test_environment(
        monkeypatch,
        [
            worker_config("worker-a", "internal-a"),
            worker_config("worker-b", "internal-b"),
        ],
    )

    async with main_module.app.router.lifespan_context(main_module.app):
        orchestrator = main_module.app.state.orchestrator

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            await orchestrator.set_health_status(
                "worker-a",
                "HEALTHY",
            )
            await orchestrator.set_health_status(
                "worker-b",
                "UNHEALTHY",
            )

            response = await client.get(
                "/v1/models/arcspot-chat/availability"
            )

            assert response.status_code == 200
            assert response.json() == {
                "model": "arcspot-chat",
                "status": "available",
                "deployments": {
                    "total": 2,
                    "healthy": 1,
                    "degraded": 0,
                    "unhealthy": 1,
                    "unknown": 0,
                },
                "available_capacity": 1,
                "routable_workers": ["worker-a"],
            }

            # Occupy the healthy worker's only slot.
            capacity_lease = await orchestrator.acquire(
                eligible_worker_ids={"worker-a"},
            )

            response = await client.get(
                "/v1/models/arcspot-chat/availability"
            )

            assert response.status_code == 200
            assert response.json()["status"] == "busy"
            assert response.json()["available_capacity"] == 0
            assert response.json()["routable_workers"] == []

            await capacity_lease.release()

            response = await client.get(
                "/v1/models/arcspot-chat/availability"
            )

            assert response.status_code == 200
            assert response.json()["status"] == "available"
            assert response.json()["available_capacity"] == 1
            assert response.json()["routable_workers"] == [
                "worker-a"
            ]

            await orchestrator.set_health_status(
                "worker-a",
                "UNHEALTHY",
            )

            response = await client.get(
                "/v1/models/arcspot-chat/availability"
            )

            assert response.status_code == 200
            assert response.json()["status"] == "unavailable"
            assert response.json()["available_capacity"] == 0
            assert response.json()["routable_workers"] == []

            await orchestrator.set_health_status(
                "worker-b",
                "DEGRADED",
            )

            response = await client.get(
                "/v1/models/arcspot-chat/availability"
            )

            assert response.status_code == 200
            assert response.json()["status"] == "degraded"
            assert response.json()["routable_workers"] == [
                "worker-b"
            ]

            await orchestrator.set_health_status(
                "worker-a",
                "UNKNOWN",
            )
            await orchestrator.set_health_status(
                "worker-b",
                "UNKNOWN",
            )

            response = await client.get(
                "/v1/models/arcspot-chat/availability"
            )

            assert response.status_code == 200
            assert response.json()["status"] == "unknown"
            assert response.json()["deployments"] == {
                "total": 2,
                "healthy": 0,
                "degraded": 0,
                "unhealthy": 0,
                "unknown": 2,
            }
            assert response.json()["routable_workers"] == []


@pytest.mark.asyncio
async def test_model_availability_prefers_degraded_when_only_degraded_worker_is_routable(
    monkeypatch,
):
    configure_test_environment(
        monkeypatch,
        [
            worker_config("worker-a", "internal-a"),
            worker_config("worker-b", "internal-b"),
        ],
    )

    async with main_module.app.router.lifespan_context(main_module.app):
        orchestrator = main_module.app.state.orchestrator

        await orchestrator.set_health_status("worker-a", "HEALTHY")
        await orchestrator.set_health_status("worker-b", "DEGRADED")

        capacity_lease = await orchestrator.acquire(
            eligible_worker_ids={"worker-a"},
        )

        try:
            async with AsyncClient(
                transport=ASGITransport(app=main_module.app),
                base_url="http://test",
            ) as client:
                response = await client.get(
                    "/v1/models/arcspot-chat/availability"
                )

            assert response.status_code == 200
            assert response.json() == {
                "model": "arcspot-chat",
                "status": "degraded",
                "deployments": {
                    "total": 2,
                    "healthy": 1,
                    "degraded": 1,
                    "unhealthy": 0,
                    "unknown": 0,
                },
                "available_capacity": 1,
                "routable_workers": ["worker-b"],
            }
        finally:
            await capacity_lease.release()


@pytest.mark.asyncio
async def test_model_availability_returns_404_for_unknown_model(
    monkeypatch,
):
    configure_test_environment(
        monkeypatch,
        [worker_config("worker-a", "internal-a")],
    )

    async with main_module.app.router.lifespan_context(main_module.app):
        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await client.get(
                "/v1/models/model-that-does-not-exist/availability"
            )

        assert response.status_code == 404
        assert response.json() == {
            "detail": "Unknown model: model-that-does-not-exist"
        }

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "snapshot_mode",
    ["missing_worker", "invalid_health_status"],
)
async def test_model_availability_treats_missing_or_invalid_worker_as_unknown(
    monkeypatch,
    snapshot_mode,
):
    configure_test_environment(
        monkeypatch,
        [worker_config("worker-a", "internal-a")],
    )

    async with main_module.app.router.lifespan_context(main_module.app):
        orchestrator = main_module.app.state.orchestrator
        original_snapshot = orchestrator.snapshot

        if snapshot_mode == "missing_worker":

            async def custom_snapshot():
                return []

        else:

            async def custom_snapshot():
                records = await original_snapshot()
                records[0]["health_status"] = "MAINTENANCE"
                return records

        monkeypatch.setattr(
            orchestrator,
            "snapshot",
            custom_snapshot,
        )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await client.get(
                "/v1/models/arcspot-chat/availability"
            )

        assert response.status_code == 200
        assert response.json() == {
            "model": "arcspot-chat",
            "status": "unknown",
            "deployments": {
                "total": 1,
                "healthy": 0,
                "degraded": 0,
                "unhealthy": 0,
                "unknown": 1,
            },
            "available_capacity": 0,
            "routable_workers": [],
        }


@pytest.mark.asyncio
async def test_chat_completion_does_not_route_stale_deployment_after_worker_replacement(
    monkeypatch,
):
    configure_test_environment(
        monkeypatch,
        [worker_config("worker-a", "internal-old")],
    )

    async with main_module.app.router.lifespan_context(main_module.app):
        manager = main_module.app.state.worker_manager
        orchestrator = main_module.app.state.orchestrator

        entered_acquire = asyncio.Event()
        resume_acquire = asyncio.Event()
        original_acquire = orchestrator.acquire

        async def paused_acquire(
            *,
            exclude_worker_ids=None,
            eligible_worker_ids=None,
        ):
            entered_acquire.set()
            await resume_acquire.wait()

            return await original_acquire(
                exclude_worker_ids=exclude_worker_ids,
                eligible_worker_ids=eligible_worker_ids,
            )

        monkeypatch.setattr(
            orchestrator,
            "acquire",
            paused_acquire,
        )

        received_models = []

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:

            request_task = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "arcspot-chat",
                        "messages": [
                            {"role": "user", "content": "Race condition test"}
                        ],
                        "stream": False,
                        "max_tokens": 2,
                    },
                )
            )

            try:
                await asyncio.wait_for(
                    entered_acquire.wait(),
                    timeout=2,
                )

                # The request has already captured the old deployment,
                # but has not acquired the worker lease yet.
                await manager.unregister_worker("worker-a")

                replacement_provider = main_module.create_provider("mock")

                async def replacement_complete(request):
                    received_models.append(request.model)
                    return {
                        "content": "response from replacement",
                        "model": request.model,
                        "finish_reason": "stop",
                        "usage": {"completion_tokens": 1},
                    }

                monkeypatch.setattr(
                    replacement_provider,
                    "complete",
                    replacement_complete,
                )

                await manager.register_worker(
                    "worker-a",
                    replacement_provider,
                    model_deployments=(
                        main_module.ModelDeployment(
                            model_id="arcspot-chat",
                            worker_id="worker-a",
                            model_name="internal-new",
                            capabilities=main_module.ModelCapabilities(
                                streaming=True,
                                max_context_tokens=4096,
                                max_output_tokens=128,
                            ),
                        ),
                    ),
                )

            finally:
                resume_acquire.set()

            response = await asyncio.wait_for(
                request_task,
                timeout=5,
            )

        assert response.status_code == 200
        assert received_models == ["internal-new"]
        assert response.json()["model"] == "arcspot-chat"

        snapshot = await manager.snapshot()
        assert all(item["active_requests"] == 0 for item in snapshot)
        assert main_module.app.state.admission_controller.active == 0

@pytest.mark.asyncio
async def test_failover_refreshes_deployment_after_worker_replacement(
    monkeypatch,
):
    configure_test_environment(
        monkeypatch,
        [
            worker_config("worker-a", "internal-a"),
            worker_config("worker-b", "internal-b"),
        ],
    )

    primary_calls = []
    replacement_calls = []

    async with main_module.app.router.lifespan_context(main_module.app):
        manager = main_module.app.state.worker_manager
        orchestrator = main_module.app.state.orchestrator

        primary_provider = manager.get_worker("worker-a").provider

        async def failing_primary(request):
            primary_calls.append(request.model)
            raise RuntimeError("Simulated worker-a failure")

        monkeypatch.setattr(
            primary_provider,
            "complete",
            failing_primary,
        )

        entered_failover = asyncio.Event()
        resume_failover = asyncio.Event()
        original_acquire = orchestrator.acquire
        acquire_calls = 0

        async def paused_failover_acquire(
            *,
            exclude_worker_ids=None,
            eligible_worker_ids=None,
        ):
            nonlocal acquire_calls
            acquire_calls += 1

            if acquire_calls == 2:
                entered_failover.set()
                await resume_failover.wait()

            return await original_acquire(
                exclude_worker_ids=exclude_worker_ids,
                eligible_worker_ids=eligible_worker_ids,
            )

        monkeypatch.setattr(
            orchestrator,
            "acquire",
            paused_failover_acquire,
        )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            request_task = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "arcspot-chat",
                        "messages": [
                            {"role": "user", "content": "Failover race test"}
                        ],
                        "stream": False,
                        "max_tokens": 2,
                    },
                )
            )

            try:
                await asyncio.wait_for(
                    entered_failover.wait(),
                    timeout=3,
                )

                await manager.unregister_worker("worker-b")

                replacement_provider = main_module.create_provider("mock")

                async def replacement_complete(request):
                    replacement_calls.append(request.model)
                    return {
                        "content": "response from replacement worker-b",
                        "model": request.model,
                        "finish_reason": "stop",
                        "usage": {"completion_tokens": 1},
                    }

                monkeypatch.setattr(
                    replacement_provider,
                    "complete",
                    replacement_complete,
                )

                await manager.register_worker(
                    "worker-b",
                    replacement_provider,
                    model_deployments=(
                        main_module.ModelDeployment(
                            model_id="arcspot-chat",
                            worker_id="worker-b",
                            model_name="internal-new",
                            capabilities=main_module.ModelCapabilities(
                                streaming=True,
                                max_context_tokens=4096,
                                max_output_tokens=128,
                            ),
                        ),
                    ),
                )

            finally:
                resume_failover.set()

            response = await asyncio.wait_for(
                request_task,
                timeout=5,
            )

        assert response.status_code == 200
        assert primary_calls == ["internal-a"]
        assert replacement_calls == ["internal-new"]
        assert response.json()["model"] == "arcspot-chat"
        assert (
            response.json()["choices"][0]["message"]["content"]
            == "response from replacement worker-b"
        )

        snapshot = await manager.snapshot()
        assert all(item["active_requests"] == 0 for item in snapshot)
        assert main_module.app.state.admission_controller.active == 0

@pytest.mark.asyncio
async def test_chat_completion_refreshes_eligible_workers_after_worker_id_changes(
    monkeypatch,
):
    configure_test_environment(
        monkeypatch,
        [worker_config("worker-a", "internal-old")],
    )

    async with main_module.app.router.lifespan_context(main_module.app):
        manager = main_module.app.state.worker_manager
        orchestrator = main_module.app.state.orchestrator

        entered_acquire = asyncio.Event()
        resume_acquire = asyncio.Event()
        original_acquire = orchestrator.acquire

        async def paused_acquire(
            *,
            exclude_worker_ids=None,
            eligible_worker_ids=None,
        ):
            entered_acquire.set()
            await resume_acquire.wait()

            return await original_acquire(
                exclude_worker_ids=exclude_worker_ids,
                eligible_worker_ids=eligible_worker_ids,
            )

        monkeypatch.setattr(
            orchestrator,
            "acquire",
            paused_acquire,
        )

        received_models = []

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            request_task = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "arcspot-chat",
                        "messages": [
                            {"role": "user", "content": "Worker identity race test"}
                        ],
                        "stream": False,
                        "max_tokens": 2,
                    },
                )
            )

            try:
                await asyncio.wait_for(
                    entered_acquire.wait(),
                    timeout=2,
                )

                await manager.unregister_worker("worker-a")

                replacement_provider = main_module.create_provider("mock")

                async def replacement_complete(request):
                    received_models.append(request.model)
                    return {
                        "content": "response from worker-b",
                        "model": request.model,
                        "finish_reason": "stop",
                        "usage": {"completion_tokens": 1},
                    }

                monkeypatch.setattr(
                    replacement_provider,
                    "complete",
                    replacement_complete,
                )

                await manager.register_worker(
                    "worker-b",
                    replacement_provider,
                    model_deployments=(
                        main_module.ModelDeployment(
                            model_id="arcspot-chat",
                            worker_id="worker-b",
                            model_name="internal-new",
                            capabilities=main_module.ModelCapabilities(
                                streaming=True,
                                max_context_tokens=4096,
                                max_output_tokens=128,
                            ),
                        ),
                    ),
                )

            finally:
                resume_acquire.set()

            response = await asyncio.wait_for(
                request_task,
                timeout=5,
            )

        assert response.status_code == 200
        assert received_models == ["internal-new"]
        assert response.json()["model"] == "arcspot-chat"
        assert (
            response.json()["choices"][0]["message"]["content"]
            == "response from worker-b"
        )

        snapshot = await manager.snapshot()
        assert all(item["active_requests"] == 0 for item in snapshot)
        assert main_module.app.state.admission_controller.active == 0


@pytest.mark.asyncio
async def test_chat_completion_skips_worker_after_deployment_removed_during_acquire(
    monkeypatch,
):
    configure_test_environment(
        monkeypatch,
        [
            worker_config("worker-a", "internal-a"),
            worker_config("worker-b", "internal-b"),
        ],
    )

    async with main_module.app.router.lifespan_context(main_module.app):
        manager = main_module.app.state.worker_manager
        orchestrator = main_module.app.state.orchestrator
        model_registry = main_module.app.state.model_registry

        primary_calls = []
        secondary_calls = []

        primary_provider = manager.get_worker("worker-a").provider
        secondary_provider = manager.get_worker("worker-b").provider

        async def primary_complete(request):
            primary_calls.append(request.model)
            raise AssertionError(
                "A worker without a compatible deployment must not be called."
            )

        async def secondary_complete(request):
            secondary_calls.append(request.model)
            return {
                "content": "response from worker-b",
                "model": request.model,
                "finish_reason": "stop",
                "usage": {"completion_tokens": 1},
            }

        monkeypatch.setattr(
            primary_provider,
            "complete",
            primary_complete,
        )
        monkeypatch.setattr(
            secondary_provider,
            "complete",
            secondary_complete,
        )

        entered_acquire = asyncio.Event()
        resume_acquire = asyncio.Event()
        original_acquire = orchestrator.acquire
        acquire_calls = []

        async def paused_acquire(
            *,
            exclude_worker_ids=None,
            eligible_worker_ids=None,
        ):
            acquire_calls.append({
                "excluded": set(exclude_worker_ids or ()),
                "eligible": (
                    set(eligible_worker_ids)
                    if eligible_worker_ids is not None
                    else None
                ),
            })

            if len(acquire_calls) == 1:
                entered_acquire.set()
                await resume_acquire.wait()

            return await original_acquire(
                exclude_worker_ids=exclude_worker_ids,
                eligible_worker_ids=eligible_worker_ids,
            )

        monkeypatch.setattr(
            orchestrator,
            "acquire",
            paused_acquire,
        )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            request_task = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "arcspot-chat",
                        "messages": [
                            {
                                "role": "user",
                                "content": "Deployment removal race test",
                            }
                        ],
                        "stream": False,
                        "max_tokens": 2,
                    },
                )
            )

            try:
                await asyncio.wait_for(
                    entered_acquire.wait(),
                    timeout=2,
                )

                removed = model_registry.unregister_worker("worker-a")

                assert len(removed) == 1
                assert manager.get_worker("worker-a") is not None
                assert model_registry.eligible_worker_ids(
                    "arcspot-chat"
                ) == ("worker-b",)

            finally:
                resume_acquire.set()

            response = await asyncio.wait_for(
                request_task,
                timeout=5,
            )

        assert response.status_code == 200
        assert primary_calls == []
        assert secondary_calls == ["internal-b"]
        assert len(acquire_calls) == 2
        assert "worker-a" in acquire_calls[1]["excluded"]
        assert acquire_calls[1]["eligible"] == {"worker-b"}

        snapshot = await manager.snapshot()
        assert all(item["active_requests"] == 0 for item in snapshot)
        assert main_module.app.state.admission_controller.active == 0


@pytest.mark.asyncio
async def test_failover_skips_worker_after_deployment_removed_during_acquire(
    monkeypatch,
):
    configure_test_environment(
        monkeypatch,
        [
            worker_config("worker-a", "internal-a"),
            worker_config("worker-b", "internal-b"),
            worker_config("worker-c", "internal-c"),
        ],
    )

    async with main_module.app.router.lifespan_context(main_module.app):
        manager = main_module.app.state.worker_manager
        orchestrator = main_module.app.state.orchestrator
        model_registry = main_module.app.state.model_registry

        primary_calls = []
        stale_calls = []
        fallback_calls = []

        primary_provider = manager.get_worker("worker-a").provider
        stale_provider = manager.get_worker("worker-b").provider
        fallback_provider = manager.get_worker("worker-c").provider

        async def failing_primary(request):
            primary_calls.append(request.model)
            raise RuntimeError("Simulated primary worker failure")

        async def stale_complete(request):
            stale_calls.append(request.model)
            raise AssertionError(
                "A worker without a deployment must not receive the request."
            )

        async def fallback_complete(request):
            fallback_calls.append(request.model)
            return {
                "content": "response from worker-c",
                "model": request.model,
                "finish_reason": "stop",
                "usage": {"completion_tokens": 1},
            }

        monkeypatch.setattr(primary_provider, "complete", failing_primary)
        monkeypatch.setattr(stale_provider, "complete", stale_complete)
        monkeypatch.setattr(fallback_provider, "complete", fallback_complete)

        entered_failover = asyncio.Event()
        resume_failover = asyncio.Event()
        original_acquire = orchestrator.acquire
        acquire_calls = []

        async def paused_failover_acquire(
            *,
            exclude_worker_ids=None,
            eligible_worker_ids=None,
        ):
            acquire_calls.append({
                "excluded": set(exclude_worker_ids or ()),
                "eligible": (
                    set(eligible_worker_ids)
                    if eligible_worker_ids is not None
                    else None
                ),
            })

            if len(acquire_calls) == 2:
                entered_failover.set()
                await resume_failover.wait()

            return await original_acquire(
                exclude_worker_ids=exclude_worker_ids,
                eligible_worker_ids=eligible_worker_ids,
            )

        monkeypatch.setattr(
            orchestrator,
            "acquire",
            paused_failover_acquire,
        )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            request_task = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "arcspot-chat",
                        "messages": [
                            {
                                "role": "user",
                                "content": "Failover deployment removal race",
                            }
                        ],
                        "stream": False,
                        "max_tokens": 2,
                    },
                )
            )

            try:
                await asyncio.wait_for(
                    entered_failover.wait(),
                    timeout=3,
                )

                removed = model_registry.unregister_worker("worker-b")

                assert len(removed) == 1
                assert manager.get_worker("worker-b") is not None
                assert model_registry.eligible_worker_ids(
                    "arcspot-chat"
                ) == ("worker-a", "worker-c")

            finally:
                resume_failover.set()

            response = await asyncio.wait_for(
                request_task,
                timeout=5,
            )

        assert response.status_code == 200
        assert primary_calls == ["internal-a"]
        assert stale_calls == []
        assert fallback_calls == ["internal-c"]
        assert len(acquire_calls) == 3
        assert "worker-b" in acquire_calls[2]["excluded"]
        assert acquire_calls[2]["eligible"] == {"worker-a", "worker-c"}

        assert response.json()["model"] == "arcspot-chat"
        assert (
            response.json()["choices"][0]["message"]["content"]
            == "response from worker-c"
        )

        snapshot = await manager.snapshot()
        assert all(item["active_requests"] == 0 for item in snapshot)
        assert main_module.app.state.admission_controller.active == 0


@pytest.mark.asyncio
async def test_failover_refreshes_snapshot_after_no_available_worker(
    monkeypatch,
):
    from app.orchestration import NoAvailableWorker

    configure_test_environment(
        monkeypatch,
        [
            worker_config("worker-a", "internal-a"),
            worker_config("worker-b", "internal-b"),
        ],
    )

    async with main_module.app.router.lifespan_context(main_module.app):
        manager = main_module.app.state.worker_manager
        orchestrator = main_module.app.state.orchestrator
        model_registry = main_module.app.state.model_registry

        removed_deployments = model_registry.unregister_worker("worker-b")

        assert len(removed_deployments) == 1
        assert model_registry.eligible_worker_ids(
            "arcspot-chat"
        ) == ("worker-a",)

        primary_calls = []
        fallback_calls = []

        primary_provider = manager.get_worker("worker-a").provider
        fallback_provider = manager.get_worker("worker-b").provider

        async def failing_primary(request):
            primary_calls.append(request.model)
            raise RuntimeError("Simulated primary worker failure")

        async def fallback_complete(request):
            fallback_calls.append(request.model)
            return {
                "content": "response after snapshot refresh",
                "model": request.model,
                "finish_reason": "stop",
                "usage": {"completion_tokens": 1},
            }

        monkeypatch.setattr(primary_provider, "complete", failing_primary)
        monkeypatch.setattr(fallback_provider, "complete", fallback_complete)

        original_acquire = orchestrator.acquire
        acquire_calls = []

        async def controlled_acquire(
            *,
            exclude_worker_ids=None,
            eligible_worker_ids=None,
        ):
            acquire_calls.append({
                "excluded": set(exclude_worker_ids or ()),
                "eligible": (
                    set(eligible_worker_ids)
                    if eligible_worker_ids is not None
                    else None
                ),
            })

            if len(acquire_calls) == 2:
                model_registry.register_deployment(removed_deployments[0])

            return await original_acquire(
                exclude_worker_ids=exclude_worker_ids,
                eligible_worker_ids=eligible_worker_ids,
            )

        monkeypatch.setattr(
            orchestrator,
            "acquire",
            controlled_acquire,
        )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "arcspot-chat",
                    "messages": [
                        {
                            "role": "user",
                            "content": "Test snapshot refresh after unavailable worker",
                        }
                    ],
                    "stream": False,
                    "max_tokens": 2,
                },
            )

        assert response.status_code == 200
        assert primary_calls == ["internal-a"]
        assert fallback_calls == ["internal-b"]

        assert len(acquire_calls) == 3

        assert acquire_calls[1]["excluded"] == {"worker-a"}
        assert acquire_calls[1]["eligible"] == {"worker-a"}

        assert acquire_calls[2]["excluded"] == {"worker-a"}
        assert acquire_calls[2]["eligible"] == {"worker-a", "worker-b"}

        assert response.json()["model"] == "arcspot-chat"
        assert (
            response.json()["choices"][0]["message"]["content"]
            == "response after snapshot refresh"
        )

        snapshot = await manager.snapshot()
        assert all(item["active_requests"] == 0 for item in snapshot)
        assert main_module.app.state.admission_controller.active == 0


@pytest.mark.asyncio
async def test_failover_returns_502_when_model_loses_all_deployments(
    monkeypatch,
):
    configure_test_environment(
        monkeypatch,
        [
            worker_config("worker-a", "internal-a"),
            worker_config("worker-b", "internal-b"),
        ],
    )

    async with main_module.app.router.lifespan_context(main_module.app):
        manager = main_module.app.state.worker_manager
        orchestrator = main_module.app.state.orchestrator
        model_registry = main_module.app.state.model_registry

        primary_calls = []
        secondary_calls = []

        primary_provider = manager.get_worker("worker-a").provider
        secondary_provider = manager.get_worker("worker-b").provider

        async def failing_primary(request):
            primary_calls.append(request.model)
            raise RuntimeError("Simulated primary failure")

        async def unexpected_secondary(request):
            secondary_calls.append(request.model)
            raise AssertionError(
                "Worker without a registered deployment must not execute."
            )

        monkeypatch.setattr(primary_provider, "complete", failing_primary)
        monkeypatch.setattr(secondary_provider, "complete", unexpected_secondary)

        entered_failover = asyncio.Event()
        resume_failover = asyncio.Event()
        original_acquire = orchestrator.acquire
        acquire_calls = []

        async def paused_failover_acquire(
            *,
            exclude_worker_ids=None,
            eligible_worker_ids=None,
        ):
            acquire_calls.append({
                "excluded": set(exclude_worker_ids or ()),
                "eligible": (
                    set(eligible_worker_ids)
                    if eligible_worker_ids is not None
                    else None
                ),
            })

            if len(acquire_calls) == 2:
                entered_failover.set()
                await resume_failover.wait()

            return await original_acquire(
                exclude_worker_ids=exclude_worker_ids,
                eligible_worker_ids=eligible_worker_ids,
            )

        monkeypatch.setattr(
            orchestrator,
            "acquire",
            paused_failover_acquire,
        )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            request_task = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "arcspot-chat",
                        "messages": [
                            {
                                "role": "user",
                                "content": "Model deployment removal during failover",
                            }
                        ],
                        "stream": False,
                        "max_tokens": 2,
                    },
                )
            )

            try:
                await asyncio.wait_for(
                    entered_failover.wait(),
                    timeout=3,
                )

                removed_a = model_registry.unregister_worker("worker-a")
                removed_b = model_registry.unregister_worker("worker-b")

                assert len(removed_a) == 1
                assert len(removed_b) == 1
                assert model_registry.list_deployments() == ()

            finally:
                resume_failover.set()

            response = await asyncio.wait_for(request_task, timeout=5)

        assert response.status_code == 502
        assert primary_calls == ["internal-a"]
        assert secondary_calls == []

        assert len(acquire_calls) == 3
        assert acquire_calls[1]["excluded"] == {"worker-a"}
        assert acquire_calls[1]["eligible"] == {"worker-a", "worker-b"}
        assert acquire_calls[2]["excluded"] == {"worker-a", "worker-b"}
        assert acquire_calls[2]["eligible"] == set()

        snapshot = await manager.snapshot()
        assert len(snapshot) == 2
        assert all(item["active_requests"] == 0 for item in snapshot)
        assert main_module.app.state.admission_controller.active == 0
        assert main_module.app.state.admission_controller.waiting == 0


@pytest.mark.asyncio
async def test_failover_skips_worker_with_open_circuit_and_releases_lease(
    monkeypatch,
):
    from app.circuit_breaker import CircuitOpenError, CircuitState

    configure_test_environment(
        monkeypatch,
        [
            worker_config("worker-a", "internal-a"),
            worker_config("worker-b", "internal-b"),
            worker_config("worker-c", "internal-c"),
        ],
    )

    async with main_module.app.router.lifespan_context(main_module.app):
        manager = main_module.app.state.worker_manager
        orchestrator = main_module.app.state.orchestrator

        primary_runtime = manager.get_worker("worker-a")
        secondary_runtime = manager.get_worker("worker-b")
        fallback_runtime = manager.get_worker("worker-c")

        primary_calls = []
        secondary_calls = []
        fallback_calls = []
        acquired_worker_ids = []

        async def failing_primary(request):
            primary_calls.append(request.model)
            raise RuntimeError("Simulated primary failure")

        async def unexpected_secondary(request):
            secondary_calls.append(request.model)
            raise AssertionError(
                "Worker with open circuit must not execute inference."
            )

        async def successful_fallback(request):
            fallback_calls.append(request.model)
            return {
                "content": "response from worker-c",
                "model": request.model,
                "finish_reason": "stop",
                "usage": {"completion_tokens": 1},
            }

        async def reject_secondary():
            raise CircuitOpenError(
                retry_after=4.0,
                state=CircuitState.OPEN,
            )

        monkeypatch.setattr(
            primary_runtime.provider,
            "complete",
            failing_primary,
        )
        monkeypatch.setattr(
            secondary_runtime.provider,
            "complete",
            unexpected_secondary,
        )
        monkeypatch.setattr(
            fallback_runtime.provider,
            "complete",
            successful_fallback,
        )
        monkeypatch.setattr(
            secondary_runtime.circuit_breaker,
            "acquire",
            reject_secondary,
        )

        original_acquire = orchestrator.acquire

        async def recording_acquire(
            *,
            exclude_worker_ids=None,
            eligible_worker_ids=None,
        ):
            lease = await original_acquire(
                exclude_worker_ids=exclude_worker_ids,
                eligible_worker_ids=eligible_worker_ids,
            )
            acquired_worker_ids.append(lease.worker.worker_id)
            return lease

        monkeypatch.setattr(
            orchestrator,
            "acquire",
            recording_acquire,
        )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "arcspot-chat",
                    "messages": [
                        {
                            "role": "user",
                            "content": "Test failover with open secondary circuit",
                        }
                    ],
                    "stream": False,
                    "max_tokens": 2,
                },
            )

        assert response.status_code == 200
        assert acquired_worker_ids == [
            "worker-a",
            "worker-b",
            "worker-c",
        ]

        assert primary_calls == ["internal-a"]
        assert secondary_calls == []
        assert fallback_calls == ["internal-c"]

        assert response.json()["model"] == "arcspot-chat"
        assert (
            response.json()["choices"][0]["message"]["content"]
            == "response from worker-c"
        )

        snapshot = await manager.snapshot()
        assert len(snapshot) == 3
        assert all(
            item["active_requests"] == 0
            for item in snapshot
        )
        assert main_module.app.state.admission_controller.active == 0


@pytest.mark.asyncio
async def test_failover_releases_lease_when_secondary_circuit_acquire_fails(
    monkeypatch,
):
    configure_test_environment(
        monkeypatch,
        [
            worker_config("worker-a", "internal-a"),
            worker_config("worker-b", "internal-b"),
        ],
    )

    async with main_module.app.router.lifespan_context(main_module.app):
        manager = main_module.app.state.worker_manager
        orchestrator = main_module.app.state.orchestrator

        primary_runtime = manager.get_worker("worker-a")
        secondary_runtime = manager.get_worker("worker-b")

        primary_calls = []
        secondary_calls = []
        acquired_worker_ids = []

        async def failing_primary(request):
            primary_calls.append(request.model)
            raise RuntimeError("Simulated primary failure")

        async def unexpected_secondary(request):
            secondary_calls.append(request.model)
            raise AssertionError(
                "Secondary provider must not execute."
            )

        async def fail_secondary_circuit_acquire():
            raise RuntimeError("Simulated secondary circuit failure")

        monkeypatch.setattr(
            primary_runtime.provider,
            "complete",
            failing_primary,
        )
        monkeypatch.setattr(
            secondary_runtime.provider,
            "complete",
            unexpected_secondary,
        )
        monkeypatch.setattr(
            secondary_runtime.circuit_breaker,
            "acquire",
            fail_secondary_circuit_acquire,
        )

        original_acquire = orchestrator.acquire

        async def recording_acquire(
            *,
            exclude_worker_ids=None,
            eligible_worker_ids=None,
        ):
            lease = await original_acquire(
                exclude_worker_ids=exclude_worker_ids,
                eligible_worker_ids=eligible_worker_ids,
            )
            acquired_worker_ids.append(lease.worker.worker_id)
            return lease

        monkeypatch.setattr(
            orchestrator,
            "acquire",
            recording_acquire,
        )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "arcspot-chat",
                    "messages": [
                        {
                            "role": "user",
                            "content": "Test unexpected circuit acquisition failure",
                        }
                    ],
                    "stream": False,
                    "max_tokens": 2,
                },
            )

        assert response.status_code == 502
        assert acquired_worker_ids == ["worker-a", "worker-b"]
        assert primary_calls == ["internal-a"]
        assert secondary_calls == []

        snapshot = await manager.snapshot()
        assert all(
            item["active_requests"] == 0
            for item in snapshot
        )
        assert main_module.app.state.admission_controller.active == 0



# ============================================================
# TOKEN-AWARE GATEWAY INTEGRATION
# ============================================================

def token_worker_config(worker_id, model_name, capacity=100):
    config = worker_config(worker_id, model_name)
    config["token_capacity"] = capacity
    config["max_concurrency"] = 4
    return config


def token_request_payload(stream=False):
    return {
        "model": "arcspot-chat",
        "messages": [
            {"role": "user", "content": "Explain KV cache."}
        ],
        "stream": stream,
        "max_tokens": 32,
    }


def token_completion(request, prompt_tokens=60):
    return {
        "content": "Token-aware response",
        "model": request.model,
        "finish_reason": "stop",
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 4,
            "total_tokens": prompt_tokens + 4,
        },
    }


def token_worker_state(record):
    return (
        record.active_requests,
        record.token_budget.reserved,
        record.token_budget.available,
    )


def assert_token_gateway_idle():
    state = main_module.app.state

    assert state.admission_controller.active == 0
    assert state.admission_controller.waiting == 0

    for record in state.orchestrator.registry.list_workers():
        assert record.active_requests == 0

        if record.token_budget is not None:
            assert record.token_budget.reserved == 0
            assert (
                record.token_budget.available
                == record.token_budget.capacity
            )


@pytest.mark.asyncio
async def test_token_gateway_concurrent_capacity_exhaustion(monkeypatch):
    configure_test_environment(
        monkeypatch,
        [token_worker_config("token-a", "internal-a")],
    )

    entered = asyncio.Event()
    release = asyncio.Event()
    executions = []

    async with main_module.app.router.lifespan_context(main_module.app):
        state = main_module.app.state
        record = state.orchestrator.registry.get("token-a")
        provider = record.provider

        assert record.token_budget.capacity == 100

        async def count_prompt_tokens(request):
            return 60

        async def controlled_complete(request):
            executions.append(request.model)
            entered.set()
            await release.wait()
            return token_completion(request)

        monkeypatch.setattr(
            provider, "count_prompt_tokens", count_prompt_tokens
        )
        monkeypatch.setattr(
            provider, "complete", controlled_complete
        )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            task = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    json=token_request_payload(),
                )
            )

            try:
                await asyncio.wait_for(entered.wait(), timeout=5)

                assert token_worker_state(record) == (1, 92, 8)
                assert state.admission_controller.active == 1

                rejected = await asyncio.wait_for(
                    client.post(
                        "/v1/chat/completions",
                        json=token_request_payload(),
                    ),
                    timeout=5,
                )

                assert rejected.status_code == 503
                assert executions == ["internal-a"]
                assert token_worker_state(record) == (1, 92, 8)
                assert state.admission_controller.active == 1

                release.set()

                response = await asyncio.wait_for(task, timeout=5)

                assert response.status_code == 200
                assert_token_gateway_idle()

                recovered = await asyncio.wait_for(
                    client.post(
                        "/v1/chat/completions",
                        json=token_request_payload(),
                    ),
                    timeout=5,
                )

                assert recovered.status_code == 200
                assert executions == ["internal-a", "internal-a"]
                assert_token_gateway_idle()

            finally:
                release.set()

                if not task.done():
                    task.cancel()

                await asyncio.gather(
                    task,
                    return_exceptions=True,
                )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "native_count",
    [None, 100, "error"],
)
async def test_token_gateway_rejects_unavailable_budget(
    monkeypatch,
    native_count,
):
    configure_test_environment(
        monkeypatch,
        [token_worker_config("token-reject", "internal-a")],
    )

    executions = []

    async with main_module.app.router.lifespan_context(main_module.app):
        state = main_module.app.state
        record = state.orchestrator.registry.get("token-reject")

        async def count_prompt_tokens(request):
            if native_count == "error":
                raise RuntimeError("Native tokenizer unavailable")

            return native_count

        async def recording_complete(request):
            executions.append(request.model)
            return token_completion(request)

        monkeypatch.setattr(
            record.provider,
            "count_prompt_tokens",
            count_prompt_tokens,
        )
        monkeypatch.setattr(
            record.provider,
            "complete",
            recording_complete,
        )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await asyncio.wait_for(
                client.post(
                    "/v1/chat/completions",
                    json=token_request_payload(),
                ),
                timeout=5,
            )

        assert response.status_code == 503
        assert executions == []
        assert_token_gateway_idle()


@pytest.mark.asyncio
async def test_token_gateway_failover_transfers_reservation(monkeypatch):
    configure_test_environment(
        monkeypatch,
        [
            token_worker_config("token-a", "internal-a", 200),
            token_worker_config("token-b", "internal-b", 200),
        ],
    )

    observations = []

    async with main_module.app.router.lifespan_context(main_module.app):
        state = main_module.app.state

        first = state.orchestrator.registry.get("token-a")
        second = state.orchestrator.registry.get("token-b")

        async def count_first(request):
            return 60

        async def count_second(request):
            return 90

        def observe(stage, request):
            observations.append({
                "stage": stage,
                "model": request.model,
                "first": token_worker_state(first),
                "second": token_worker_state(second),
                "admission": state.admission_controller.active,
            })

        async def failing_complete(request):
            observe("primary", request)
            raise RuntimeError("Primary inference failed")

        async def successful_complete(request):
            observe("secondary", request)
            return token_completion(request, prompt_tokens=90)

        monkeypatch.setattr(
            first.provider, "count_prompt_tokens", count_first
        )
        monkeypatch.setattr(
            second.provider, "count_prompt_tokens", count_second
        )
        monkeypatch.setattr(
            first.provider, "complete", failing_complete
        )
        monkeypatch.setattr(
            second.provider, "complete", successful_complete
        )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await asyncio.wait_for(
                client.post(
                    "/v1/chat/completions",
                    json=token_request_payload(),
                ),
                timeout=5,
            )

        assert response.status_code == 200
        assert response.json()["model"] == "arcspot-chat"
        assert response.json()["usage"]["prompt_tokens"] == 90

        assert observations == [
            {
                "stage": "primary",
                "model": "internal-a",
                "first": (1, 92, 108),
                "second": (0, 0, 200),
                "admission": 1,
            },
            {
                "stage": "secondary",
                "model": "internal-b",
                "first": (0, 0, 200),
                "second": (1, 122, 78),
                "admission": 1,
            },
        ]

        assert_token_gateway_idle()


@pytest.mark.asyncio
async def test_token_gateway_streaming_releases_reservation(monkeypatch):
    configure_test_environment(
        monkeypatch,
        [token_worker_config("token-stream", "internal-a")],
    )

    observations = []

    async with main_module.app.router.lifespan_context(main_module.app):
        state = main_module.app.state
        record = state.orchestrator.registry.get("token-stream")

        async def count_prompt_tokens(request):
            return 60

        async def controlled_stream(request):
            for chunk in ("Token-aware ", "stream"):
                observations.append((
                    request.model,
                    token_worker_state(record),
                    state.admission_controller.active,
                ))

                yield chunk

        monkeypatch.setattr(
            record.provider,
            "count_prompt_tokens",
            count_prompt_tokens,
        )
        monkeypatch.setattr(
            record.provider,
            "generate",
            controlled_stream,
        )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await asyncio.wait_for(
                client.post(
                    "/v1/chat/completions",
                    json=token_request_payload(stream=True),
                ),
                timeout=5,
            )

        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        assert "[DONE]" in response.text

        assert observations == [
            ("internal-a", (1, 92, 8), 1),
            ("internal-a", (1, 92, 8), 1),
        ]

        assert_token_gateway_idle()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phase",
    ["tokenization", "generation"],
)
async def test_token_gateway_cancellation_releases_resources(
    monkeypatch,
    phase,
):
    configure_test_environment(
        monkeypatch,
        [token_worker_config("token-cancel", "internal-a")],
    )

    entered = asyncio.Event()
    exited = asyncio.Event()

    async with main_module.app.router.lifespan_context(main_module.app):
        state = main_module.app.state
        record = state.orchestrator.registry.get("token-cancel")

        async def wait_until_cancelled():
            entered.set()

            try:
                await asyncio.Future()
            finally:
                exited.set()

        async def count_prompt_tokens(request):
            if phase == "tokenization":
                await wait_until_cancelled()

            return 60

        async def controlled_complete(request):
            if phase == "generation":
                await wait_until_cancelled()

            return token_completion(request)

        monkeypatch.setattr(
            record.provider,
            "count_prompt_tokens",
            count_prompt_tokens,
        )
        monkeypatch.setattr(
            record.provider,
            "complete",
            controlled_complete,
        )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            task = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    json=token_request_payload(),
                )
            )

            try:
                await asyncio.wait_for(entered.wait(), timeout=5)

                assert state.admission_controller.active == 1

                if phase == "tokenization":
                    assert token_worker_state(record) == (0, 0, 100)
                else:
                    assert token_worker_state(record) == (1, 92, 8)

            finally:
                task.cancel()

                result = await asyncio.wait_for(
                    asyncio.gather(task, return_exceptions=True),
                    timeout=5,
                )

        assert isinstance(result[0], asyncio.CancelledError)
        assert exited.is_set()

        assert_token_gateway_idle()



@pytest.mark.asyncio
async def test_token_gateway_stream_disconnect_releases_resources(
    monkeypatch,
):
    configure_test_environment(
        monkeypatch,
        [token_worker_config("token-disconnect", "internal-a")],
    )

    first_chunk_sent = asyncio.Event()
    generation_waiting = asyncio.Event()
    generation_exited = asyncio.Event()
    disconnect = asyncio.Event()

    observations = []
    response_status = []

    async with main_module.app.router.lifespan_context(main_module.app):
        state = main_module.app.state
        record = state.orchestrator.registry.get("token-disconnect")

        async def count_prompt_tokens(request):
            return 60

        async def controlled_stream(request):
            try:
                observations.append((
                    request.model,
                    token_worker_state(record),
                    state.admission_controller.active,
                ))

                yield "TOKEN_DISCONNECT_PROBE"

                generation_waiting.set()
                await asyncio.Future()

            finally:
                generation_exited.set()

        monkeypatch.setattr(
            record.provider,
            "count_prompt_tokens",
            count_prompt_tokens,
        )

        monkeypatch.setattr(
            record.provider,
            "generate",
            controlled_stream,
        )

        body = json.dumps(
            token_request_payload(stream=True)
        ).encode("utf-8")

        scope = {
            "type": "http",
            "asgi": {
                "version": "3.0",
                "spec_version": "2.3",
            },
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "root_path": "",
            "headers": [
                (b"host", b"test"),
                (b"content-type", b"application/json"),
                (
                    b"content-length",
                    str(len(body)).encode("ascii"),
                ),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("test", 80),
        }

        body_delivered = False

        async def receive():
            nonlocal body_delivered

            if not body_delivered:
                body_delivered = True

                return {
                    "type": "http.request",
                    "body": body,
                    "more_body": False,
                }

            await disconnect.wait()

            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.start":
                response_status.append(message["status"])

            if message["type"] == "http.response.body":
                if b"TOKEN_DISCONNECT_PROBE" in message.get(
                    "body", b""
                ):
                    first_chunk_sent.set()

        task = asyncio.create_task(
            main_module.app(scope, receive, send)
        )

        try:
            await asyncio.wait_for(
                first_chunk_sent.wait(),
                timeout=5,
            )

            await asyncio.wait_for(
                generation_waiting.wait(),
                timeout=5,
            )

            assert response_status == [200]

            assert observations == [
                ("internal-a", (1, 92, 8), 1),
            ]

            assert token_worker_state(record) == (1, 92, 8)
            assert state.admission_controller.active == 1

            # Simulate a client disconnect during active generation.
            disconnect.set()

            await asyncio.wait_for(task, timeout=5)

            await asyncio.wait_for(
                generation_exited.wait(),
                timeout=5,
            )

            # Shielded cleanup tasks may finish asynchronously.
            async def wait_for_cleanup():
                while (
                    record.active_requests != 0
                    or record.token_budget.reserved != 0
                    or state.admission_controller.active != 0
                    or state.admission_controller.waiting != 0
                ):
                    await asyncio.sleep(0.005)

            await asyncio.wait_for(
                wait_for_cleanup(),
                timeout=5,
            )

            assert_token_gateway_idle()
            assert record.token_budget.available == 100

        finally:
            disconnect.set()

            if not task.done():
                task.cancel()

            await asyncio.wait_for(
                asyncio.gather(task, return_exceptions=True),
                timeout=5,
            )



# ============================================================
# MODEL CONTEXT WINDOW ENFORCEMENT
# ============================================================

def context_worker_config(
    worker_id,
    model_name,
    context_limit,
    capacity=200,
):
    config = token_worker_config(
        worker_id,
        model_name,
        capacity,
    )

    config["models"][0]["capabilities"][
        "max_context_tokens"
    ] = context_limit

    return config


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("context_limit", "expected_status"),
    [
        (91, 503),
        (92, 200),
        (93, 200),
    ],
)
async def test_token_gateway_model_context_boundary(
    monkeypatch,
    context_limit,
    expected_status,
):
    configure_test_environment(
        monkeypatch,
        [
            context_worker_config(
                "context-worker",
                "internal-context-model",
                context_limit,
            )
        ],
    )

    tokenization_models = []
    executions = []

    async with main_module.app.router.lifespan_context(main_module.app):
        state = main_module.app.state
        record = state.orchestrator.registry.get(
            "context-worker"
        )

        async def count_prompt_tokens(request):
            tokenization_models.append(request.model)
            return 60

        async def recording_complete(request):
            executions.append((
                request.model,
                token_worker_state(record),
            ))

            return token_completion(request)

        monkeypatch.setattr(
            record.provider,
            "count_prompt_tokens",
            count_prompt_tokens,
        )

        monkeypatch.setattr(
            record.provider,
            "complete",
            recording_complete,
        )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await asyncio.wait_for(
                client.post(
                    "/v1/chat/completions",
                    json=token_request_payload(),
                ),
                timeout=5,
            )

        assert response.status_code == expected_status

        assert tokenization_models == [
            "internal-context-model"
        ]

        if expected_status == 200:
            assert executions == [
                ("internal-context-model", (1, 92, 108)),
            ]
        else:
            assert executions == []

        assert_token_gateway_idle()


@pytest.mark.asyncio
async def test_token_gateway_routes_to_compatible_context(
    monkeypatch,
):
    configure_test_environment(
        monkeypatch,
        [
            context_worker_config(
                "context-a", "internal-a", 91
            ),
            context_worker_config(
                "context-b", "internal-b", 128
            ),
        ],
    )

    executions = []
    tokenization_models = []

    async with main_module.app.router.lifespan_context(main_module.app):
        state = main_module.app.state

        async def count_prompt_tokens(request):
            tokenization_models.append(request.model)
            return 60

        for worker_id in ("context-a", "context-b"):
            record = state.orchestrator.registry.get(worker_id)

            async def recording_complete(request, current=record):
                executions.append((
                    current.worker_id,
                    request.model,
                    token_worker_state(current),
                ))

                return token_completion(request)

            monkeypatch.setattr(
                record.provider,
                "count_prompt_tokens",
                count_prompt_tokens,
            )

            monkeypatch.setattr(
                record.provider,
                "complete",
                recording_complete,
            )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await asyncio.wait_for(
                client.post(
                    "/v1/chat/completions",
                    json=token_request_payload(),
                ),
                timeout=5,
            )

        assert response.status_code == 200

        assert sorted(tokenization_models) == [
            "internal-a", "internal-b"
        ]

        assert executions == [
            ("context-b", "internal-b", (1, 92, 108)),
        ]

        assert_token_gateway_idle()


@pytest.mark.asyncio
async def test_token_gateway_failover_enforces_context_limit(
    monkeypatch,
):
    configure_test_environment(
        monkeypatch,
        [
            context_worker_config(
                "context-a", "internal-a", 128
            ),
            context_worker_config(
                "context-b", "internal-b", 91
            ),
        ],
    )

    executions = []

    async with main_module.app.router.lifespan_context(main_module.app):
        state = main_module.app.state

        first = state.orchestrator.registry.get("context-a")
        second = state.orchestrator.registry.get("context-b")

        async def count_prompt_tokens(request):
            return 60

        async def failing_complete(request):
            executions.append((
                request.model,
                token_worker_state(first),
            ))

            raise RuntimeError("Primary inference failed")

        async def secondary_complete(request):
            executions.append((
                request.model,
                token_worker_state(second),
            ))

            return token_completion(request)

        for record in (first, second):
            monkeypatch.setattr(
                record.provider,
                "count_prompt_tokens",
                count_prompt_tokens,
            )

        monkeypatch.setattr(
            first.provider,
            "complete",
            failing_complete,
        )

        monkeypatch.setattr(
            second.provider,
            "complete",
            secondary_complete,
        )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await asyncio.wait_for(
                client.post(
                    "/v1/chat/completions",
                    json=token_request_payload(),
                ),
                timeout=5,
            )

        assert response.status_code == 502

        assert executions == [
            ("internal-a", (1, 92, 108)),
        ]

        assert_token_gateway_idle()


@pytest.mark.asyncio
async def test_token_gateway_recounts_changed_deployment(
    monkeypatch,
):
    from dataclasses import replace

    configure_test_environment(
        monkeypatch,
        [
            context_worker_config(
                "context-replaced",
                "internal-original",
                128,
            ),
        ],
    )

    tokenization_models = []
    executions = []

    async with main_module.app.router.lifespan_context(main_module.app):
        state = main_module.app.state

        record = state.orchestrator.registry.get(
            "context-replaced"
        )

        registry = state.model_registry
        original_resolve = registry.resolve

        changed = False

        def resolve(model_id):
            deployments = original_resolve(model_id)

            if not changed:
                return deployments

            return tuple(
                replace(
                    deployment,
                    model_name="internal-replacement",
                    capabilities=replace(
                        deployment.capabilities,
                        max_context_tokens=91,
                    ),
                )
                for deployment in deployments
            )

        async def count_prompt_tokens(request):
            nonlocal changed

            tokenization_models.append(request.model)
            changed = True

            return 60

        async def recording_complete(request):
            executions.append(request.model)
            return token_completion(request)

        monkeypatch.setattr(
            registry,
            "resolve",
            resolve,
        )

        monkeypatch.setattr(
            record.provider,
            "count_prompt_tokens",
            count_prompt_tokens,
        )

        monkeypatch.setattr(
            record.provider,
            "complete",
            recording_complete,
        )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await asyncio.wait_for(
                client.post(
                    "/v1/chat/completions",
                    json=token_request_payload(),
                ),
                timeout=5,
            )

        assert response.status_code == 503

        assert tokenization_models == [
            "internal-original",
            "internal-replacement",
        ]

        assert executions == []

        assert_token_gateway_idle()



@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["initial", "failover"])
@pytest.mark.parametrize("replacement_context", [91, 128])
async def test_token_gateway_revalidates_after_circuit_acquire(
    monkeypatch,
    phase,
    replacement_context,
):
    from dataclasses import replace

    workers = [
        context_worker_config(
            "race-a", "internal-a", 128
        ),
    ]

    if phase == "failover":
        workers.append(
            context_worker_config(
                "race-b", "internal-b", 128
            )
        )

    configure_test_environment(monkeypatch, workers)

    target_id = (
        "race-a" if phase == "initial" else "race-b"
    )

    changed = False
    tokenization_models = []
    executions = []
    abandoned = []

    async with main_module.app.router.lifespan_context(main_module.app):
        state = main_module.app.state
        registry = state.model_registry
        original_resolve = registry.resolve

        target_runtime = state.worker_manager.get_worker(
            target_id
        )

        breaker = target_runtime.circuit_breaker
        original_acquire = breaker.acquire

        def resolve(model_id):
            deployments = original_resolve(model_id)

            if not changed:
                return deployments

            return tuple(
                replace(
                    deployment,
                    model_name="internal-replacement",
                    capabilities=replace(
                        deployment.capabilities,
                        max_context_tokens=replacement_context,
                    ),
                )
                if deployment.worker_id == target_id
                else deployment
                for deployment in deployments
            )

        class TrackingPermit:
            def __init__(self, permit):
                self.permit = permit

            def __getattr__(self, name):
                return getattr(self.permit, name)

            async def abandon(self):
                await self.permit.abandon()
                abandoned.append(target_id)

        async def changing_acquire():
            nonlocal changed

            permit = await original_acquire()

            if not changed:
                changed = True
                return TrackingPermit(permit)

            return permit

        monkeypatch.setattr(
            registry,
            "resolve",
            resolve,
        )

        monkeypatch.setattr(
            breaker,
            "acquire",
            changing_acquire,
        )

        async def count_prompt_tokens(request):
            tokenization_models.append(request.model)

            if request.model == "internal-replacement":
                return 70

            return 60

        for record in state.orchestrator.registry.list_workers():

            async def recording_complete(
                request,
                current=record,
            ):
                executions.append((
                    request.model,
                    current.token_budget.reserved,
                ))

                if (
                    phase == "failover"
                    and current.worker_id == "race-a"
                ):
                    raise RuntimeError("Primary inference failed")

                prompt_tokens = (
                    70
                    if request.model == "internal-replacement"
                    else 60
                )

                return token_completion(
                    request,
                    prompt_tokens=prompt_tokens,
                )

            monkeypatch.setattr(
                record.provider,
                "count_prompt_tokens",
                count_prompt_tokens,
            )

            monkeypatch.setattr(
                record.provider,
                "complete",
                recording_complete,
            )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await asyncio.wait_for(
                client.post(
                    "/v1/chat/completions",
                    json=token_request_payload(),
                ),
                timeout=5,
            )

        assert changed is True
        assert abandoned == [target_id]

        assert tokenization_models.count(
            "internal-replacement"
        ) == 1

        expected_executions = []

        if phase == "failover":
            expected_executions.append(
                ("internal-a", 92)
            )

        if replacement_context == 128:
            assert response.status_code == 200

            expected_executions.append(
                ("internal-replacement", 102)
            )

            assert response.json()["usage"]["prompt_tokens"] == 70

        else:
            expected_status = (
                503 if phase == "initial" else 502
            )

            assert response.status_code == expected_status

        assert executions == expected_executions

        assert_token_gateway_idle()



# ============================================================
# BOUNDED ROUTING RETRIES
# ============================================================

@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["initial", "failover"])
@pytest.mark.parametrize("prompt_tokens", [60, 180])
async def test_token_gateway_bounds_continuous_deployment_changes(
    monkeypatch,
    phase,
    prompt_tokens,
):
    workers = [
        context_worker_config(
            "churn-a", "internal-a", 128
        ),
    ]

    if phase == "failover":
        workers.append(
            context_worker_config(
                "churn-b", "internal-b", 128
            )
        )

    configure_test_environment(monkeypatch, workers)

    target_id = (
        "churn-a" if phase == "initial" else "churn-b"
    )

    revision = 0
    primary_failed = False
    tokenization_attempts = []
    executions = []

    async with main_module.app.router.lifespan_context(main_module.app):
        from dataclasses import replace

        state = main_module.app.state
        registry = state.model_registry
        original_resolve = registry.resolve

        def resolve(model_id):
            deployments = original_resolve(model_id)

            if revision == 0:
                return deployments

            return tuple(
                replace(
                    deployment,
                    model_name=f"internal-revision-{revision}",
                )
                if deployment.worker_id == target_id
                else deployment
                for deployment in deployments
            )

        monkeypatch.setattr(
            registry,
            "resolve",
            resolve,
        )

        for record in state.orchestrator.registry.list_workers():

            async def count_prompt_tokens(
                request,
                current=record,
            ):
                nonlocal revision

                should_change = (
                    current.worker_id == target_id
                    and (
                        phase == "initial"
                        or primary_failed
                    )
                )

                if should_change:
                    tokenization_attempts.append(request.model)
                    revision += 1
                    return prompt_tokens

                return 60

            async def recording_complete(
                request,
                current=record,
            ):
                nonlocal primary_failed

                executions.append((
                    current.worker_id,
                    request.model,
                    current.token_budget.reserved,
                ))

                if (
                    phase == "failover"
                    and current.worker_id == "churn-a"
                ):
                    primary_failed = True
                    raise RuntimeError("Primary inference failed")

                return token_completion(request)

            monkeypatch.setattr(
                record.provider,
                "count_prompt_tokens",
                count_prompt_tokens,
            )

            monkeypatch.setattr(
                record.provider,
                "complete",
                recording_complete,
            )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            response = await asyncio.wait_for(
                client.post(
                    "/v1/chat/completions",
                    json=token_request_payload(),
                ),
                timeout=5,
            )

        if phase == "initial":
            assert response.status_code == 503
            assert executions == []
            expected_attempts = 8

        else:
            assert response.status_code == 502

            assert executions == [
                ("churn-a", "internal-a", 92),
            ]

            # Initial acquisition consumed one shared attempt.
            expected_attempts = 7

        assert len(tokenization_attempts) == expected_attempts
        assert revision == expected_attempts

        assert_token_gateway_idle()



# ============================================================
# GLOBAL TOKENIZATION CONCURRENCY
# ============================================================

async def wait_for_tokenizer_entries(queue, count):
    entries = []

    for _ in range(count):
        entries.append(
            await asyncio.wait_for(
                queue.get(),
                timeout=5,
            )
        )

    return entries


@pytest.mark.asyncio
async def test_token_gateway_global_tokenization_concurrency(
    monkeypatch,
):
    configure_test_environment(
        monkeypatch,
        [
            token_worker_config(
                f"global-token-{index}",
                f"internal-{index}",
                capacity=200,
            )
            for index in range(3)
        ],
    )

    entered = asyncio.Queue()
    release = asyncio.Event()

    active = 0
    peak = 0
    calls = []

    async with main_module.app.router.lifespan_context(main_module.app):
        state = main_module.app.state

        async def controlled_count(request):
            nonlocal active, peak

            active += 1
            peak = max(peak, active)
            calls.append(request.model)

            entered.put_nowait(request.model)

            try:
                await release.wait()
                return 60
            finally:
                active -= 1

        async def complete(request):
            return token_completion(request)

        for record in state.orchestrator.registry.list_workers():
            monkeypatch.setattr(
                record.provider,
                "count_prompt_tokens",
                controlled_count,
            )

            monkeypatch.setattr(
                record.provider,
                "complete",
                complete,
            )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            tasks = []

            try:
                first_task = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        json=token_request_payload(),
                    )
                )

                tasks.append(first_task)

                await wait_for_tokenizer_entries(entered, 3)

                assert active == 3

                second_task = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        json=token_request_payload(),
                    )
                )

                tasks.append(second_task)

                await wait_for_tokenizer_entries(entered, 1)

                assert active == 4
                assert peak == 4
                assert state.admission_controller.active == 2

                release.set()

                responses = await asyncio.wait_for(
                    asyncio.gather(*tasks),
                    timeout=5,
                )

                assert [
                    response.status_code
                    for response in responses
                ] == [200, 200]

            finally:
                release.set()

                for task in tasks:
                    if not task.done():
                        task.cancel()

                await asyncio.gather(
                    *tasks,
                    return_exceptions=True,
                )

        assert len(calls) == 6
        assert peak == 4
        assert active == 0

        assert_token_gateway_idle()


@pytest.mark.asyncio
async def test_token_gateway_global_tokenization_permits_recovered(
    monkeypatch,
):
    configure_test_environment(
        monkeypatch,
        [
            token_worker_config(
                f"cancel-token-{index}",
                f"internal-{index}",
                capacity=200,
            )
            for index in range(4)
        ],
    )

    entered = asyncio.Queue()
    release = asyncio.Event()

    active = 0
    peak = 0
    completed_counts = 0
    cancelled_counts = 0

    async with main_module.app.router.lifespan_context(main_module.app):
        state = main_module.app.state

        async def controlled_count(request):
            nonlocal active, peak
            nonlocal completed_counts, cancelled_counts

            active += 1
            peak = max(peak, active)

            entered.put_nowait(request.model)

            try:
                await release.wait()

                completed_counts += 1

                return 60

            except asyncio.CancelledError:
                cancelled_counts += 1
                raise

            finally:
                active -= 1

        async def complete(request):
            return token_completion(request)

        for record in state.orchestrator.registry.list_workers():
            monkeypatch.setattr(
                record.provider,
                "count_prompt_tokens",
                controlled_count,
            )

            monkeypatch.setattr(
                record.provider,
                "complete",
                complete,
            )

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            tasks = []

            try:
                cancelled_task = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        json=token_request_payload(),
                    )
                )

                tasks.append(cancelled_task)

                await wait_for_tokenizer_entries(entered, 4)

                assert active == 4
                assert state.admission_controller.active == 1

                cancelled_task.cancel()

                result = await asyncio.wait_for(
                    asyncio.gather(
                        cancelled_task,
                        return_exceptions=True,
                    ),
                    timeout=5,
                )

                assert isinstance(
                    result[0],
                    asyncio.CancelledError,
                )

                assert active == 0
                assert cancelled_counts == 4
                assert completed_counts == 0

                assert_token_gateway_idle()

                # A new request must recover all four permits.
                recovery_task = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        json=token_request_payload(),
                    )
                )

                tasks.append(recovery_task)

                await wait_for_tokenizer_entries(entered, 4)

                assert active == 4

                release.set()

                response = await asyncio.wait_for(
                    recovery_task,
                    timeout=5,
                )

                assert response.status_code == 200

            finally:
                release.set()

                for task in tasks:
                    if not task.done():
                        task.cancel()

                await asyncio.gather(
                    *tasks,
                    return_exceptions=True,
                )

        assert active == 0
        assert peak == 4
        assert completed_counts == 4
        assert cancelled_counts == 4

        assert_token_gateway_idle()



# ============================================================
# TOKEN BUDGET API VISIBILITY
# ============================================================

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "surface",
    [
        "snapshot",
        "health",
        "admin_list",
        "admin_detail",
    ],
)
async def test_token_gateway_budget_visibility(
    monkeypatch,
    surface,
):
    from app.admin.security import require_admin

    budgeted_id = "visibility-budgeted"
    legacy_id = "visibility-legacy"

    configure_test_environment(
        monkeypatch,
        [
            token_worker_config(
                budgeted_id,
                "internal-budgeted",
                capacity=2048,
            ),
            worker_config(
                legacy_id,
                "internal-legacy",
            ),
        ],
    )

    # Test-only override: authentication behavior is covered
    # by the existing administrative security test suite.
    monkeypatch.setitem(
        main_module.app.dependency_overrides,
        require_admin,
        lambda: None,
    )

    fields = (
        "token_capacity",
        "reserved_tokens",
        "available_tokens",
        "token_utilization",
    )

    legacy_keys = {
        "worker_id",
        "provider",
        "health_status",
        "active_requests",
        "max_concurrency",
        "utilization",
    }

    async with main_module.app.router.lifespan_context(
        main_module.app
    ):
        state = main_module.app.state

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:

            async def get_json(path):
                response = await asyncio.wait_for(
                    client.get(path),
                    timeout=5,
                )

                assert response.status_code == 200

                return response.json()

            async def read_workers():
                if surface == "snapshot":
                    records = await state.worker_manager.snapshot()

                elif surface == "health":
                    payload = await get_json(
                        "/workers/health"
                    )
                    records = payload["workers"]

                elif surface == "admin_list":
                    payload = await get_json(
                        "/admin/workers"
                    )

                    assert payload["object"] == "list"
                    assert payload["count"] == 2

                    records = payload["data"]

                else:
                    records = [
                        await get_json(
                            f"/admin/workers/{worker_id}"
                        )
                        for worker_id in (
                            budgeted_id,
                            legacy_id,
                        )
                    ]

                assert len(records) == 2

                result = {
                    record["worker_id"]: record
                    for record in records
                }

                assert set(result) == {
                    budgeted_id,
                    legacy_id,
                }

                return result

            def assert_visibility(records, reserved):
                budgeted = records[budgeted_id]
                legacy = records[legacy_id]

                assert {
                    field: budgeted[field]
                    for field in fields
                } == {
                    "token_capacity": 2048,
                    "reserved_tokens": reserved,
                    "available_tokens": 2048 - reserved,
                    "token_utilization": reserved / 2048,
                }

                assert budgeted["active_requests"] == (
                    1 if reserved else 0
                )

                assert budgeted["max_concurrency"] == 4

                assert budgeted["utilization"] == (
                    0.25 if reserved else 0.0
                )

                assert legacy["active_requests"] == 0

                # Preserve legacy response structure.
                assert all(
                    field not in legacy
                    for field in fields
                )

                if surface != "health":
                    assert set(legacy) == legacy_keys

                    assert set(budgeted) == (
                        legacy_keys | set(fields)
                    )

            assert_visibility(
                await read_workers(),
                reserved=0,
            )

            lease = await state.orchestrator.acquire(
                eligible_worker_ids={budgeted_id},
                token_count=512,
            )

            try:
                assert_visibility(
                    await read_workers(),
                    reserved=512,
                )

            finally:
                await lease.release()

            assert_visibility(
                await read_workers(),
                reserved=0,
            )

        assert_token_gateway_idle()
