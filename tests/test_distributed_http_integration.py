import asyncio
import json
import threading

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

import app.main as main_module
from app.chat.metrics import WORKER_INFERENCE_ATTEMPTS


class FakeResourceMonitor:
    def __init__(self, interval_seconds=1.0):
        self.interval_seconds = interval_seconds

    async def start(self):
        pass

    async def stop(self):
        return {}

    def latest_sample(self):
        return None


async def idle_metrics_publisher(monitor):
    await asyncio.Event().wait()


@contextmanager
def inference_server(engine, model):
    calls = []
    lock = threading.Lock()
    unavailable = threading.Event()
    health_unavailable = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def send_json(self, status, payload):
            body = json.dumps(payload).encode("utf-8")

            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if health_unavailable.is_set():
                self.send_json(
                    503,
                    {"error": "Health check unavailable"},
                )
                return

            if engine == "llama_cpp" and self.path == "/health":
                self.send_json(200, {"status": "ok"})
                return

            if engine == "ollama" and self.path == "/api/tags":
                self.send_json(
                    200,
                    {"models": [{"name": model}]},
                )
                return

            self.send_json(404, {"error": "Unknown endpoint"})

        def send_stream(self, payload):
            if engine == "llama_cpp":
                fragments = [
                    'data: ' + json.dumps({
                        "choices": [{
                            "delta": {"content": "Hello "},
                            "finish_reason": None,
                        }]
                    }) + "\n\n",
                    'data: ' + json.dumps({
                        "choices": [{
                            "delta": {"content": "llama"},
                            "finish_reason": None,
                        }]
                    }) + "\n\n",
                    'data: ' + json.dumps({
                        "choices": [{
                            "delta": {},
                            "finish_reason": "stop",
                        }],
                        "usage": {
                            "prompt_tokens": 3,
                            "completion_tokens": 2,
                            "total_tokens": 5,
                        },
                        "timings": {"predicted_ms": 100},
                    }) + "\n\n",
                    "data: [DONE]\n\n",
                ]
                content_type = "text/event-stream"
            else:
                fragments = [
                    json.dumps({
                        "message": {"content": "Hello "},
                        "done": False,
                    }) + "\n",
                    json.dumps({
                        "message": {"content": "ollama"},
                        "done": False,
                    }) + "\n",
                    json.dumps({
                        "message": {"content": ""},
                        "done": True,
                        "done_reason": "stop",
                        "prompt_eval_count": 3,
                        "eval_count": 2,
                        "eval_duration": 100000000,
                    }) + "\n",
                ]
                content_type = "application/x-ndjson"

            chunks = [
                fragment.encode("utf-8")
                for fragment in fragments
            ]

            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header(
                "Content-Length",
                str(sum(len(chunk) for chunk in chunks)),
            )
            self.end_headers()

            for chunk in chunks:
                self.wfile.write(chunk)
                self.wfile.flush()

        def do_POST(self):
            expected_path = (
                "/v1/chat/completions"
                if engine == "llama_cpp"
                else "/api/chat"
            )

            if self.path != expected_path:
                self.send_json(404, {"error": "Unknown endpoint"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))

            with lock:
                calls.append(payload)

            if unavailable.is_set():
                self.send_json(
                    503,
                    {"error": "Engine temporarily unavailable"},
                )
                return

            if payload.get("model") != model:
                self.send_json(400, {"error": "Incorrect model"})
                return

            if payload.get("stream") is True:
                self.send_stream(payload)
                return

            if engine == "llama_cpp":
                self.send_json(
                    200,
                    {
                        "model": model,
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "response-from-llama",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 3,
                            "completion_tokens": 2,
                            "total_tokens": 5,
                        },
                    },
                )
            else:
                self.send_json(
                    200,
                    {
                        "model": model,
                        "message": {
                            "role": "assistant",
                            "content": "response-from-ollama",
                        },
                        "done": True,
                        "done_reason": "stop",
                        "prompt_eval_count": 3,
                        "eval_count": 2,
                        "eval_duration": 100000000,
                    },
                )

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True

    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
    )
    thread.start()

    stopped = False

    def stop_server():
        nonlocal stopped

        if stopped:
            return

        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

        assert not thread.is_alive()

        stopped = True

    try:
        yield {
            "url": f"http://127.0.0.1:{server.server_port}",
            "calls": calls,
            "unavailable": unavailable,
            "health_unavailable": health_unavailable,
            "stop": stop_server,
        }
    finally:
        stop_server()


def worker_config(worker_id, provider, base_url, model):
    return {
        "worker_id": worker_id,
        "provider": provider,
        "max_concurrency": 1,
        "provider_options": {
            "base_url": base_url,
            "model": model,
            "timeout": 5.0,
        },
        "models": [
            {
                "id": "arcspot-chat",
                "model_name": model,
                "capabilities": {
                    "streaming": True,
                    "tool_calling": False,
                    "max_context_tokens": 4096,
                    "max_output_tokens": 128,
                },
            }
        ],
    }


@pytest.mark.asyncio
async def test_distributed_http_routing_and_failover(monkeypatch):
    with (
        inference_server("llama_cpp", "internal-llama") as llama,
        inference_server("ollama", "internal-ollama") as ollama,
    ):
        workers = [
            worker_config(
                "worker-a",
                "llama_cpp",
                llama["url"] + "/v1",
                "internal-llama",
            ),
            worker_config(
                "worker-b",
                "ollama",
                ollama["url"],
                "internal-ollama",
            ),
        ]

        monkeypatch.setenv(
            "ARCSPOT_WORKERS_JSON",
            json.dumps(workers),
        )
        monkeypatch.setenv(
            "ARCSPOT_WORKER_HEALTH_INTERVAL_SECONDS",
            "60",
        )
        monkeypatch.setenv(
            "ARCSPOT_WORKER_HEALTH_TIMEOUT_SECONDS",
            "2",
        )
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

        async with main_module.app.router.lifespan_context(
            main_module.app
        ):
            manager = main_module.app.state.worker_manager

            primary = manager.get_worker("worker-a").provider
            secondary = manager.get_worker("worker-b").provider

            assert primary.client is not secondary.client

            registry = main_module.app.state.worker_registry

            assert registry.get("worker-a").health_status == "HEALTHY"
            assert registry.get("worker-b").health_status == "HEALTHY"

            payload = {
                "model": "arcspot-chat",
                "messages": [
                    {"role": "user", "content": "Integration test"}
                ],
                "stream": False,
                "max_tokens": 2,
            }

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main_module.app),
                base_url="http://test",
            ) as client:

                # Normal routing through the primary HTTP endpoint.
                response = await client.post(
                    "/v1/chat/completions",
                    json=payload,
                )

                assert response.status_code == 200, response.text
                assert response.json()["model"] == "arcspot-chat"
                assert (
                    response.json()["choices"][0]["message"]["content"]
                    == "response-from-llama"
                )

                assert len(llama["calls"]) == 1
                assert len(ollama["calls"]) == 0

                # Real HTTP 503 from the primary endpoint.
                llama["unavailable"].set()

                response = await client.post(
                    "/v1/chat/completions",
                    json=payload,
                )

                assert response.status_code == 200, response.text
                assert response.json()["model"] == "arcspot-chat"
                assert (
                    response.json()["choices"][0]["message"]["content"]
                    == "response-from-ollama"
                )

                assert len(llama["calls"]) == 2
                assert len(ollama["calls"]) == 1

                assert llama["calls"][-1]["model"] == "internal-llama"
                assert ollama["calls"][-1]["model"] == "internal-ollama"

            snapshot = await manager.snapshot()

            assert len(snapshot) == 2
            assert all(
                item["active_requests"] == 0
                for item in snapshot
            )
            assert main_module.app.state.admission_controller.active == 0

        assert primary.client.is_closed
        assert secondary.client.is_closed
        assert manager.list_workers() == ()
        assert registry.list_workers() == ()


async def wait_for_worker_health(record, expected):
    async def poll():
        while record.health_status != expected:
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout=5.0)


@pytest.mark.asyncio
async def test_distributed_http_worker_recovery(monkeypatch):
    with (
        inference_server("llama_cpp", "internal-llama") as llama,
        inference_server("ollama", "internal-ollama") as ollama,
    ):
        workers = [
            worker_config(
                "worker-a",
                "llama_cpp",
                llama["url"] + "/v1",
                "internal-llama",
            ),
            worker_config(
                "worker-b",
                "ollama",
                ollama["url"],
                "internal-ollama",
            ),
        ]

        workers[0]["runtime_options"] = {
            "health_interval_seconds": 0.25,
            "health_timeout_seconds": 2.0,
            "health_failure_threshold": 2,
        }

        monkeypatch.setenv(
            "ARCSPOT_WORKERS_JSON",
            json.dumps(workers),
        )
        monkeypatch.setenv(
            "ARCSPOT_WORKER_HEALTH_INTERVAL_SECONDS",
            "60",
        )
        monkeypatch.setenv(
            "ARCSPOT_WORKER_HEALTH_TIMEOUT_SECONDS",
            "2",
        )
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

        async with main_module.app.router.lifespan_context(
            main_module.app
        ):
            manager = main_module.app.state.worker_manager
            registry = main_module.app.state.worker_registry
            orchestrator = main_module.app.state.orchestrator

            primary = registry.get("worker-a")
            secondary = registry.get("worker-b")

            assert primary.health_status == "HEALTHY"
            assert secondary.health_status == "HEALTHY"

            llama["health_unavailable"].set()
            llama["unavailable"].set()

            await wait_for_worker_health(primary, "DEGRADED")
            await wait_for_worker_health(primary, "UNHEALTHY")

            assert secondary.health_status == "HEALTHY"

            payload = {
                "model": "arcspot-chat",
                "messages": [
                    {"role": "user", "content": "Recovery test"}
                ],
                "stream": False,
                "max_tokens": 2,
            }

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main_module.app),
                base_url="http://test",
            ) as client:

                # Unhealthy worker must not receive inference.
                response = await client.post(
                    "/v1/chat/completions",
                    json=payload,
                )

                assert response.status_code == 200, response.text
                assert (
                    response.json()["choices"][0]["message"]["content"]
                    == "response-from-ollama"
                )

                assert len(llama["calls"]) == 0
                assert len(ollama["calls"]) == 1

                # Restore the primary engine.
                llama["unavailable"].clear()
                llama["health_unavailable"].clear()

                await wait_for_worker_health(primary, "HEALTHY")

                runtime = manager.get_worker("worker-a")

                assert (
                    runtime.health_snapshot["consecutive_failures"]
                    == 0
                )

                # Reserve secondary capacity to verify recovered routing.
                lease = await orchestrator.acquire(
                    eligible_worker_ids={"worker-b"}
                )

                try:
                    response = await client.post(
                        "/v1/chat/completions",
                        json=payload,
                    )

                    assert response.status_code == 200, response.text
                    assert (
                        response.json()["choices"][0]["message"]["content"]
                        == "response-from-llama"
                    )

                    assert len(llama["calls"]) == 1
                    assert len(ollama["calls"]) == 1

                finally:
                    await lease.release()

            snapshot = await manager.snapshot()

            assert len(snapshot) == 2
            assert all(
                item["active_requests"] == 0
                for item in snapshot
            )

            assert main_module.app.state.admission_controller.active == 0

        assert manager.list_workers() == ()
        assert registry.list_workers() == ()



@pytest.mark.asyncio
@pytest.mark.parametrize(
    "engine,expected_content",
    [
        ("llama_cpp", "Hello llama"),
        ("ollama", "Hello ollama"),
    ],
)
async def test_distributed_http_streaming(
    monkeypatch,
    engine,
    expected_content,
):
    with (
        inference_server("llama_cpp", "internal-llama") as llama,
        inference_server("ollama", "internal-ollama") as ollama,
    ):
        workers = [
            worker_config(
                "worker-a",
                "llama_cpp",
                llama["url"] + "/v1",
                "internal-llama",
            ),
            worker_config(
                "worker-b",
                "ollama",
                ollama["url"],
                "internal-ollama",
            ),
        ]

        monkeypatch.setenv(
            "ARCSPOT_WORKERS_JSON",
            json.dumps(workers),
        )
        monkeypatch.setenv(
            "ARCSPOT_WORKER_HEALTH_INTERVAL_SECONDS",
            "60",
        )
        monkeypatch.setenv(
            "ARCSPOT_WORKER_HEALTH_TIMEOUT_SECONDS",
            "2",
        )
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

        async with main_module.app.router.lifespan_context(
            main_module.app
        ):
            manager = main_module.app.state.worker_manager
            orchestrator = main_module.app.state.orchestrator

            other_worker = (
                "worker-b"
                if engine == "llama_cpp"
                else "worker-a"
            )

            reserved_lease = await orchestrator.acquire(
                eligible_worker_ids={other_worker}
            )

            try:
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(
                        app=main_module.app
                    ),
                    base_url="http://test",
                ) as client:

                    response = await client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "arcspot-chat",
                            "messages": [
                                {
                                    "role": "user",
                                    "content": "Streaming integration",
                                }
                            ],
                            "stream": True,
                            "max_tokens": 2,
                        },
                    )

                assert response.status_code == 200
                assert "text/event-stream" in response.headers[
                    "content-type"
                ]

                frames = [
                    line[5:].strip()
                    for line in response.text.splitlines()
                    if line.startswith("data:")
                ]

                assert frames[-1] == "[DONE]"
                assert frames.count("[DONE]") == 1

                events = [
                    json.loads(frame)
                    for frame in frames[:-1]
                ]

                assert events
                assert all("error" not in event for event in events)
                assert all(
                    event["model"] == "arcspot-chat"
                    for event in events
                )

                fragments = []
                finish_reasons = []
                usage_events = []

                for event in events:
                    if "usage" in event:
                        usage_events.append(event["usage"])

                    for choice in event.get("choices", []):
                        content = choice.get("delta", {}).get(
                            "content"
                        )

                        if content:
                            fragments.append(content)

                        reason = choice.get("finish_reason")

                        if reason is not None:
                            finish_reasons.append(reason)

                assert "".join(fragments) == expected_content
                assert len(fragments) == 2
                assert finish_reasons == ["stop"]

                assert usage_events == [
                    {
                        "prompt_tokens": 3,
                        "completion_tokens": 2,
                        "total_tokens": 5,
                    }
                ]

                selected_server = (
                    llama if engine == "llama_cpp" else ollama
                )

                other_server = (
                    ollama if engine == "llama_cpp" else llama
                )

                expected_model = (
                    "internal-llama"
                    if engine == "llama_cpp"
                    else "internal-ollama"
                )

                assert len(selected_server["calls"]) == 1
                assert len(other_server["calls"]) == 0

                assert selected_server["calls"][0]["stream"] is True
                assert (
                    selected_server["calls"][0]["model"]
                    == expected_model
                )

            finally:
                await reserved_lease.release()

            snapshot = await manager.snapshot()

            assert len(snapshot) == 2
            assert all(
                item["active_requests"] == 0
                for item in snapshot
            )

            assert main_module.app.state.admission_controller.active == 0

        assert manager.list_workers() == ()



@pytest.mark.asyncio
async def test_distributed_http_connection_failure(monkeypatch):
    with (
        inference_server("llama_cpp", "internal-llama") as llama,
        inference_server("ollama", "internal-ollama") as ollama,
    ):
        workers = [
            worker_config(
                "worker-a",
                "llama_cpp",
                llama["url"] + "/v1",
                "internal-llama",
            ),
            worker_config(
                "worker-b",
                "ollama",
                ollama["url"],
                "internal-ollama",
            ),
        ]

        monkeypatch.setenv(
            "ARCSPOT_WORKERS_JSON",
            json.dumps(workers),
        )
        monkeypatch.setenv(
            "ARCSPOT_WORKER_HEALTH_INTERVAL_SECONDS",
            "60",
        )
        monkeypatch.setenv(
            "ARCSPOT_WORKER_HEALTH_TIMEOUT_SECONDS",
            "2",
        )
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

        async with main_module.app.router.lifespan_context(
            main_module.app
        ):
            manager = main_module.app.state.worker_manager
            registry = main_module.app.state.worker_registry

            assert registry.get("worker-a").health_status == "HEALTHY"
            assert registry.get("worker-b").health_status == "HEALTHY"

            failure_metric = WORKER_INFERENCE_ATTEMPTS.labels(
                provider="llama_cpp",
                worker_id="worker-a",
                outcome="failure",
            )

            failures_before = failure_metric._value.get()

            # Stop the primary TCP listener after startup.
            await asyncio.to_thread(llama["stop"])

            # Prove that the endpoint is actually unreachable.
            async with httpx.AsyncClient(
                timeout=2.0,
                trust_env=False,
            ) as probe:
                with pytest.raises((httpx.ConnectError, httpx.ConnectTimeout)):
                    await probe.get(llama["url"] + "/health")

            # The scheduler has not received another health update yet.
            assert registry.get("worker-a").health_status == "HEALTHY"

            payload = {
                "model": "arcspot-chat",
                "messages": [
                    {
                        "role": "user",
                        "content": "TCP failover test",
                    }
                ],
                "stream": False,
                "max_tokens": 2,
            }

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main_module.app),
                base_url="http://test",
            ) as client:

                response = await client.post(
                    "/v1/chat/completions",
                    json=payload,
                )

                assert response.status_code == 200, response.text
                assert response.json()["model"] == "arcspot-chat"

                assert (
                    response.json()["choices"][0]["message"]["content"]
                    == "response-from-ollama"
                )

                assert failures_before + 1 == failure_metric._value.get()

                assert len(llama["calls"]) == 0
                assert len(ollama["calls"]) == 1
                assert (
                    ollama["calls"][0]["model"]
                    == "internal-ollama"
                )

                snapshot = await manager.snapshot()

                assert all(
                    item["active_requests"] == 0
                    for item in snapshot
                )

                assert (
                    main_module.app.state.admission_controller.active
                    == 0
                )

                # Stop the remaining endpoint.
                await asyncio.to_thread(ollama["stop"])

                # With both engines offline, fail safely.
                response = await client.post(
                    "/v1/chat/completions",
                    json=payload,
                )

                assert response.status_code == 502, response.text

                snapshot = await manager.snapshot()

                assert all(
                    item["active_requests"] == 0
                    for item in snapshot
                )

                assert (
                    main_module.app.state.admission_controller.active
                    == 0
                )

        assert manager.list_workers() == ()
        assert registry.list_workers() == ()


@pytest.mark.asyncio
async def test_dynamic_registration_rejects_failed_initial_health(monkeypatch):
    from app.worker_discovery import WorkerNotRegistered

    with inference_server("llama_cpp", "internal-probe") as server:
        monkeypatch.setenv("ARCSPOT_WORKERS_JSON", "")
        monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
        monkeypatch.setattr(main_module, "ResourceMonitor", FakeResourceMonitor)
        monkeypatch.setattr(main_module, "_publish_resource_metrics", idle_metrics_publisher)

        app = main_module.app

        async with app.router.lifespan_context(app):
            server["health_unavailable"].set()

            registrar = app.state.dynamic_worker_registrar
            manager = app.state.worker_manager
            discovery = app.state.worker_discovery
            registry = app.state.worker_registry
            models = app.state.model_registry

            config = {
                "worker_id": "startup-health-probe",
                "provider": "llama_cpp",
                "endpoint": server["url"] + "/v1",
                "max_concurrency": 1,
                "provider_options": {"model": "internal-probe"},
                "runtime_options": {
                    "health_interval_seconds": 60.0,
                    "health_failure_threshold": 3,
                },
                "models": [
                    {
                        "id": "startup-probe-model",
                        "model_name": "internal-probe",
                    }
                ],
            }

            with pytest.raises(RuntimeError, match="(?i)initial health"):
                await registrar.register(config)

            assert "startup-probe-model" not in models.list_models()

            with pytest.raises(KeyError):
                manager.get_worker("startup-health-probe")

            with pytest.raises(KeyError):
                registry.get("startup-health-probe")

            with pytest.raises(WorkerNotRegistered):
                await discovery.get("startup-health-probe")

            with pytest.raises(KeyError):
                await registrar.get_registration("startup-health-probe")

            assert app.state.admission_controller.active == 0


@pytest.mark.asyncio
async def test_admin_dynamic_registration_api(monkeypatch):
    import json
    import httpx

    token = "arcspot-test-" + "a" * 48
    headers = {"Authorization": "Bearer " + token}
    policy_env = "ARCSPOT_ADMIN_ALLOWED_ENDPOINTS"

    with inference_server("llama_cpp", "internal-admin") as server:
        monkeypatch.setenv("ARCSPOT_WORKERS_JSON", "")
        monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
        monkeypatch.delenv("ARCSPOT_ADMIN_TOKEN", raising=False)
        monkeypatch.delenv(policy_env, raising=False)
        monkeypatch.setattr(main_module, "ResourceMonitor", FakeResourceMonitor)
        monkeypatch.setattr(main_module, "_publish_resource_metrics", idle_metrics_publisher)

        app = main_module.app
        endpoint = server["url"] + "/v1"
        payload = {
            "worker_id": "admin-dynamic-worker",
            "provider": "llama_cpp",
            "endpoint": endpoint,
            "max_concurrency": 2,
            "models": [{"id": "admin-dynamic-model", "model_name": "internal-admin"}],
        }

        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post("/admin/workers", json=payload, headers=headers)
                assert response.status_code == 503, response.text

                monkeypatch.setenv("ARCSPOT_ADMIN_TOKEN", token)

                response = await client.post("/admin/workers", json=payload)
                assert response.status_code == 401, response.text

                response = await client.post("/admin/workers", json=payload, headers={"Authorization": "Bearer invalid"})
                assert response.status_code == 401, response.text

                response = await client.post("/admin/workers", json=payload, headers=headers)
                assert response.status_code == 503, response.text

                monkeypatch.setenv(policy_env, json.dumps(["http://127.0.0.1:1/v1"]))
                response = await client.post("/admin/workers", json=payload, headers=headers)
                assert response.status_code == 403, response.text

                monkeypatch.setenv(policy_env, json.dumps([endpoint]))
                response = await client.post("/admin/workers", json={**payload, "max_concurrency": 0}, headers=headers)
                assert response.status_code == 422, response.text

                response = await client.post("/admin/workers", json={**payload, "provider_options": {}}, headers=headers)
                assert response.status_code == 422, response.text

                models = app.state.model_registry
                assert "admin-dynamic-model" not in models.list_models()

                server["health_unavailable"].set()
                response = await client.post("/admin/workers", json=payload, headers=headers)
                assert response.status_code == 503, response.text
                assert response.json()["detail"] == "Worker registration unavailable."
                assert "admin-dynamic-model" not in models.list_models()

                server["health_unavailable"].clear()
                response = await client.post("/admin/workers", json=payload, headers=headers)
                assert response.status_code == 201, response.text

                data = response.json()
                assert data["worker_id"] == payload["worker_id"]
                assert data["state"] == "ACTIVE"
                assert data["endpoint"] == endpoint
                assert "generation" not in data
                assert token not in response.text
                assert len(data["deployments"]) == 1
                assert data["deployments"][0]["model_id"] == "admin-dynamic-model"
                assert "admin-dynamic-model" in models.list_models()

                response = await client.post("/admin/workers", json=payload, headers=headers)
                assert response.status_code == 409, response.text

                response = await client.get("/admin/workers/admin-dynamic-worker", headers=headers)
                assert response.status_code == 200, response.text
                assert response.json()["worker_id"] == payload["worker_id"]


@pytest.mark.asyncio
async def test_admin_concurrent_registration(monkeypatch):
    import asyncio
    import json
    import httpx

    token = "arcspot-concurrency-test-" + "a" * 48
    headers = {"Authorization": "Bearer " + token}

    with inference_server("llama_cpp", "internal-concurrent") as server:
        endpoint = server["url"] + "/v1"
        monkeypatch.setenv("ARCSPOT_WORKERS_JSON", "")
        monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
        monkeypatch.setenv("ARCSPOT_ADMIN_TOKEN", token)
        monkeypatch.setenv("ARCSPOT_ADMIN_ALLOWED_ENDPOINTS", json.dumps([endpoint]))
        monkeypatch.setattr(main_module, "ResourceMonitor", FakeResourceMonitor)
        monkeypatch.setattr(main_module, "_publish_resource_metrics", idle_metrics_publisher)

        app = main_module.app
        worker_id = "concurrent-admin-worker"
        model_id = "concurrent-admin-model"
        payload = {
            "worker_id": worker_id,
            "endpoint": endpoint,
            "max_concurrency": 2,
            "models": [{"id": model_id, "model_name": "internal-concurrent"}],
        }

        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                responses = await asyncio.gather(
                    client.post("/admin/workers", json=payload, headers=headers),
                    client.post("/admin/workers", json=payload, headers=headers),
                )

                assert sorted(r.status_code for r in responses) == [201, 409]
                success = next(r for r in responses if r.status_code == 201)
                conflict = next(r for r in responses if r.status_code == 409)
                assert success.json()["worker_id"] == worker_id
                assert conflict.json()["detail"] == "Worker registration conflict."

                manager = app.state.worker_manager
                registrar = app.state.dynamic_worker_registrar
                models = app.state.model_registry
                discovery = app.state.worker_discovery

                workers = await manager.snapshot()
                assert sum(w["worker_id"] == worker_id for w in workers) == 1

                registrations = await registrar.list_registrations()
                assert sum(r.worker_id == worker_id for r in registrations) == 1

                deployments = models.resolve(model_id)
                assert len(deployments) == 1
                assert deployments[0].worker_id == worker_id

                lease = await discovery.get(worker_id)
                registration = await registrar.get_registration(worker_id)
                assert lease["generation"] == registration.generation
                assert lease["expired"] is False
                assert app.state.admission_controller.active == 0

            assert manager.get_worker(worker_id) is not None


@pytest.mark.asyncio
async def test_admin_safe_worker_removal(monkeypatch):
    import json
    import httpx
    from app.worker_discovery import WorkerLeaseExpired, WorkerNotRegistered

    token = "arcspot-removal-test-" + "a" * 48
    headers = {"Authorization": "Bearer " + token}

    with inference_server("llama_cpp", "internal-removal") as server:
        endpoint = server["url"] + "/v1"
        worker_id = "admin-removal-worker"
        model_id = "admin-removal-model"

        monkeypatch.setenv("ARCSPOT_WORKERS_JSON", "")
        monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
        monkeypatch.setenv("ARCSPOT_ADMIN_TOKEN", token)
        monkeypatch.setenv("ARCSPOT_ADMIN_ALLOWED_ENDPOINTS", json.dumps([endpoint]))
        monkeypatch.setattr(main_module, "ResourceMonitor", FakeResourceMonitor)
        monkeypatch.setattr(main_module, "_publish_resource_metrics", idle_metrics_publisher)

        app = main_module.app
        payload = {
            "worker_id": worker_id,
            "endpoint": endpoint,
            "models": [{"id": model_id, "model_name": "internal-removal"}],
        }

        async with app.router.lifespan_context(app):
            reconciler = app.state.worker_discovery_reconciler
            await reconciler.stop()

            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post("/admin/workers", json=payload, headers=headers)
                assert response.status_code == 201, response.text

                registration = await app.state.dynamic_worker_registrar.get_registration(worker_id)
                generation = registration.generation

                response = await client.delete("/admin/workers/" + worker_id)
                assert response.status_code == 401, response.text

                response = await client.delete("/admin/workers/" + worker_id, headers=headers)
                assert response.status_code == 202, response.text
                assert response.json()["worker_id"] == worker_id
                assert response.json()["state"] == "DRAINING"
                assert "generation" not in response.text

                workers = await app.state.worker_manager.snapshot()
                assert any(w["worker_id"] == worker_id and w["health_status"] == "UNHEALTHY" for w in workers)

                lease = await app.state.worker_discovery.get(worker_id)
                assert lease["expired"] is True
                assert lease["generation"] == generation

                with pytest.raises(WorkerLeaseExpired):
                    await app.state.worker_discovery.heartbeat(worker_id, generation)

                assert model_id in app.state.model_registry.list_models()

                result = await reconciler.reconcile_once()
                assert worker_id in result["removed"]

                with pytest.raises(WorkerNotRegistered):
                    await app.state.worker_discovery.get(worker_id)

                with pytest.raises(KeyError):
                    app.state.worker_manager.get_worker(worker_id)

                with pytest.raises(KeyError):
                    await app.state.dynamic_worker_registrar.get_registration(worker_id)

                assert model_id not in app.state.model_registry.list_models()
                assert app.state.admission_controller.active == 0



@pytest.mark.asyncio
async def test_admin_removal_preserves_active_lease(monkeypatch):
    import json
    import httpx
    from app.orchestration import NoAvailableWorker
    from app.worker_discovery import WorkerNotRegistered

    token = "arcspot-active-removal-" + "a" * 48
    headers = {"Authorization": "Bearer " + token}

    with inference_server("llama_cpp", "internal-active") as server:
        endpoint = server["url"] + "/v1"
        worker_id = "admin-active-removal-worker"
        model_id = "admin-active-removal-model"

        monkeypatch.setenv("ARCSPOT_WORKERS_JSON", "")
        monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
        monkeypatch.setenv("ARCSPOT_ADMIN_TOKEN", token)
        monkeypatch.setenv("ARCSPOT_ADMIN_ALLOWED_ENDPOINTS", json.dumps([endpoint]))
        monkeypatch.setattr(main_module, "ResourceMonitor", FakeResourceMonitor)
        monkeypatch.setattr(main_module, "_publish_resource_metrics", idle_metrics_publisher)

        app = main_module.app
        payload = {
            "worker_id": worker_id,
            "endpoint": endpoint,
            "models": [{"id": model_id, "model_name": "internal-active"}],
        }

        async with app.router.lifespan_context(app):
            reconciler = app.state.worker_discovery_reconciler
            await reconciler.stop()
            manager = app.state.worker_manager
            orchestrator = manager.orchestrator
            discovery = app.state.worker_discovery
            models = app.state.model_registry

            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post("/admin/workers", json=payload, headers=headers)
                assert response.status_code == 201, response.text

                runtime = manager.get_worker(worker_id)
                lease = await orchestrator.acquire(eligible_worker_ids={worker_id})

                try:
                    assert lease.worker.worker_id == worker_id
                    assert orchestrator.registry.get(worker_id).active_requests == 1

                    response = await client.delete("/admin/workers/" + worker_id, headers=headers)
                    assert response.status_code == 202, response.text
                    assert response.json()["state"] == "DRAINING"

                    first = await reconciler.reconcile_once()
                    assert worker_id in first["draining"]
                    assert worker_id not in first["removed"]
                    assert manager.get_worker(worker_id) is runtime
                    assert orchestrator.registry.get(worker_id).active_requests == 1
                    assert orchestrator.registry.get(worker_id).health_status == "UNHEALTHY"
                    assert runtime.provider.client.is_closed is False
                    assert model_id in models.list_models()
                    assert (await discovery.get(worker_id))["expired"] is True

                    with pytest.raises(NoAvailableWorker):
                        await orchestrator.acquire(eligible_worker_ids={worker_id})
                finally:
                    await lease.release()

                second = await reconciler.reconcile_once()
                assert worker_id in second["removed"]
                assert runtime.provider.client.is_closed is True
                assert model_id not in models.list_models()

                with pytest.raises(KeyError):
                    manager.get_worker(worker_id)

                with pytest.raises(WorkerNotRegistered):
                    await discovery.get(worker_id)

                assert app.state.admission_controller.active == 0



@pytest.mark.asyncio
async def test_admin_removal_recovers_after_revoke_failure(monkeypatch):
    import json
    import httpx
    from app.worker_discovery import WorkerNotRegistered

    token = "arcspot-revoke-recovery-" + "a" * 48
    headers = {"Authorization": "Bearer " + token}

    with inference_server("llama_cpp", "internal-recovery") as server:
        endpoint = server["url"] + "/v1"
        worker_id = "admin-revoke-recovery-worker"
        model_id = "admin-revoke-recovery-model"

        monkeypatch.setenv("ARCSPOT_WORKERS_JSON", "")
        monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
        monkeypatch.setenv("ARCSPOT_ADMIN_TOKEN", token)
        monkeypatch.setenv("ARCSPOT_ADMIN_ALLOWED_ENDPOINTS", json.dumps([endpoint]))
        monkeypatch.setattr(main_module, "ResourceMonitor", FakeResourceMonitor)
        monkeypatch.setattr(main_module, "_publish_resource_metrics", idle_metrics_publisher)

        app = main_module.app
        payload = {
            "worker_id": worker_id,
            "endpoint": endpoint,
            "models": [{"id": model_id, "model_name": "internal-recovery"}],
        }

        async with app.router.lifespan_context(app):
            reconciler = app.state.worker_discovery_reconciler
            await reconciler.stop()
            discovery = app.state.worker_discovery
            manager = app.state.worker_manager
            models = app.state.model_registry

            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post("/admin/workers", json=payload, headers=headers)
                assert response.status_code == 201, response.text

                runtime = manager.get_worker(worker_id)
                original_revoke = discovery.revoke
                attempts = 0

                async def fail_once(target_id, generation):
                    nonlocal attempts
                    attempts += 1
                    if attempts == 1:
                        raise OSError("simulated revocation failure")
                    return await original_revoke(target_id, generation)

                monkeypatch.setattr(discovery, "revoke", fail_once)

                response = await client.delete("/admin/workers/" + worker_id, headers=headers)
                assert response.status_code == 503, response.text
                assert response.json()["detail"] == "Worker removal unavailable."
                assert attempts == 1

                assert manager.get_worker(worker_id) is runtime
                assert runtime.provider.client.is_closed is False
                assert manager.orchestrator.registry.get(worker_id).health_status == "UNHEALTHY"
                assert (await discovery.get(worker_id))["expired"] is False
                assert model_id in models.list_models()

                response = await client.delete("/admin/workers/" + worker_id, headers=headers)
                assert response.status_code == 202, response.text
                assert attempts == 2
                assert (await discovery.get(worker_id))["expired"] is True

                result = await reconciler.reconcile_once()
                assert worker_id in result["removed"]
                assert runtime.provider.client.is_closed is True
                assert model_id not in models.list_models()

                with pytest.raises(KeyError):
                    manager.get_worker(worker_id)

                with pytest.raises(WorkerNotRegistered):
                    await discovery.get(worker_id)

                assert app.state.admission_controller.active == 0



@pytest.mark.asyncio
async def test_admin_concurrent_delete_is_idempotent(monkeypatch):
    import asyncio
    import json
    import httpx
    from app.worker_discovery import WorkerNotRegistered

    token = "arcspot-concurrent-delete-" + "a" * 48
    headers = {"Authorization": "Bearer " + token}

    with inference_server("llama_cpp", "internal-delete-race") as server:
        endpoint = server["url"] + "/v1"
        worker_id = "admin-concurrent-delete-worker"
        model_id = "admin-concurrent-delete-model"

        monkeypatch.setenv("ARCSPOT_WORKERS_JSON", "")
        monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
        monkeypatch.setenv("ARCSPOT_ADMIN_TOKEN", token)
        monkeypatch.setenv("ARCSPOT_ADMIN_ALLOWED_ENDPOINTS", json.dumps([endpoint]))
        monkeypatch.setattr(main_module, "ResourceMonitor", FakeResourceMonitor)
        monkeypatch.setattr(main_module, "_publish_resource_metrics", idle_metrics_publisher)

        app = main_module.app
        payload = {
            "worker_id": worker_id,
            "endpoint": endpoint,
            "models": [{"id": model_id, "model_name": "internal-delete-race"}],
        }

        async with app.router.lifespan_context(app):
            reconciler = app.state.worker_discovery_reconciler
            await reconciler.stop()
            manager = app.state.worker_manager
            discovery = app.state.worker_discovery
            models = app.state.model_registry

            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post("/admin/workers", json=payload, headers=headers)
                assert response.status_code == 201, response.text

                runtime = manager.get_worker(worker_id)
                generation = (await discovery.get(worker_id))["generation"]
                original_begin = manager.begin_worker_draining
                first_entered = asyncio.Event()
                continue_draining = asyncio.Event()
                calls = 0

                async def paused_begin(target_worker_id, *, expected_runtime=None):
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        first_entered.set()
                    await continue_draining.wait()
                    return await original_begin(target_worker_id, expected_runtime=expected_runtime)

                monkeypatch.setattr(manager, "begin_worker_draining", paused_begin)
                url = "/admin/workers/" + worker_id
                first = asyncio.create_task(client.delete(url, headers=headers))
                second = asyncio.create_task(client.delete(url, headers=headers))

                try:
                    await asyncio.wait_for(first_entered.wait(), timeout=3)
                    await asyncio.sleep(0)
                    assert calls == 1
                    assert not second.done()
                finally:
                    continue_draining.set()

                responses = await asyncio.gather(first, second)
                monkeypatch.setattr(manager, "begin_worker_draining", original_begin)

                assert calls == 2
                assert sorted(response.status_code for response in responses) == [202, 202]
                assert all(response.json() == {"worker_id": worker_id, "state": "DRAINING"} for response in responses)
                assert manager.get_worker(worker_id) is runtime
                assert manager.orchestrator.registry.get(worker_id).health_status == "UNHEALTHY"

                current = await discovery.get(worker_id)
                assert current["generation"] == generation
                assert current["expired"] is True
                assert len(models.resolve(model_id)) == 1

                result = await reconciler.reconcile_once()
                assert result["removed"].count(worker_id) == 1
                assert runtime.provider.client.is_closed is True
                assert model_id not in models.list_models()

                with pytest.raises(WorkerNotRegistered):
                    await discovery.get(worker_id)

                with pytest.raises(KeyError):
                    manager.get_worker(worker_id)

                response = await client.delete(url, headers=headers)
                assert response.status_code == 404, response.text
                assert app.state.admission_controller.active == 0



@pytest.mark.asyncio
@pytest.mark.parametrize("fail_revoke", [False, True])
async def test_admin_delete_cancellation_completes_revocation(monkeypatch, caplog, fail_revoke):
    import asyncio
    import json
    import httpx
    from app.worker_discovery import WorkerLeaseExpired, WorkerNotRegistered

    token = "arcspot-delete-cancellation-" + "a" * 48
    headers = {"Authorization": "Bearer " + token}

    with inference_server("llama_cpp", "internal-cancel") as server:
        endpoint = server["url"] + "/v1"
        worker_id = "admin-cancel-worker"
        model_id = "admin-cancel-model"

        monkeypatch.setenv("ARCSPOT_WORKERS_JSON", "")
        monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
        monkeypatch.setenv("ARCSPOT_ADMIN_TOKEN", token)
        monkeypatch.setenv("ARCSPOT_ADMIN_ALLOWED_ENDPOINTS", json.dumps([endpoint]))
        monkeypatch.setattr(main_module, "ResourceMonitor", FakeResourceMonitor)
        monkeypatch.setattr(main_module, "_publish_resource_metrics", idle_metrics_publisher)

        app = main_module.app
        payload = {
            "worker_id": worker_id,
            "endpoint": endpoint,
            "models": [{"id": model_id, "model_name": "internal-cancel"}],
        }

        async with app.router.lifespan_context(app):
            reconciler = app.state.worker_discovery_reconciler
            await reconciler.stop()
            manager = app.state.worker_manager
            discovery = app.state.worker_discovery
            models = app.state.model_registry

            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post("/admin/workers", json=payload, headers=headers)
                assert response.status_code == 201, response.text

                runtime = manager.get_worker(worker_id)
                generation = (await discovery.get(worker_id))["generation"]
                original_revoke = discovery.revoke
                revoke_entered = asyncio.Event()
                allow_revoke = asyncio.Event()

                async def paused_revoke(target_id, target_generation):
                    revoke_entered.set()
                    await allow_revoke.wait()
                    if fail_revoke:
                        raise OSError("synthetic sensitive revocation failure")
                    return await original_revoke(target_id, target_generation)

                monkeypatch.setattr(discovery, "revoke", paused_revoke)
                deletion = asyncio.create_task(client.delete("/admin/workers/" + worker_id, headers=headers))

                try:
                    await asyncio.wait_for(revoke_entered.wait(), timeout=3)
                    deletion.cancel()
                    await asyncio.sleep(0)
                finally:
                    allow_revoke.set()

                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(deletion, timeout=3)

                monkeypatch.setattr(discovery, "revoke", original_revoke)

                assert manager.get_worker(worker_id) is runtime
                assert manager.orchestrator.registry.get(worker_id).health_status == "UNHEALTHY"
                assert (await discovery.get(worker_id))["expired"] is (not fail_revoke)
                assert runtime.provider.client.is_closed is False
                assert model_id in models.list_models()

                if fail_revoke:
                    records = [r for r in caplog.records if r.name == "app.admin.router" and r.levelname == "ERROR"]
                    assert len(records) == 1
                    assert records[0].exc_info is None
                    assert "OSError" in records[0].getMessage()
                    assert "synthetic sensitive revocation failure" not in caplog.text
                else:
                    with pytest.raises(WorkerLeaseExpired):
                        await discovery.heartbeat(worker_id, generation)

                result = await reconciler.reconcile_once()
                assert worker_id in result["removed"]
                assert runtime.provider.client.is_closed is True
                assert model_id not in models.list_models()

                with pytest.raises(WorkerNotRegistered):
                    await discovery.get(worker_id)

                with pytest.raises(KeyError):
                    manager.get_worker(worker_id)

                assert app.state.admission_controller.active == 0



@pytest.mark.asyncio
async def test_admin_removal_recovers_without_second_delete(monkeypatch):
    import json
    import httpx
    from app.worker_discovery import WorkerNotRegistered

    token = "arcspot-auto-recovery-" + "a" * 48
    headers = {"Authorization": "Bearer " + token}

    with inference_server("llama_cpp", "internal-auto-recovery") as server:
        endpoint = server["url"] + "/v1"
        worker_id = "admin-auto-recovery-worker"
        model_id = "admin-auto-recovery-model"

        monkeypatch.setenv("ARCSPOT_WORKERS_JSON", "")
        monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
        monkeypatch.setenv("ARCSPOT_ADMIN_TOKEN", token)
        monkeypatch.setenv("ARCSPOT_ADMIN_ALLOWED_ENDPOINTS", json.dumps([endpoint]))
        monkeypatch.setattr(main_module, "ResourceMonitor", FakeResourceMonitor)
        monkeypatch.setattr(main_module, "_publish_resource_metrics", idle_metrics_publisher)

        app = main_module.app
        payload = {
            "worker_id": worker_id,
            "endpoint": endpoint,
            "models": [{"id": model_id, "model_name": "internal-auto-recovery"}],
        }

        async with app.router.lifespan_context(app):
            reconciler = app.state.worker_discovery_reconciler
            await reconciler.stop()
            discovery = app.state.worker_discovery
            manager = app.state.worker_manager
            models = app.state.model_registry

            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post("/admin/workers", json=payload, headers=headers)
                assert response.status_code == 201, response.text

                original_revoke = discovery.revoke
                attempts = 0

                async def fail_once(target_id, generation):
                    nonlocal attempts
                    attempts += 1
                    if attempts == 1:
                        raise OSError("simulated transient revocation failure")
                    return await original_revoke(target_id, generation)

                monkeypatch.setattr(discovery, "revoke", fail_once)

                response = await client.delete("/admin/workers/" + worker_id, headers=headers)
                assert response.status_code == 503, response.text
                assert attempts == 1
                assert manager.orchestrator.registry.get(worker_id).health_status == "UNHEALTHY"

                for _ in range(3):
                    await reconciler.reconcile_once()
                    if attempts > 1:
                        break

                assert attempts >= 2, "Reconciler did not retry revocation."

                with pytest.raises(WorkerNotRegistered):
                    await discovery.get(worker_id)

                with pytest.raises(KeyError):
                    manager.get_worker(worker_id)

                assert model_id not in models.list_models()
                assert app.state.admission_controller.active == 0

