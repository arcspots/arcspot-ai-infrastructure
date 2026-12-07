import asyncio
import json

import httpx
import pytest

import app.main as main_module


TEST_TOKEN = "arcspot-admin-test-" + "a" * 48

ADMIN_PATHS = (
    "/admin/workers",
    "/admin/workers/admin-test-worker",
    "/admin/deployments",
)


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


@pytest.mark.asyncio
async def test_admin_queries_with_real_components(monkeypatch):
    workers = [
        {
            "worker_id": "admin-test-worker",
            "provider": "mock",
            "max_concurrency": 2,
            "models": [
                {
                    "id": "arcspot-admin-test",
                    "model_name": "internal-test-model",
                    "capabilities": {
                        "streaming": True,
                        "tool_calling": False,
                        "max_context_tokens": 4096,
                        "max_output_tokens": 128,
                    },
                }
            ],
        }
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

    app = main_module.app

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:

            # Disabled control plane.
            monkeypatch.delenv(
                "ARCSPOT_ADMIN_TOKEN",
                raising=False,
            )

            for path in ADMIN_PATHS:
                response = await client.get(path)
                assert response.status_code == 503

            # Authentication is mandatory.
            monkeypatch.setenv(
                "ARCSPOT_ADMIN_TOKEN",
                TEST_TOKEN,
            )

            for path in ADMIN_PATHS:
                response = await client.get(path)
                assert response.status_code == 401

                response = await client.get(
                    path,
                    headers={
                        "Authorization": "Bearer invalid-token"
                    },
                )
                assert response.status_code == 401

            headers = {
                "Authorization": f"Bearer {TEST_TOKEN}"
            }

            # List workers.
            response = await client.get(
                "/admin/workers",
                headers=headers,
            )

            assert response.status_code == 200, response.text

            body = response.json()

            assert body["object"] == "list"
            assert body["count"] == 1

            worker = body["data"][0]

            assert worker == {
                "worker_id": "admin-test-worker",
                "provider": "mock",
                "health_status": "HEALTHY",
                "active_requests": 0,
                "max_concurrency": 2,
                "utilization": 0.0,
            }

            assert TEST_TOKEN not in response.text

            # Individual worker.
            response = await client.get(
                "/admin/workers/admin-test-worker",
                headers=headers,
            )

            assert response.status_code == 200
            assert response.json() == worker

            # Unknown worker.
            response = await client.get(
                "/admin/workers/nonexistent",
                headers=headers,
            )

            assert response.status_code == 404

            # List model deployments.
            response = await client.get(
                "/admin/deployments",
                headers=headers,
            )

            assert response.status_code == 200

            body = response.json()

            assert body["object"] == "list"
            assert body["count"] == 1

            assert body["data"][0] == {
                "model_id": "arcspot-admin-test",
                "worker_id": "admin-test-worker",
                "model_name": "internal-test-model",
                "capabilities": {
                    "streaming": True,
                    "tool_calling": False,
                    "max_context_tokens": 4096,
                    "max_output_tokens": 128,
                },
            }

            assert TEST_TOKEN not in response.text

            # Public endpoints remain accessible.
            response = await client.get("/health")
            assert response.status_code == 200

            response = await client.get("/v1/models")
            assert response.status_code == 200

        assert app.state.admission_controller.active == 0

    assert app.state.worker_manager.list_workers() == ()
    assert app.state.model_registry.list_deployments() == ()