import json

import httpx
import pytest
import pytest_asyncio
from pydantic import ValidationError

import app.main as main_module
from app.admin.schemas import WorkerHeartbeatRequest, WorkerRegistrationRequest
from test_distributed_http_integration import (
    FakeResourceMonitor,
    idle_metrics_publisher,
    inference_server,
)


TOKEN = "arcspot-heartbeat-test-" + "a" * 48
HEADERS = {"Authorization": "Bearer " + TOKEN}
WORKER_ID = "heartbeat-worker"
MODEL_ID = "heartbeat-model"
HEARTBEAT_URL = f"/admin/workers/{WORKER_ID}/heartbeat"
TTL = 30.0


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest_asyncio.fixture
async def gateway(monkeypatch):
    """A running gateway with a controllable lease clock and manual reconciliation."""
    with inference_server("llama_cpp", "internal-heartbeat") as server:
        endpoint = server["url"] + "/v1"
        monkeypatch.setenv("ARCSPOT_WORKERS_JSON", "")
        monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
        monkeypatch.setenv("ARCSPOT_ADMIN_TOKEN", TOKEN)
        monkeypatch.setenv("ARCSPOT_ADMIN_ALLOWED_ENDPOINTS", json.dumps([endpoint]))
        monkeypatch.setattr(main_module, "ResourceMonitor", FakeResourceMonitor)
        monkeypatch.setattr(main_module, "_publish_resource_metrics", idle_metrics_publisher)

        app = main_module.app
        async with app.router.lifespan_context(app):
            await app.state.worker_discovery_reconciler.stop()
            clock = Clock()
            monkeypatch.setattr(app.state.worker_discovery, "_clock", clock)

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
                headers=HEADERS,
            ) as client:

                async def register(**overrides):
                    response = await client.post("/admin/workers", json={
                        "worker_id": WORKER_ID,
                        "endpoint": endpoint,
                        "lease_ttl_seconds": TTL,
                        "models": [{"id": MODEL_ID, "model_name": "internal-heartbeat"}],
                        **overrides,
                    })
                    assert response.status_code == 201, response.text
                    return response.json()

                yield app, client, clock, register


@pytest.mark.asyncio
async def test_heartbeats_keep_worker_registered_past_its_original_lease(gateway):
    app, client, clock, register = gateway
    registration = await register(lease_renewal="worker")

    assert registration["lease_renewal"] == "worker"
    assert registration["lease_ttl_seconds"] == TTL

    for _ in range(3):
        clock.now += 20
        response = await client.post(
            HEARTBEAT_URL, json={"generation": registration["generation"]}
        )
        assert response.status_code == 200, response.text
        assert response.json() == {
            "worker_id": WORKER_ID,
            "lease_ttl_seconds": TTL,
            "expires_in_seconds": TTL,
        }

    result = await app.state.worker_discovery_reconciler.reconcile_once()
    assert WORKER_ID not in result["removed"]
    assert MODEL_ID in app.state.model_registry.list_models()


@pytest.mark.asyncio
async def test_silent_worker_is_removed_and_can_register_again(gateway):
    app, client, clock, register = gateway
    old = await register(lease_renewal="worker")
    assert app.state.dynamic_worker_registrar._heartbeat_tasks == {}

    clock.now += TTL
    response = await client.post(HEARTBEAT_URL, json={"generation": old["generation"]})
    assert response.status_code == 409
    assert response.json()["detail"] == "Worker lease expired."

    result = await app.state.worker_discovery_reconciler.reconcile_once()
    assert WORKER_ID in result["removed"]
    assert MODEL_ID not in app.state.model_registry.list_models()

    response = await client.post(HEARTBEAT_URL, json={"generation": old["generation"]})
    assert response.status_code == 404

    new = await register(lease_renewal="worker")
    assert new["generation"] != old["generation"]

    response = await client.post(HEARTBEAT_URL, json={"generation": old["generation"]})
    assert response.status_code == 409
    assert response.json()["detail"] == "Worker registration changed."
    assert new["generation"] not in response.text

    response = await client.post(HEARTBEAT_URL, json={"generation": new["generation"]})
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_heartbeat_cannot_revive_a_removed_worker(gateway):
    app, client, _, register = gateway
    registration = await register(lease_renewal="worker")

    response = await client.delete(f"/admin/workers/{WORKER_ID}")
    assert response.status_code == 202

    response = await client.post(
        HEARTBEAT_URL, json={"generation": registration["generation"]}
    )
    assert response.status_code == 409

    result = await app.state.worker_discovery_reconciler.reconcile_once()
    assert WORKER_ID in result["removed"]


@pytest.mark.asyncio
async def test_default_registration_is_still_renewed_by_the_gateway(gateway):
    app, _, _, register = gateway
    registration = await register()

    assert set(registration) == {"worker_id", "state", "endpoint", "deployments"}
    assert WORKER_ID in app.state.dynamic_worker_registrar._heartbeat_tasks


@pytest.mark.asyncio
async def test_heartbeat_requires_admin_credentials(gateway, monkeypatch):
    app, client, clock, register = gateway
    registration = await register(lease_renewal="worker")
    body = {"generation": registration["generation"]}
    clock.now += 10

    response = await client.post(
        HEARTBEAT_URL, json=body, headers={"Authorization": "Bearer invalid"}
    )
    assert response.status_code == 401

    monkeypatch.delenv("ARCSPOT_ADMIN_TOKEN")
    response = await client.post(HEARTBEAT_URL, json=body)
    assert response.status_code == 503

    lease = await app.state.worker_discovery.get(WORKER_ID)
    assert lease["expires_in_seconds"] == TTL - 10


@pytest.mark.asyncio
@pytest.mark.parametrize("path_id,body", [
    (WORKER_ID, {}),
    (WORKER_ID, {"generation": ""}),
    (WORKER_ID, {"generation": "geração"}),
    (WORKER_ID, {"generation": "a" * 129}),
    (WORKER_ID, {"generation": 1}),
    (WORKER_ID, {"generation": "valid", "lease_ttl_seconds": 3600}),
    ("%20", {"generation": "valid"}),
])
async def test_invalid_heartbeat_is_rejected(gateway, path_id, body):
    _, client, _, _ = gateway
    response = await client.post(f"/admin/workers/{path_id}/heartbeat", json=body)
    assert response.status_code == 422, response.text


@pytest.mark.parametrize("value", ["", "none", "WORKER", None, True])
def test_invalid_lease_renewal_is_rejected(value):
    with pytest.raises(ValidationError):
        WorkerRegistrationRequest.model_validate({
            "worker_id": WORKER_ID,
            "endpoint": "http://127.0.0.1:9931/v1",
            "models": [{"id": "m", "model_name": "m"}],
            "lease_renewal": value,
        })


def test_generated_tokens_match_the_heartbeat_schema():
    import secrets

    for _ in range(200):
        WorkerHeartbeatRequest(generation=secrets.token_urlsafe(32))
