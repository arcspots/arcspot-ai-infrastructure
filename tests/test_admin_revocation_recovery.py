from types import SimpleNamespace

import pytest

from app.worker_discovery import WorkerDiscovery
from app.worker_discovery_monitor import WorkerDiscoveryReconciler


async def register(discovery):
    return await discovery.register("worker-a", "llama_cpp", "http://127.0.0.1:9931/v1", 1)


@pytest.mark.asyncio
async def test_recovery_after_consecutive_revocation_failures(monkeypatch, caplog):
    discovery = WorkerDiscovery()
    registration = await register(discovery)
    runtime = object()
    manager = SimpleNamespace(get_worker=lambda worker_id: runtime)
    reconciler = WorkerDiscoveryReconciler(discovery, manager)
    reconciler.track_admin_revocation("worker-a", registration["generation"], runtime)
    original = discovery.revoke
    attempts = 0

    async def intermittent_revoke(worker_id, generation):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise OSError("transient failure")
        return await original(worker_id, generation)

    monkeypatch.setattr(discovery, "revoke", intermittent_revoke)
    await reconciler._retry_admin_revocations()
    await reconciler._retry_admin_revocations()
    assert attempts == 2
    assert "transient failure" not in caplog.text
    records = [r for r in caplog.records if "Administrative revocation retry failed" in r.getMessage()]
    assert len(records) == 2
    assert all(r.levelname == "ERROR" for r in records)
    assert all(r.exc_info is None for r in records)
    assert all("OSError" in r.getMessage() for r in records)
    assert (await discovery.get("worker-a"))["expired"] is False
    await reconciler._retry_admin_revocations()
    assert attempts == 3
    assert (await discovery.get("worker-a"))["expired"] is True
    assert reconciler._pending_admin_revocations == {}


@pytest.mark.asyncio
async def test_stale_generation_does_not_revoke_new_worker(monkeypatch):
    discovery = WorkerDiscovery()
    old = await register(discovery)
    runtime = object()
    manager = SimpleNamespace(get_worker=lambda worker_id: runtime)
    reconciler = WorkerDiscoveryReconciler(discovery, manager)
    reconciler.track_admin_revocation("worker-a", old["generation"], runtime)
    await discovery.unregister("worker-a", old["generation"])
    new = await register(discovery)
    attempts = 0
    original = discovery.revoke

    async def tracked_revoke(worker_id, generation):
        nonlocal attempts
        attempts += 1
        return await original(worker_id, generation)

    monkeypatch.setattr(discovery, "revoke", tracked_revoke)
    await reconciler._retry_admin_revocations()
    current = await discovery.get("worker-a")
    assert current["generation"] == new["generation"]
    assert current["expired"] is False
    assert attempts == 0
    assert reconciler._pending_admin_revocations == {}



@pytest.mark.asyncio
async def test_replaced_runtime_cannot_be_revoked(monkeypatch):
    discovery = WorkerDiscovery()
    registration = await register(discovery)
    old_runtime = object()
    new_runtime = object()
    manager = SimpleNamespace(get_worker=lambda worker_id: new_runtime)
    reconciler = WorkerDiscoveryReconciler(discovery, manager)
    reconciler.track_admin_revocation("worker-a", registration["generation"], old_runtime)
    attempts = 0
    original = discovery.revoke

    async def tracked_revoke(worker_id, generation):
        nonlocal attempts
        attempts += 1
        return await original(worker_id, generation)

    monkeypatch.setattr(discovery, "revoke", tracked_revoke)
    await reconciler._retry_admin_revocations()
    assert attempts == 0
    assert (await discovery.get("worker-a"))["expired"] is False
    assert reconciler._pending_admin_revocations == {}



@pytest.mark.asyncio
async def test_missing_worker_clears_pending_revocation():
    discovery = WorkerDiscovery()
    registration = await register(discovery)
    runtime = object()
    manager = SimpleNamespace(get_worker=lambda worker_id: runtime)
    reconciler = WorkerDiscoveryReconciler(discovery, manager)
    reconciler.track_admin_revocation("worker-a", registration["generation"], runtime)
    await discovery.unregister("worker-a", registration["generation"])

    await reconciler._retry_admin_revocations()

    assert reconciler._pending_admin_revocations == {}
    assert await discovery.list_expired() == ()

