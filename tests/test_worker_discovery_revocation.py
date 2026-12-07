import pytest

from app.worker_discovery import (
    WorkerDiscovery,
    WorkerGenerationMismatch,
    WorkerLeaseExpired,
)


async def register_worker(discovery, worker_id):
    return await discovery.register(
        worker_id=worker_id,
        provider="llama_cpp",
        endpoint="http://127.0.0.1:9931/v1",
        max_concurrency=1,
    )


@pytest.mark.asyncio
async def test_revocation_blocks_heartbeat():
    discovery = WorkerDiscovery()
    registration = await register_worker(discovery, "revoke-worker")
    generation = registration["generation"]
    revoked = await discovery.revoke("revoke-worker", generation)
    assert revoked["expired"] is True
    assert (await discovery.get("revoke-worker"))["expired"] is True
    with pytest.raises(WorkerLeaseExpired):
        await discovery.heartbeat("revoke-worker", generation)
    expired = await discovery.list_expired()
    assert any(item["worker_id"] == "revoke-worker" for item in expired)


@pytest.mark.asyncio
async def test_revocation_rejects_wrong_generation():
    discovery = WorkerDiscovery()
    await register_worker(discovery, "first-worker")
    second = await register_worker(discovery, "second-worker")
    with pytest.raises(WorkerGenerationMismatch):
        await discovery.revoke("first-worker", second["generation"])
    assert (await discovery.get("first-worker"))["expired"] is False


@pytest.mark.asyncio
async def test_old_generation_cannot_revoke_new_registration():
    discovery = WorkerDiscovery()
    old = await register_worker(discovery, "reused-worker")
    await discovery.unregister("reused-worker", old["generation"])
    new = await register_worker(discovery, "reused-worker")
    with pytest.raises(WorkerGenerationMismatch):
        await discovery.revoke("reused-worker", old["generation"])
    assert (await discovery.get("reused-worker"))["generation"] == new["generation"]
    assert (await discovery.get("reused-worker"))["expired"] is False


@pytest.mark.asyncio
async def test_revocation_is_idempotent():
    discovery = WorkerDiscovery()
    registration = await register_worker(discovery, "idempotent-worker")
    generation = registration["generation"]
    first = await discovery.revoke("idempotent-worker", generation)
    second = await discovery.revoke("idempotent-worker", generation)
    assert first["expired"] is True
    assert second["expired"] is True
    assert first["generation"] == second["generation"]

