from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from app.admin.router import remove_worker
from app.worker_discovery import WorkerGenerationMismatch


@pytest.mark.asyncio
async def test_stale_delete_never_drains_replacement_worker():
    old_registration = SimpleNamespace(generation="generation-old")
    new_registration = SimpleNamespace(generation="generation-new")
    replacement_runtime = object()
    manager = SimpleNamespace(
        get_worker=lambda worker_id: replacement_runtime,
        begin_worker_draining=AsyncMock(return_value=True),
    )
    discovery = SimpleNamespace(
        get=AsyncMock(return_value={"generation": "generation-old"}),
        revoke=AsyncMock(side_effect=WorkerGenerationMismatch("stale generation")),
    )
    registrar = SimpleNamespace(
        get_registration=AsyncMock(side_effect=[old_registration, new_registration]),
        begin_admin_draining=AsyncMock(return_value=False),
    )
    reconciler = SimpleNamespace(track_admin_revocation=lambda *args: None)
    state = SimpleNamespace(
        dynamic_worker_registrar=registrar,
        worker_manager=manager,
        worker_discovery=discovery,
        worker_discovery_reconciler=reconciler,
    )
    request = SimpleNamespace(app=SimpleNamespace(state=state))

    with pytest.raises(HTTPException) as error:
        await remove_worker("worker-a", request)

    assert error.value.status_code == 409
    manager.begin_worker_draining.assert_not_awaited()
    discovery.revoke.assert_not_awaited()
