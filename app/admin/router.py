"""Administrative control plane endpoints."""

from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Request

from app.admin.security import require_admin
import asyncio
import logging
import httpx

from app.admin.endpoint_policy import (
    EndpointNotAllowed,
    EndpointPolicyUnavailable,
    require_allowed_endpoint,
)
from app.admin.schemas import WORKER_ID_PATTERN, WorkerHeartbeatRequest, WorkerHeartbeatResponse, WorkerRegistrationRequest, WorkerResponse, WorkerListResponse, DeploymentListResponse, WorkerRegistrationResponse, WorkerRemovalResponse
from app.dynamic_worker_registrar import DynamicRegistrationConflict
from app.worker_manager import WorkerRuntimeConflict
from app.worker_discovery import WorkerAlreadyRegistered, WorkerGenerationMismatch, WorkerLeaseExpired, WorkerNotRegistered
from app.model_registry import ModelDeploymentConflict


router = APIRouter(
    prefix="/admin",
    tags=["Administrative Control Plane"],
    dependencies=[Depends(require_admin)],
)


def require_component(request: Request, name: str):
    component = getattr(request.app.state, name, None)

    if component is None:
        raise HTTPException(
            status_code=503,
            detail="Administrative component unavailable.",
        )

    return component


@router.get("/workers", response_model=WorkerListResponse, response_model_exclude_unset=True, responses={401: {"description": "Invalid administrative credentials."}, 503: {"description": "Administrative service unavailable."}})
async def list_workers(request: Request):
    manager = require_component(request, "worker_manager")

    workers = await manager.snapshot()

    return {
        "object": "list",
        "count": len(workers),
        "data": workers,
    }


@router.get("/workers/{worker_id}", response_model=WorkerResponse, response_model_exclude_unset=True, responses={401: {"description": "Invalid administrative credentials."}, 404: {"description": "Worker not found."}, 503: {"description": "Administrative service unavailable."}})
async def get_worker(worker_id: str, request: Request):
    manager = require_component(request, "worker_manager")

    workers = await manager.snapshot()

    for worker in workers:
        if worker["worker_id"] == worker_id:
            return worker

    raise HTTPException(
        status_code=404,
        detail="Worker not found.",
    )


@router.get("/deployments", response_model=DeploymentListResponse, responses={401: {"description": "Invalid administrative credentials."}, 503: {"description": "Administrative service unavailable."}})
async def list_deployments(request: Request):
    registry = require_component(request, "model_registry")

    deployments = [
        asdict(deployment)
        for deployment in registry.list_deployments()
    ]

    return {
        "object": "list",
        "count": len(deployments),
        "data": deployments,
    }


@router.post(
    '/workers',
    status_code=201, response_model=WorkerRegistrationResponse, response_model_exclude_unset=True,
    summary='Register a dynamic inference worker',
    description='Register an authorized llama.cpp worker after successful initial health validation.',
    responses={
        201: {'description': 'Worker registered successfully.'},
        401: {'description': 'Invalid or missing administrative credentials.'},
        403: {'description': 'Worker endpoint is not authorized.'},
        409: {'description': 'Worker registration conflict.'},
        422: {'description': 'Invalid registration payload.'},
        503: {'description': 'Administrative policy or registration service unavailable.'},
    },
)
async def register_worker(payload: WorkerRegistrationRequest, request: Request):
    try:
        endpoint = require_allowed_endpoint(payload.endpoint)
    except EndpointPolicyUnavailable:
        raise HTTPException(status_code=503, detail='Worker endpoint policy unavailable.') from None
    except EndpointNotAllowed:
        raise HTTPException(status_code=403, detail='Worker endpoint is not authorized.') from None

    registrar = require_component(request, 'dynamic_worker_registrar')
    config = payload.to_registrar_config()
    config['endpoint'] = endpoint

    try:
        registration = await registrar.register(config)
    except (DynamicRegistrationConflict, WorkerRuntimeConflict, WorkerAlreadyRegistered, ModelDeploymentConflict):
        raise HTTPException(status_code=409, detail='Worker registration conflict.') from None
    except (RuntimeError, ValueError, httpx.HTTPError, OSError) as exc:
        logging.getLogger(__name__).warning('Administrative registration failed: %s', type(exc).__name__)
        raise HTTPException(status_code=503, detail='Worker registration unavailable.') from None

    response = {
        'worker_id': registration.worker_id,
        'state': registration.state.value,
        'endpoint': registration.endpoint,
        'deployments': [asdict(item) for item in registration.deployments],
    }

    if registration.lease_renewal == 'worker':
        # The generation is disclosed only to callers that must send heartbeats.
        response.update(
            generation=registration.generation,
            lease_ttl_seconds=registration.lease_ttl_seconds,
            lease_renewal=registration.lease_renewal,
        )

    return response


@router.post(
    '/workers/{worker_id}/heartbeat',
    response_model=WorkerHeartbeatResponse,
    summary='Renew a dynamic worker lease',
    description='Renew the lease of the registration identified by its generation. An expired or revoked lease cannot be renewed.',
    responses={
        401: {'description': 'Invalid administrative credentials.'},
        404: {'description': 'Dynamic worker not found.'},
        409: {'description': 'Worker registration changed or its lease expired.'},
        503: {'description': 'Administrative service unavailable.'},
    },
)
async def renew_worker_lease(
    worker_id: Annotated[str, Path(max_length=128, pattern=WORKER_ID_PATTERN)],
    payload: WorkerHeartbeatRequest,
    request: Request,
):
    discovery = require_component(request, 'worker_discovery')

    try:
        lease = await discovery.heartbeat(worker_id, payload.generation)
    except WorkerNotRegistered:
        raise HTTPException(status_code=404, detail='Dynamic worker not found.') from None
    except WorkerGenerationMismatch:
        raise HTTPException(status_code=409, detail='Worker registration changed.') from None
    except WorkerLeaseExpired:
        raise HTTPException(status_code=409, detail='Worker lease expired.') from None

    return lease


@router.delete('/workers/{worker_id}', status_code=202, response_model=WorkerRemovalResponse, responses={401: {'description': 'Invalid administrative credentials.'}, 404: {'description': 'Dynamic worker not found.'}, 409: {'description': 'Worker registration changed.'}, 503: {'description': 'Worker removal unavailable.'}})
async def remove_worker(worker_id: str, request: Request):
    registrar = require_component(request, 'dynamic_worker_registrar')
    manager = require_component(request, 'worker_manager')
    discovery = require_component(request, 'worker_discovery')
    reconciler = require_component(request, 'worker_discovery_reconciler')

    try:
        registration = await registrar.get_registration(worker_id)
    except KeyError:
        raise HTTPException(status_code=404, detail='Dynamic worker not found.') from None

    try:
        lease = await discovery.get(worker_id)
        runtime = manager.get_worker(worker_id)
    except (WorkerNotRegistered, KeyError):
        raise HTTPException(status_code=409, detail='Worker registration changed.') from None

    if lease['generation'] != registration.generation:
        raise HTTPException(status_code=409, detail='Worker registration changed.')

    async def drain_then_revoke():
        started = await registrar.begin_admin_draining(worker_id, expected_generation=registration.generation, expected_runtime=runtime)
        if not started:
            raise WorkerGenerationMismatch('Worker runtime changed.')
        reconciler.track_admin_revocation(worker_id, registration.generation, runtime)
        await discovery.revoke(worker_id, registration.generation)

    task = asyncio.create_task(drain_then_revoke(), name=f'admin-remove:{worker_id}')
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        try:
            task.result()
        except Exception as exc:
            logging.getLogger(__name__).error('Administrative removal failed after cancellation: %s.', type(exc).__name__)
        raise
    except (WorkerNotRegistered, WorkerGenerationMismatch):
        raise HTTPException(status_code=409, detail='Worker registration changed.') from None
    except (RuntimeError, ValueError, OSError) as exc:
        logging.getLogger(__name__).warning('Administrative removal failed: %s', type(exc).__name__)
        raise HTTPException(status_code=503, detail='Worker removal unavailable.') from None

    return {'worker_id': worker_id, 'state': 'DRAINING'}
