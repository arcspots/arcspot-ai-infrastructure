
from contextlib import asynccontextmanager
from dataclasses import asdict
import asyncio
import os
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Gauge,
    generate_latest,
)
from starlette.responses import Response

from app.admission import AdmissionController

from app.admin.router import router as admin_router
from app.admin.security import require_admin
from app.api_keys import ApiKey, load_api_keys, require_api_key
from app.chat.completion import complete_chat
from app.chat.errors import ChatRequestError
from app.chat.service import ChatCompletionService
from app.chat.streaming import ChatCompletionStream
from app.coordination import (
    SharedRateLimiter,
    load_coordinator,
    load_shared_worker_capacity,
)
from app.schemas import ChatCompletionRequest
from app.providers.registry import provider_registry
from app.rate_limit import TokenBucketRateLimiter
from app.orchestration import InferenceOrchestrator, WorkerRegistry
from app.worker_manager import WorkerManager
from app.model_registry import (
    ModelRegistry,
    ModelDeployment,
    ModelCapabilities,
    UnknownModelError,
)
from app.worker_config import (
    load_worker_configs,
    validate_runtime_options,
)
from app.worker_performance import WorkerPerformanceTracker
from app.resource_monitor import ResourceMonitor
from app.worker_discovery import WorkerDiscovery
from app.dynamic_worker_registrar import DynamicWorkerRegistrar
from app.worker_discovery_monitor import (
    WorkerDiscoveryReconciler,
    ReconcilerStopTimeoutError,
)
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# RESOURCE METRICS
# ============================================================

SYSTEM_CPU = Gauge(
    "arcspot_system_cpu_usage_percent",
    "System-wide CPU usage percentage",
)

SYSTEM_MEMORY = Gauge(
    "arcspot_system_memory_usage_percent",
    "System-wide memory usage percentage",
)

SYSTEM_MEMORY_USED = Gauge(
    "arcspot_system_memory_used_bytes",
    "System memory used in bytes",
)

SYSTEM_MEMORY_AVAILABLE = Gauge(
    "arcspot_system_memory_available_bytes",
    "System memory available in bytes",
)

PROCESS_CPU = Gauge(
    "arcspot_process_cpu_usage_percent",
    "Gateway process CPU usage percentage",
)

PROCESS_MEMORY_RSS = Gauge(
    "arcspot_process_memory_rss_bytes",
    "Gateway process resident memory in bytes",
)

PROCESS_MEMORY_PERCENT = Gauge(
    "arcspot_process_memory_usage_percent",
    "Gateway process memory usage percentage",
)

PROCESS_THREADS = Gauge(
    "arcspot_process_threads",
    "Number of threads used by the gateway process",
)

RESOURCE_MONITOR_UP = Gauge(
    "arcspot_resource_monitor_up",
    "Whether the resource monitor is running",
)


async def _publish_resource_metrics(monitor: ResourceMonitor) -> None:
    """Publishes the latest monitor sample to Prometheus gauges."""
    while True:
        sample = monitor.latest_sample()

        if sample:
            system = sample.get("system") or {}

            system_metrics = (
                ("cpu_percent", SYSTEM_CPU),
                ("memory_percent", SYSTEM_MEMORY),
                ("memory_used_bytes", SYSTEM_MEMORY_USED),
                ("memory_available_bytes", SYSTEM_MEMORY_AVAILABLE),
            )

            for key, gauge in system_metrics:
                value = system.get(key)
                if value is not None:
                    gauge.set(value)

            processes = sample.get("processes") or {}
            process = processes.get("benchmark_client") or {}

            unavailable_statuses = {
                "stopped",
                "pid_reused",
                "unavailable",
                "inaccessible",
            }

            if process.get("status") not in unavailable_statuses:
                process_metrics = (
                    ("cpu_percent", PROCESS_CPU),
                    ("rss_bytes", PROCESS_MEMORY_RSS),
                    ("memory_percent", PROCESS_MEMORY_PERCENT),
                    ("threads", PROCESS_THREADS),
                )

                for key, gauge in process_metrics:
                    value = process.get(key)
                    if value is not None:
                        gauge.set(value)

        await asyncio.sleep(monitor.interval_seconds)
# ============================================================
# PROVIDER SELECTION
# ============================================================
def create_provider(
    provider_name: str | None = None,
    provider_options: dict | None = None,
):
    """Creates an isolated instance through the provider registry."""
    return provider_registry.create(
        name=provider_name,
        options=provider_options,
    )

@asynccontextmanager
async def lifespan(app: FastAPI):
    worker_configs = load_worker_configs()
    rate_limit_capacity = int(os.getenv("ARCSPOT_RATE_LIMIT_CAPACITY", "60"))
    rate_limit_refill_rate = float(
        os.getenv("ARCSPOT_RATE_LIMIT_REFILL_RATE", "1")
    )

    # None keeps every limit in the memory of this gateway.
    coordinator = load_coordinator()
    shared_worker_capacity = load_shared_worker_capacity(coordinator)

    # None leaves the inference routes open, as before keys existed.
    app.state.api_keys = load_api_keys(
        default_capacity=rate_limit_capacity,
        default_refill_rate=rate_limit_refill_rate,
        coordinator=coordinator,
    )

    performance_tracker = WorkerPerformanceTracker(
        alpha=float(
            os.getenv("ARCSPOT_WORKER_PERFORMANCE_EWMA_ALPHA", "0.2")
        ),
        failure_window_seconds=float(
            os.getenv("ARCSPOT_ROUTER_FAILURE_WINDOW_SECONDS", "300")
        ),
    )

    registry = WorkerRegistry()
    orchestrator = InferenceOrchestrator(
        registry,
        performance_tracker=performance_tracker,
        min_successful_executions=int(
            os.getenv("ARCSPOT_ROUTER_MIN_SUCCESSFUL_EXECUTIONS", "3")
        ),
        shared_capacity=shared_worker_capacity,
    )
    model_registry = ModelRegistry()
    manager = WorkerManager(orchestrator, model_registry)

    discovery = WorkerDiscovery()
    registrar = DynamicWorkerRegistrar(
        discovery=discovery,
        provider_registry_instance=provider_registry,
        worker_manager=manager,
    )
    reconciler = WorkerDiscoveryReconciler(
        discovery=discovery,
        manager=manager,
        registrar=registrar,
    )

    app.state.worker_registry = registry
    app.state.orchestrator = orchestrator
    app.state.worker_manager = manager
    app.state.model_registry = model_registry
    app.state.worker_performance_tracker = performance_tracker
    app.state.worker_discovery = discovery
    app.state.dynamic_worker_registrar = registrar
    app.state.worker_discovery_reconciler = reconciler

    resource_monitor = None
    resource_metrics_task = None
    try:
        if coordinator is not None:
            await coordinator.start()

        runtimes = []

        for worker_config in worker_configs:
            runtime_options = {
                "health_interval_seconds": float(
                    os.getenv("ARCSPOT_WORKER_HEALTH_INTERVAL_SECONDS", "10")
                ),
                "health_timeout_seconds": float(
                    os.getenv("ARCSPOT_WORKER_HEALTH_TIMEOUT_SECONDS", "3")
                ),
                "health_failure_threshold": int(
                    os.getenv("ARCSPOT_WORKER_HEALTH_FAILURE_THRESHOLD", "3")
                ),
                "degraded_latency_seconds": float(
                    os.getenv(
                        "ARCSPOT_WORKER_HEALTH_DEGRADED_LATENCY_SECONDS",
                        "1.5",
                    )
                ),
                "circuit_failure_threshold": int(
                    os.getenv("ARCSPOT_CIRCUIT_BREAKER_FAILURE_THRESHOLD", "5")
                ),
                "circuit_recovery_seconds": float(
                    os.getenv("ARCSPOT_CIRCUIT_BREAKER_RECOVERY_SECONDS", "30")
                ),
            }

            # Worker-specific options override global defaults.
            runtime_options.update(worker_config["runtime_options"])
            runtime_options = validate_runtime_options(
                runtime_options,
                f"worker {worker_config['worker_id']}.runtime_options",
            )

            model_deployments = tuple(
                ModelDeployment(
                    model_id=model["id"],
                    worker_id=worker_config["worker_id"],
                    model_name=model["model_name"],
                    capabilities=ModelCapabilities(**model["capabilities"]),
                )
                for model in worker_config.get("models", [])
            )

            provider = create_provider(
                provider_name=worker_config["provider"],
                provider_options=worker_config["provider_options"],
            )

            runtime = await manager.register_worker(
                worker_id=worker_config["worker_id"],
                provider=provider,
                max_concurrency=worker_config["max_concurrency"],
                model_deployments=model_deployments,
                **(
                    {"token_capacity": worker_config["token_capacity"]}
                    if "token_capacity" in worker_config
                    else {}
                ),
                **runtime_options,
            )

            runtimes.append(runtime)

        if not runtimes:
            raise RuntimeError("O pool não possui workers inicializados.")

        # Compatibility aliases point to the first worker.
        primary_runtime = runtimes[0]
        app.state.provider = primary_runtime.provider
        app.state.circuit_breaker = primary_runtime.circuit_breaker
        app.state.worker_health_monitor = primary_runtime.health_monitor

        # Global concurrency and queue controller.
        app.state.admission_controller = AdmissionController(
            max_concurrency=int(
                os.getenv("ARCSPOT_MAX_CONCURRENCY", "2")
            ),
            max_queue_size=int(
                os.getenv("ARCSPOT_MAX_QUEUE_SIZE", "10")
            ),
            queue_timeout_seconds=float(
                os.getenv("ARCSPOT_QUEUE_TIMEOUT_SECONDS", "30")
            ),
        )

        # Per-address request rate limiter, used when no API keys are set.
        app.state.rate_limiter = TokenBucketRateLimiter(
            capacity=rate_limit_capacity,
            refill_rate=rate_limit_refill_rate,
            max_clients=int(
                os.getenv("ARCSPOT_RATE_LIMIT_MAX_CLIENTS", "10000")
            ),
        )

        if coordinator is not None:
            app.state.rate_limiter = SharedRateLimiter(
                coordinator, app.state.rate_limiter, scope="address"
            )

        resource_monitor = ResourceMonitor(
            interval_seconds=float(
                os.getenv("ARCSPOT_RESOURCE_MONITOR_INTERVAL_SECONDS", "1.0")
            )
        )
        await resource_monitor.start()
        app.state.resource_monitor = resource_monitor

        resource_metrics_task = asyncio.create_task(
            _publish_resource_metrics(resource_monitor),
            name="arcspot-resource-metrics-publisher",
        )
        RESOURCE_MONITOR_UP.set(1)

        await reconciler.start()

        yield
    finally:
        try:
            try:
                await reconciler.stop()
            except ReconcilerStopTimeoutError:
                # Cooperative stop timed out. Cancel and
                # await shielded cleanup before stopping the Manager.
                task = reconciler._task
                if task is not None:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        finally:
            try:
                if resource_metrics_task is not None:
                    resource_metrics_task.cancel()
                    try:
                        await resource_metrics_task
                    except asyncio.CancelledError:
                        pass
            finally:
                try:
                    if resource_monitor is not None:
                        await resource_monitor.stop()
                finally:
                    RESOURCE_MONITOR_UP.set(0)
                    try:
                        await registrar.shutdown()
                    finally:
                        try:
                            await manager.shutdown()
                        finally:
                            if coordinator is not None:
                                await coordinator.close()
app = FastAPI(
    title="ARCSPOT AI Infrastructure",
    version="0.4.0",
    description=(
        "Inference gateway foundation for distributed AI systems experiments."
    ),
    lifespan=lifespan,
)


# ============================================================
# HEALTH CHECK
# ============================================================

app.include_router(admin_router)


@app.get("/health")
async def health():
    provider = getattr(app.state, "provider", None)

    return {
        "status": "ok",
        "service": "arcspot-inference-gateway",
        "version": app.version,
        "provider": getattr(
            provider,
            "name",
            "not_initialized",
        ),
    }


# ============================================================
# PROMETHEUS METRICS ENDPOINT
# ============================================================

@app.get("/v1/models", dependencies=[Depends(require_api_key)])
async def list_models():
    """Lists public aliases registered in the gateway."""
    model_registry = getattr(app.state, "model_registry", None)

    model_ids = (
        model_registry.list_models()
        if model_registry is not None
        else ()
    )

    return {
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "created": 0,
                "owned_by": "arcspot",
            }
            for model_id in model_ids
        ],
    }


@app.get(
    "/v1/models/{model_id}/availability",
    dependencies=[Depends(require_api_key)],
)
async def model_availability(model_id: str):
    """Returns the operational availability of a model's deployments."""
    model_registry = getattr(app.state, "model_registry", None)

    if model_registry is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown model: {model_id}",
        )

    try:
        deployments = model_registry.resolve(model_id)
    except UnknownModelError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown model: {model_id}",
        ) from exc

    worker_snapshot = await app.state.orchestrator.snapshot()
    worker_by_id = {
        worker["worker_id"]: worker
        for worker in worker_snapshot
    }

    counts = {
        "total": len(deployments),
        "healthy": 0,
        "degraded": 0,
        "unhealthy": 0,
        "unknown": 0,
    }

    routable_workers = []
    routable_statuses = set()
    available_capacity = 0

    for deployment in deployments:
        worker = worker_by_id.get(deployment.worker_id)

        worker_status = (
            worker["health_status"]
            if worker is not None
            else "UNKNOWN"
        )

        normalized_status = str(worker_status).upper()

        if normalized_status not in {
            "HEALTHY",
            "DEGRADED",
            "UNHEALTHY",
            "UNKNOWN",
        }:
            normalized_status = "UNKNOWN"

        counts[normalized_status.lower()] += 1

        if normalized_status not in {"HEALTHY", "DEGRADED"}:
            continue

        if worker is None:
            continue

        free_capacity = max(
            0,
            worker["max_concurrency"] - worker["active_requests"],
        )

        available_capacity += free_capacity

        if free_capacity > 0:
            routable_workers.append(deployment.worker_id)
            routable_statuses.add(normalized_status)

    if "HEALTHY" in routable_statuses:
        overall_status = "available"
    elif "DEGRADED" in routable_statuses:
        overall_status = "degraded"
    elif counts["healthy"] > 0 or counts["degraded"] > 0:
        overall_status = "busy"
    elif counts["unhealthy"] == counts["total"]:
        overall_status = "unavailable"
    else:
        overall_status = "unknown"

    return {
        "model": model_id,
        "status": overall_status,
        "deployments": counts,
        "available_capacity": available_capacity,
        "routable_workers": routable_workers,
    }


@app.get("/workers/health", dependencies=[Depends(require_admin)])
async def workers_health():
    manager = getattr(app.state, "worker_manager", None)

    if manager is None:
        raise HTTPException(
            status_code=503,
            detail="Worker manager is not initialized.",
        )

    worker_records = await manager.snapshot()
    workers = []

    for record in worker_records:
        runtime = manager.get_worker(record["worker_id"])
        health = runtime.health_monitor.snapshot()

        worker_data = {
            "latency_seconds": health.get("latency_seconds"),
            "consecutive_failures": health.get("consecutive_failures", 0),
            "last_checked_at": health.get("last_checked_at"),
            "last_error": "Health check failed." if health.get("last_error") else None,
            "details": None,
            "worker_id": record["worker_id"],
            "worker": record["worker_id"],
            "provider": record["provider"],
            "status": health["status"],
            "orchestrator_status": record["health_status"],
            "active_requests": record["active_requests"],
            "max_concurrency": record["max_concurrency"],
            "utilization": record["utilization"],
        }

        # Expose logical token capacity only for budgeted workers.
        for key in (
            "token_capacity",
            "reserved_tokens",
            "available_tokens",
            "token_utilization",
        ):
            if key in record:
                worker_data[key] = record[key]

        workers.append(worker_data)

    statuses = [worker["status"] for worker in workers]

    if not statuses:
        overall_status = "unknown"
    elif any(status == "UNHEALTHY" for status in statuses):
        overall_status = "unhealthy"
    elif any(status == "DEGRADED" for status in statuses):
        overall_status = "degraded"
    elif all(status == "HEALTHY" for status in statuses):
        overall_status = "ok"
    else:
        overall_status = "unknown"

    return {
        "status": overall_status,
        "workers": workers,
    }


@app.get("/workers/performance", dependencies=[Depends(require_admin)])
async def workers_performance():
    tracker = getattr(
        app.state,
        "worker_performance_tracker",
        None,
    )

    if tracker is None:
        raise HTTPException(
            status_code=503,
            detail="Worker performance tracker is not initialized.",
        )

    return {
        "workers": [
            asdict(snapshot)
            for snapshot in tracker.list_snapshots()
        ]
    }


@app.get("/metrics")
async def metrics():
    return Response(
        generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


# ============================================================
# CHAT COMPLETIONS
# ============================================================

def _client_id(http_request: Request, api_key: ApiKey | None) -> str:
    """Identify the client by its key, or by the connection without one."""
    if api_key is not None:
        return api_key.key_id

    if http_request.client is not None:
        return http_request.client.host

    return "unknown"


@app.post("/v1/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    http_request: Request,
    http_response: Response,
    api_key: Annotated[ApiKey | None, Depends(require_api_key)],
):
    """Translate between HTTP and the chat completion service."""
    state = app.state
    service = ChatCompletionService(
        default_provider_name=state.provider.name,
        rate_limiter=(
            api_key.rate_limiter if api_key is not None else state.rate_limiter
        ),
        token_quota=api_key.token_quota if api_key is not None else None,
        admission_controller=state.admission_controller,
        orchestrator=state.orchestrator,
        worker_manager=state.worker_manager,
        performance_tracker=state.worker_performance_tracker,
        model_registry=getattr(state, "model_registry", None),
    )

    diagnostic_id = uuid4().hex
    response_headers = {
        "X-Request-ID": request.request_id,
        "X-Diagnostic-ID": diagnostic_id,
    }

    try:
        execution = await service.prepare(
            request,
            client_id=_client_id(http_request, api_key),
            diagnostic_id=diagnostic_id,
        )

        if not request.stream:
            http_response.headers.update(response_headers)
            return await complete_chat(execution)

    except ChatRequestError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.detail,
            headers=exc.headers,
        ) from exc

    return StreamingResponse(
        ChatCompletionStream(execution).events(),
        media_type="text/event-stream",
        headers=response_headers,
        # Covers streams that are never iterated; release is idempotent.
        background=BackgroundTask(execution.release_all),
    )
