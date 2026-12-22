
from contextlib import asynccontextmanager
from dataclasses import asdict
import asyncio
import json
import logging
import math
import os
import time
from typing import AsyncIterator
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from starlette.responses import Response

from app.admission import (
    AdmissionController,
    AdmissionRejected,
    AdmissionTimeout,
)

from app.admin.router import router as admin_router
from app.admin.security import require_admin
from app.schemas import ChatCompletionRequest, ChatCompletionResponse
from app.providers.registry import provider_registry
from app.rate_limit import TokenBucketRateLimiter
from app.circuit_breaker import CircuitOpenError
from app.orchestration import InferenceOrchestrator, WorkerRegistry, NoAvailableWorker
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

logger = logging.getLogger("uvicorn.error")


def _log_inference_diagnostics(
    *,
    diagnostic_id,
    provider,
    worker_id,
    streaming,
    outcome,
    admission_wait_seconds,
    routing_seconds,
    ttft_seconds,
    generation_seconds,
    inference_seconds,
    total_seconds,
):
    try:
        event = {
            "diagnostic_id": diagnostic_id,
            "provider": provider,
            "worker_id": worker_id,
            "streaming": streaming,
            "outcome": outcome,
            "admission_wait_ms": admission_wait_seconds * 1000.0,
            "routing_ms": routing_seconds * 1000.0,
            "ttft_ms": (
                ttft_seconds * 1000.0
                if ttft_seconds is not None
                else None
            ),
            "generation_ms": (
                generation_seconds * 1000.0
                if generation_seconds is not None
                else None
            ),
            "inference_ms": inference_seconds * 1000.0,
            "total_ms": total_seconds * 1000.0,
        }

        logger.info(
            "inference_request_completed %s",
            json.dumps(event, ensure_ascii=False),
        )
    except Exception:
        # Diagnostics must never prevent resource release.
        pass


# ============================================================
# PROMETHEUS METRICS
# ============================================================

REQUESTS = Counter(
    "arcspot_http_requests_total",
    "Total chat completion requests",
    ["provider", "streaming", "status"],
)

INFERENCE_OUTCOMES = Counter(
    "arcspot_inference_outcomes_total",
    "Total inference outcomes, separated from HTTP response status",
    ["provider", "outcome"],
)

WORKER_INFERENCE_ATTEMPTS = Counter(
    "arcspot_worker_inference_attempts_total",
    "Total inference attempts executed by each worker",
    ["provider", "worker_id", "outcome"],
)

DURATION = Histogram(
    "arcspot_http_request_duration_seconds",
    "End-to-end chat completion request duration",
    ["provider", "streaming"],
)

TTFT = Histogram(
    "arcspot_time_to_first_chunk_seconds",
    "Gateway-observed time from request start until the first non-empty content chunk",
    ["provider"],
)

CHUNK_INTERVAL = Histogram(
    "arcspot_stream_chunk_interarrival_seconds",
    "Gateway-observed interval between non-empty content chunks; includes delivery delays; chunks are not necessarily tokens",
    ["provider"],
)

GENERATION_DURATION = Histogram(
    "arcspot_generation_duration_seconds",
    "Gateway-observed stream duration after first content; may include client backpressure",
    ["provider", "streaming"],
)

PROVIDER_GENERATION_DURATION = Histogram(
    "arcspot_provider_generation_duration_seconds",
    "Native generation duration reported by the inference provider",
    ["provider", "streaming"],
)

PROVIDER_GENERATION_TOKENS_PER_SECOND = Histogram(
    "arcspot_provider_generation_tokens_per_second",
    "Completion tokens divided by native provider generation duration",
    ["provider", "streaming"],
    buckets=(5, 10, 20, 30, 35, 38, 40, 42, 45, 48, 50, 55, 60, 75, 100),
)

GENERATED_TOKENS = Counter(
    "arcspot_generation_tokens_total",
    "Completion tokens reported by the inference provider",
    ["provider"],
)

STREAM_CHUNKS = Counter(
    "arcspot_stream_chunks_total",
    "Content chunks received from inference providers; not necessarily tokens",
    ["provider"],
)

GENERATION_TOKENS_PER_SECOND = Histogram(
    "arcspot_generation_tokens_per_second",
    "Completion tokens divided by gateway-observed stream duration; may include client backpressure",
    ["provider", "streaming"],
    buckets=(5, 10, 20, 30, 35, 38, 40, 42, 45, 48, 50, 55, 60, 75, 100),
)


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

    performance_tracker = WorkerPerformanceTracker(
        alpha=float(
            os.getenv("ARCSPOT_WORKER_PERFORMANCE_EWMA_ALPHA", "0.2")
        )
    )

    registry = WorkerRegistry()
    orchestrator = InferenceOrchestrator(
        registry,
        performance_tracker=performance_tracker,
        min_successful_executions=int(
            os.getenv("ARCSPOT_ROUTER_MIN_SUCCESSFUL_EXECUTIONS", "3")
        ),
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

        # Per-client request rate limiter.
        app.state.rate_limiter = TokenBucketRateLimiter(
            capacity=int(os.getenv("ARCSPOT_RATE_LIMIT_CAPACITY", "60")),
            refill_rate=float(
                os.getenv("ARCSPOT_RATE_LIMIT_REFILL_RATE", "1")
            ),
            max_clients=int(
                os.getenv("ARCSPOT_RATE_LIMIT_MAX_CLIENTS", "10000")
            ),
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
                        await manager.shutdown()
app = FastAPI(
    title="ARCSPOT AI Infrastructure",
    version="0.3.0",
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

@app.get("/v1/models")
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


@app.get("/v1/models/{model_id}/availability")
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

@app.post("/v1/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    http_request: Request,
    http_response: Response,
):

    provider = app.state.provider
    provider_name = provider.name

    diagnostic_id = uuid4().hex
    started_at = time.perf_counter()
    streaming = request.stream
    http_response.headers["X-Request-ID"] = request.request_id
    http_response.headers["X-Diagnostic-ID"] = diagnostic_id

    # Resolve the public alias before reserving capacity.
    # Preserve legacy routing when no deployments are registered.
    model_registry = getattr(app.state, "model_registry", None)
    deployment_by_worker = {}
    eligible_worker_ids = None
    provider_request = request

    if model_registry is not None and model_registry.list_models():
        try:
            deployments = model_registry.resolve(request.model)
        except UnknownModelError as exc:
            REQUESTS.labels(
                provider=provider_name,
                streaming=str(streaming).lower(),
                status="404",
            ).inc()
            DURATION.labels(
                provider=provider_name,
                streaming=str(streaming).lower(),
            ).observe(time.perf_counter() - started_at)

            raise HTTPException(
                status_code=404,
                detail=f"Unknown model: {request.model}",
            ) from exc

        requirements = ModelCapabilities(
            streaming=request.stream,
            max_output_tokens=request.max_tokens,
        )

        compatible_deployments = tuple(
            deployment
            for deployment in deployments
            if deployment.capabilities.supports(requirements)
        )

        deployment_by_worker = {
            deployment.worker_id: deployment
            for deployment in compatible_deployments
        }
        eligible_worker_ids = set(deployment_by_worker)

        if not eligible_worker_ids:
            REQUESTS.labels(
                provider=provider_name,
                streaming=str(streaming).lower(),
                status="503",
            ).inc()
            DURATION.labels(
                provider=provider_name,
                streaming=str(streaming).lower(),
            ).observe(time.perf_counter() - started_at)

            raise HTTPException(
                status_code=503,
                detail=(
                    f"No deployment of model '{request.model}' "
                    "supports the requested capabilities."
                ),
                headers={"Retry-After": "1"},
            )

    # Identify the client from the connection received by the ASGI server.
    def refresh_deployment_snapshot():
        nonlocal deployment_by_worker, eligible_worker_ids

        if model_registry is None or eligible_worker_ids is None:
            return False

        try:
            current_deployments = model_registry.resolve(request.model)
        except UnknownModelError:
            current_deployments = ()

        compatible = tuple(
            deployment
            for deployment in current_deployments
            if deployment.capabilities.supports(requirements)
        )

        refreshed_deployment_by_worker = {
            deployment.worker_id: deployment
            for deployment in compatible
        }
        snapshot_changed = (
            refreshed_deployment_by_worker != deployment_by_worker
        )

        deployment_by_worker = refreshed_deployment_by_worker
        eligible_worker_ids = set(deployment_by_worker)

        return snapshot_changed

    async def validate_reserved_deployment(
        reserved_lease,
        expected_deployment,
        permit,
    ) -> bool:
        """Revalidate the tokenized deployment after circuit acquisition."""

        if reserved_lease.worker.token_budget is None:
            return True

        valid = False

        try:
            refresh_deployment_snapshot()

            current_deployment = deployment_by_worker.get(
                reserved_lease.worker.worker_id
            )

            valid = current_deployment == expected_deployment

            return valid

        finally:
            if not valid:
                await permit.abandon()

    client_id = (
        http_request.client.host
        if http_request.client is not None
        else "unknown"
    )

    allowed, retry_after = await app.state.rate_limiter.allow(client_id)

    if not allowed:
        REQUESTS.labels(
            provider=provider_name,
            streaming=str(streaming).lower(),
            status="429",
        ).inc()

        DURATION.labels(
            provider=provider_name,
            streaming=str(streaming).lower(),
        ).observe(time.perf_counter() - started_at)

        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Try again later.",
            headers={
                "Retry-After": str(max(1, math.ceil(retry_after)))
            },
        )

    # Reserve global capacity and the bounded queue first.
    controller = app.state.admission_controller

    admission_started_at = time.perf_counter()

    try:
        lease = await controller.acquire()
        admission_wait_seconds = max(
            0.0, time.perf_counter() - admission_started_at
        )

    except (AdmissionRejected, AdmissionTimeout) as exc:
        REQUESTS.labels(
            provider=provider_name,
            streaming=str(streaming).lower(),
            status="503",
        ).inc()

        DURATION.labels(
            provider=provider_name,
            streaming=str(streaming).lower(),
        ).observe(time.perf_counter() - started_at)

        raise HTTPException(
            status_code=503,
            detail="Admission queue timeout." if isinstance(exc, AdmissionTimeout) else "Capacity exhausted",
            headers={"Retry-After": "1"},
        ) from exc

    # Select healthy workers and skip those with open circuit breakers.
    excluded_worker_ids = set()
    open_circuit_retry_after = None

    routing_started_at = time.perf_counter()

    # Allow normal worker traversal plus bounded deployment retries.
    routing_attempts_remaining = max(
        8,
        len(app.state.orchestrator.registry.list_workers()) + 4,
    )

    while True:
        try:
            if routing_attempts_remaining <= 0:
                raise NoAvailableWorker(
                    "Routing attempt budget exhausted."
                )

            routing_attempts_remaining -= 1
            routing_deployments = dict(deployment_by_worker)

            worker_lease = await app.state.orchestrator.acquire_for_request(
                request=request,
                exclude_worker_ids=excluded_worker_ids,
                eligible_worker_ids=eligible_worker_ids,
                deployments=routing_deployments,
            )

        except NoAvailableWorker as exc:
            snapshot_changed = refresh_deployment_snapshot()

            if (
                routing_attempts_remaining > 0
                and snapshot_changed
                and eligible_worker_ids
                and eligible_worker_ids - excluded_worker_ids
            ):
                continue

            try:
                await lease.release()
            finally:
                REQUESTS.labels(
                    provider=provider_name,
                    streaming=str(streaming).lower(),
                    status="503",
                ).inc()

                DURATION.labels(
                    provider=provider_name,
                    streaming=str(streaming).lower(),
                ).observe(time.perf_counter() - started_at)

            retry_after = (
                max(1, math.ceil(open_circuit_retry_after))
                if open_circuit_retry_after is not None
                else 1
            )

            raise HTTPException(
                status_code=503,
                detail="No healthy inference worker with available capacity is currently available.",
                headers={"Retry-After": str(retry_after)},
            ) from exc

        except BaseException:
            await lease.release()
            raise

        try:
            selected_worker_id = worker_lease.worker.worker_id

            # Revalidate the alias after acquiring the lease: the worker may have been
            # removed and re-registered while waiting.
            refresh_deployment_snapshot()
            deployment = deployment_by_worker.get(selected_worker_id)

            if eligible_worker_ids is not None and deployment is None:
                excluded_worker_ids.add(selected_worker_id)
                await worker_lease.release()
                continue

            # A native token count must match the selected deployment.
            if (
                worker_lease.worker.token_budget is not None
                and deployment != routing_deployments.get(selected_worker_id)
            ):
                await worker_lease.release()
                continue

            runtime = app.state.worker_manager.get_worker(
                selected_worker_id
            )


            provider = worker_lease.worker.provider
            provider_name = provider.name

            provider_request = (
                request.model_copy(update={"model": deployment.model_name})
                if deployment is not None
                else request
            )

            circuit_permit = await runtime.circuit_breaker.acquire()

            if not await validate_reserved_deployment(
                worker_lease,
                deployment,
                circuit_permit,
            ):
                await worker_lease.release()
                continue

        except CircuitOpenError as exc:
            worker_id = worker_lease.worker.worker_id
            excluded_worker_ids.add(worker_id)

            if open_circuit_retry_after is None:
                open_circuit_retry_after = exc.retry_after
            else:
                open_circuit_retry_after = min(
                    open_circuit_retry_after,
                    exc.retry_after,
                )

            # Release capacity before trying another worker.
            try:
                await worker_lease.release()
            except BaseException:
                await lease.release()
                raise

            continue

        except BaseException:
            try:
                await worker_lease.release()
            finally:
                await lease.release()
            raise

        # Worker selected and circuit breaker permit acquired.
        break

    routing_seconds = max(
        0.0, time.perf_counter() - routing_started_at
    )

    async def switch_to_next_worker() -> bool:
        """Replace a failed worker, keeping the global admission lease.

        Returns False when no other worker can take the request.
        """
        nonlocal routing_attempts_remaining, worker_lease, runtime
        nonlocal circuit_permit, selected_worker_id
        nonlocal provider, provider_name, provider_request

        excluded_worker_ids.add(selected_worker_id)

        # Keep global admission but release the failed worker.
        await worker_lease.release()

        # Find another worker, skipping open circuits.
        while True:
            try:
                if routing_attempts_remaining <= 0:
                    raise NoAvailableWorker(
                        "Routing attempt budget exhausted."
                    )

                routing_attempts_remaining -= 1
                routing_deployments = dict(deployment_by_worker)

                next_worker_lease = (
                    await app.state.orchestrator.acquire_for_request(
                        request=request,
                        exclude_worker_ids=excluded_worker_ids,
                        eligible_worker_ids=eligible_worker_ids,
                        deployments=routing_deployments,
                    )
                )

            except NoAvailableWorker:
                snapshot_changed = refresh_deployment_snapshot()

                if (
                    routing_attempts_remaining > 0
                    and snapshot_changed
                    and eligible_worker_ids
                    and eligible_worker_ids - excluded_worker_ids
                ):
                    continue

                return False

            try:
                next_worker_id = (
                    next_worker_lease.worker.worker_id
                )

                # Failover must also validate the current deployment
                # without reusing the previous attempt's snapshot.
                refresh_deployment_snapshot()
                next_deployment = deployment_by_worker.get(
                    next_worker_id
                )

                if (
                    eligible_worker_ids is not None
                    and next_deployment is None
                ):
                    excluded_worker_ids.add(next_worker_id)
                    await next_worker_lease.release()
                    continue

                if (
                    next_worker_lease.worker.token_budget is not None
                    and next_deployment
                    != routing_deployments.get(next_worker_id)
                ):
                    await next_worker_lease.release()
                    continue

                next_runtime = (
                    app.state.worker_manager.get_worker(
                        next_worker_id
                    )
                )

                next_circuit_permit = (
                    await next_runtime.circuit_breaker.acquire()
                )

                if not await validate_reserved_deployment(
                    next_worker_lease,
                    next_deployment,
                    next_circuit_permit,
                ):
                    await next_worker_lease.release()
                    continue

            except CircuitOpenError:
                excluded_worker_ids.add(next_worker_id)
                await next_worker_lease.release()
                continue

            except BaseException:
                await next_worker_lease.release()
                raise

            # Replace resources from the previous attempt.
            worker_lease = next_worker_lease
            runtime = next_runtime
            circuit_permit = next_circuit_permit

            selected_worker_id = next_worker_id
            provider = worker_lease.worker.provider
            provider_name = provider.name

            provider_request = (
                request.model_copy(
                    update={"model": next_deployment.model_name}
                )
                if next_deployment is not None
                else request
            )

            return True

    # --------------------------------------------------------
    # STREAMING SSE
    # --------------------------------------------------------

    if streaming:

        async def event_stream() -> AsyncIterator[str]:

            chunk_count = 0
            status = "200"

            first_chunk_at = None
            previous_chunk_at = None

            usage = None
            finish_reason = "stop"
            provider_generation_duration_seconds = None
            inference_started_at = time.perf_counter()
            inference_outcome = "cancelled"
            provider_wait_elapsed = 0.0
            attempt_recorded = False

            async def timed_provider_stream(stream):
                nonlocal provider_wait_elapsed

                iterator = stream.__aiter__()

                while True:
                    wait_started_at = time.perf_counter()

                    try:
                        item = await anext(iterator)
                    except StopAsyncIteration:
                        return
                    finally:
                        provider_wait_elapsed += max(
                            0.0,
                            time.perf_counter() - wait_started_at,
                        )

                    yield item

            async def provider_events():
                """Yield provider events, retrying until content arrives.

                Once content was received the client may have seen it, so a
                later failure propagates instead of being replayed elsewhere.
                """
                nonlocal provider_wait_elapsed, attempt_recorded
                nonlocal usage, finish_reason
                nonlocal provider_generation_duration_seconds

                while True:
                    content_received = False

                    try:
                        # Providers with metadata support may supply
                        # usage and finish_reason during streaming.
                        generate_with_metadata = getattr(
                            provider,
                            "generate_with_metadata",
                            None,
                        )

                        if generate_with_metadata is not None:
                            stream = generate_with_metadata(provider_request)
                        else:
                            stream = provider.generate(provider_request)

                        async for item in timed_provider_stream(stream):
                            event = (
                                item
                                if generate_with_metadata is not None
                                else {"content": item}
                            )

                            if event.get("content"):
                                content_received = True

                            yield event

                        return

                    except Exception:
                        if content_received:
                            raise

                        # Count the failure before trying another worker.
                        app.state.worker_performance_tracker.record_failure(
                            selected_worker_id,
                            provider_name,
                            provider_wait_elapsed,
                        )

                        WORKER_INFERENCE_ATTEMPTS.labels(
                            provider=provider_name,
                            worker_id=selected_worker_id,
                            outcome="failure",
                        ).inc()

                        attempt_recorded = True
                        await circuit_permit.failure()

                        try:
                            switched = await switch_to_next_worker()
                        except Exception:
                            # The client still needs a terminal SSE event.
                            logger.exception("Streaming failover failed.")
                            switched = False

                        if not switched:
                            raise

                    # Discard everything reported by the failed attempt.
                    attempt_recorded = False
                    provider_wait_elapsed = 0.0
                    usage = None
                    finish_reason = "stop"
                    provider_generation_duration_seconds = None

            try:
                async for event in provider_events():

                    content = event.get("content") or ""

                    # Capture token counts reported by the provider.
                    if event.get("usage"):
                        usage = event["usage"]

                    candidate_duration = event.get(
                        "generation_duration_seconds"
                    )
                    try:
                        valid_candidate_duration = (
                            isinstance(candidate_duration, (int, float))
                            and not isinstance(candidate_duration, bool)
                            and math.isfinite(candidate_duration)
                            and candidate_duration > 0
                        )
                    except (OverflowError, TypeError):
                        valid_candidate_duration = False

                    if valid_candidate_duration:
                        provider_generation_duration_seconds = float(
                            candidate_duration
                        )

                    # Preserve the actual finish reason.
                    if event.get("finish_reason"):
                        finish_reason = event["finish_reason"]

                    if content:

                        now = time.perf_counter()

                        # TTFT: time to the first chunk.
                        if first_chunk_at is None:

                            first_chunk_at = now

                            TTFT.labels(
                                provider=provider_name
                            ).observe(
                                first_chunk_at - started_at
                            )

                        # Interval between chunks.
                        elif previous_chunk_at is not None:

                            CHUNK_INTERVAL.labels(
                                provider=provider_name
                            ).observe(
                                now - previous_chunk_at
                            )

                        previous_chunk_at = now
                        chunk_count += 1

                        chunk = {
                            "id": f"chatcmpl-{request.request_id}",
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": request.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "content": content
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }

                        yield (
                            f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        )

                # The provider completed generation normally.
                inference_outcome = "success"
                await circuit_permit.success()

                # ------------------------------------------------
                # FORWARD USAGE TO THE SSE CLIENT
                # ------------------------------------------------

                if usage:

                    usage_chunk = {
                        "id": f"chatcmpl-{request.request_id}",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": request.model,
                        "choices": [],
                        "usage": usage,
                    }

                    yield (
                        f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n"
                    )

                # ------------------------------------------------
                # FINAL STREAMING EVENT
                # ------------------------------------------------

                final_chunk = {
                    "id": f"chatcmpl-{request.request_id}",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": request.model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason,
                        }
                    ],
                }

                yield (
                    f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
                )

                yield "data: [DONE]\n\n"

            except asyncio.CancelledError:
                inference_outcome = "cancelled"
                await circuit_permit.abandon()
                raise

            except Exception as exc:
                inference_outcome = "failure"
                await circuit_permit.failure()

                # HTTP 200 headers may already have been sent.
                # Report the error within the SSE stream.

                status = "stream_error"

                error = {
                    "error": {
                        "message": "Inference provider failed.",
                        "type": "inference_provider_error",
                    }
                }

                yield (
                    f"data: {json.dumps(error, ensure_ascii=False)}\n\n"
                )

                yield "data: [DONE]\n\n"

            finally:

                finished_at = time.perf_counter()

                inference_elapsed = max(
                    0.0,
                    finished_at - inference_started_at,
                )

                _log_inference_diagnostics(
                    diagnostic_id=diagnostic_id,
                    provider=provider_name,
                    worker_id=selected_worker_id,
                    streaming=True,
                    outcome=inference_outcome,
                    admission_wait_seconds=admission_wait_seconds,
                    routing_seconds=routing_seconds,
                    ttft_seconds=(
                        first_chunk_at - started_at
                        if first_chunk_at is not None
                        else None
                    ),
                    generation_seconds=(
                        finished_at - first_chunk_at
                        if first_chunk_at is not None
                        else None
                    ),
                    inference_seconds=inference_elapsed,
                    total_seconds=max(0.0, finished_at - started_at),
                )

                INFERENCE_OUTCOMES.labels(
                    provider=provider_name,
                    outcome=inference_outcome,
                ).inc()

                # A failure before any content was recorded when it happened.
                if not attempt_recorded:
                    WORKER_INFERENCE_ATTEMPTS.labels(
                        provider=provider_name,
                        worker_id=selected_worker_id,
                        outcome=inference_outcome,
                    ).inc()

                if inference_outcome == "success":
                    app.state.worker_performance_tracker.record_success(
                        selected_worker_id,
                        provider_name,
                        provider_wait_elapsed,
                    )
                elif inference_outcome == "failure" and not attempt_recorded:
                    app.state.worker_performance_tracker.record_failure(
                        selected_worker_id,
                        provider_name,
                        provider_wait_elapsed,
                    )

                # Number of chunks, not tokens.
                if chunk_count:

                    STREAM_CHUNKS.labels(
                        provider=provider_name
                    ).inc(chunk_count)

                # Actual tokens reported by the provider.
                completion_tokens = (
                    usage or {}
                ).get("completion_tokens")

                if (
                    isinstance(completion_tokens, int)
                    and completion_tokens >= 0
                ):

                    GENERATED_TOKENS.labels(
                        provider=provider_name
                    ).inc(completion_tokens)

                # Generation duration after the first chunk.
                if first_chunk_at is not None:

                    generation_seconds = max(
                        0.0,
                        finished_at - first_chunk_at,
                    )

                    GENERATION_DURATION.labels(
                        provider=provider_name,
                        streaming="true",
                    ).observe(generation_seconds)

                    # Report throughput only when actual usage is available.
                    if (
                        isinstance(completion_tokens, int)
                        and completion_tokens > 0
                        and generation_seconds > 0
                    ):

                        GENERATION_TOKENS_PER_SECOND.labels(
                            provider=provider_name,
                            streaming="true",
                        ).observe(
                            completion_tokens / generation_seconds
                        )

                if (
                    inference_outcome == "success"
                    and provider_generation_duration_seconds is not None
                ):
                    PROVIDER_GENERATION_DURATION.labels(
                        provider=provider_name,
                        streaming="true",
                    ).observe(provider_generation_duration_seconds)

                    if (
                        isinstance(completion_tokens, int)
                        and not isinstance(completion_tokens, bool)
                        and completion_tokens > 0
                    ):
                        PROVIDER_GENERATION_TOKENS_PER_SECOND.labels(
                            provider=provider_name,
                            streaming="true",
                        ).observe(
                            completion_tokens
                            / provider_generation_duration_seconds
                        )

                REQUESTS.labels(
                    provider=provider_name,
                    streaming="true",
                    status=status,
                ).inc()

                DURATION.labels(
                    provider=provider_name,
                    streaming="true",
                ).observe(
                    finished_at - started_at
                )

                # Ensure release even when the stream is cancelled.
                await release_stream_resources()

        async def release_stream_resources():
            # Release all resources even if one cleanup step fails.
            try:
                await circuit_permit.abandon()
            finally:
                try:
                    await worker_lease.release()
                finally:
                    await lease.release()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "X-Request-ID": request.request_id,
                "X-Diagnostic-ID": diagnostic_id,
            },
            background=BackgroundTask(release_stream_resources),
        )

    # --------------------------------------------------------
    # NON-STREAMING
    # --------------------------------------------------------

    inference_started_at = time.perf_counter()
    inference_outcome = "cancelled"

    try:
        # Each worker can be attempted only once for this request.
        while True:
            attempt_started_at = time.perf_counter()

            try:
                result = await provider.complete(provider_request)

            except asyncio.CancelledError:
                inference_outcome = "cancelled"

                WORKER_INFERENCE_ATTEMPTS.labels(
                    provider=provider_name,
                    worker_id=selected_worker_id,
                    outcome="cancelled",
                ).inc()

                await circuit_permit.abandon()
                raise

            except Exception as provider_exc:
                inference_elapsed = max(
                    0.0,
                    time.perf_counter() - attempt_started_at,
                )

                app.state.worker_performance_tracker.record_failure(
                    selected_worker_id,
                    provider_name,
                    inference_elapsed,
                )

                inference_outcome = "failure"

                WORKER_INFERENCE_ATTEMPTS.labels(
                    provider=provider_name,
                    worker_id=selected_worker_id,
                    outcome="failure",
                ).inc()

                # Count the failure before trying another worker.
                await circuit_permit.failure()

                if not await switch_to_next_worker():
                    raise HTTPException(
                        status_code=502,
                        detail="Inference provider failed.",
                    ) from provider_exc

                continue

            # Success: record only the attempt that returned a response.
            inference_elapsed = max(
                0.0,
                time.perf_counter() - attempt_started_at,
            )

            app.state.worker_performance_tracker.record_success(
                selected_worker_id,
                provider_name,
                inference_elapsed,
            )

            inference_outcome = "success"

            WORKER_INFERENCE_ATTEMPTS.labels(
                provider=provider_name,
                worker_id=selected_worker_id,
                outcome="success",
            ).inc()

            await circuit_permit.success()

            break

        usage = result.get("usage") or {}

        completion_tokens = usage.get("completion_tokens")

        if (
            isinstance(completion_tokens, int)
            and completion_tokens >= 0
            and not usage.get("synthetic", False)
        ):
            GENERATED_TOKENS.labels(
                provider=provider_name
            ).inc(completion_tokens)

        elapsed = time.perf_counter() - started_at

        generation_seconds = result.get(
            "generation_duration_seconds"
        )

        try:
            valid_generation_duration = (
                isinstance(generation_seconds, (int, float))
                and not isinstance(generation_seconds, bool)
                and math.isfinite(generation_seconds)
                and generation_seconds > 0
            )
        except (OverflowError, TypeError):
            valid_generation_duration = False

        if valid_generation_duration:
            PROVIDER_GENERATION_DURATION.labels(
                provider=provider_name,
                streaming="false",
            ).observe(generation_seconds)

            if (
                isinstance(completion_tokens, int)
                and not isinstance(completion_tokens, bool)
                and completion_tokens > 0
            ):
                PROVIDER_GENERATION_TOKENS_PER_SECOND.labels(
                    provider=provider_name,
                    streaming="false",
                ).observe(
                    completion_tokens / generation_seconds
                )

        response = ChatCompletionResponse(
            id=f"chatcmpl-{request.request_id}",
            model=request.model,
            choices=[
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": result["content"],
                    },
                    "finish_reason": result.get(
                        "finish_reason",
                        "stop",
                    ),
                }
            ],
            usage=usage,
        )

        REQUESTS.labels(
            provider=provider_name,
            streaming="false",
            status="200",
        ).inc()

        DURATION.labels(
            provider=provider_name,
            streaming="false",
        ).observe(elapsed)

        return response

    except asyncio.CancelledError:
        inference_outcome = "cancelled"
        await circuit_permit.abandon()
        raise

    except HTTPException as exc:
        REQUESTS.labels(
            provider=provider_name,
            streaming="false",
            status=str(exc.status_code),
        ).inc()

        DURATION.labels(
            provider=provider_name,
            streaming="false",
        ).observe(
            time.perf_counter() - started_at
        )

        raise

    except Exception as exc:
        if inference_outcome not in ("failure", "success"):
            inference_elapsed = max(
                0.0,
                time.perf_counter() - inference_started_at,
            )

            app.state.worker_performance_tracker.record_failure(
                selected_worker_id,
                provider_name,
                inference_elapsed,
            )

            inference_outcome = "failure"
            await circuit_permit.failure()

        REQUESTS.labels(
            provider=provider_name,
            streaming="false",
            status="502",
        ).inc()

        DURATION.labels(
            provider=provider_name,
            streaming="false",
        ).observe(
            time.perf_counter() - started_at
        )

        raise HTTPException(
            status_code=502,
            detail="Inference provider failed.",
        ) from exc

    finally:
        finished_at = time.perf_counter()

        _log_inference_diagnostics(
            diagnostic_id=diagnostic_id,
            provider=provider_name,
            worker_id=selected_worker_id,
            streaming=False,
            outcome=inference_outcome,
            admission_wait_seconds=admission_wait_seconds,
            routing_seconds=routing_seconds,
            ttft_seconds=None,
            generation_seconds=None,
            inference_seconds=max(
                0.0, finished_at - inference_started_at
            ),
            total_seconds=max(0.0, finished_at - started_at),
        )

        INFERENCE_OUTCOMES.labels(
            provider=provider_name,
            outcome=inference_outcome,
        ).inc()

        # Release worker capacity first, then global admission.
        try:
            await worker_lease.release()
        finally:
            await lease.release()
