
from contextlib import asynccontextmanager
from dataclasses import asdict
import asyncio
import json
import math
import os
import time
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request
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
from app.providers.llama_cpp import LlamaCppProvider
from app.providers.mock import MockProvider
from app.schemas import ChatCompletionRequest, ChatCompletionResponse
from app.rate_limit import TokenBucketRateLimiter
from app.circuit_breaker import CircuitOpenError
from app.orchestration import InferenceOrchestrator, WorkerRegistry, NoAvailableWorker
from app.worker_manager import WorkerManager
from app.worker_config import load_worker_configs
from app.worker_performance import WorkerPerformanceTracker
from app.resource_monitor import ResourceMonitor
from dotenv import load_dotenv

load_dotenv()


# ============================================================
# MÃƒÆ’Ã¢â‚¬Â°TRICAS PROMETHEUS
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
    "Time from request start until the first non-empty streamed content chunk",
    ["provider"],
)

CHUNK_INTERVAL = Histogram(
    "arcspot_stream_chunk_interarrival_seconds",
    "Time between consecutive non-empty content chunks; chunks are not necessarily tokens",
    ["provider"],
)

GENERATION_DURATION = Histogram(
    "arcspot_generation_duration_seconds",
    "Generation time after the first streamed content chunk",
    ["provider", "streaming"],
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
    "Completion tokens divided by measured generation duration, when usage is available",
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
    """Publica a amostra mais recente do monitor nos gauges do Prometheus."""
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
# SELEÃ‡ÃƒO DO PROVIDER
# ============================================================
def create_provider(
    provider_name: str | None = None,
    provider_options: dict | None = None,
):
    """Cria uma inst?ncia isolada do provider configurado."""

    options = provider_options or {}

    if provider_name is None:
        provider_name = os.getenv("ARCSPOT_PROVIDER", "mock")

    provider_name = provider_name.strip().lower()

    if provider_name == "mock":
        if options:
            raise RuntimeError(
                "MockProvider n?o aceita provider_options."
            )
        return MockProvider()

    if provider_name == "llama_cpp":
        return LlamaCppProvider(
            base_url=options.get(
                "base_url",
                os.getenv(
                    "LLAMA_CPP_BASE_URL",
                    "http://127.0.0.1:9931/v1",
                ),
            ),
            model=options.get(
                "model",
                os.getenv(
                    "LLAMA_CPP_MODEL",
                    "Qwen2.5-0.5B-Instruct",
                ),
            ),
            timeout=float(
                options.get(
                    "timeout",
                    os.getenv("LLAMA_CPP_TIMEOUT_SECONDS", "180"),
                )
            ),
            stream_include_usage=options.get(
                "stream_include_usage",
                os.getenv(
                    "LLAMA_CPP_STREAM_INCLUDE_USAGE",
                    "false",
                ).strip().lower() in {"1", "true", "yes", "on"},
            ),
        )

    raise RuntimeError(
        f"Unsupported ARCSPOT_PROVIDER={provider_name!r}. "
        "Supported values: mock, llama_cpp."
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
    manager = WorkerManager(orchestrator)

    app.state.worker_registry = registry
    app.state.orchestrator = orchestrator
    app.state.worker_manager = manager
    app.state.worker_performance_tracker = performance_tracker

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

            # Op??es espec?ficas do worker sobrescrevem os padr?es globais.
            runtime_options.update(worker_config["runtime_options"])

            provider = create_provider(
                provider_name=worker_config["provider"],
                provider_options=worker_config["provider_options"],
            )

            runtime = await manager.register_worker(
                worker_id=worker_config["worker_id"],
                provider=provider,
                max_concurrency=worker_config["max_concurrency"],
                **runtime_options,
            )

            runtimes.append(runtime)

        if not runtimes:
            raise RuntimeError("O pool n?o possui workers inicializados.")

        # Aliases de compatibilidade: apontam para o primeiro worker.
        primary_runtime = runtimes[0]
        app.state.provider = primary_runtime.provider
        app.state.circuit_breaker = primary_runtime.circuit_breaker
        app.state.worker_health_monitor = primary_runtime.health_monitor

        # Controlador global de concorr?ncia e fila.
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

        # Limitador de requisi??es por cliente.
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

        yield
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

@app.get("/workers/health")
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
            **health,
            "worker_id": record["worker_id"],
            "worker": record["worker_id"],
            "provider": record["provider"],
            "status": health["status"],
            "orchestrator_status": record["health_status"],
            "active_requests": record["active_requests"],
            "max_concurrency": record["max_concurrency"],
            "utilization": record["utilization"],
        }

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


@app.get("/workers/performance")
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
async def chat_completions(request: ChatCompletionRequest, http_request: Request):

    provider = app.state.provider
    provider_name = provider.name

    started_at = time.perf_counter()
    streaming = request.stream

    # Identifica o cliente pela conexao recebida pelo servidor ASGI.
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

    # Reserva primeiro a capacidade global e a fila limitada.
    controller = app.state.admission_controller

    try:
        lease = await controller.acquire()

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
            detail=str(exc),
            headers={"Retry-After": "1"},
        ) from exc

    # Seleciona workers saudaveis e ignora aqueles com circuit breaker aberto.
    excluded_worker_ids = set()
    open_circuit_retry_after = None

    while True:
        try:
            worker_lease = await app.state.orchestrator.acquire(
                exclude_worker_ids=excluded_worker_ids
            )

        except NoAvailableWorker as exc:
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
            runtime = app.state.worker_manager.get_worker(
                worker_lease.worker.worker_id
            )

            selected_worker_id = worker_lease.worker.worker_id
            provider = worker_lease.worker.provider
            provider_name = provider.name

            circuit_permit = await runtime.circuit_breaker.acquire()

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

            # Libera a capacidade antes de tentar outro worker.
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

        # Worker e circuit permit adquiridos com sucesso.
        break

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
            inference_started_at = time.perf_counter()
            inference_outcome = "cancelled"

            try:
                # Providers com suporte a metadados podem fornecer
                # usage e finish_reason durante o streaming.

                generate_with_metadata = getattr(
                    provider,
                    "generate_with_metadata",
                    None,
                )

                if generate_with_metadata is not None:

                    stream_iterator = generate_with_metadata(request)

                    async for event in stream_iterator:

                        content = event.get("content") or ""

                        # Captura os tokens informados pelo provider.
                        if event.get("usage"):
                            usage = event["usage"]

                        # Preserva o motivo real de finalizaÃƒÆ’Ã‚Â§ÃƒÆ’Ã‚Â£o.
                        if event.get("finish_reason"):
                            finish_reason = event["finish_reason"]

                        if content:

                            now = time.perf_counter()

                            # TTFT: tempo atÃƒÆ’Ã‚Â© o primeiro fragmento.
                            if first_chunk_at is None:

                                first_chunk_at = now

                                TTFT.labels(
                                    provider=provider_name
                                ).observe(
                                    first_chunk_at - started_at
                                )

                            # Intervalo entre fragmentos.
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

                # ------------------------------------------------
                # FALLBACK PARA PROVIDERS SEM METADADOS
                # ------------------------------------------------

                else:

                    async for content in provider.generate(request):

                        if not content:
                            continue

                        now = time.perf_counter()

                        if first_chunk_at is None:

                            first_chunk_at = now

                            TTFT.labels(
                                provider=provider_name
                            ).observe(
                                first_chunk_at - started_at
                            )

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

                # O provider terminou a geracao normalmente.
                inference_outcome = "success"
                await circuit_permit.success()

                # ------------------------------------------------
                # NOVO: ENCAMINHAMENTO DO USAGE AO CLIENTE SSE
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
                # EVENTO FINAL DO STREAMING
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

                # Os headers HTTP 200 podem ja ter sido enviados.
                # Registramos o erro no prÃƒÆ’Ã‚Â³prio fluxo SSE.

                status = "stream_error"

                error = {
                    "error": {
                        "message": str(exc),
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

                INFERENCE_OUTCOMES.labels(
                    provider=provider_name,
                    outcome=inference_outcome,
                ).inc()

                WORKER_INFERENCE_ATTEMPTS.labels(
                    provider=provider_name,
                    worker_id=selected_worker_id,
                    outcome=inference_outcome,
                ).inc()

                if inference_outcome == "success":
                    app.state.worker_performance_tracker.record_success(
                        selected_worker_id,
                        provider_name,
                        inference_elapsed,
                    )
                elif inference_outcome == "failure":
                    app.state.worker_performance_tracker.record_failure(
                        selected_worker_id,
                        provider_name,
                        inference_elapsed,
                    )

                # Quantidade de fragmentos, nÃƒÆ’Ã‚Â£o de tokens.
                if chunk_count:

                    STREAM_CHUNKS.labels(
                        provider=provider_name
                    ).inc(chunk_count)

                # Tokens reais informados pelo provider.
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

                # DuraÃƒÆ’Ã‚Â§ÃƒÆ’Ã‚Â£o da geraÃƒÆ’Ã‚Â§ÃƒÆ’Ã‚Â£o apÃƒÆ’Ã‚Â³s o primeiro fragmento.
                if first_chunk_at is not None:

                    generation_seconds = max(
                        0.0,
                        finished_at - first_chunk_at,
                    )

                    GENERATION_DURATION.labels(
                        provider=provider_name,
                        streaming="true",
                    ).observe(generation_seconds)

                    # Throughput somente quando hÃƒÆ’Ã‚Â¡ usage real.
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

                # Garante a liberacao mesmo quando o stream e cancelado.
                await release_stream_resources()

        async def release_stream_resources():
            # Libera todos os recursos mesmo se uma etapa de cleanup falhar.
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
            background=BackgroundTask(release_stream_resources),
        )

    # --------------------------------------------------------
    # NON-STREAMING
    # --------------------------------------------------------

    inference_started_at = time.perf_counter()
    inference_outcome = "cancelled"

    try:
        # Cada worker pode ser tentado uma unica vez nesta requisicao.
        while True:
            attempt_started_at = time.perf_counter()

            try:
                result = await provider.complete(request)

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

                # Contabiliza a falha antes de tentar outro worker.
                await circuit_permit.failure()

                excluded_worker_ids.add(selected_worker_id)

                # Mantem a admissao global, mas libera o worker que falhou.
                await worker_lease.release()

                # Procura outro worker, ignorando circuitos abertos.
                while True:
                    try:
                        next_worker_lease = (
                            await app.state.orchestrator.acquire(
                                exclude_worker_ids=excluded_worker_ids
                            )
                        )

                    except NoAvailableWorker:
                        raise HTTPException(
                            status_code=502,
                            detail=(
                                "Inference provider error: "
                                f"{provider_exc}"
                            ),
                        ) from provider_exc

                    try:
                        next_worker_id = (
                            next_worker_lease.worker.worker_id
                        )

                        next_runtime = (
                            app.state.worker_manager.get_worker(
                                next_worker_id
                            )
                        )

                        next_circuit_permit = (
                            await next_runtime.circuit_breaker.acquire()
                        )

                    except CircuitOpenError:
                        excluded_worker_ids.add(next_worker_id)
                        await next_worker_lease.release()
                        continue

                    except BaseException:
                        await next_worker_lease.release()
                        raise

                    # Substitui os recursos da tentativa anterior.
                    worker_lease = next_worker_lease
                    runtime = next_runtime
                    circuit_permit = next_circuit_permit

                    selected_worker_id = next_worker_id
                    provider = worker_lease.worker.provider
                    provider_name = provider.name

                    break

                continue

            # Sucesso: registra somente a tentativa que respondeu.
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

        if (
            isinstance(generation_seconds, (int, float))
            and generation_seconds > 0
        ):
            GENERATION_DURATION.labels(
                provider=provider_name,
                streaming="false",
            ).observe(generation_seconds)

            if (
                isinstance(completion_tokens, int)
                and completion_tokens > 0
            ):
                GENERATION_TOKENS_PER_SECOND.labels(
                    provider=provider_name,
                    streaming="false",
                ).observe(
                    completion_tokens / generation_seconds
                )

        response = ChatCompletionResponse(
            id=f"chatcmpl-{request.request_id}",
            model=result.get("model") or request.model,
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
        if inference_outcome != "failure":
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
            detail=f"Inference provider error: {exc}",
        ) from exc

    finally:
        INFERENCE_OUTCOMES.labels(
            provider=provider_name,
            outcome=inference_outcome,
        ).inc()

        # Libera primeiro a capacidade do worker e depois a admissao global.
        try:
            await worker_lease.release()
        finally:
            await lease.release()
