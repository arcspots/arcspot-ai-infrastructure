from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from prometheus_client import Counter, Gauge, Histogram


ROUTING_DECISIONS = Counter(
    "arcspot_worker_routing_decisions_total",
    "Total de decisões de roteamento por worker",
    ["worker", "provider", "health_status"],
)

ROUTING_UNAVAILABLE = Counter(
    "arcspot_worker_routing_unavailable_total",
    "Total de tentativas sem worker elegível",
)

ROUTING_DURATION = Histogram(
    "arcspot_worker_routing_duration_seconds",
    "Tempo total gasto para selecionar e reservar um worker",
    buckets=(0.0001, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

WORKER_ACTIVE_REQUESTS = Gauge(
    "arcspot_worker_active_requests",
    "Requisições de inferência ativas por worker",
    ["worker", "provider"],
)

WORKER_MAX_CONCURRENCY = Gauge(
    "arcspot_worker_max_concurrency",
    "Maximum concurrent inference requests configured per worker",
    ["worker", "provider"],
)

WORKER_UTILIZATION = Gauge(
    "arcspot_worker_utilization_ratio",
    "Worker capacity utilization ratio between zero and one",
    ["worker", "provider"],
)

WORKER_AVAILABLE_CAPACITY = Gauge(
    "arcspot_worker_available_capacity",
    "Available concurrent inference slots per worker",
    ["worker", "provider"],
)



@dataclass(slots=True)
class WorkerRecord:
    """Representa um worker registrado na infraestrutura."""

    worker_id: str
    provider: Any
    max_concurrency: int = 1
    health_status: str = "UNKNOWN"
    active_requests: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.worker_id.strip():
            raise ValueError("worker_id não pode ser vazio.")

        if self.max_concurrency < 1:
            raise ValueError("max_concurrency precisa ser pelo menos 1.")

        if self.health_status not in {
            "UNKNOWN", "HEALTHY", "DEGRADED", "UNHEALTHY"
        }:
            raise ValueError("Estado de saúde inválido.")

        if self.active_requests < 0:
            raise ValueError("active_requests não pode ser negativo.")

        if self.active_requests > self.max_concurrency:
            raise ValueError("Carga ativa excede a capacidade do worker.")

    @property
    def provider_name(self) -> str:
        return str(getattr(self.provider, "name", "unknown"))


def _update_worker_capacity_metrics(worker: WorkerRecord) -> None:
    """Atualiza as m?tricas de capacidade do worker."""
    labels = (worker.worker_id, worker.provider_name)

    WORKER_ACTIVE_REQUESTS.labels(*labels).set(worker.active_requests)
    WORKER_MAX_CONCURRENCY.labels(*labels).set(worker.max_concurrency)
    WORKER_UTILIZATION.labels(*labels).set(
        worker.active_requests / worker.max_concurrency
    )
    WORKER_AVAILABLE_CAPACITY.labels(*labels).set(
        worker.max_concurrency - worker.active_requests
    )


def _remove_worker_capacity_metrics(worker: WorkerRecord) -> None:
    """Remove as s?ries Prometheus do worker."""
    labels = (worker.worker_id, worker.provider_name)

    WORKER_ACTIVE_REQUESTS.remove(*labels)
    WORKER_MAX_CONCURRENCY.remove(*labels)
    WORKER_UTILIZATION.remove(*labels)
    WORKER_AVAILABLE_CAPACITY.remove(*labels)


from app.worker_performance import WorkerPerformanceTracker


class WorkerRegistry:
    """Mantém o registro dos workers disponíveis."""

    def __init__(self) -> None:
        self._workers: dict[str, WorkerRecord] = {}

    def register(self, worker: WorkerRecord) -> None:
        if worker.worker_id in self._workers:
            raise ValueError(
                f"Worker {worker.worker_id!r} já está registrado."
            )

        self._workers[worker.worker_id] = worker
        _update_worker_capacity_metrics(worker)

    def unregister(self, worker_id: str) -> WorkerRecord:
        worker = self.get(worker_id)

        if worker.active_requests > 0:
            raise RuntimeError(
                f"Worker {worker_id!r} possui requisições ativas."
            )

        removed = self._workers.pop(worker_id)
        _remove_worker_capacity_metrics(removed)
        return removed

    def get(self, worker_id: str) -> WorkerRecord:
        try:
            return self._workers[worker_id]
        except KeyError as exc:
            raise KeyError(
                f"Worker {worker_id!r} não encontrado."
            ) from exc

    def list_workers(self) -> tuple[WorkerRecord, ...]:
        return tuple(
            self._workers[key]
            for key in sorted(self._workers)
        )

    def set_health_status(
        self,
        worker_id: str,
        status: str,
    ) -> None:
        if status not in {
            "UNKNOWN", "HEALTHY", "DEGRADED", "UNHEALTHY"
        }:
            raise ValueError("Estado de saúde inválido.")

        self.get(worker_id).health_status = status


class NoAvailableWorker(RuntimeError):
    """Nenhum worker saudável e com capacidade disponível."""


class WorkerLease:
    """Reserva uma unidade de capacidade de um worker."""

    def __init__(
        self,
        orchestrator: InferenceOrchestrator,
        worker: WorkerRecord,
    ) -> None:
        self.worker = worker
        self._orchestrator = orchestrator
        self._released = False
        self._release_task: asyncio.Task | None = None

    async def release(self) -> None:
        if self._release_task is None:
            self._released = True
            self._release_task = asyncio.create_task(
                self._orchestrator._release(self.worker.worker_id)
            )

        await asyncio.shield(self._release_task)

class InferenceOrchestrator:
    """Seleciona workers considerando saúde e capacidade."""

    HEALTH_PRIORITY = {
        "HEALTHY": 0,
        "DEGRADED": 1,
    }

    def __init__(
        self,
        registry: WorkerRegistry,
        performance_tracker: WorkerPerformanceTracker | None = None,
        min_successful_executions: int = 3,
    ) -> None:
        if (
            isinstance(min_successful_executions, bool)
            or not isinstance(min_successful_executions, int)
            or min_successful_executions < 1
        ):
            raise ValueError(
                "min_successful_executions deve ser um inteiro positivo."
            )

        self.registry = registry
        self.performance_tracker = performance_tracker
        self.min_successful_executions = min_successful_executions
        self._lock = asyncio.Lock()

    async def acquire(
        self,
        exclude_worker_ids: set[str] | None = None,
    ) -> WorkerLease:
        """Mede a duracao total da selecao e reserva de capacidade."""
        started_at = perf_counter()

        try:
            return await self._acquire(exclude_worker_ids)
        finally:
            ROUTING_DURATION.observe(perf_counter() - started_at)

    async def _acquire(
        self,
        exclude_worker_ids: set[str] | None = None,
    ) -> WorkerLease:
        """Seleciona e reserva capacidade de forma atomica."""

        excluded = exclude_worker_ids or set()

        async with self._lock:
            candidates = [
                worker
                for worker in self.registry.list_workers()
                if worker.worker_id not in excluded
                and worker.health_status in self.HEALTH_PRIORITY
                and worker.active_requests < worker.max_concurrency
            ]

            if not candidates:
                ROUTING_UNAVAILABLE.inc()
                raise NoAvailableWorker(
                    "Nenhum worker elegível possui capacidade disponível."
                )

            # Primeiro prioriza saúde, depois menor utilização relativa.
            # O ID desempata de forma determinística.
            # A sa?de continua sendo o primeiro crit?rio.
            best_health_priority = min(
                self.HEALTH_PRIORITY[worker.health_status]
                for worker in candidates
            )

            healthy_candidates = [
                worker
                for worker in candidates
                if self.HEALTH_PRIORITY[worker.health_status]
                == best_health_priority
            ]

            selected = None

            # A lat?ncia s? participa da decis?o quando todos os
            # candidatos possuem hist?rico suficiente.
            if self.performance_tracker is not None:
                snapshots = {
                    worker.worker_id: self.performance_tracker.get_snapshot(
                        worker.worker_id,
                        worker.provider_name,
                    )
                    for worker in healthy_candidates
                }

                performance_is_ready = all(
                    snapshot is not None
                    and snapshot.successful_executions
                    >= self.min_successful_executions
                    and snapshot.ewma_latency_seconds is not None
                    for snapshot in snapshots.values()
                )

                if performance_is_ready:
                    selected = min(
                        healthy_candidates,
                        key=lambda worker: (
                            snapshots[
                                worker.worker_id
                            ].ewma_latency_seconds
                            * (
                                1
                                + worker.active_requests
                                / worker.max_concurrency
                            ),
                            worker.active_requests / worker.max_concurrency,
                            worker.active_requests,
                            worker.worker_id,
                        ),
                    )

            # Cold start ou hist?rico incompleto: comportamento anterior.
            if selected is None:
                selected = min(
                    healthy_candidates,
                    key=lambda worker: (
                        worker.active_requests / worker.max_concurrency,
                        worker.active_requests,
                        worker.worker_id,
                    ),
                )

            selected.active_requests += 1
            _update_worker_capacity_metrics(selected)

            ROUTING_DECISIONS.labels(
                selected.worker_id,
                selected.provider_name,
                selected.health_status,
            ).inc()

            return WorkerLease(self, selected)

    async def _release(self, worker_id: str) -> None:
        async with self._lock:
            worker = self.registry.get(worker_id)

            if worker.active_requests <= 0:
                raise RuntimeError(
                    f"Contador de carga inconsistente no worker {worker_id!r}."
                )

            worker.active_requests -= 1
            _update_worker_capacity_metrics(worker)

    async def set_health_status(
        self,
        worker_id: str,
        status: str,
    ) -> None:
        async with self._lock:
            self.registry.set_health_status(worker_id, status)

    async def unregister_worker(self, worker_id: str) -> WorkerRecord:
        async with self._lock:
            removed = self.registry.unregister(worker_id)
            if self.performance_tracker is not None:
                self.performance_tracker.remove_worker(
                    removed.worker_id,
                    removed.provider_name,
                )
            return removed

    async def snapshot(self) -> list[dict[str, Any]]:
        async with self._lock:
            return [
                {
                    "worker_id": worker.worker_id,
                    "provider": worker.provider_name,
                    "health_status": worker.health_status,
                    "active_requests": worker.active_requests,
                    "max_concurrency": worker.max_concurrency,
                    "utilization": (
                        worker.active_requests / worker.max_concurrency
                    ),
                }
                for worker in self.registry.list_workers()
            ]
