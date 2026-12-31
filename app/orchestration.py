from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from prometheus_client import Counter, Gauge, Histogram

from app.coordination import (
    CoordinationUnavailable,
    SharedWorkerCapacity,
    SharedWorkerLease,
)
from app.token_budget import TokenBudget
from app.schemas import ChatCompletionRequest
from app.model_registry import ModelDeployment


ROUTING_DECISIONS = Counter(
    "arcspot_worker_routing_decisions_total",
    "Total routing decisions per worker",
    ["worker", "provider", "health_status"],
)

ROUTING_UNAVAILABLE = Counter(
    "arcspot_worker_routing_unavailable_total",
    "Total attempts without an eligible worker",
)

ROUTING_DURATION = Histogram(
    "arcspot_worker_routing_duration_seconds",
    "Total time spent selecting and reserving a worker",
    buckets=(0.0001, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

WORKER_ACTIVE_REQUESTS = Gauge(
    "arcspot_worker_active_requests",
    "Active inference requests per worker",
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

WORKER_TOKEN_CAPACITY = Gauge(
    "arcspot_worker_token_capacity",
    "Configured logical token capacity per worker",
    ["worker", "provider"],
)

WORKER_RESERVED_TOKENS = Gauge(
    "arcspot_worker_reserved_tokens",
    "Tokens reserved by active inference requests",
    ["worker", "provider"],
)

WORKER_AVAILABLE_TOKENS = Gauge(
    "arcspot_worker_available_tokens",
    "Available logical token capacity per worker",
    ["worker", "provider"],
)

WORKER_TOKEN_UTILIZATION = Gauge(
    "arcspot_worker_token_utilization_ratio",
    "Logical token budget utilization ratio between zero and one",
    ["worker", "provider"],
)

TOKENIZATION_ACTIVE = Gauge(
    "arcspot_tokenization_active",
    "Native token counting operations currently executing",
)

TOKENIZATION_DURATION = Histogram(
    "arcspot_tokenization_duration_seconds",
    "Native token counting duration excluding semaphore wait",
    buckets=(
        0.001, 0.005, 0.01, 0.025, 0.05,
        0.1, 0.25, 0.5, 1.0, 2.5,
        5.0, 10.0, 20.0, 30.0,
    ),
)

TOKENIZATION_REQUESTS = Counter(
    "arcspot_tokenization_requests_total",
    "Completed native token counting attempts by outcome",
    ["outcome"],
)

TOKEN_BUDGET_REJECTIONS = Counter(
    "arcspot_token_budget_rejections_total",
    "Unsuccessful routing attempts with insufficient token capacity among otherwise eligible workers",
)



@dataclass(slots=True)
class WorkerRecord:
    """Represents a worker registered in the infrastructure."""

    worker_id: str
    provider: Any
    max_concurrency: int = 1
    health_status: str = "UNKNOWN"
    active_requests: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    token_capacity: int | None = None
    token_budget: TokenBudget | None = field(
        init=False, default=None, repr=False
    )

    def __post_init__(self) -> None:
        if not self.worker_id.strip():
            raise ValueError("worker_id não pode ser vazio.")

        if (
            isinstance(self.max_concurrency, bool)
            or not isinstance(self.max_concurrency, int)
            or self.max_concurrency < 1
        ):
            raise ValueError(
                "max_concurrency precisa ser um inteiro >= 1."
            )

        if self.health_status not in {
            "UNKNOWN", "HEALTHY", "DEGRADED", "UNHEALTHY"
        }:
            raise ValueError("Estado de saúde inválido.")

        if (
            isinstance(self.active_requests, bool)
            or not isinstance(self.active_requests, int)
            or self.active_requests < 0
        ):
            raise ValueError(
                "active_requests precisa ser um inteiro >= 0."
            )

        if self.active_requests > self.max_concurrency:
            raise ValueError("Carga ativa excede a capacidade do worker.")

        if self.token_capacity is not None:
            if self.active_requests != 0:
                raise ValueError(
                    "Token-aware workers must start without active requests"
                )

            self.token_budget = TokenBudget(self.token_capacity)

    @property
    def provider_name(self) -> str:
        return str(getattr(self.provider, "name", "unknown"))


def _update_worker_capacity_metrics(worker: WorkerRecord) -> None:
    """Updates worker capacity metrics."""
    labels = (worker.worker_id, worker.provider_name)

    try:
        WORKER_ACTIVE_REQUESTS.labels(*labels).set(worker.active_requests)
        WORKER_MAX_CONCURRENCY.labels(*labels).set(worker.max_concurrency)
        WORKER_UTILIZATION.labels(*labels).set(
            worker.active_requests / worker.max_concurrency
        )
        WORKER_AVAILABLE_CAPACITY.labels(*labels).set(
            worker.max_concurrency - worker.active_requests
        )

        budget = worker.token_budget

        if budget is not None:
            WORKER_TOKEN_CAPACITY.labels(*labels).set(
                budget.capacity
            )
            WORKER_RESERVED_TOKENS.labels(*labels).set(
                budget.reserved
            )
            WORKER_AVAILABLE_TOKENS.labels(*labels).set(
                budget.available
            )
            WORKER_TOKEN_UTILIZATION.labels(*labels).set(
                budget.utilization
            )
    except Exception as update_error:
        try:
            _remove_worker_capacity_metrics(worker)
        except Exception as cleanup_error:
            raise update_error from cleanup_error
        raise


def _remove_worker_capacity_metrics(worker: WorkerRecord) -> None:
    """Removes all Prometheus series for the worker."""
    labels = (worker.worker_id, worker.provider_name)
    metrics = (
        WORKER_ACTIVE_REQUESTS,
        WORKER_MAX_CONCURRENCY,
        WORKER_UTILIZATION,
        WORKER_AVAILABLE_CAPACITY,
    )

    if worker.token_budget is not None:
        metrics += (
            WORKER_TOKEN_CAPACITY,
            WORKER_RESERVED_TOKENS,
            WORKER_AVAILABLE_TOKENS,
            WORKER_TOKEN_UTILIZATION,
        )
    first_error = None

    for metric in metrics:
        try:
            metric.remove(*labels)
        except Exception as exc:
            if first_error is None:
                first_error = exc

    if first_error is not None:
        raise first_error


from app.worker_performance import WorkerPerformanceTracker


class WorkerRegistry:
    """Maintains the registry of available workers."""

    def __init__(self) -> None:
        self._workers: dict[str, WorkerRecord] = {}

    def register(self, worker: WorkerRecord) -> None:
        if worker.worker_id in self._workers:
            raise ValueError(
                f"Worker {worker.worker_id!r} já está registrado."
            )

        _update_worker_capacity_metrics(worker)
        self._workers[worker.worker_id] = worker

    def unregister(self, worker_id: str) -> WorkerRecord:
        worker = self.get(worker_id)

        if worker.active_requests > 0:
            raise RuntimeError(
                f"Worker {worker_id!r} possui requisições ativas."
            )

        _remove_worker_capacity_metrics(worker)
        return self._workers.pop(worker_id)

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
    """No healthy worker has available capacity."""


class WorkerLease:
    """Reserves one unit of worker capacity."""

    def __init__(
        self,
        orchestrator: InferenceOrchestrator,
        worker: WorkerRecord,
        reserved_tokens: int = 0,
        shared_lease: SharedWorkerLease | None = None,
    ) -> None:
        self.worker = worker
        self._reserved_tokens = reserved_tokens
        self._shared_lease = shared_lease
        self._orchestrator = orchestrator
        self._released = False
        self._release_task: asyncio.Task | None = None

    async def release(self) -> None:
        if self._release_task is None:
            self._released = True

            if self._shared_lease is not None:
                # Only queued here, so cancellation cannot skip it.
                self._orchestrator.shared_capacity.release(self._shared_lease)

            if self._reserved_tokens:
                release_operation = self._orchestrator._release(
                    self.worker.worker_id,
                    reserved_tokens=self._reserved_tokens,
                )
            else:
                release_operation = self._orchestrator._release(
                    self.worker.worker_id
                )

            self._release_task = asyncio.create_task(release_operation)

        await asyncio.shield(self._release_task)

class InferenceOrchestrator:
    """Selects workers based on health and capacity."""

    HEALTH_PRIORITY = {
        "HEALTHY": 0,
        "DEGRADED": 1,
    }

    def __init__(
        self,
        registry: WorkerRegistry,
        performance_tracker: WorkerPerformanceTracker | None = None,
        min_successful_executions: int = 3,
        shared_capacity: SharedWorkerCapacity | None = None,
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
        # Capacity of the same workers used by other gateways, through Redis.
        self.shared_capacity = shared_capacity
        self._lock = asyncio.Lock()

        # Shared across all requests handled by this orchestrator.
        self._tokenization_limiter = asyncio.Semaphore(4)

    async def acquire(
        self,
        exclude_worker_ids: set[str] | None = None,
        eligible_worker_ids: set[str] | None = None,
        token_count: int | None = None,
    ) -> WorkerLease:
        """Measures total selection and capacity reservation time."""
        started_at = perf_counter()

        try:
            if token_count is None:
                return await self._acquire(
                    exclude_worker_ids, eligible_worker_ids
                )

            return await self._acquire(
                exclude_worker_ids,
                eligible_worker_ids,
                token_count=token_count,
            )
        finally:
            try:
                ROUTING_DURATION.observe(perf_counter() - started_at)
            except Exception:
                # Observability failures must not hide a lease.
                pass

    async def acquire_for_request(
        self,
        request: ChatCompletionRequest,
        exclude_worker_ids: set[str] | None = None,
        eligible_worker_ids: set[str] | None = None,
        *,
        deployments: dict[str, ModelDeployment] | None = None,
    ) -> WorkerLease:
        """Count native tokens before atomically reserving worker capacity."""

        started_at = perf_counter()
        excluded = set(exclude_worker_ids or ())
        eligible = (
            None
            if eligible_worker_ids is None
            else set(eligible_worker_ids)
        )

        deployment_snapshot = dict(deployments or {})
        token_demands: dict[str, tuple[WorkerRecord, int]] = {}
        delegated_to_legacy = False

        try:
            async with self._lock:
                candidates = tuple(
                    worker
                    for worker in self.registry.list_workers()
                    if worker.token_budget is not None
                    and worker.worker_id not in excluded
                    and (
                        eligible is None
                        or worker.worker_id in eligible
                    )
                    and worker.health_status in self.HEALTH_PRIORITY
                )

            if not candidates:
                delegated_to_legacy = True

                return await self.acquire(
                    exclude_worker_ids=excluded,
                    eligible_worker_ids=eligible,
                )

            # Never perform engine I/O while holding the routing lock.
            # Tokenization concurrency is bounded across all requests.

            async def measure(worker: WorkerRecord) -> None:
                async with self._tokenization_limiter:
                    started = perf_counter()
                    outcome = "error"
                    active_recorded = False

                    try:
                        try:
                            TOKENIZATION_ACTIVE.inc()
                            active_recorded = True
                        except Exception:
                            pass

                        deployment = deployment_snapshot.get(
                            worker.worker_id
                        )

                        provider_request = (
                            request.model_copy(
                                update={"model": deployment.model_name}
                            )
                            if deployment is not None
                            else request
                        )

                        try:
                            prompt_tokens = await (
                                worker.provider.count_prompt_tokens(
                                    provider_request
                                )
                            )
                        except Exception as exc:
                            logging.getLogger(__name__).warning(
                                "Native token counting failed for worker %s: %s",
                                worker.worker_id,
                                type(exc).__name__,
                            )
                            return

                        if (
                            type(prompt_tokens) is not int
                            or prompt_tokens < 1
                        ):
                            outcome = "invalid"
                            return

                        total = prompt_tokens + request.max_tokens

                        context_limit = (
                            deployment.capabilities.max_context_tokens
                            if deployment is not None
                            else None
                        )

                        if (
                            context_limit is not None
                            and total > context_limit
                        ):
                            outcome = "context_limit"
                            return

                        token_demands[worker.worker_id] = (
                            worker,
                            total,
                        )

                        outcome = "success"

                    except asyncio.CancelledError:
                        outcome = "cancelled"
                        raise

                    finally:
                        elapsed = max(
                            0.0,
                            perf_counter() - started,
                        )

                        if active_recorded:
                            try:
                                TOKENIZATION_ACTIVE.dec()
                            except Exception:
                                pass

                        try:
                            TOKENIZATION_DURATION.observe(elapsed)
                        except Exception:
                            pass

                        try:
                            TOKENIZATION_REQUESTS.labels(
                                outcome=outcome
                            ).inc()
                        except Exception:
                            pass

            if candidates:
                try:
                    async with asyncio.timeout(25.0):
                        async with asyncio.TaskGroup() as group:
                            for worker in candidates:
                                group.create_task(measure(worker))

                except TimeoutError:
                    logging.getLogger(__name__).warning(
                        "Native token counting deadline exceeded"
                    )

            return await self._acquire(
                exclude_worker_ids=excluded,
                eligible_worker_ids=eligible,
                token_demands=token_demands,
            )

        finally:
            if not delegated_to_legacy:
                try:
                    ROUTING_DURATION.observe(
                        perf_counter() - started_at
                    )
                except Exception:
                    pass

    async def _acquire(
        self,
        exclude_worker_ids: set[str] | None = None,
        eligible_worker_ids: set[str] | None = None,
        token_count: int | None = None,
        *,
        token_demands: dict[str, tuple[WorkerRecord, int]] | None = None,
    ) -> WorkerLease:
        """Selects and reserves capacity atomically."""

        if token_count is not None and (
            isinstance(token_count, bool)
            or not isinstance(token_count, int)
            or token_count < 1
        ):
            raise ValueError("token_count must be a positive integer")

        excluded = exclude_worker_ids or set()

        def required_tokens(worker: WorkerRecord) -> int | None:
            if token_demands is None:
                return token_count

            demand = token_demands.get(worker.worker_id)

            # Reject stale counts after unregister/re-register.
            if demand is None or demand[0] is not worker:
                return None

            return demand[1]

        async with self._lock:
            slot_candidates = [
                worker
                for worker in self.registry.list_workers()
                if (
                    eligible_worker_ids is None
                    or worker.worker_id in eligible_worker_ids
                )
                and worker.worker_id not in excluded
                and worker.health_status in self.HEALTH_PRIORITY
                and worker.active_requests < worker.max_concurrency
            ]

            candidates = []
            budget_blocked = False

            for worker in slot_candidates:
                budget = worker.token_budget

                if budget is None:
                    candidates.append(worker)
                    continue

                demand = required_tokens(worker)

                if demand is None:
                    # Missing or stale token counts are not budget exhaustion.
                    continue

                if not budget.can_reserve(demand):
                    budget_blocked = True
                    continue

                candidates.append(worker)

            if not candidates and budget_blocked:
                try:
                    TOKEN_BUDGET_REJECTIONS.inc()
                except Exception:
                    # Telemetry must not alter routing decisions.
                    pass

            if not candidates:
                ROUTING_UNAVAILABLE.inc()
                raise NoAvailableWorker(
                    "Nenhum worker elegível possui capacidade disponível."
                )

            def capacity_pressure(worker: WorkerRecord) -> float:
                """Return the dominant logical capacity utilization."""

                slot_utilization = (
                    worker.active_requests / worker.max_concurrency
                )

                budget = worker.token_budget

                if budget is None:
                    return slot_utilization

                return max(
                    slot_utilization,
                    budget.utilization,
                )

            def by_preference(tier: list[WorkerRecord]) -> list[WorkerRecord]:
                """Order workers of one health level, best first."""

                # Latency affects the decision only when all
                # candidates have sufficient history.
                if self.performance_tracker is not None:
                    snapshots = {
                        worker.worker_id: self.performance_tracker.get_snapshot(
                            worker.worker_id,
                            worker.provider_name,
                        )
                        for worker in tier
                    }

                    performance_is_ready = all(
                        snapshot is not None
                        and snapshot.successful_executions
                        >= self.min_successful_executions
                        and snapshot.ewma_latency_seconds is not None
                        for snapshot in snapshots.values()
                    )

                    if performance_is_ready:

                        def routing_score(worker: WorkerRecord) -> tuple:
                            snapshot = snapshots[worker.worker_id]

                            assert snapshot is not None
                            assert snapshot.ewma_latency_seconds is not None

                            utilization = (
                                capacity_pressure(worker)
                            )
                            adjusted_latency = (
                                snapshot.ewma_latency_seconds
                                * (1 + utilization)
                                * (1 + snapshot.recent_failure_rate)
                            )
                            return (
                                adjusted_latency,
                                utilization,
                                worker.active_requests,
                                worker.worker_id,
                            )

                        return sorted(tier, key=routing_score)

                # Cold start or incomplete history: use the previous behavior.
                return sorted(
                    tier,
                    key=lambda worker: (
                        capacity_pressure(worker),
                        worker.active_requests,
                        worker.worker_id,
                    ),
                )

            # Prioritize health first, then lower relative utilization.
            # Use the ID to break ties deterministically.
            # A lower health level is used only when every worker of the
            # higher ones is full across all gateways.
            ordered: list[WorkerRecord] = []

            for priority in sorted(
                {self.HEALTH_PRIORITY[worker.health_status] for worker in candidates}
            ):
                ordered += by_preference(
                    [
                        worker
                        for worker in candidates
                        if self.HEALTH_PRIORITY[worker.health_status] == priority
                    ]
                )

            selected = None
            shared_lease = None

            for worker in ordered:
                if self.shared_capacity is None:
                    selected = worker
                    break

                budget = worker.token_budget

                try:
                    shared_lease = await self.shared_capacity.reserve(
                        worker.worker_id,
                        slots=worker.max_concurrency,
                        token_limit=(
                            budget.capacity if budget is not None else None
                        ),
                        tokens=(
                            required_tokens(worker) or 0
                            if budget is not None
                            else 0
                        ),
                    )
                except CoordinationUnavailable:
                    # Redis cannot decide: the local limits still apply.
                    selected = worker
                    break

                if shared_lease is not None:
                    selected = worker
                    break

            if selected is None:
                ROUTING_UNAVAILABLE.inc()
                raise NoAvailableWorker(
                    "Every eligible worker is busy with requests of other gateways."
                )

            try:
                reserved_tokens = 0

                if selected.token_budget is not None:
                    demand = required_tokens(selected)
                    assert demand is not None

                    if not selected.token_budget.try_reserve(demand):
                        raise RuntimeError("Token reservation invariant violated")

                    reserved_tokens = demand

                selected.active_requests += 1

                try:
                    _update_worker_capacity_metrics(selected)
                except Exception:
                    # Capacity reservation is operational state; metrics are observability.
                    pass

                try:
                    ROUTING_DECISIONS.labels(
                        selected.worker_id,
                        selected.provider_name,
                        selected.health_status,
                    ).inc()
                except Exception:
                    # A metric failure must not invalidate the reservation.
                    pass

                if reserved_tokens:
                    return WorkerLease(
                        self,
                        selected,
                        reserved_tokens=reserved_tokens,
                        shared_lease=shared_lease,
                    )

                return WorkerLease(self, selected, shared_lease=shared_lease)
            except BaseException:
                if shared_lease is not None:
                    self.shared_capacity.release(shared_lease)
                raise

    async def _release(
        self,
        worker_id: str,
        reserved_tokens: int = 0,
    ) -> None:
        async with self._lock:
            worker = self.registry.get(worker_id)

            if worker.active_requests <= 0:
                raise RuntimeError(
                    f"Contador de carga inconsistente no worker {worker_id!r}."
                )

            if worker.token_budget is not None:
                worker.token_budget.release(reserved_tokens)
            elif reserved_tokens != 0:
                raise RuntimeError(
                    "Token reservation belongs to an unbudgeted worker"
                )

            worker.active_requests -= 1

            try:
                _update_worker_capacity_metrics(worker)
            except Exception:
                pass

    async def set_health_status(
        self,
        worker_id: str,
        status: str,
    ) -> None:
        async with self._lock:
            self.registry.set_health_status(worker_id, status)

    async def unregister_worker(self, worker_id: str) -> WorkerRecord:
        async with self._lock:
            worker = self.registry.get(worker_id)

            if worker.active_requests > 0:
                raise RuntimeError(
                    f"Worker {worker_id!r} possui requisi\u00e7\u00f5es ativas."
                )

            if self.performance_tracker is not None:
                self.performance_tracker.remove_worker(
                    worker.worker_id,
                    worker.provider_name,
                )

            return self.registry.unregister(worker_id)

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
                    **(
                        {
                            "token_capacity": worker.token_budget.capacity,
                            "reserved_tokens": worker.token_budget.reserved,
                            "available_tokens": worker.token_budget.available,
                            "token_utilization": worker.token_budget.utilization,
                        }
                        if worker.token_budget is not None
                        else {}
                    ),
                }
                for worker in self.registry.list_workers()
            ]
