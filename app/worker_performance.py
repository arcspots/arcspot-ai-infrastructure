from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from prometheus_client import Counter, Gauge, Histogram


INFERENCE_EXECUTIONS = Counter(
    "arcspot_worker_inference_executions_total",
    "Inference executions by worker and outcome",
    ["worker", "provider", "outcome"],
)

INFERENCE_LATENCY = Histogram(
    "arcspot_worker_inference_latency_seconds",
    "Observed inference execution latency per worker",
    ["worker", "provider", "outcome"],
)

INFERENCE_LATENCY_EWMA = Gauge(
    "arcspot_worker_inference_latency_ewma_seconds",
    "EWMA latency of successful inference executions per worker",
    ["worker", "provider"],
)

INFERENCE_CONSECUTIVE_FAILURES = Gauge(
    "arcspot_worker_inference_consecutive_failures",
    "Consecutive inference failures per worker",
    ["worker", "provider"],
)


@dataclass(frozen=True, slots=True)
class WorkerPerformanceSnapshot:
    worker_id: str
    provider: str
    total_attempts: int
    successful_executions: int
    failed_executions: int
    consecutive_failures: int
    last_attempt_latency_seconds: float | None
    last_success_latency_seconds: float | None
    ewma_latency_seconds: float | None
    last_success_at: float | None
    recent_attempts: int
    recent_failures: int

    @property
    def recent_failure_rate(self) -> float:
        """Failed share of the attempts inside the failure window."""
        if self.recent_attempts == 0:
            return 0.0

        return self.recent_failures / self.recent_attempts


@dataclass(slots=True)
class _WorkerPerformanceState:
    total_attempts: int = 0
    successful_executions: int = 0
    failed_executions: int = 0
    consecutive_failures: int = 0
    last_attempt_latency_seconds: float | None = None
    last_success_latency_seconds: float | None = None
    ewma_latency_seconds: float | None = None
    last_success_at: float | None = None
    # Completion time and failure flag of each attempt inside the window.
    recent_outcomes: deque[tuple[float, bool]] = field(default_factory=deque)
    recent_failures: int = 0

    def record_outcome(self, now: float, *, failed: bool) -> None:
        self.recent_outcomes.append((now, failed))
        self.recent_failures += failed

    def discard_outcomes_until(self, cutoff: float) -> None:
        while self.recent_outcomes and self.recent_outcomes[0][0] <= cutoff:
            _, failed = self.recent_outcomes.popleft()
            self.recent_failures -= failed


class WorkerPerformanceTracker:
    """Collects execution metrics without interfering with routing."""

    def __init__(
        self,
        *,
        alpha: float = 0.2,
        failure_window_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            raise ValueError("alpha precisa ser numérico.")

        if not math.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("alpha precisa estar no intervalo (0, 1].")

        if (
            isinstance(failure_window_seconds, bool)
            or not isinstance(failure_window_seconds, (int, float))
            or not math.isfinite(failure_window_seconds)
            or failure_window_seconds <= 0
        ):
            raise ValueError(
                "failure_window_seconds must be a finite positive number"
            )

        if not callable(clock):
            raise ValueError("clock precisa ser chamável.")

        self.alpha = float(alpha)
        self.failure_window_seconds = float(failure_window_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._states: dict[tuple[str, str], _WorkerPerformanceState] = {}

    @staticmethod
    def _validate_identity(worker_id: str, provider: str) -> None:
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id não pode ser vazio.")

        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("provider não pode ser vazio.")

    @staticmethod
    def _validate_latency(latency_seconds: float) -> float:
        if (
            isinstance(latency_seconds, bool)
            or not isinstance(latency_seconds, (int, float))
        ):
            raise ValueError("latency_seconds precisa ser numérico.")

        latency = float(latency_seconds)

        if not math.isfinite(latency) or latency < 0:
            raise ValueError(
                "latency_seconds precisa ser finito e não negativo."
            )

        return latency

    def _get_or_create_state(
        self,
        worker_id: str,
        provider: str,
    ) -> _WorkerPerformanceState:
        key = (worker_id, provider)

        if key not in self._states:
            self._states[key] = _WorkerPerformanceState()

        return self._states[key]

    def record_success(
        self,
        worker_id: str,
        provider: str,
        latency_seconds: float | None,
    ) -> WorkerPerformanceSnapshot:
        self._validate_identity(worker_id, provider)
        latency = (
            self._validate_latency(latency_seconds)
            if latency_seconds is not None
            else None
        )

        with self._lock:
            state = self._get_or_create_state(worker_id, provider)

            state.total_attempts += 1
            state.successful_executions += 1
            state.consecutive_failures = 0
            state.last_attempt_latency_seconds = latency

            now = self._clock()
            state.last_success_at = now
            state.record_outcome(now, failed=False)

            if latency is not None:
                state.last_success_latency_seconds = latency

                if state.ewma_latency_seconds is None:
                    state.ewma_latency_seconds = latency
                else:
                    state.ewma_latency_seconds = (
                        self.alpha * latency
                        + (1 - self.alpha) * state.ewma_latency_seconds
                    )

            INFERENCE_EXECUTIONS.labels(
                worker_id, provider, "success"
            ).inc()

            if latency is not None:
                INFERENCE_LATENCY.labels(
                    worker_id, provider, "success"
                ).observe(latency)

                ewma_latency = state.ewma_latency_seconds

                if ewma_latency is None:
                    raise RuntimeError(
                        "EWMA deveria estar definida apos uma latencia valida"
                    )

                INFERENCE_LATENCY_EWMA.labels(
                    worker_id, provider
                ).set(ewma_latency)

            INFERENCE_CONSECUTIVE_FAILURES.labels(
                worker_id, provider
            ).set(0)

            return self._snapshot(worker_id, provider, state)

    def record_failure(
        self,
        worker_id: str,
        provider: str,
        latency_seconds: float | None,
    ) -> WorkerPerformanceSnapshot:
        self._validate_identity(worker_id, provider)
        latency = (
            self._validate_latency(latency_seconds)
            if latency_seconds is not None
            else None
        )

        with self._lock:
            state = self._get_or_create_state(worker_id, provider)

            state.total_attempts += 1
            state.failed_executions += 1
            state.consecutive_failures += 1
            state.last_attempt_latency_seconds = latency
            state.record_outcome(self._clock(), failed=True)

            INFERENCE_EXECUTIONS.labels(
                worker_id, provider, "failure"
            ).inc()

            if latency is not None:
                INFERENCE_LATENCY.labels(
                    worker_id, provider, "failure"
                ).observe(latency)

            INFERENCE_CONSECUTIVE_FAILURES.labels(
                worker_id, provider
            ).set(state.consecutive_failures)

            return self._snapshot(worker_id, provider, state)

    def _snapshot(
        self,
        worker_id: str,
        provider: str,
        state: _WorkerPerformanceState,
    ) -> WorkerPerformanceSnapshot:
        # Outcomes also expire on read, so an idle worker recovers its ranking.
        state.discard_outcomes_until(
            self._clock() - self.failure_window_seconds
        )

        return WorkerPerformanceSnapshot(
            worker_id=worker_id,
            provider=provider,
            total_attempts=state.total_attempts,
            successful_executions=state.successful_executions,
            failed_executions=state.failed_executions,
            consecutive_failures=state.consecutive_failures,
            last_attempt_latency_seconds=state.last_attempt_latency_seconds,
            last_success_latency_seconds=state.last_success_latency_seconds,
            ewma_latency_seconds=state.ewma_latency_seconds,
            last_success_at=state.last_success_at,
            recent_attempts=len(state.recent_outcomes),
            recent_failures=state.recent_failures,
        )

    def remove_worker(self, worker_id: str, provider: str) -> bool:
        """Removes metrics and history for a worker/provider pair."""
        self._validate_identity(worker_id, provider)
        key = (worker_id, provider)

        with self._lock:
            removed = key in self._states

            INFERENCE_EXECUTIONS.remove(worker_id, provider, "success")
            INFERENCE_EXECUTIONS.remove(worker_id, provider, "failure")
            INFERENCE_LATENCY.remove(worker_id, provider, "success")
            INFERENCE_LATENCY.remove(worker_id, provider, "failure")
            INFERENCE_LATENCY_EWMA.remove(worker_id, provider)
            INFERENCE_CONSECUTIVE_FAILURES.remove(worker_id, provider)

            self._states.pop(key, None)
            return removed

    def get_snapshot(
        self,
        worker_id: str,
        provider: str,
    ) -> WorkerPerformanceSnapshot | None:
        self._validate_identity(worker_id, provider)

        with self._lock:
            state = self._states.get((worker_id, provider))

            if state is None:
                return None

            return self._snapshot(worker_id, provider, state)

    def list_snapshots(self) -> tuple[WorkerPerformanceSnapshot, ...]:
        with self._lock:
            return tuple(
                self._snapshot(worker_id, provider, state)
                for (worker_id, provider), state in sorted(
                    self._states.items()
                )
            )
