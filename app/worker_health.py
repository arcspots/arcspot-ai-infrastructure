from __future__ import annotations

import asyncio
import math
import time
from datetime import datetime, timezone
from typing import Any

from prometheus_client import Counter, Gauge


WORKER_HEALTH_STATUS = Gauge(
    "arcspot_worker_health_status",
    "Worker health: 1 healthy, 0.5 degraded, 0 unhealthy, -1 unknown",
    ["worker", "provider"],
)

WORKER_HEALTH_LATENCY = Gauge(
    "arcspot_worker_health_latency_seconds",
    "Latency of the latest worker health check",
    ["worker", "provider"],
)

WORKER_HEALTH_FAILURES = Gauge(
    "arcspot_worker_health_consecutive_failures",
    "Consecutive failed health checks for a worker",
    ["worker", "provider"],
)

WORKER_HEALTH_CHECKS = Counter(
    "arcspot_worker_health_checks_total",
    "Total worker health checks",
    ["worker", "provider", "result"],
)


class WorkerHealthMonitor:
    """Monitors provider availability without running inference."""

    STATUS_VALUES = {
        "UNKNOWN": -1.0,
        "HEALTHY": 1.0,
        "DEGRADED": 0.5,
        "UNHEALTHY": 0.0,
    }

    def __init__(
        self,
        provider: Any,
        interval_seconds: float = 10.0,
        timeout_seconds: float = 3.0,
        failure_threshold: int = 3,
        degraded_latency_seconds: float = 1.5,
        worker_name: str | None = None,
    ) -> None:
        for name, value in (
            ("interval_seconds", interval_seconds),
            ("timeout_seconds", timeout_seconds),
            ("degraded_latency_seconds", degraded_latency_seconds),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} precisa ser um número finito positivo.")

            try:
                valid = math.isfinite(value) and value > 0
            except (OverflowError, TypeError):
                valid = False

            if not valid:
                raise ValueError(f"{name} precisa ser um número finito positivo.")

        if (
            isinstance(failure_threshold, bool)
            or not isinstance(failure_threshold, int)
            or failure_threshold < 1
        ):
            raise ValueError("failure_threshold precisa ser um inteiro pelo menos 1.")

        self.provider = provider
        self.worker_name = (
            worker_name or getattr(provider, "name", "default")
        )
        self.provider_name = getattr(provider, "name", "unknown")
        self.interval_seconds = interval_seconds
        self.timeout_seconds = timeout_seconds
        self.failure_threshold = failure_threshold
        self.degraded_latency_seconds = degraded_latency_seconds

        self._task: asyncio.Task | None = None
        self._stop_requested = False
        self._check_lock = asyncio.Lock()
        self._consecutive_failures = 0
        self._record = {
            "worker": self.worker_name,
            "provider": self.provider_name,
            "status": "UNKNOWN",
            "latency_seconds": None,
            "consecutive_failures": 0,
            "last_checked_at": None,
            "last_error": None,
            "details": None,
        }

        self._update_metrics()

    def _update_metrics(self) -> None:
        labels = (self.worker_name, self.provider_name)
        status = self._record["status"]

        WORKER_HEALTH_STATUS.labels(*labels).set(
            self.STATUS_VALUES[status]
        )
        WORKER_HEALTH_FAILURES.labels(*labels).set(
            self._consecutive_failures
        )

        latency = self._record["latency_seconds"]
        if latency is not None:
            WORKER_HEALTH_LATENCY.labels(*labels).set(latency)

    def remove_metrics(self) -> None:
        """Removes all Prometheus series belonging to this worker."""
        labels = (self.worker_name, self.provider_name)
        WORKER_HEALTH_STATUS.remove(*labels)
        WORKER_HEALTH_LATENCY.remove(*labels)
        WORKER_HEALTH_FAILURES.remove(*labels)
        WORKER_HEALTH_CHECKS.remove(*labels, "success")
        WORKER_HEALTH_CHECKS.remove(*labels, "failure")

    async def check_once(self) -> dict:
        """Runs one check; also supports deterministic tests."""
        async with self._check_lock:
            started_at = time.perf_counter()
            checked_at = datetime.now(timezone.utc).isoformat()

            try:
                details = await asyncio.wait_for(
                    self.provider.health_check(),
                    timeout=self.timeout_seconds,
                )
                latency = time.perf_counter() - started_at

                if latency > self.timeout_seconds:
                    raise TimeoutError(
                        "health check exceeded configured timeout"
                    )

                self._consecutive_failures = 0
                status = (
                    "DEGRADED"
                    if latency > self.degraded_latency_seconds
                    else "HEALTHY"
                )

                self._record.update({
                    "status": status,
                    "latency_seconds": latency,
                    "consecutive_failures": 0,
                    "last_checked_at": checked_at,
                    "last_error": None,
                    "details": details,
                })

                WORKER_HEALTH_CHECKS.labels(
                    self.worker_name, self.provider_name, "success"
                ).inc()

            except asyncio.CancelledError:
                raise
            except Exception as exc:
                latency = time.perf_counter() - started_at
                self._consecutive_failures += 1

                status = (
                    "UNHEALTHY"
                    if self._consecutive_failures >= self.failure_threshold
                    else "DEGRADED"
                )

                self._record.update({
                    "status": status,
                    "latency_seconds": latency,
                    "consecutive_failures": self._consecutive_failures,
                    "last_checked_at": checked_at,
                    "last_error": (
                        f"{type(exc).__name__}: health check timed out"
                        if isinstance(exc, TimeoutError)
                        else (
                            f"{type(exc).__name__}: "
                            f"{str(exc) or 'no error message provided'}"
                        )
                    )[:1000],
                    "details": None,
                })

                WORKER_HEALTH_CHECKS.labels(
                    self.worker_name, self.provider_name, "failure"
                ).inc()

            self._update_metrics()
            return self.snapshot()

    async def _run(self) -> None:
        while not self._stop_requested:
            await self.check_once()
            # A provider may suppress cancellation while finishing its check.
            # Do not start another interval or check after shutdown was requested.
            if self._stop_requested:
                return
            await asyncio.sleep(self.interval_seconds)

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_requested = False
        self._task = asyncio.create_task(
            self._run(),
            name=f"worker-health-{self.worker_name}",
        )

    async def stop(self) -> None:
        self._stop_requested = True
        task = self._task

        if task is None:
            return

        task.cancel()

        try:
            # asyncio.wait does not propagate caller cancellation to the monitored task.
            await asyncio.wait({task})

            try:
                await task
            except asyncio.CancelledError:
                # Expected task cancellation during shutdown.
                pass
        finally:
            # Preserve the task reference if stop() is cancelled before completion.
            if task.done() and self._task is task:
                self._task = None

    def snapshot(self) -> dict:
        return dict(self._record)
