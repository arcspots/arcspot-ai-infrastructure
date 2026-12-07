from __future__ import annotations

import asyncio
import inspect
import logging
from enum import Enum
from typing import Any, Awaitable, Callable

from app.circuit_breaker import CircuitBreaker
from app.providers.base import InferenceProvider
from app.worker_health import WorkerHealthMonitor


logger = logging.getLogger(__name__)

HealthUpdateCallback = Callable[
    [str, dict[str, Any]],
    Awaitable[None] | None,
]


class WorkerRuntimeState(str, Enum):
    CREATED = "CREATED"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    FAILED = "FAILED"


class WorkerRuntime:
    """Manages worker resources and lifecycle."""

    def __init__(
        self,
        worker_id: str,
        provider: InferenceProvider,
        max_concurrency: int = 1,
        health_interval_seconds: float = 10.0,
        health_timeout_seconds: float = 3.0,
        health_failure_threshold: int = 3,
        degraded_latency_seconds: float = 1.5,
        circuit_failure_threshold: int = 5,
        circuit_recovery_seconds: float = 30.0,
        on_health_update: HealthUpdateCallback | None = None,
    ) -> None:
        if not worker_id or not worker_id.strip():
            raise ValueError("worker_id não pode ser vazio.")

        if (
            isinstance(max_concurrency, bool)
            or not isinstance(max_concurrency, int)
            or max_concurrency < 1
        ):
            raise ValueError(
                "max_concurrency precisa ser um inteiro >= 1."
            )

        self.worker_id = worker_id
        self.provider = provider
        self.max_concurrency = max_concurrency
        self.on_health_update = on_health_update

        provider_name = str(getattr(provider, "name", "unknown"))

        self.health_monitor = WorkerHealthMonitor(
            provider=provider,
            interval_seconds=health_interval_seconds,
            timeout_seconds=health_timeout_seconds,
            failure_threshold=health_failure_threshold,
            degraded_latency_seconds=degraded_latency_seconds,
            worker_name=worker_id,
        )

        # The unique identifier prevents circuit breakers
        # from different workers from sharing the same metrics.
        self.circuit_breaker = CircuitBreaker(
            provider=f"{worker_id}:{provider_name}",
            failure_threshold=circuit_failure_threshold,
            recovery_timeout_seconds=circuit_recovery_seconds,
        )

        self._state = WorkerRuntimeState.CREATED
        self._health_snapshot = self.health_monitor.snapshot()
        self._health_task: asyncio.Task | None = None
        self._stop_event: asyncio.Event | None = None
        self._lifecycle_lock = asyncio.Lock()
        self._provider_closed = False
        self._provider_close_task: asyncio.Task[None] | None = None

    @staticmethod
    def _consume_provider_close_result(task: asyncio.Task[None]) -> None:
        # Avoid "Task exception was never retrieved" if the caller was
        # cancelled and the operation fails before another stop() call.
        if not task.cancelled():
            task.exception()

    @property
    def state(self) -> WorkerRuntimeState:
        return self._state

    @property
    def health_status(self) -> str:
        return str(self._health_snapshot["status"])

    @property
    def health_snapshot(self) -> dict[str, Any]:
        return dict(self._health_snapshot)

    async def _notify_health_update(
        self,
        snapshot: dict[str, Any],
    ) -> None:
        if self.on_health_update is None:
            return

        try:
            result = self.on_health_update(self.worker_id, snapshot)

            if inspect.isawaitable(result):
                await result

        except Exception as exc:
            logger.error(
                "Worker health notification failed for %s: %s.",
                self.worker_id,
                type(exc).__name__,
            )

    async def _run_health_monitor(
        self,
        ready: asyncio.Future,
        stop_event: asyncio.Event,
    ) -> None:
        while not stop_event.is_set():
            try:
                snapshot = await self.health_monitor.check_once()
            except Exception as exc:
                if not ready.done():
                    ready.set_exception(exc)
                raise

            self._health_snapshot = snapshot

            await self._notify_health_update(snapshot)

            if not ready.done():
                ready.set_result(snapshot)

            # Wait for the next check or the shutdown signal.
            # The Event allows stopping the monitor without forced cancellation.
            try:
                await asyncio.wait_for(
                    stop_event.wait(),
                    timeout=self.health_monitor.interval_seconds,
                )
            except asyncio.TimeoutError:
                continue

    async def start(self) -> dict[str, Any]:
        """Starts the monitor and awaits the first health check."""

        async with self._lifecycle_lock:
            if self._state == WorkerRuntimeState.RUNNING:
                return self.health_snapshot

            if self._state != WorkerRuntimeState.CREATED:
                raise RuntimeError(
                    f"Worker {self.worker_id!r} não pode iniciar "
                    f"no estado {self._state.value}."
                )

            self._state = WorkerRuntimeState.STARTING

            loop = asyncio.get_running_loop()
            ready = loop.create_future()
            self._stop_event = asyncio.Event()

            self._health_task = asyncio.create_task(
                self._run_health_monitor(ready, self._stop_event),
                name=f"worker-runtime-{self.worker_id}",
            )

            try:
                snapshot = await asyncio.wait_for(
                    asyncio.shield(ready),
                    timeout=self.health_monitor.timeout_seconds + 2.0,
                )
            except BaseException:
                task = self._health_task

                try:
                    if self._stop_event is not None:
                        self._stop_event.set()

                    if task is not None:
                        done, _ = await asyncio.wait(
                            {task},
                            timeout=self.health_monitor.timeout_seconds + 5.0,
                        )

                        if done:
                            try:
                                await task
                            except BaseException:
                                # Preserve the original start() exception.
                                pass
                            finally:
                                # Release the reference only after the task has finished.
                                if self._health_task is task:
                                    self._health_task = None
                finally:
                    self._state = WorkerRuntimeState.FAILED

                raise

            self._state = WorkerRuntimeState.RUNNING
            return snapshot

    async def stop(self) -> None:
        """Stops the monitor and closes provider resources."""

        async with self._lifecycle_lock:
            if self._state == WorkerRuntimeState.STOPPED:
                return

            self._state = WorkerRuntimeState.STOPPING

            # Keep the reference until the monitor is confirmed to have stopped.
            task = self._health_task

            if self._stop_event is not None:
                self._stop_event.set()

            if task is not None:
                done, _ = await asyncio.wait(
                    {task},
                    timeout=self.health_monitor.timeout_seconds + 5.0,
                )

                if not done:
                    self._state = WorkerRuntimeState.FAILED
                    raise RuntimeError(
                        f"Worker {self.worker_id!r} não encerrou "
                        "o monitor dentro do tempo limite."
                    )

                try:
                    await task
                except BaseException:
                    # The task has finished; its reference is no longer needed.
                    if task.done():
                        self._health_task = None

                    self._state = WorkerRuntimeState.FAILED
                    raise

                self._health_task = None

            if not self._provider_closed:
                close_task = self._provider_close_task

                if close_task is None:
                    close_task = asyncio.create_task(
                        self.provider.aclose(),
                        name=f"worker-provider-close-{self.worker_id}",
                    )
                    close_task.add_done_callback(
                        self._consume_provider_close_result
                    )
                    self._provider_close_task = close_task

                try:
                    await asyncio.shield(close_task)
                except asyncio.CancelledError:
                    # Caller cancellation must not cancel provider cleanup.
                    if close_task.cancelled():
                        self._provider_close_task = None
                        self._state = WorkerRuntimeState.FAILED
                    raise
                except BaseException:
                    # Provider cleanup failed; a later stop() call may retry.
                    # Retry closing the provider.
                    self._provider_close_task = None
                    self._state = WorkerRuntimeState.FAILED
                    raise

                self._provider_closed = True
                self._provider_close_task = None

            self.health_monitor.remove_metrics()
            self._state = WorkerRuntimeState.STOPPED
