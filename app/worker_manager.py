from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from app.worker_config import validate_token_capacity
from app.orchestration import InferenceOrchestrator, WorkerRecord
from app.model_registry import ModelDeployment, ModelRegistry
from app.providers.base import InferenceProvider
from app.worker_runtime import WorkerRuntime, WorkerRuntimeState

logger = logging.getLogger(__name__)


class WorkerRuntimeConflict(ValueError):
    pass


class WorkerManager:
    """Manages the worker lifecycle."""

    def __init__(
        self,
        orchestrator: InferenceOrchestrator,
        model_registry: ModelRegistry | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.model_registry = model_registry
        self._runtimes: dict[str, WorkerRuntime] = {}

        # Coordinate only shared Manager state.
        self._lock = asyncio.Lock()
        self._condition = asyncio.Condition(self._lock)

        # Operations accepted before shutdown started.
        self._active_operations = 0

        # Exclusive provider ownership by identity.
        self._reserved_providers: dict[int, InferenceProvider] = {}

        # Serialize lifecycle operations for the same worker.
        self._worker_locks: dict[str, asyncio.Lock] = {}
        self._stopping_workers: set[str] = set()

        # Control the shutdown barrier and execution.
        self._shutting_down = False
        self._shutdown_complete = False
        self._shutdown_lock = asyncio.Lock()

    async def _on_health_update(
        self,
        worker_id: str,
        snapshot: dict[str, Any],
    ) -> None:
        async with self._condition:
            runtime = self._runtimes.get(worker_id)

            if (
                runtime is None
                or worker_id in self._stopping_workers
                or runtime.state in {
                    WorkerRuntimeState.STOPPING,
                    WorkerRuntimeState.STOPPED,
                    WorkerRuntimeState.FAILED,
                }
            ):
                return

            await self.orchestrator.set_health_status(
                worker_id,
                snapshot["status"],
            )

    async def begin_worker_draining(
        self,
        worker_id: str,
        *,
        expected_runtime: WorkerRuntime | None = None,
    ) -> bool:
        """Isolates the expected runtime and blocks late health updates."""
        async with self._condition:
            if self._shutting_down or self._shutdown_complete:
                raise RuntimeError(
                    "WorkerManager esta encerrando e nao aceita "
                    "novas operacoes de drenagem."
                )

            runtime = self._runtimes.get(worker_id)
            if runtime is None:
                if expected_runtime is not None:
                    return False
                raise KeyError(
                    f"Worker '{worker_id}' nao encontrado."
                )

            if (
                expected_runtime is not None
                and runtime is not expected_runtime
            ):
                return False

            already_stopping = worker_id in self._stopping_workers
            self._stopping_workers.add(worker_id)

            try:
                await self.orchestrator.set_health_status(
                    worker_id,
                    "UNHEALTHY",
                )
            except BaseException:
                if not already_stopping:
                    self._stopping_workers.discard(worker_id)
                raise

            return True

    async def _finish_operation(self) -> None:
        async def finish() -> None:
            async with self._condition:
                self._active_operations -= 1
                self._condition.notify_all()

        cleanup_task = asyncio.create_task(finish())

        try:
            await asyncio.shield(cleanup_task)
        except asyncio.CancelledError:
            while not cleanup_task.done():
                try:
                    await asyncio.shield(cleanup_task)
                except asyncio.CancelledError:
                    continue

            cleanup_task.result()
            raise

    async def register_worker(
        self,
        worker_id: str,
        provider: InferenceProvider,
        *,
        max_concurrency: int = 1,
        token_capacity: int | None = None,
        model_deployments: tuple[ModelDeployment, ...] = (),
        on_provider_accepted: Callable[[WorkerRuntime], None] | None = None,
        require_initial_health: bool = False,
        **runtime_options: Any,
    ) -> WorkerRuntime:
        if not isinstance(provider, InferenceProvider):
            raise TypeError(
                "provider deve implementar InferenceProvider."
            )

        token_capacity = validate_token_capacity(token_capacity)

        model_registry = self.model_registry
        deployments = tuple(model_deployments)

        if deployments and model_registry is None:
            raise RuntimeError(
                "Model deployments exigem um ModelRegistry."
            )

        if any(
            not isinstance(item, ModelDeployment)
            for item in deployments
        ):
            raise TypeError(
                "model_deployments deve conter ModelDeployment."
            )

        if any(item.worker_id != worker_id for item in deployments):
            raise ValueError(
                "Todos os deployments devem pertencer ao worker informado."
            )

        async with self._condition:
            if self._shutting_down or self._shutdown_complete:
                raise RuntimeError(
                    "WorkerManager esta encerrando e nao aceita novos registros."
                )

            if worker_id in self._runtimes:
                raise WorkerRuntimeConflict(
                    f"Worker '{worker_id}' ja esta registrado."
                )

            provider_key = id(provider)
            existing_provider = self._reserved_providers.get(provider_key)

            if existing_provider is provider:
                raise ValueError(
                    "A mesma instancia de provider nao pode ser "
                    "compartilhada entre workers."
                )

            runtime = WorkerRuntime(
                worker_id=worker_id,
                provider=provider,
                max_concurrency=max_concurrency,
                on_health_update=self._on_health_update,
                **runtime_options,
            )

            record = WorkerRecord(
                worker_id=worker_id,
                provider=provider,
                max_concurrency=max_concurrency,
                health_status="UNKNOWN",
                token_capacity=token_capacity,
            )

            self.orchestrator.registry.register(record)

            self._runtimes[worker_id] = runtime
            self._reserved_providers[provider_key] = provider

            worker_lock = asyncio.Lock()
            self._worker_locks[worker_id] = worker_lock

            # Notify ownership transfer while state is protected.
            # If the callback fails, publication is rolled back before
            # releasing the condition, and provider ownership remains external.
            try:
                if on_provider_accepted is not None:
                    on_provider_accepted(runtime)
            except BaseException:
                self._runtimes.pop(worker_id, None)

                if self._reserved_providers.get(provider_key) is provider:
                    self._reserved_providers.pop(provider_key, None)

                self._worker_locks.pop(worker_id, None)
                self.orchestrator.registry.unregister(worker_id)
                raise

            self._active_operations += 1

        try:
            # Startup and cleanup are protected by the per-worker lock.
            async with worker_lock:
                try:
                    initial_health = await runtime.start()

                    if require_initial_health and (
                        initial_health.get('consecutive_failures') != 0
                        or initial_health.get('status') not in {'HEALTHY', 'DEGRADED'}
                    ):
                        raise RuntimeError('Worker initial health check failed.')

                    # Publish models only after healthy startup.
                    if deployments and model_registry is not None:
                        model_registry.register_deployments(
                            deployments
                        )

                except BaseException:
                    # Cleanup happens before releasing the per-worker lock.
                    try:
                        await runtime.stop()
                        await self.orchestrator.unregister_worker(worker_id)

                    except BaseException as log_exc:
                        logger.error(
                            "Falha na limpeza do worker '%s'. "
                            "Worker mantido registrado para recuperacao." " (%s)",
                            worker_id,
                            type(log_exc).__name__,
                        )

                        try:
                            await self.orchestrator.set_health_status(
                                worker_id,
                                "UNHEALTHY",
                            )
                        except BaseException as log_exc:
                            logger.error(
                                "Falha ao marcar worker '%s' como UNHEALTHY." " (%s)",
                                worker_id,
                                type(log_exc).__name__,
                            )

                    else:
                        await self._remove_worker_runtime(worker_id, runtime)

                    raise

            logger.info("Worker '%s' iniciado.", worker_id)
            return runtime
        finally:
            await self._finish_operation()

    def get_worker(self, worker_id: str) -> WorkerRuntime:
        try:
            return self._runtimes[worker_id]
        except KeyError:
            raise KeyError(
                f"Worker '{worker_id}' nao encontrado."
            ) from None

    def list_workers(self) -> tuple[WorkerRuntime, ...]:
        return tuple(
            self._runtimes[worker_id]
            for worker_id in sorted(self._runtimes)
        )

    async def snapshot(self) -> list[dict[str, Any]]:
        return await self.orchestrator.snapshot()

    async def _unregister_worker_records(
        self,
        worker_id: str,
    ) -> None:
        model_registry = self.model_registry
        removed_deployments = ()

        if model_registry is not None:
            removed_deployments = (
                model_registry.unregister_worker(worker_id)
            )

        try:
            await self.orchestrator.unregister_worker(worker_id)
        except BaseException:
            if removed_deployments and model_registry is not None:
                try:
                    self.orchestrator.registry.get(worker_id)
                except KeyError:
                    # Worker was already removed; do not restore orphaned deployments.
                    pass
                else:
                    try:
                        model_registry.register_deployments(
                            removed_deployments
                        )
                    except BaseException as log_exc:
                        logger.error(
                            "Failed to restore deployments for worker '%s' "
                            "after orchestration removal failure." " (%s)",
                            worker_id,
                            type(log_exc).__name__,
                        )
            raise

    async def _remove_worker_runtime(
        self,
        worker_id: str,
        runtime: WorkerRuntime,
    ) -> None:
        async def remove_maps() -> None:
            async with self._condition:
                if self._runtimes.get(worker_id) is runtime:
                    self._runtimes.pop(worker_id, None)
                    self._reserved_providers.pop(
                        id(runtime.provider),
                        None,
                    )
                    self._worker_locks.pop(worker_id, None)
                    self._stopping_workers.discard(worker_id)

        cleanup_task = asyncio.create_task(remove_maps())

        try:
            await asyncio.shield(cleanup_task)
        except asyncio.CancelledError:
            # Finish shielded cleanup before propagating cancellation.
            while not cleanup_task.done():
                try:
                    await asyncio.shield(cleanup_task)
                except asyncio.CancelledError:
                    continue

            cleanup_task.result()
            raise

    async def unregister_worker(
        self,
        worker_id: str,
        *,
        expected_runtime: WorkerRuntime | None = None,
    ) -> bool:
        async with self._condition:
            if self._shutting_down or self._shutdown_complete:
                raise RuntimeError(
                    "WorkerManager esta encerrando e nao aceita "
                    "novas operacoes de remocao."
                )

            try:
                runtime = self.get_worker(worker_id)
            except KeyError:
                if expected_runtime is not None:
                    return False
                raise

            if (
                expected_runtime is not None
                and runtime is not expected_runtime
            ):
                return False

            worker_lock = self._worker_locks[worker_id]
            self._active_operations += 1

        try:
            async with worker_lock:

                if self._runtimes.get(worker_id) is not runtime:
                    if expected_runtime is not None:
                        return False

                    raise KeyError(
                        f"Worker '{worker_id}' nao encontrado."
                    )

                record = self.orchestrator.registry.get(worker_id)
                previous_health = record.health_status

                async with self._condition:
                    already_stopping = (
                        worker_id in self._stopping_workers
                    )
                    self._stopping_workers.add(worker_id)

                    try:
                        await self.orchestrator.set_health_status(
                            worker_id,
                            "UNHEALTHY",
                        )
                    except BaseException:
                        if not already_stopping:
                            self._stopping_workers.discard(worker_id)
                        raise

                    if record.active_requests > 0 and not already_stopping:
                        try:
                            await self.orchestrator.set_health_status(
                                worker_id,
                                previous_health,
                            )
                        finally:
                            self._stopping_workers.discard(worker_id)

                if record.active_requests > 0:
                    raise RuntimeError(
                        f"Worker '{worker_id}' possui "
                        f"{record.active_requests} requisicao(oes) ativa(s)."
                    )


                await runtime.stop()

                try:
                    await self._unregister_worker_records(worker_id)
                except BaseException:
                    try:
                        self.orchestrator.registry.get(worker_id)
                    except KeyError:
                        await self._remove_worker_runtime(
                            worker_id,
                            runtime,
                        )
                    raise

                await self._remove_worker_runtime(worker_id, runtime)

                logger.info("Worker '%s' removido.", worker_id)
                return True

        finally:
            await self._finish_operation()

    async def shutdown(self) -> None:
        # Prevent concurrent shutdown execution.
        async with self._shutdown_lock:
            completed = False

            try:
                async with self._condition:
                    if self._shutdown_complete:
                        completed = True
                        return

                    # Block new operations before awaiting existing ones.
                    self._shutting_down = True

                    await self._condition.wait_for(
                        lambda: self._active_operations == 0
                    )

                worker_ids = sorted(self._runtimes)

                # Remove runtimes left behind by a previous partial removal.
                orphaned_worker_ids = []

                for worker_id in worker_ids:
                    try:
                        self.orchestrator.registry.get(worker_id)
                    except KeyError:
                        orphaned_worker_ids.append(worker_id)

                for worker_id in orphaned_worker_ids:
                    runtime = self._runtimes.get(worker_id)

                    if runtime is None:
                        continue

                    await runtime.stop()
                    await self._remove_worker_runtime(
                        worker_id,
                        runtime,
                    )

                worker_ids = sorted(self._runtimes)

                if not worker_ids:
                    completed = True
                    self._shutdown_complete = True
                    logger.info("Todos os workers foram encerrados.")
                    return

                # The barrier and snapshot are atomic with respect
                # to health update callbacks.
                async with self._condition:
                    self._stopping_workers.update(worker_ids)

                    previous_health = {
                        worker_id: self.orchestrator.registry.get(
                            worker_id
                        ).health_status
                        for worker_id in worker_ids
                    }

                # Block new allocations before checking active requests.
                marked_unhealthy = []

                try:
                    for worker_id in worker_ids:
                        await self.orchestrator.set_health_status(
                            worker_id,
                            "UNHEALTHY",
                        )
                        marked_unhealthy.append(worker_id)

                except BaseException:
                    async def rollback_shutdown_preparation():
                        # Unchanged workers may receive health updates again.
                        resumable_workers = (
                            set(worker_ids) - set(marked_unhealthy)
                        )

                        # Roll back only workers whose update completed.
                        for worker_id in reversed(marked_unhealthy):
                            try:
                                await self.orchestrator.set_health_status(
                                    worker_id,
                                    previous_health[worker_id],
                                )
                            except Exception as log_exc:
                                logger.error(
                                    "Falha ao restaurar saude do worker '%s' "
                                    "apos falha na preparacao do shutdown." " (%s)",
                                    worker_id,
                                    type(log_exc).__name__,
                                )
                            else:
                                resumable_workers.add(worker_id)

                        async with self._condition:
                            self._stopping_workers.difference_update(
                                resumable_workers
                            )

                    rollback_task = asyncio.create_task(
                        rollback_shutdown_preparation()
                    )

                    try:
                        await asyncio.shield(rollback_task)
                    except asyncio.CancelledError:
                        # Rollback must finish before propagating
                        # shutdown cancellation.
                        while not rollback_task.done():
                            try:
                                await asyncio.shield(rollback_task)
                            except asyncio.CancelledError:
                                continue

                        rollback_task.result()
                        raise

                    raise

                active_workers = [
                    worker_id
                    for worker_id in worker_ids
                    if self.orchestrator.registry.get(
                        worker_id
                    ).active_requests > 0
                ]

                if active_workers:
                    async def restore_health_and_release_barrier():
                        resumable_workers = set()
                        restoration_failures = []

                        for worker_id in worker_ids:
                            try:
                                await self.orchestrator.set_health_status(
                                    worker_id,
                                    previous_health[worker_id],
                                )
                            except Exception as log_exc:
                                restoration_failures.append(worker_id)
                                logger.error(
                                    "Falha ao restaurar saude do worker '%s' "
                                    "apos shutdown com requisicoes ativas." " (%s)",
                                    worker_id,
                                    type(log_exc).__name__,
                                )
                            else:
                                resumable_workers.add(worker_id)

                        async with self._condition:
                            self._stopping_workers.difference_update(
                                resumable_workers
                            )

                        return restoration_failures

                    restoration_task = asyncio.create_task(
                        restore_health_and_release_barrier()
                    )

                    try:
                        restoration_failures = await asyncio.shield(
                            restoration_task
                        )
                    except asyncio.CancelledError:
                        # Finish restoration and release the barriers
                        # before propagating cancellation.
                        while not restoration_task.done():
                            try:
                                await asyncio.shield(restoration_task)
                            except asyncio.CancelledError:
                                continue

                        restoration_task.result()
                        raise

                    if restoration_failures:
                        raise RuntimeError(
                            "Falha ao restaurar a saude dos workers: "
                            + ", ".join(restoration_failures)
                        )

                    raise RuntimeError(
                        "Shutdown cancelado: existem requisicoes ativas "
                        "nos workers: " + ", ".join(active_workers)
                    )

                failures = []

                for worker_id in worker_ids:
                    runtime = self._runtimes.get(worker_id)

                    if runtime is None:
                        continue

                    worker_lock = self._worker_locks[worker_id]

                    try:
                        async with worker_lock:
                            await runtime.stop()

                            # Keep the worker registered if deployment
                            # removal fails, allowing a later retry.
                            try:
                                await self._unregister_worker_records(
                                    worker_id
                                )
                            except BaseException as exc:
                                try:
                                    self.orchestrator.registry.get(worker_id)
                                except KeyError:
                                    await self._remove_worker_runtime(
                                        worker_id,
                                        runtime,
                                    )

                                    if not isinstance(exc, Exception):
                                        raise exc

                                    logger.warning(
                                        "Worker '%s' ja removido da "
                                        "orquestracao; runtime reconciliado.",
                                        worker_id,
                                    )
                                else:
                                    raise
                            else:
                                await self._remove_worker_runtime(
                                    worker_id,
                                    runtime,
                                )

                    except Exception as log_exc:
                        failures.append(worker_id)
                        logger.error(
                            "Falha ao encerrar worker '%s'." " (%s)",
                            worker_id,
                            type(log_exc).__name__,
                        )

                if failures:
                    raise RuntimeError(
                        "Falha ao encerrar os seguintes workers: "
                        + ", ".join(failures)
                    )

                completed = True
                self._shutdown_complete = True

                logger.info("Todos os workers foram encerrados.")

            finally:
                async def finish_shutdown() -> None:
                    async with self._condition:
                        if not completed:
                            # Allow shutdown to be retried after failure or cancellation.
                            self._shutting_down = False

                        self._condition.notify_all()

                cleanup_task = asyncio.create_task(finish_shutdown())

                try:
                    await asyncio.shield(cleanup_task)
                except asyncio.CancelledError:
                    while not cleanup_task.done():
                        try:
                            await asyncio.shield(cleanup_task)
                        except asyncio.CancelledError:
                            continue

                    cleanup_task.result()
                    raise
