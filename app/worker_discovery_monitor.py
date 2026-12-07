from __future__ import annotations

import asyncio
import logging
import math
from typing import Any

from prometheus_client import Counter, Gauge

from app.worker_discovery import (
    WorkerDiscovery,
    WorkerGenerationMismatch,
    WorkerNotRegistered,
)
from app.worker_manager import WorkerManager
from app.dynamic_worker_registrar import DynamicWorkerRegistrar
from app.worker_runtime import WorkerRuntime


logger = logging.getLogger(__name__)

DISCOVERY_EXPIRED_WORKERS = Counter(
    "arcspot_discovery_expired_workers_total",
    "Workers identificados com leases expirados",
)

DISCOVERY_REMOVED_WORKERS = Counter(
    "arcspot_discovery_removed_workers_total",
    "Workers removidos após expiração e encerramento seguro",
)

DISCOVERY_DRAINING_WORKERS = Gauge(
    "arcspot_discovery_draining_workers",
    "Workers expirados aguardando a conclusão de requisições ativas",
)

DISCOVERY_CLEANUP_FAILURES = Counter(
    "arcspot_discovery_cleanup_failures_total",
    "Falhas durante a remoção de workers expirados",
)


class ReconcilerStopTimeoutError(RuntimeError):
    """The Reconciler did not stop within the allotted time."""


class WorkerDiscoveryReconciler:
    """
    Reconciles expired leases with the WorkerManager lifecycle.

    Expired workers are first isolated from routing. Removal
    happens only when there are no active requests and the provider
    can close its resources.
    """

    def __init__(
        self,
        discovery: WorkerDiscovery,
        manager: WorkerManager,
        interval_seconds: float = 5.0,
        registrar: DynamicWorkerRegistrar | None = None,
    ) -> None:
        if (
            isinstance(interval_seconds, bool)
            or not isinstance(interval_seconds, (int, float))
        ):
            raise ValueError("interval_seconds precisa ser um numero finito maior que zero.")

        try:
            interval_is_finite = math.isfinite(interval_seconds)
        except OverflowError:
            interval_is_finite = False

        if not interval_is_finite or interval_seconds <= 0:
            raise ValueError("interval_seconds precisa ser um numero finito maior que zero.")

        self.discovery = discovery
        self.manager = manager
        self.registrar = registrar
        self.interval_seconds = float(interval_seconds)

        self._task: asyncio.Task | None = None
        self._stop_event: asyncio.Event | None = None
        self._reconcile_lock = asyncio.Lock()
        self._pending_discovery_cleanup: dict[str, str] = {}
        self._pending_admin_revocations: dict[str, tuple[str, WorkerRuntime]] = {}

    async def _remove_expired_worker(
        self,
        worker_id: str,
        generation: str,
        runtime: WorkerRuntime,
    ) -> bool:
        """Removes the correct runtime, then the expected lease."""
        try:
            current_registration = await self.discovery.get(worker_id)
        except WorkerNotRegistered:
            return False

        if (
            current_registration["generation"] != generation
            or not current_registration["expired"]
        ):
            return False

        registrar = self.registrar
        dynamic_registration = None

        if registrar is not None:
            if await registrar.is_registering(worker_id):
                return False

            try:
                dynamic_registration = (
                    await registrar.get_registration(worker_id)
                )
            except KeyError:
                dynamic_registration = None

        if registrar is not None and dynamic_registration is not None:
            if dynamic_registration.generation != generation:
                return False

            removed = await registrar.unregister_runtime(
                worker_id,
                expected_generation=generation,
                expected_runtime=runtime,
            )
        else:
            removed = await self.manager.unregister_worker(
                worker_id,
                expected_runtime=runtime,
            )

        if not removed:
            return False

        # The runtime has stopped. The lease can now be removed.
        self._pending_discovery_cleanup[worker_id] = generation

        await self.discovery.unregister(worker_id, generation)

        self._pending_discovery_cleanup.pop(worker_id, None)
        return True

    def track_admin_revocation(self, worker_id: str, generation: str, runtime: WorkerRuntime) -> None:
        self._pending_admin_revocations[worker_id] = (generation, runtime)

    def _forget_admin_revocation(self, worker_id: str, generation: str, runtime: WorkerRuntime) -> None:
        current = self._pending_admin_revocations.get(worker_id)
        if current is not None and current[0] == generation and current[1] is runtime:
            self._pending_admin_revocations.pop(worker_id, None)

    async def _retry_admin_revocations(self) -> None:
        for worker_id, (generation, runtime) in tuple(self._pending_admin_revocations.items()):
            try:
                lease = await self.discovery.get(worker_id)
                if lease['generation'] != generation:
                    self._forget_admin_revocation(worker_id, generation, runtime)
                    continue
                current_runtime = self.manager.get_worker(worker_id)
                if current_runtime is not runtime:
                    self._forget_admin_revocation(worker_id, generation, runtime)
                    continue
                if not lease['expired']:
                    await self.discovery.revoke(worker_id, generation)
            except (WorkerNotRegistered, WorkerGenerationMismatch):
                self._forget_admin_revocation(worker_id, generation, runtime)
            except Exception as exc:
                logger.error("Administrative revocation retry failed for %s: %s.", worker_id, type(exc).__name__)
            else:
                self._forget_admin_revocation(worker_id, generation, runtime)

    async def reconcile_once(self) -> dict[str, Any]:
        """
        Processes expired leases once.

        The operation is idempotent: workers still active or with failed
        shutdown remain isolated for a later retry.
        """

        async with self._reconcile_lock:
            await self._retry_admin_revocations()
            expired = await self.discovery.list_expired()

            # Discard stale pending entries even when the new lease
            # is still active and does not appear in list_expired().
            stale_pending_generations = {}
            for pending_worker_id, pending_generation in tuple(
                self._pending_discovery_cleanup.items()
            ):
                try:
                    current = await self.discovery.get(
                        pending_worker_id
                    )
                except WorkerNotRegistered:
                    self._pending_discovery_cleanup.pop(
                        pending_worker_id,
                        None,
                    )
                    stale_pending_generations[pending_worker_id] = (
                        pending_generation
                    )
                    continue
                except Exception:
                    # Keep the pending entry for a later retry.
                    continue

                if current["generation"] != pending_generation:
                    self._pending_discovery_cleanup.pop(
                        pending_worker_id,
                        None,
                    )
                    stale_pending_generations[pending_worker_id] = (
                        pending_generation
                    )

            removed = []
            draining = []
            failed = []

            for registration in expired:
                worker_id = registration["worker_id"]
                generation = registration["generation"]

                try:
                    stale_generation = stale_pending_generations.get(
                        worker_id
                    )
                    if stale_generation == generation:
                        continue

                    pending_generation = (
                        self._pending_discovery_cleanup.get(worker_id)
                    )

                    if pending_generation is not None:
                        if pending_generation == generation:
                            # The runtime has already stopped. Retry only
                            # the lease removal step.
                            try:
                                await self.discovery.unregister(
                                    worker_id,
                                    generation,
                                )
                            except (
                                WorkerNotRegistered,
                                WorkerGenerationMismatch,
                            ):
                                # The old lease is already gone or has been
                                # replaced. Never touch the new one.
                                self._pending_discovery_cleanup.pop(
                                    worker_id,
                                    None,
                                )
                                continue

                            self._pending_discovery_cleanup.pop(
                                worker_id,
                                None,
                            )

                            removed.append(worker_id)
                            DISCOVERY_REMOVED_WORKERS.inc()

                            logger.info(
                                "Lease residual do worker '%s' removido "
                                "após recuperação de cleanup.",
                                worker_id,
                            )
                            continue

                        # A new generation never inherits an old pending entry.
                        self._pending_discovery_cleanup.pop(
                            worker_id,
                            None,
                        )

                    # Do not reconcile a worker while the Registrar
                    # is still coordinating its startup.
                    if (
                        self.registrar is not None
                        and await self.registrar.is_registering(worker_id)
                    ):
                        continue

                    # If dynamic cache exists, the generation must match.
                    if self.registrar is not None:
                        try:
                            dynamic_registration = (
                                await self.registrar.get_registration(worker_id)
                            )
                        except KeyError:
                            dynamic_registration = None
                        else:
                            if dynamic_registration.generation != generation:
                                continue

                    try:
                        runtime = self.manager.get_worker(worker_id)
                    except KeyError:
                        recovered = False

                        if self.registrar is not None:
                            recovered = (
                                await self.registrar.recover_orphaned_registration(
                                    worker_id,
                                    expected_generation=generation,
                                )
                            )

                        if not recovered:
                            raise

                        # The runtime and Orchestrator registration no longer exist.
                        # Keep the pending entry if lease removal fails.
                        self._pending_discovery_cleanup[worker_id] = generation
                        await self.discovery.unregister(worker_id, generation)
                        self._pending_discovery_cleanup.pop(worker_id, None)

                        removed.append(worker_id)
                        DISCOVERY_REMOVED_WORKERS.inc()

                        logger.info(
                            "Worker remoto '%s' recuperado apos remocao parcial.",
                            worker_id,
                        )
                        continue

                    # Confirm that the lease still has the same generation.
                    try:
                        current_registration = await self.discovery.get(
                            worker_id
                        )
                    except WorkerNotRegistered:
                        continue

                    if (
                        current_registration["generation"] != generation
                        or not current_registration["expired"]
                    ):
                        continue

                    # Identity is validated under the Manager lock.
                    draining_started = await self.manager.begin_worker_draining(
                        worker_id,
                        expected_runtime=runtime,
                    )
                    if not draining_started:
                        continue

                    record = self.manager.orchestrator.registry.get(
                        worker_id
                    )


                    if record.active_requests > 0:
                        draining.append(worker_id)
                        DISCOVERY_DRAINING_WORKERS.set(len(draining))
                        continue

                    # WorkerManager closes the provider before removing it.
                    cleanup_task = asyncio.create_task(
                        self._remove_expired_worker(
                            worker_id,
                            generation,
                            runtime,
                        ),
                        name=f"remove-expired-worker-{worker_id}",
                    )

                    try:
                        await asyncio.shield(cleanup_task)
                    except asyncio.CancelledError:
                        while not cleanup_task.done():
                            try:
                                await asyncio.shield(cleanup_task)
                            except asyncio.CancelledError:
                                continue
                            except Exception:
                                break

                        try:
                            cleanup_task.result()
                        except Exception as exc:
                            logger.error(
                                "Falha na limpeza protegida do worker '%s': %s.",
                                worker_id,
                                type(exc).__name__,
                            )
                        raise

                    if not cleanup_task.result():
                        continue

                    removed.append(worker_id)
                    DISCOVERY_REMOVED_WORKERS.inc()

                    logger.info(
                        "Worker remoto '%s' removido após expiração.",
                        worker_id,
                    )

                except KeyError:
                    # Discovery registration without a matching runtime:
                    # do not remove it automatically, as it may indicate
                    # an inconsistency that requires investigation.
                    failed.append(worker_id)
                    DISCOVERY_CLEANUP_FAILURES.inc()
                    logger.error("Worker '%s' possui registro sem runtime: KeyError.", worker_id)

                except Exception as exc:
                    failed.append(worker_id)
                    DISCOVERY_CLEANUP_FAILURES.inc()
                    logger.error("Falha ao reconciliar worker expirado '%s': %s.", worker_id, type(exc).__name__)

                finally:
                    DISCOVERY_EXPIRED_WORKERS.inc()

            DISCOVERY_DRAINING_WORKERS.set(len(draining))

            return {
                "expired": len(expired),
                "removed": removed,
                "draining": draining,
                "failed": failed,
            }

    async def _run(self) -> None:
        if self._stop_event is None:
            return

        while not self._stop_event.is_set():
            try:
                await self.reconcile_once()
            except Exception as exc:
                logger.error("Falha inesperada no ciclo de reconciliação: %s.", type(exc).__name__)

            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=self.interval_seconds,
                )
            except asyncio.TimeoutError:
                continue

    async def start(self) -> None:
        """Starts the periodic loop without duplicating tasks."""

        if self._task is not None and not self._task.done():
            return

        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(
            self._run(),
            name="worker-discovery-reconciler",
        )

    async def stop(self) -> None:
        """Cooperatively stops the reconciliation loop."""

        task = self._task

        if task is None:
            return

        if self._stop_event is not None:
            self._stop_event.set()

        done, _ = await asyncio.wait(
            {task},
            timeout=self.interval_seconds + 10.0,
        )

        if not done:
            raise ReconcilerStopTimeoutError(
                "WorkerDiscoveryReconciler não encerrou no tempo limite."
            )

        try:
            await task
        finally:
            if self._task is task:
                self._task = None
                self._stop_event = None
