from __future__ import annotations

import asyncio
import logging
from typing import Any

from prometheus_client import Counter, Gauge

from app.worker_discovery import WorkerDiscovery
from app.worker_manager import WorkerManager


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


class WorkerDiscoveryReconciler:
    """
    Reconcilia leases expirados com o ciclo de vida do WorkerManager.

    Workers expirados são primeiro isolados do roteamento. A remoção
    só acontece quando não existem requisições ativas e o provider
    consegue encerrar seus recursos.
    """

    def __init__(
        self,
        discovery: WorkerDiscovery,
        manager: WorkerManager,
        interval_seconds: float = 5.0,
    ) -> None:
        if (
            isinstance(interval_seconds, bool)
            or not isinstance(interval_seconds, (int, float))
            or interval_seconds <= 0
        ):
            raise ValueError("interval_seconds precisa ser maior que zero.")

        self.discovery = discovery
        self.manager = manager
        self.interval_seconds = float(interval_seconds)

        self._task: asyncio.Task | None = None
        self._stop_event: asyncio.Event | None = None
        self._reconcile_lock = asyncio.Lock()
        self._pending_discovery_cleanup: dict[str, str] = {}

    async def _remove_expired_worker(
        self,
        worker_id: str,
        generation: str,
    ) -> None:
        """Remove runtime e lease como uma opera??o protegida."""
        await self.manager.unregister_worker(worker_id)

        # Registra a fase concluída antes de tentar remover o lease.
        self._pending_discovery_cleanup[worker_id] = generation

        await self.discovery.unregister(worker_id, generation)

        self._pending_discovery_cleanup.pop(worker_id, None)

    async def reconcile_once(self) -> dict[str, Any]:
        """
        Processa leases expirados uma vez.

        A operação é idempotente: workers ainda ativos ou com falha
        de encerramento permanecem isolados para nova tentativa.
        """

        async with self._reconcile_lock:
            expired = await self.discovery.list_expired()

            removed = []
            draining = []
            failed = []

            for registration in expired:
                worker_id = registration["worker_id"]
                generation = registration["generation"]

                try:
                    pending_generation = (
                        self._pending_discovery_cleanup.get(worker_id)
                    )

                    if pending_generation is not None:
                        if pending_generation == generation:
                            # O runtime já foi encerrado. Repetimos somente
                            # a etapa de remoção do lease.
                            await self.discovery.unregister(
                                worker_id,
                                generation,
                            )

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

                        # Uma geração nova nunca herda a pendência antiga.
                        self._pending_discovery_cleanup.pop(
                            worker_id,
                            None,
                        )

                    runtime = self.manager.get_worker(worker_id)
                    record = self.manager.orchestrator.registry.get(
                        worker_id
                    )

                    # Primeiro bloqueia novas alocações.
                    await self.manager.orchestrator.set_health_status(
                        worker_id,
                        "UNHEALTHY",
                    )

                    if record.active_requests > 0:
                        draining.append(worker_id)
                        DISCOVERY_DRAINING_WORKERS.set(len(draining))
                        continue

                    # WorkerManager encerra o provider antes de removê-lo.
                    cleanup_task = asyncio.create_task(
                        self._remove_expired_worker(
                            worker_id,
                            generation,
                        ),
                        name=f"remove-expired-worker-{worker_id}",
                    )

                    try:
                        await asyncio.shield(cleanup_task)
                    except asyncio.CancelledError:
                        try:
                            await asyncio.shield(cleanup_task)
                        except Exception:
                            logger.exception(
                                "Falha na limpeza protegida do worker '%s'.",
                                worker_id,
                            )
                        raise

                    removed.append(worker_id)
                    DISCOVERY_REMOVED_WORKERS.inc()

                    logger.info(
                        "Worker remoto '%s' removido após expiração.",
                        worker_id,
                    )

                except KeyError:
                    # Registro de descoberta sem runtime correspondente:
                    # não removemos automaticamente, pois pode indicar
                    # inconsistência que precisa de investigação.
                    failed.append(worker_id)
                    DISCOVERY_CLEANUP_FAILURES.inc()
                    logger.exception(
                        "Worker '%s' possui registro sem runtime.",
                        worker_id,
                    )

                except Exception:
                    failed.append(worker_id)
                    DISCOVERY_CLEANUP_FAILURES.inc()
                    logger.exception(
                        "Falha ao reconciliar worker expirado '%s'.",
                        worker_id,
                    )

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
            except Exception:
                logger.exception(
                    "Falha inesperada no ciclo de reconciliação."
                )

            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=self.interval_seconds,
                )
            except asyncio.TimeoutError:
                continue

    async def start(self) -> None:
        """Inicia o ciclo periódico sem duplicar tarefas."""

        if self._task is not None and not self._task.done():
            return

        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(
            self._run(),
            name="worker-discovery-reconciler",
        )

    async def stop(self) -> None:
        """Encerra cooperativamente o ciclo de reconciliação."""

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
            raise RuntimeError(
                "WorkerDiscoveryReconciler não encerrou no tempo limite."
            )

        await task
        self._task = None
        self._stop_event = None
