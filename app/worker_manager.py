from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.orchestration import InferenceOrchestrator, WorkerRecord
from app.providers.base import InferenceProvider
from app.worker_runtime import WorkerRuntime

logger = logging.getLogger(__name__)


class WorkerManager:
    """Gerencia o ciclo de vida dos workers."""

    def __init__(self, orchestrator: InferenceOrchestrator) -> None:
        self.orchestrator = orchestrator
        self._runtimes: dict[str, WorkerRuntime] = {}
        self._lock = asyncio.Lock()

    async def _on_health_update(
        self,
        worker_id: str,
        snapshot: dict[str, Any],
    ) -> None:
        await self.orchestrator.set_health_status(
            worker_id,
            snapshot["status"],
        )

    async def register_worker(
        self,
        worker_id: str,
        provider: InferenceProvider,
        *,
        max_concurrency: int = 1,
        **runtime_options: Any,
    ) -> WorkerRuntime:
        async with self._lock:
            if worker_id in self._runtimes:
                raise ValueError(
                    f"Worker '{worker_id}' ja esta registrado."
                )

            if any(
                runtime.provider is provider
                for runtime in self._runtimes.values()
            ):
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
            )

            self.orchestrator.registry.register(record)
            self._runtimes[worker_id] = runtime

            try:
                await runtime.start()
            except BaseException:
                try:
                    await runtime.stop()
                except BaseException:
                    logger.exception(
                        "Falha na limpeza do worker '%s'. "
                        "Worker mantido registrado para recuperacao.",
                        worker_id,
                    )
                    await self.orchestrator.set_health_status(
                        worker_id,
                        "UNHEALTHY",
                    )
                else:
                    await self.orchestrator.unregister_worker(worker_id)
                    self._runtimes.pop(worker_id, None)

                raise

            logger.info("Worker '%s' iniciado.", worker_id)
            return runtime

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

    async def unregister_worker(self, worker_id: str) -> None:
        async with self._lock:
            runtime = self.get_worker(worker_id)
            record = self.orchestrator.registry.get(worker_id)
            previous_health = record.health_status

            await self.orchestrator.set_health_status(
                worker_id,
                "UNHEALTHY",
            )

            if record.active_requests > 0:
                await self.orchestrator.set_health_status(
                    worker_id,
                    previous_health,
                )
                raise RuntimeError(
                    f"Worker '{worker_id}' possui "
                    f"{record.active_requests} requisicao(oes) ativa(s)."
                )

            # Se stop falhar, o worker permanece registrado e indisponivel.
            await runtime.stop()

            await self.orchestrator.unregister_worker(worker_id)
            self._runtimes.pop(worker_id)

            logger.info("Worker '%s' removido.", worker_id)

    async def shutdown(self) -> None:
        async with self._lock:
            worker_ids = sorted(self._runtimes)

            if not worker_ids:
                return

            previous_health = {
                worker_id: self.orchestrator.registry.get(
                    worker_id
                ).health_status
                for worker_id in worker_ids
            }

            # Bloqueia novas alocacoes antes de verificar requisicoes.
            for worker_id in worker_ids:
                await self.orchestrator.set_health_status(
                    worker_id,
                    "UNHEALTHY",
                )

            active_workers = [
                worker_id
                for worker_id in worker_ids
                if self.orchestrator.registry.get(
                    worker_id
                ).active_requests > 0
            ]

            if active_workers:
                for worker_id in worker_ids:
                    await self.orchestrator.set_health_status(
                        worker_id,
                        previous_health[worker_id],
                    )

                raise RuntimeError(
                    "Shutdown cancelado: existem requisicoes ativas "
                    "nos workers: " + ", ".join(active_workers)
                )

            failures = []

            for worker_id in worker_ids:
                runtime = self._runtimes[worker_id]

                try:
                    await runtime.stop()
                    await self.orchestrator.unregister_worker(worker_id)
                    self._runtimes.pop(worker_id)
                except Exception:
                    failures.append(worker_id)
                    logger.exception(
                        "Falha ao encerrar worker '%s'.",
                        worker_id,
                    )

            if failures:
                raise RuntimeError(
                    "Falha ao encerrar os seguintes workers: "
                    + ", ".join(failures)
                )

            logger.info("Todos os workers foram encerrados.")
