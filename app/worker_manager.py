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

        # Coordena apenas o estado compartilhado do manager.
        self._lock = asyncio.Lock()
        self._condition = asyncio.Condition(self._lock)

        # Operações aceitas antes do início do shutdown.
        self._active_operations = 0

        # Exclusividade dos providers por identidade.
        self._reserved_providers: dict[int, InferenceProvider] = {}

        # Serializa operações de lifecycle do mesmo worker.
        self._worker_locks: dict[str, asyncio.Lock] = {}

        # Controla a barreira e a execução do shutdown.
        self._shutting_down = False
        self._shutdown_complete = False
        self._shutdown_lock = asyncio.Lock()

    async def _on_health_update(
        self,
        worker_id: str,
        snapshot: dict[str, Any],
    ) -> None:
        await self.orchestrator.set_health_status(
            worker_id,
            snapshot["status"],
        )

    async def _finish_operation(self) -> None:
        async with self._condition:
            self._active_operations -= 1
            self._condition.notify_all()

    async def register_worker(
        self,
        worker_id: str,
        provider: InferenceProvider,
        *,
        max_concurrency: int = 1,
        **runtime_options: Any,
    ) -> WorkerRuntime:
        async with self._condition:
            if self._shutting_down or self._shutdown_complete:
                raise RuntimeError(
                    "WorkerManager esta encerrando e nao aceita novos registros."
                )

            if worker_id in self._runtimes:
                raise ValueError(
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
            )

            self.orchestrator.registry.register(record)

            self._runtimes[worker_id] = runtime
            self._reserved_providers[provider_key] = provider

            worker_lock = asyncio.Lock()
            self._worker_locks[worker_id] = worker_lock

            self._active_operations += 1

        try:
            # Startup e cleanup protegidos pelo lock individual.
            async with worker_lock:
                try:
                    await runtime.start()

                except BaseException:
                    # Cleanup ocorre antes de liberar o lock individual.
                    try:
                        await runtime.stop()
                        await self.orchestrator.unregister_worker(worker_id)

                    except BaseException:
                        logger.exception(
                            "Falha na limpeza do worker '%s'. "
                            "Worker mantido registrado para recuperacao.",
                            worker_id,
                        )

                        try:
                            await self.orchestrator.set_health_status(
                                worker_id,
                                "UNHEALTHY",
                            )
                        except BaseException:
                            logger.exception(
                                "Falha ao marcar worker '%s' como UNHEALTHY.",
                                worker_id,
                            )

                    else:
                        async with self._condition:
                            if self._runtimes.get(worker_id) is runtime:
                                self._runtimes.pop(worker_id, None)
                                self._reserved_providers.pop(id(provider), None)
                                self._worker_locks.pop(worker_id, None)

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

    async def unregister_worker(self, worker_id: str) -> None:
        async with self._condition:
            if self._shutting_down or self._shutdown_complete:
                raise RuntimeError(
                    "WorkerManager esta encerrando e nao aceita "
                    "novas operacoes de remocao."
                )

            runtime = self.get_worker(worker_id)
            worker_lock = self._worker_locks[worker_id]
            self._active_operations += 1

        try:
            async with worker_lock:
                # Outra operacao pode ter removido o worker enquanto
                # esta operacao aguardava o lock individual.
                if self._runtimes.get(worker_id) is not runtime:
                    raise KeyError(
                        f"Worker '{worker_id}' nao encontrado."
                    )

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

                # Stop fora do lock global.
                await runtime.stop()

                await self.orchestrator.unregister_worker(worker_id)

                async with self._condition:
                    if self._runtimes.get(worker_id) is runtime:
                        self._runtimes.pop(worker_id, None)
                        self._reserved_providers.pop(
                            id(runtime.provider),
                            None,
                        )
                        self._worker_locks.pop(worker_id, None)

                logger.info("Worker '%s' removido.", worker_id)

        finally:
            await self._finish_operation()

    async def shutdown(self) -> None:
        # Impede execucoes concorrentes do proprio shutdown.
        async with self._shutdown_lock:
            completed = False

            try:
                async with self._condition:
                    if self._shutdown_complete:
                        completed = True
                        return

                    # Fecha a entrada antes de aguardar operacoes existentes.
                    self._shutting_down = True

                    await self._condition.wait_for(
                        lambda: self._active_operations == 0
                    )

                worker_ids = sorted(self._runtimes)

                if not worker_ids:
                    completed = True
                    self._shutdown_complete = True
                    logger.info("Todos os workers foram encerrados.")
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
                    runtime = self._runtimes.get(worker_id)

                    if runtime is None:
                        continue

                    worker_lock = self._worker_locks[worker_id]

                    try:
                        async with worker_lock:
                            await runtime.stop()

                            await self.orchestrator.unregister_worker(
                                worker_id
                            )

                            async with self._condition:
                                if self._runtimes.get(worker_id) is runtime:
                                    self._runtimes.pop(worker_id, None)
                                    self._reserved_providers.pop(
                                        id(runtime.provider),
                                        None,
                                    )
                                    self._worker_locks.pop(
                                        worker_id,
                                        None,
                                    )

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

                completed = True
                self._shutdown_complete = True

                logger.info("Todos os workers foram encerrados.")

            finally:
                async with self._condition:
                    if not completed:
                        # Permite uma nova tentativa de shutdown
                        # quando houve falha ou cancelamento.
                        self._shutting_down = False

                    self._condition.notify_all()
