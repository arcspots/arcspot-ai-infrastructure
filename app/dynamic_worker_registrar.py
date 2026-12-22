import asyncio
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from app.model_registry import ModelCapabilities, ModelDeployment
from app.providers.registry import ProviderRegistry, provider_registry
from app.worker_config import (
    validate_runtime_options,
    validate_token_capacity,
)
from app.worker_runtime import WorkerRuntime
from app.worker_discovery import (
    WorkerDiscovery,
    WorkerGenerationMismatch,
    WorkerLeaseExpired,
    WorkerNotRegistered,
)


class DynamicWorkerState(str, Enum):
    DISCOVERED = "DISCOVERED"
    REGISTERING = "REGISTERING"
    ACTIVE = "ACTIVE"
    ROLLBACK = "ROLLBACK"


@dataclass(frozen=True, slots=True)
class DynamicWorkerRegistration:
    worker_id: str
    generation: str
    state: DynamicWorkerState
    endpoint: str
    deployments: tuple[ModelDeployment, ...]
    lease_ttl_seconds: float
    lease_renewal: str


class DynamicRegistrationConflict(RuntimeError):
    pass


class DynamicWorkerRegistrar:
    """Coordinates discovery, provider creation and runtime registration."""

    def __init__(
        self,
        discovery: WorkerDiscovery,
        provider_registry_instance: ProviderRegistry,
        worker_manager: Any,
    ) -> None:
        if not isinstance(discovery, WorkerDiscovery):
            raise TypeError("discovery precisa ser WorkerDiscovery.")

        if not isinstance(provider_registry_instance, ProviderRegistry):
            raise TypeError(
                "provider_registry_instance precisa ser ProviderRegistry."
            )

        if worker_manager.model_registry is None:
            raise ValueError("WorkerManager precisa de ModelRegistry.")

        self.discovery = discovery
        self.provider_registry = provider_registry_instance
        self.worker_manager = worker_manager

        self._lock = asyncio.Lock()
        self._in_progress: set[str] = set()
        self._active: dict[str, DynamicWorkerRegistration] = {}
        self._removing: set[str] = set()

        self._heartbeat_tasks: dict[
            str,
            tuple[str, asyncio.Event, asyncio.Task],
        ] = {}
        self._operations_idle = asyncio.Event()
        self._operations_idle.set()
        self._closing = False
        self._shutdown_task: asyncio.Task | None = None
        self._shutdown_waiters = 0

    async def _heartbeat_loop(
        self,
        worker_id: str,
        generation: str,
        interval: float,
        stop_event: asyncio.Event,
    ) -> None:
        """Periodically renews the lease for the active generation."""
        try:
            while True:
                try:
                    await asyncio.wait_for(
                        stop_event.wait(),
                        timeout=interval,
                    )
                    return
                except asyncio.TimeoutError:
                    pass

                try:
                    await self.discovery.heartbeat(worker_id, generation)
                except (
                    WorkerLeaseExpired,
                    WorkerGenerationMismatch,
                    WorkerNotRegistered,
                ):
                    return
                except asyncio.CancelledError:
                    raise
                except Exception:
                    continue
        finally:
            current_task = asyncio.current_task()

            async with self._lock:
                entry = self._heartbeat_tasks.get(worker_id)

                if (
                    entry is not None
                    and entry[0] == generation
                    and entry[2] is current_task
                ):
                    self._heartbeat_tasks.pop(worker_id, None)

    async def _await_heartbeat_tasks(
        self,
        tasks: tuple[asyncio.Task, ...],
    ) -> None:
        if not tasks:
            return

        cleanup = asyncio.gather(*tasks, return_exceptions=True)
        cancelled = False

        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                cancelled = True

        cleanup.result()

        if cancelled:
            raise asyncio.CancelledError

    def _start_heartbeat_locked(
        self,
        worker_id: str,
        generation: str,
        lease_ttl_seconds: float,
    ) -> None:
        if worker_id in self._heartbeat_tasks:
            raise RuntimeError(
                f"Ja existe heartbeat para o worker {worker_id!r}."
            )

        stop_event = asyncio.Event()
        task = asyncio.create_task(
            self._heartbeat_loop(
                worker_id,
                generation,
                lease_ttl_seconds / 3.0,
                stop_event,
            ),
            name=f"worker-heartbeat:{worker_id}:{generation}",
        )
        self._heartbeat_tasks[worker_id] = (
            generation,
            stop_event,
            task,
        )

    async def _stop_heartbeat(
        self,
        worker_id: str,
        generation: str,
    ) -> None:
        async with self._lock:
            entry = self._heartbeat_tasks.get(worker_id)
            if entry is None or entry[0] != generation:
                return

            self._heartbeat_tasks.pop(worker_id, None)
            _, stop_event, task = entry
            stop_event.set()

        await self._await_heartbeat_tasks((task,))

    async def _stop_all_heartbeats(self) -> None:
        async with self._lock:
            entries = tuple(self._heartbeat_tasks.values())
            self._heartbeat_tasks.clear()

            for _, stop_event, _ in entries:
                stop_event.set()

        await self._await_heartbeat_tasks(
            tuple(task for _, _, task in entries)
        )

    async def _finish_shutdown(self) -> None:
        await self._operations_idle.wait()
        await self._stop_all_heartbeats()

    async def shutdown(self) -> None:
        """Blocks new operations and awaits shared shutdown."""
        async with self._lock:
            self._closing = True
            task = self._shutdown_task

            if task is None or (
                task.done()
                and (task.cancelled() or task.exception() is not None)
            ):
                task = asyncio.create_task(
                    self._finish_shutdown(),
                    name="dynamic-worker-registrar-shutdown",
                )
                self._shutdown_task = task

            self._shutdown_waiters += 1

        try:
            await asyncio.shield(task)
        finally:
            async with self._lock:
                self._shutdown_waiters -= 1

                if self._shutdown_waiters == 0 and not task.done():
                    task.cancel()

    def _validate_config(self, config: Any) -> dict:
        if not isinstance(config, dict):
            raise ValueError("config precisa ser um objeto.")

        allowed = {
            "worker_id",
            "provider",
            "endpoint",
            "max_concurrency",
            "token_capacity",
            "lease_ttl_seconds",
            "lease_renewal",
            "provider_options",
            "runtime_options",
            "models",
        }
        unknown = set(config) - allowed
        if unknown:
            raise ValueError(
                f"Campos desconhecidos na configuração: {sorted(unknown)}"
            )

        worker_id = config.get("worker_id")
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id precisa ser uma string não vazia.")
        worker_id = worker_id.strip()

        provider = config.get("provider")
        if provider != "llama_cpp":
            raise ValueError("Dynamic registration suporta somente llama_cpp.")

        endpoint = config.get("endpoint")
        if not isinstance(endpoint, str) or not endpoint.strip():
            raise ValueError("endpoint precisa ser uma string não vazia.")
        endpoint = endpoint.strip().rstrip("/")

        max_concurrency = config.get("max_concurrency", 1)
        if (
            isinstance(max_concurrency, bool)
            or not isinstance(max_concurrency, int)
            or max_concurrency < 1
        ):
            raise ValueError("max_concurrency precisa ser um inteiro >= 1.")

        token_capacity = validate_token_capacity(
            config.get("token_capacity")
        )

        ttl = config.get("lease_ttl_seconds")
        if ttl is not None:
            if isinstance(ttl, bool) or not isinstance(ttl, (int, float)):
                raise ValueError("lease_ttl_seconds precisa ser maior que zero.")

            try:
                finite = math.isfinite(ttl)
            except OverflowError:
                finite = False

            if not finite or ttl <= 0:
                raise ValueError("lease_ttl_seconds precisa ser maior que zero.")

        lease_renewal = config.get("lease_renewal", "gateway")
        if lease_renewal not in ("gateway", "worker"):
            raise ValueError("lease_renewal must be 'gateway' or 'worker'.")

        provider_options = config.get("provider_options", {})
        if not isinstance(provider_options, dict):
            raise ValueError("provider_options precisa ser um objeto.")
        provider_options = dict(provider_options)

        configured_url = provider_options.get("base_url")
        if configured_url is not None:
            if (
                not isinstance(configured_url, str)
                or configured_url.strip().rstrip("/") != endpoint
            ):
                raise ValueError(
                    "endpoint precisa corresponder a provider_options.base_url."
                )

        provider_options["base_url"] = endpoint

        self.provider_registry.validate_options(
            provider,
            provider_options,
            "provider_options",
        )

        runtime_options = validate_runtime_options(
            config.get("runtime_options", {}),
            "runtime_options",
        )

        models = config.get("models")
        if not isinstance(models, list) or not models:
            raise ValueError("models precisa ser uma lista não vazia.")

        deployments = []
        seen_ids = set()

        for index, model in enumerate(models):
            prefix = f"models[{index}]"
            if not isinstance(model, dict):
                raise ValueError(f"{prefix} precisa ser um objeto.")

            unknown_model_fields = set(model) - {
                "id",
                "model_name",
                "capabilities",
            }
            if unknown_model_fields:
                raise ValueError(
                    f"{prefix} contém campos desconhecidos: "
                    f"{sorted(unknown_model_fields)}"
                )

            model_id = model.get("id")
            model_name = model.get("model_name")
            capabilities = model.get("capabilities", {})

            if not isinstance(model_id, str) or not model_id.strip():
                raise ValueError(f"{prefix}.id inválido.")
            if not isinstance(model_name, str) or not model_name.strip():
                raise ValueError(f"{prefix}.model_name inválido.")
            if model_id.strip() in seen_ids:
                raise ValueError(f"Alias duplicado: {model_id.strip()!r}.")
            if not isinstance(capabilities, dict):
                raise ValueError(f"{prefix}.capabilities precisa ser um objeto.")

            try:
                validated_capabilities = ModelCapabilities(**capabilities)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{prefix}.capabilities inválidas: {exc}"
                ) from exc

            normalized_id = model_id.strip()
            seen_ids.add(normalized_id)
            deployments.append(
                ModelDeployment(
                    model_id=normalized_id,
                    worker_id=worker_id,
                    model_name=model_name.strip(),
                    capabilities=validated_capabilities,
                )
            )

        return {
            "worker_id": worker_id,
            "provider": provider,
            "endpoint": endpoint,
            "max_concurrency": max_concurrency,
            **(
                {"token_capacity": token_capacity}
                if token_capacity is not None
                else {}
            ),
            "lease_ttl_seconds": ttl,
            "lease_renewal": lease_renewal,
            "provider_options": provider_options,
            "runtime_options": runtime_options,
            "deployments": tuple(deployments),
        }

    async def _rollback(
        self,
        worker_id: str,
        generation: str,
        provider: Any | None,
        provider_accepted: bool,
        runtime: Any | None,
    ) -> None:
        if runtime is not None:
            removed = await self.worker_manager.unregister_worker(
                worker_id,
                expected_runtime=runtime,
            )

            if not removed:
                try:
                    current_runtime = self.worker_manager.get_worker(
                        worker_id
                    )
                except KeyError:
                    # The Manager already removed the runtime during startup rollback.
                    pass
                else:
                    if current_runtime is not runtime:
                        reason = "foi substituido por outro runtime"
                    else:
                        reason = "continua registrado no Manager"

                    raise RuntimeError(
                        f"Worker {worker_id!r} {reason}; "
                        "a Discovery lease foi preservada."
                    )

        elif provider is not None and not provider_accepted:
            # The Manager rejected registration before taking ownership of the provider.
            await provider.aclose()

        # Remove the lease only after confirming resource cleanup.
        try:
            await self.discovery.unregister(worker_id, generation)
        except (WorkerNotRegistered, WorkerGenerationMismatch):
            # Never remove a newer generation.
            pass

    async def _shielded_rollback(
        self,
        worker_id: str,
        generation: str,
        provider: Any | None,
        provider_accepted: bool,
        runtime: Any | None,
    ) -> None:
        task = asyncio.create_task(
            self._rollback(
                worker_id,
                generation,
                provider,
                provider_accepted,
                runtime,
            )
        )
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as cancellation_error:
            # Keep shielding rollback from repeated cancellation.
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
                except BaseException:
                    # The task failed; retrieve the exception below.
                    break

            try:
                task.result()
            except BaseException as rollback_error:
                cancellation_error.add_note(
                    "Rollback failed while completing cancellation: "
                    f"{type(rollback_error).__name__}: {rollback_error}"
                )

            raise

    async def register(self, config: dict) -> DynamicWorkerRegistration:
        normalized = self._validate_config(config)
        worker_id = normalized["worker_id"]

        async with self._lock:
            if self._closing:
                raise RuntimeError("DynamicWorkerRegistrar esta encerrando.")

            if (
                worker_id in self._in_progress
                or worker_id in self._active
                or worker_id in self._removing
            ):
                raise DynamicRegistrationConflict(
                    f"Worker {worker_id!r} já está registrado ou em registro."
                )
            self._in_progress.add(worker_id)
            self._operations_idle.clear()

        generation = None
        provider = None
        provider_accepted = False
        runtime = None

        def mark_provider_accepted(accepted_runtime: WorkerRuntime) -> None:
            nonlocal provider_accepted, runtime
            runtime = accepted_runtime
            provider_accepted = True

        try:
            discovered = await self.discovery.register(
                worker_id=worker_id,
                provider=normalized["provider"],
                endpoint=normalized["endpoint"],
                max_concurrency=normalized["max_concurrency"],
                lease_ttl_seconds=normalized["lease_ttl_seconds"],
            )
            generation = discovered["generation"]

            provider = self.provider_registry.create(
                normalized["provider"],
                normalized["provider_options"],
            )

            runtime = await self.worker_manager.register_worker(
                worker_id,
                provider,
                max_concurrency=normalized["max_concurrency"],
                model_deployments=normalized["deployments"],
                **(
                    {"token_capacity": normalized["token_capacity"]}
                    if "token_capacity" in normalized
                    else {}
                ),
                on_provider_accepted=mark_provider_accepted,
                require_initial_health=True,
                **normalized["runtime_options"],
            )

            current = await self.discovery.get(worker_id)
            if (
                current["generation"] != generation
                or current["expired"]
            ):
                raise RuntimeError(
                    f"Lease do worker {worker_id!r} expirou durante o startup."
                )

            result = DynamicWorkerRegistration(
                worker_id=worker_id,
                generation=generation,
                state=DynamicWorkerState.ACTIVE,
                endpoint=normalized["endpoint"],
                deployments=normalized["deployments"],
                lease_ttl_seconds=discovered["lease_ttl_seconds"],
                lease_renewal=normalized["lease_renewal"],
            )

            async with self._lock:
                if result.lease_renewal == "gateway":
                    self._start_heartbeat_locked(
                        worker_id,
                        generation,
                        result.lease_ttl_seconds,
                    )
                self._active[worker_id] = result

            return result

        except BaseException as registration_error:
            if generation is not None:
                try:
                    await self._shielded_rollback(
                        worker_id,
                        generation,
                        provider,
                        provider_accepted,
                        runtime,
                    )
                except BaseException as rollback_error:
                    registration_error.add_note(
                        "The registration rollback also failed: "
                        f"{type(rollback_error).__name__}: {rollback_error}"
                    )

            raise

        finally:
            async with self._lock:
                self._in_progress.discard(worker_id)
                if not self._in_progress and not self._removing:
                    self._operations_idle.set()

    async def unregister_runtime(
        self,
        worker_id: str,
        *,
        expected_generation: str,
        expected_runtime: WorkerRuntime | None = None,
    ) -> bool:
        """Removes the runtime and cache without removing the discovery lease."""
        async with self._lock:
            if self._closing:
                return False

            if worker_id in self._in_progress or worker_id in self._removing:
                return False

            registration = self._active.get(worker_id)
            if (
                registration is None
                or registration.generation != expected_generation
            ):
                return False

            self._removing.add(worker_id)
            self._operations_idle.clear()

        try:
            try:
                runtime = self.worker_manager.get_worker(worker_id)
            except KeyError:
                return False

            if expected_runtime is not None and runtime is not expected_runtime:
                return False

            try:
                removed = await self.worker_manager.unregister_worker(
                    worker_id,
                    expected_runtime=runtime,
                )
            except asyncio.CancelledError:
                try:
                    self.worker_manager.get_worker(worker_id)
                except KeyError:
                    runtime_absent = True
                else:
                    runtime_absent = False

                try:
                    self.worker_manager.orchestrator.registry.get(worker_id)
                except KeyError:
                    registration_absent = True
                else:
                    registration_absent = False

                if runtime_absent and registration_absent:
                    async with self._lock:
                        current = self._active.get(worker_id)
                        if (
                            current is not None
                            and current.generation == expected_generation
                        ):
                            self._active.pop(worker_id)

                    await self._stop_heartbeat(
                        worker_id,
                        expected_generation,
                    )

                raise

            except RuntimeError as exc:
                if "WorkerManager esta encerrando" not in str(exc):
                    raise

                try:
                    self.worker_manager.get_worker(worker_id)
                except KeyError:
                    runtime_absent = True
                else:
                    runtime_absent = False

                try:
                    self.worker_manager.orchestrator.registry.get(worker_id)
                except KeyError:
                    registration_absent = True
                else:
                    registration_absent = False

                if not (runtime_absent and registration_absent):
                    raise

                async with self._lock:
                    current = self._active.get(worker_id)
                    if (
                        current is not None
                        and current.generation == expected_generation
                    ):
                        self._active.pop(worker_id)

                await self._stop_heartbeat(
                    worker_id,
                    expected_generation,
                )
                return True

            if not removed:
                return False

            async with self._lock:
                current = self._active.get(worker_id)
                if (
                    current is None
                    or current.generation != expected_generation
                ):
                    return False

                self._active.pop(worker_id)

            await self._stop_heartbeat(
                worker_id,
                expected_generation,
            )
            return True

        finally:
            async with self._lock:
                self._removing.discard(worker_id)
                if not self._in_progress and not self._removing:
                    self._operations_idle.set()

    async def recover_orphaned_registration(
        self,
        worker_id: str,
        *,
        expected_generation: str,
    ) -> bool:
        """Removes dynamic cache only when neither runtime nor registry entry exists."""
        async with self._lock:
            if self._closing:
                return False

            if (
                worker_id in self._in_progress
                or worker_id in self._removing
            ):
                return False

            registration = self._active.get(worker_id)
            if (
                registration is None
                or registration.generation != expected_generation
            ):
                return False

            self._removing.add(worker_id)
            self._operations_idle.clear()

        try:
            try:
                lease = await self.discovery.get(worker_id)
            except WorkerNotRegistered:
                return False

            if (
                lease["generation"] != expected_generation
                or not lease["expired"]
            ):
                return False

            try:
                self.worker_manager.get_worker(worker_id)
            except KeyError:
                pass
            else:
                return False

            try:
                self.worker_manager.orchestrator.registry.get(worker_id)
            except KeyError:
                pass
            else:
                return False

            # Revalidate the lease before discarding the local cache.
            try:
                current_lease = await self.discovery.get(worker_id)
            except WorkerNotRegistered:
                return False

            if (
                current_lease["generation"] != expected_generation
                or not current_lease["expired"]
            ):
                return False

            async with self._lock:
                current = self._active.get(worker_id)
                if (
                    current is None
                    or current.generation != expected_generation
                ):
                    return False

                self._active.pop(worker_id)

            await self._stop_heartbeat(
                worker_id,
                expected_generation,
            )
            return True

        finally:
            async with self._lock:
                self._removing.discard(worker_id)
                if not self._in_progress and not self._removing:
                    self._operations_idle.set()

    async def is_registering(self, worker_id: str) -> bool:
        """Reports whether the worker is being registered."""
        async with self._lock:
            return worker_id in self._in_progress

    async def begin_admin_draining(
        self,
        worker_id: str,
        *,
        expected_generation: str,
        expected_runtime: WorkerRuntime,
    ) -> bool:
        """Fence stale administrative removals before draining a runtime."""
        async with self._lock:
            current = self._active.get(worker_id)
            if (
                self._closing
                or worker_id in self._in_progress
                or worker_id in self._removing
                or current is None
                or current.generation != expected_generation
            ):
                return False

            return await self.worker_manager.begin_worker_draining(
                worker_id,
                expected_runtime=expected_runtime,
            )

    async def get_registration(
        self,
        worker_id: str,
    ) -> DynamicWorkerRegistration:
        async with self._lock:
            try:
                return self._active[worker_id]
            except KeyError:
                raise KeyError(
                    f"Worker {worker_id!r} não está ativo no Registrar."
                ) from None

    async def list_registrations(self) -> tuple[DynamicWorkerRegistration, ...]:
        async with self._lock:
            return tuple(
                self._active[key] for key in sorted(self._active)
            )
