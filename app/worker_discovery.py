from __future__ import annotations

import asyncio
import math
import secrets
import time
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urlsplit


class WorkerDiscoveryError(RuntimeError):
    """Erro base do servi?o de descoberta."""


class WorkerAlreadyRegistered(WorkerDiscoveryError):
    """O identificador j? possui um registro."""


class WorkerNotRegistered(WorkerDiscoveryError):
    """O worker n?o possui registro ativo."""


class WorkerGenerationMismatch(WorkerDiscoveryError):
    """A gera??o informada n?o corresponde ao registro atual."""


class WorkerLeaseExpired(WorkerDiscoveryError):
    """O lease expirou e exige novo registro."""


@dataclass(frozen=True, slots=True)
class WorkerRegistration:
    """Representa um registro remoto e sua gera??o."""

    worker_id: str
    generation: str
    provider: str
    endpoint: str
    max_concurrency: int
    lease_ttl_seconds: float
    registered_at: float
    last_heartbeat_at: float
    expires_at: float

    def snapshot(self, now: float) -> dict:
        remaining = max(0.0, self.expires_at - now)

        return {
            "worker_id": self.worker_id,
            "generation": self.generation,
            "provider": self.provider,
            "endpoint": self.endpoint,
            "max_concurrency": self.max_concurrency,
            "lease_ttl_seconds": self.lease_ttl_seconds,
            "last_heartbeat_age_seconds": max(
                0.0, now - self.last_heartbeat_at
            ),
            "expires_in_seconds": remaining,
            "expired": remaining <= 0.0,
        }


class WorkerDiscovery:
    """
    Registro de workers remotos com leases e fencing por gera??o.

    O servi?o n?o executa infer?ncias nem altera o WorkerRegistry.
    Essa separa??o permite validar descoberta antes da integra??o
    com o ciclo de vida dos workers.
    """

    SUPPORTED_PROVIDERS = {"llama_cpp"}

    def __init__(
        self,
        default_lease_ttl_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._validate_positive_number(
            default_lease_ttl_seconds,
            "default_lease_ttl_seconds",
        )

        if not callable(clock):
            raise ValueError("clock precisa ser uma fun??o cham?vel.")

        self.default_lease_ttl_seconds = float(
            default_lease_ttl_seconds
        )
        self._clock = clock
        self._registrations: dict[str, WorkerRegistration] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _validate_positive_number(value: float, field: str) -> None:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{field} precisa ser um n?mero finito maior que zero.")

    @staticmethod
    def _validate_worker_id(worker_id: str) -> str:
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id precisa ser uma string n?o vazia.")

        return worker_id.strip()

    @staticmethod
    def _validate_generation(generation: str) -> str:
        if not isinstance(generation, str) or not generation:
            raise ValueError("generation precisa ser uma string n?o vazia.")

        return generation

    @staticmethod
    def _validate_endpoint(endpoint: str) -> str:
        if not isinstance(endpoint, str) or not endpoint.strip():
            raise ValueError("endpoint precisa ser uma URL n?o vazia.")

        normalized = endpoint.strip()

        try:
            parsed = urlsplit(normalized)
            hostname = parsed.hostname
            port = parsed.port
            username = parsed.username
            password = parsed.password
        except ValueError as exc:
            raise ValueError("endpoint cont?m uma URL inv?lida.") from exc

        if parsed.scheme not in {"http", "https"} or not hostname:
            raise ValueError("endpoint precisa utilizar HTTP ou HTTPS.")

        if any(character.isspace() for character in hostname):
            raise ValueError("endpoint cont?m um hostname inv?lido.")

        if username is not None or password is not None:
            raise ValueError("Credenciais n?o podem ser inclu?das na URL.")

        if port is not None and not 1 <= port <= 65535:
            raise ValueError("A porta do endpoint precisa estar entre 1 e 65535.")

        if parsed.query or parsed.fragment:
            raise ValueError("endpoint n?o pode conter query ou fragment.")

        return normalized.rstrip("/")

    async def register(
        self,
        worker_id: str,
        provider: str,
        endpoint: str,
        max_concurrency: int,
        lease_ttl_seconds: float | None = None,
    ) -> dict:
        """Registra um worker e cria uma nova gera??o exclusiva."""

        worker_id = self._validate_worker_id(worker_id)

        if not isinstance(provider, str) or provider not in self.SUPPORTED_PROVIDERS:
            raise ValueError(f"Provider n?o suportado: {provider!r}.")

        endpoint = self._validate_endpoint(endpoint)

        if (
            isinstance(max_concurrency, bool)
            or not isinstance(max_concurrency, int)
            or max_concurrency < 1
        ):
            raise ValueError("max_concurrency precisa ser inteiro >= 1.")

        ttl = (
            self.default_lease_ttl_seconds
            if lease_ttl_seconds is None
            else lease_ttl_seconds
        )
        self._validate_positive_number(ttl, "lease_ttl_seconds")
        ttl = float(ttl)

        async with self._lock:
            if worker_id in self._registrations:
                raise WorkerAlreadyRegistered(
                    f"Worker {worker_id!r} j? possui registro."
                )

            now = self._clock()

            registration = WorkerRegistration(
                worker_id=worker_id,
                generation=secrets.token_urlsafe(32),
                provider=provider,
                endpoint=endpoint,
                max_concurrency=max_concurrency,
                lease_ttl_seconds=ttl,
                registered_at=now,
                last_heartbeat_at=now,
                expires_at=now + ttl,
            )

            self._registrations[worker_id] = registration

            return registration.snapshot(now)

    async def heartbeat(
        self,
        worker_id: str,
        generation: str,
    ) -> dict:
        """
        Renova o lease somente para a gera??o atual e ainda v?lida.

        Um lease expirado n?o pode ser ressuscitado por heartbeat.
        """

        worker_id = self._validate_worker_id(worker_id)
        generation = self._validate_generation(generation)

        async with self._lock:
            registration = self._registrations.get(worker_id)

            if registration is None:
                raise WorkerNotRegistered(
                    f"Worker {worker_id!r} n?o est? registrado."
                )

            if not secrets.compare_digest(
                registration.generation,
                generation,
            ):
                raise WorkerGenerationMismatch(
                    f"Gera??o inv?lida para o worker {worker_id!r}."
                )

            now = self._clock()

            if now >= registration.expires_at:
                raise WorkerLeaseExpired(
                    f"Lease do worker {worker_id!r} expirou."
                )

            renewed = WorkerRegistration(
                worker_id=registration.worker_id,
                generation=registration.generation,
                provider=registration.provider,
                endpoint=registration.endpoint,
                max_concurrency=registration.max_concurrency,
                lease_ttl_seconds=registration.lease_ttl_seconds,
                registered_at=registration.registered_at,
                last_heartbeat_at=now,
                expires_at=now + registration.lease_ttl_seconds,
            )

            self._registrations[worker_id] = renewed

            return renewed.snapshot(now)

    async def get(self, worker_id: str) -> dict:
        worker_id = self._validate_worker_id(worker_id)

        async with self._lock:
            registration = self._registrations.get(worker_id)

            if registration is None:
                raise WorkerNotRegistered(
                    f"Worker {worker_id!r} n?o est? registrado."
                )

            return registration.snapshot(self._clock())

    async def list_registrations(self) -> tuple[dict, ...]:
        async with self._lock:
            now = self._clock()

            return tuple(
                self._registrations[worker_id].snapshot(now)
                for worker_id in sorted(self._registrations)
            )

    async def list_expired(self) -> tuple[dict, ...]:
        """Identifica leases expirados sem remover registros."""

        async with self._lock:
            now = self._clock()

            return tuple(
                self._registrations[worker_id].snapshot(now)
                for worker_id in sorted(self._registrations)
                if now >= self._registrations[worker_id].expires_at
            )

    async def unregister(
        self,
        worker_id: str,
        generation: str,
    ) -> dict:
        """Remove um registro somente quando a gera??o corresponde."""

        worker_id = self._validate_worker_id(worker_id)
        generation = self._validate_generation(generation)

        async with self._lock:
            registration = self._registrations.get(worker_id)

            if registration is None:
                raise WorkerNotRegistered(
                    f"Worker {worker_id!r} n?o est? registrado."
                )

            if not secrets.compare_digest(
                registration.generation,
                generation,
            ):
                raise WorkerGenerationMismatch(
                    f"Gera??o inv?lida para o worker {worker_id!r}."
                )

            removed = self._registrations.pop(worker_id)
            return removed.snapshot(self._clock())
