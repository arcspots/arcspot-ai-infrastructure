from __future__ import annotations

import asyncio
import math
import secrets
import time
from dataclasses import dataclass, replace
from typing import Callable
from urllib.parse import urlsplit


class WorkerDiscoveryError(RuntimeError):
    """Base discovery service error."""


class WorkerAlreadyRegistered(WorkerDiscoveryError):
    """The identifier already has a registration."""


class WorkerNotRegistered(WorkerDiscoveryError):
    """The worker has no active registration."""


class WorkerGenerationMismatch(WorkerDiscoveryError):
    """The supplied generation does not match the current registration."""


class WorkerLeaseExpired(WorkerDiscoveryError):
    """The lease has expired and requires re-registration."""


@dataclass(frozen=True, slots=True)
class WorkerRegistration:
    """Represents a remote registration and its generation."""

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
    Remote worker registry with leases and generation fencing.

    The service does not run inference or modify WorkerRegistry.
    This separation allows discovery validation before integration
    with the worker lifecycle.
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
            raise ValueError("clock precisa ser uma função chamável.")

        self.default_lease_ttl_seconds = float(
            default_lease_ttl_seconds
        )
        self._clock = clock
        self._registrations: dict[str, WorkerRegistration] = {}
        self._lock = asyncio.Lock()

    def _now(self) -> float:
        """Returns a validated monotonic clock reading."""
        value = self._clock()

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("clock precisa retornar um número finito.")

        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False

        if not finite:
            raise ValueError("clock precisa retornar um número finito.")

        return float(value)

    @staticmethod
    def _calculate_expiration(now: float, ttl: float) -> float:
        """Calculates expiration and rejects non-finite results."""
        try:
            expires_at = now + ttl
        except OverflowError as exc:
            raise ValueError(
                "expires_at precisa ser um número finito."
            ) from exc

        if not math.isfinite(expires_at):
            raise ValueError("expires_at precisa ser um número finito.")

        return expires_at

    @staticmethod
    def _validate_positive_number(value: float, field: str) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{field} precisa ser um número finito maior que zero.")

        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False

        if not finite or value <= 0:
            raise ValueError(f"{field} precisa ser um número finito maior que zero.")

    @staticmethod
    def _validate_worker_id(worker_id: str) -> str:
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id precisa ser uma string não vazia.")

        return worker_id.strip()

    @staticmethod
    def _validate_generation(generation: str) -> str:
        if not isinstance(generation, str) or not generation:
            raise ValueError("generation precisa ser uma string não vazia.")

        return generation

    @staticmethod
    def _validate_endpoint(endpoint: str) -> str:
        if not isinstance(endpoint, str) or not endpoint.strip():
            raise ValueError("endpoint precisa ser uma URL não vazia.")

        normalized = endpoint.strip()

        try:
            parsed = urlsplit(normalized)
            hostname = parsed.hostname
            port = parsed.port
            username = parsed.username
            password = parsed.password
        except ValueError as exc:
            raise ValueError("endpoint contém uma URL inválida.") from exc

        if parsed.scheme not in {"http", "https"} or not hostname:
            raise ValueError("endpoint precisa utilizar HTTP ou HTTPS.")

        if any(character.isspace() for character in hostname):
            raise ValueError("endpoint contém um hostname inválido.")

        if username is not None or password is not None:
            raise ValueError("Credenciais não podem ser incluídas na URL.")

        if port is not None and not 1 <= port <= 65535:
            raise ValueError("A porta do endpoint precisa estar entre 1 e 65535.")

        if parsed.query or parsed.fragment:
            raise ValueError("endpoint não pode conter query ou fragment.")

        return normalized.rstrip("/")

    async def register(
        self,
        worker_id: str,
        provider: str,
        endpoint: str,
        max_concurrency: int,
        lease_ttl_seconds: float | None = None,
    ) -> dict:
        """Registers a worker and creates a new unique generation."""

        worker_id = self._validate_worker_id(worker_id)

        if not isinstance(provider, str) or provider not in self.SUPPORTED_PROVIDERS:
            raise ValueError(f"Provider não suportado: {provider!r}.")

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
                    f"Worker {worker_id!r} já possui registro."
                )

            now = self._now()
            expires_at = self._calculate_expiration(now, ttl)

            registration = WorkerRegistration(
                worker_id=worker_id,
                generation=secrets.token_urlsafe(32),
                provider=provider,
                endpoint=endpoint,
                max_concurrency=max_concurrency,
                lease_ttl_seconds=ttl,
                registered_at=now,
                last_heartbeat_at=now,
                expires_at=expires_at,
            )

            self._registrations[worker_id] = registration

            return registration.snapshot(now)

    async def revoke(
        self,
        worker_id: str,
        generation: str,
    ) -> dict:
        '''Expire a generation-fenced lease without deleting its record.'''
        worker_id = self._validate_worker_id(worker_id)
        generation = self._validate_generation(generation)

        async with self._lock:
            registration = self._registrations.get(worker_id)
            if registration is None:
                raise WorkerNotRegistered('Worker is not registered.')

            if not secrets.compare_digest(registration.generation, generation):
                raise WorkerGenerationMismatch('Worker generation mismatch.')

            now = self._now()
            revoked = replace(registration, expires_at=min(registration.expires_at, now))
            self._registrations[worker_id] = revoked
            return revoked.snapshot(now)

    async def heartbeat(
        self,
        worker_id: str,
        generation: str,
    ) -> dict:
        """
        Renews the lease only for the current, still-valid generation.

        A heartbeat cannot revive an expired lease.
        """

        worker_id = self._validate_worker_id(worker_id)
        generation = self._validate_generation(generation)

        async with self._lock:
            registration = self._registrations.get(worker_id)

            if registration is None:
                raise WorkerNotRegistered(
                    f"Worker {worker_id!r} não está registrado."
                )

            if not secrets.compare_digest(
                registration.generation,
                generation,
            ):
                raise WorkerGenerationMismatch(
                    f"Geração inválida para o worker {worker_id!r}."
                )

            now = self._now()

            if now >= registration.expires_at:
                raise WorkerLeaseExpired(
                    f"Lease do worker {worker_id!r} expirou."
                )

            expires_at = self._calculate_expiration(
                now,
                registration.lease_ttl_seconds,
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
                expires_at=expires_at,
            )

            self._registrations[worker_id] = renewed

            return renewed.snapshot(now)

    async def get(self, worker_id: str) -> dict:
        worker_id = self._validate_worker_id(worker_id)

        async with self._lock:
            registration = self._registrations.get(worker_id)

            if registration is None:
                raise WorkerNotRegistered(
                    f"Worker {worker_id!r} não está registrado."
                )

            return registration.snapshot(self._now())

    async def list_registrations(self) -> tuple[dict, ...]:
        async with self._lock:
            now = self._now()

            return tuple(
                self._registrations[worker_id].snapshot(now)
                for worker_id in sorted(self._registrations)
            )

    async def list_expired(self) -> tuple[dict, ...]:
        """Identifies expired leases without removing registrations."""

        async with self._lock:
            now = self._now()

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
        """Removes a registration only when the generation matches."""

        worker_id = self._validate_worker_id(worker_id)
        generation = self._validate_generation(generation)

        async with self._lock:
            registration = self._registrations.get(worker_id)

            if registration is None:
                raise WorkerNotRegistered(
                    f"Worker {worker_id!r} não está registrado."
                )

            if not secrets.compare_digest(
                registration.generation,
                generation,
            ):
                raise WorkerGenerationMismatch(
                    f"Geração inválida para o worker {worker_id!r}."
                )

            now = self._now()
            removed = self._registrations.pop(worker_id)
            return removed.snapshot(now)
