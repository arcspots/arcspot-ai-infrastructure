from __future__ import annotations

from dataclasses import dataclass, field
from threading import RLock


class UnknownModelError(LookupError):
    """The requested public alias does not exist in the registry."""


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    """Capabilities declared by a model deployment."""

    streaming: bool = False
    tool_calling: bool = False
    max_context_tokens: int | None = None
    max_output_tokens: int | None = None

    def __post_init__(self) -> None:
        if type(self.streaming) is not bool:
            raise ValueError("streaming precisa ser booleano.")

        if type(self.tool_calling) is not bool:
            raise ValueError("tool_calling precisa ser booleano.")

        for name in ("max_context_tokens", "max_output_tokens"):
            value = getattr(self, name)

            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
            ):
                raise ValueError(f"{name} precisa ser inteiro >= 1.")

    def supports(self, requirements: ModelCapabilities) -> bool:
        """Checks whether this deployment meets the requested requirements."""

        if not isinstance(requirements, ModelCapabilities):
            raise TypeError(
                "requirements precisa ser ModelCapabilities."
            )

        if requirements.streaming and not self.streaming:
            return False

        if requirements.tool_calling and not self.tool_calling:
            return False

        if requirements.max_context_tokens is not None:
            if (
                self.max_context_tokens is None
                or self.max_context_tokens < requirements.max_context_tokens
            ):
                return False

        if requirements.max_output_tokens is not None:
            if (
                self.max_output_tokens is None
                or self.max_output_tokens < requirements.max_output_tokens
            ):
                return False

        return True


@dataclass(frozen=True, slots=True)
class ModelDeployment:
    """Maps a public alias to an actual model served by a worker."""

    model_id: str
    worker_id: str
    model_name: str
    capabilities: ModelCapabilities = field(
        default_factory=ModelCapabilities
    )

    def __post_init__(self) -> None:
        for name in ("model_id", "worker_id", "model_name"):
            value = getattr(self, name)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} não pode ser vazio.")

            object.__setattr__(self, name, value.strip())

        if not isinstance(self.capabilities, ModelCapabilities):
            raise ValueError(
                "capabilities precisa ser uma instância de ModelCapabilities."
            )


class ModelDeploymentConflict(ValueError):
    pass


class ModelRegistry:
    """Registry of public aliases and their deployments by worker."""

    def __init__(self) -> None:
        self._deployments: dict[
            str, dict[str, ModelDeployment]
        ] = {}
        self._lock = RLock()

    def register_deployment(self, deployment: ModelDeployment) -> None:
        self.register_deployments((deployment,))

    def register_deployments(
        self,
        deployments: tuple[ModelDeployment, ...],
    ) -> None:
        batch = tuple(deployments)

        if not batch:
            return

        for item in batch:
            if not isinstance(item, ModelDeployment):
                raise TypeError(
                    "deployment precisa ser ModelDeployment."
                )

        batch_keys = [
            (item.model_id, item.worker_id)
            for item in batch
        ]

        if len(batch_keys) != len(set(batch_keys)):
            raise ValueError(
                "Lote contém deployment duplicado."
            )

        with self._lock:
            # Validate the entire batch before modifying the registry.
            for item in batch:
                existing = self._deployments.get(item.model_id, {})

                if item.worker_id in existing:
                    raise ModelDeploymentConflict(
                        f"Worker {item.worker_id!r} já oferece "
                        f"o modelo {item.model_id!r}."
                    )

            # Update a copy to ensure atomic publication.
            updated = {
                model_id: workers.copy()
                for model_id, workers in self._deployments.items()
            }

            for item in batch:
                updated.setdefault(
                    item.model_id,
                    {},
                )[item.worker_id] = item

            # Publish only after the entire batch has been applied.
            self._deployments = updated
    def unregister_worker(self, worker_id: str) -> tuple[ModelDeployment, ...]:
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id não pode ser vazio.")

        worker_id = worker_id.strip()
        removed: list[ModelDeployment] = []

        with self._lock:
            for model_id in tuple(self._deployments):
                workers = self._deployments[model_id]
                deployment = workers.pop(worker_id, None)

                if deployment is not None:
                    removed.append(deployment)

                if not workers:
                    del self._deployments[model_id]

        return tuple(sorted(
            removed,
            key=lambda item: (item.model_id, item.worker_id),
        ))

    def resolve(self, model_id: str) -> tuple[ModelDeployment, ...]:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id não pode ser vazio.")

        model_id = model_id.strip()

        with self._lock:
            workers = self._deployments.get(model_id)

            if not workers:
                raise UnknownModelError(
                    f"Modelo público {model_id!r} não está registrado."
                )

            return tuple(
                workers[worker_id]
                for worker_id in sorted(workers)
            )

    def eligible_worker_ids(
        self,
        model_id: str,
        requirements: ModelCapabilities | None = None,
    ) -> tuple[str, ...]:
        if requirements is None:
            requirements = ModelCapabilities()

        if not isinstance(requirements, ModelCapabilities):
            raise TypeError(
                "requirements precisa ser ModelCapabilities."
            )

        deployments = self.resolve(model_id)

        return tuple(
            deployment.worker_id
            for deployment in deployments
            if deployment.capabilities.supports(requirements)
        )

    def list_models(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._deployments))

    def list_deployments(self) -> tuple[ModelDeployment, ...]:
        with self._lock:
            return tuple(
                self._deployments[model_id][worker_id]
                for model_id in sorted(self._deployments)
                for worker_id in sorted(self._deployments[model_id])
            )


