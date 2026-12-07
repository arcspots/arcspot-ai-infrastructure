import math
import os
from dataclasses import dataclass
from typing import Callable

from app.providers.base import InferenceProvider
from app.providers.llama_cpp import LlamaCppProvider
from app.providers.mock import MockProvider
from app.providers.ollama import OllamaProvider


ProviderFactory = Callable[[dict], InferenceProvider]
ProviderValidator = Callable[[dict, str], None]


@dataclass(frozen=True)
class ProviderDefinition:
    name: str
    factory: ProviderFactory
    validate_options: ProviderValidator


class ProviderRegistry:
    """Central registry of inference engines."""

    def __init__(self):
        self._providers: dict[str, ProviderDefinition] = {}

    def register(self, definition: ProviderDefinition) -> None:
        if not isinstance(definition, ProviderDefinition):
            raise TypeError(
                "definition precisa ser ProviderDefinition."
            )

        if not isinstance(definition.name, str):
            raise TypeError("ProviderDefinition.name precisa ser uma string.")

        if not callable(definition.factory):
            raise TypeError("ProviderDefinition.factory precisa ser callable.")

        if not callable(definition.validate_options):
            raise TypeError(
                "ProviderDefinition.validate_options precisa ser callable."
            )

        name = definition.name.strip().lower()

        if not name:
            raise ValueError("O nome do provider não pode ser vazio.")

        if name in self._providers:
            raise ValueError(f"Provider {name!r} já registrado.")

        normalized_definition = ProviderDefinition(
            name=name,
            factory=definition.factory,
            validate_options=definition.validate_options,
        )
        self._providers[name] = normalized_definition

    def supports(self, name: object) -> bool:
        """Reports whether the registry knows a provider."""
        return isinstance(name, str) and name in self._providers

    def get(self, name: str) -> ProviderDefinition:
        normalized = name.strip().lower()

        try:
            return self._providers[normalized]
        except KeyError as exc:
            raise RuntimeError(
                f"Unsupported ARCSPOT_PROVIDER={normalized!r}. "
                f"Supported values: {', '.join(self.names())}."
            ) from exc

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._providers))

    def validate_options(
        self,
        name: str,
        options: dict,
        prefix: str,
    ) -> None:
        definition = self.get(name)
        definition.validate_options(options, prefix)

    def create(
        self,
        name: str | None = None,
        options: dict | None = None,
    ) -> InferenceProvider:
        provider_name = (
            name if name is not None
            else os.getenv("ARCSPOT_PROVIDER", "mock")
        )

        normalized = provider_name.strip().lower()
        provider_options = {} if options is None else options

        definition = self.get(normalized)

        if not isinstance(provider_options, dict):
            raise ValueError("provider_options precisa ser um objeto.")

        try:
            definition.validate_options(
                provider_options,
                "provider_options",
            )
        except ValueError as exc:
            if normalized == "mock":
                raise RuntimeError(
                    "MockProvider não aceita provider_options."
                ) from exc
            raise

        provider = definition.factory(provider_options)
        if not isinstance(provider, InferenceProvider):
            raise TypeError(
                f"Provider factory '{normalized}' deve retornar InferenceProvider."
            )

        return provider


def _validate_mock_options(options: dict, prefix: str) -> None:
    unknown = set(options)

    if unknown:
        raise ValueError(
            f"{prefix} invalidas para mock: {sorted(unknown)}"
        )


def _validate_timeout(value, prefix: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{prefix}.timeout precisa ser numerico.")

    try:
        valid = math.isfinite(value) and value > 0
    except OverflowError:
        valid = False

    if not valid:
        raise ValueError(
            f"{prefix}.timeout precisa ser finito e maior que zero."
        )


def _resolve_timeout(options: dict, environment_variable: str, prefix: str) -> float:
    raw_value = options.get(
        "timeout",
        os.getenv(environment_variable, "180"),
    )

    try:
        timeout = float(raw_value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            f"{prefix}.timeout precisa ser numerico."
        ) from None

    _validate_timeout(timeout, prefix)
    return timeout


def _validate_llama_options(options: dict, prefix: str) -> None:
    allowed = {
        "base_url",
        "model",
        "timeout",
        "stream_include_usage",
    }

    unknown = set(options) - allowed

    if unknown:
        raise ValueError(
            f"{prefix} invalidas para llama_cpp: {sorted(unknown)}"
        )

    for field in ("base_url", "model"):
        if field in options:
            value = options[field]

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{prefix}.{field} invalida."
                )

    if "timeout" in options:
        _validate_timeout(options["timeout"], prefix)

    if "stream_include_usage" in options:
        if not isinstance(options["stream_include_usage"], bool):
            raise ValueError(
                f"{prefix}.stream_include_usage "
                "precisa ser booleano."
            )


def _validate_ollama_options(options: dict, prefix: str) -> None:
    allowed = {"base_url", "model", "timeout"}
    unknown = set(options) - allowed

    if unknown:
        raise ValueError(
            f"{prefix} invalidas para ollama: {sorted(unknown)}"
        )

    for field in ("base_url", "model"):
        if field in options:
            value = options[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{prefix}.{field} invalida.")

    if "timeout" in options:
        _validate_timeout(options["timeout"], prefix)


def _create_mock(options: dict) -> InferenceProvider:
    if options:
        raise RuntimeError(
            "MockProvider não aceita provider_options."
        )

    return MockProvider()


def _create_llama_cpp(options: dict) -> InferenceProvider:
    _validate_llama_options(options, "provider_options")

    return LlamaCppProvider(
        base_url=options.get(
            "base_url",
            os.getenv(
                "LLAMA_CPP_BASE_URL",
                "http://127.0.0.1:9931/v1",
            ),
        ),
        model=options.get(
            "model",
            os.getenv(
                "LLAMA_CPP_MODEL",
                "Qwen2.5-0.5B-Instruct",
            ),
        ),
        timeout=_resolve_timeout(
            options,
            "LLAMA_CPP_TIMEOUT_SECONDS",
            "provider_options",
        ),
        stream_include_usage=options.get(
            "stream_include_usage",
            os.getenv(
                "LLAMA_CPP_STREAM_INCLUDE_USAGE",
                "false",
            ).strip().lower() in {"1", "true", "yes", "on"},
        ),
    )


def _create_ollama(options: dict) -> InferenceProvider:
    _validate_ollama_options(options, "provider_options")

    return OllamaProvider(
        base_url=options.get(
            "base_url",
            os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        ),
        model=options.get(
            "model",
            os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b"),
        ),
        timeout=_resolve_timeout(
            options,
            "OLLAMA_TIMEOUT_SECONDS",
            "provider_options",
        ),
    )


provider_registry = ProviderRegistry()

provider_registry.register(
    ProviderDefinition(
        name="mock",
        factory=_create_mock,
        validate_options=_validate_mock_options,
    )
)

provider_registry.register(
    ProviderDefinition(
        name="llama_cpp",
        factory=_create_llama_cpp,
        validate_options=_validate_llama_options,
    )
)


provider_registry.register(
    ProviderDefinition(
        name="ollama",
        factory=_create_ollama,
        validate_options=_validate_ollama_options,
    )
)
