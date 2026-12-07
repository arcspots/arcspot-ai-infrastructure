import json
import math
import os
from typing import Any, Mapping

from app.providers.registry import provider_registry
from app.model_registry import ModelCapabilities


_ALLOWED_WORKER_KEYS = {
    "worker_id",
    "provider",
    "max_concurrency",
    "token_capacity",
    "provider_options",
    "runtime_options",
    "models",
}

_ALLOWED_MODEL_KEYS = {"id", "model_name", "capabilities"}

_ALLOWED_CAPABILITY_KEYS = {
    "streaming",
    "tool_calling",
    "max_context_tokens",
    "max_output_tokens",
}

_ALLOWED_RUNTIME_OPTIONS = {
    "health_interval_seconds",
    "health_timeout_seconds",
    "health_failure_threshold",
    "degraded_latency_seconds",
    "circuit_failure_threshold",
    "circuit_recovery_seconds",
}


def _positive_number(value: Any, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} precisa ser numerico.")

    try:
        valid = math.isfinite(value) and value > 0
    except OverflowError:
        valid = False

    if not valid:
        raise ValueError(
            f"{field} precisa ser finito e maior que zero."
        )


def validate_runtime_options(
    runtime_options: Any,
    prefix: str = "runtime_options",
) -> dict:
    """Validates global or worker-specific runtime options."""

    if not isinstance(runtime_options, dict):
        raise ValueError(f"{prefix} precisa ser um objeto.")

    unknown = set(runtime_options) - _ALLOWED_RUNTIME_OPTIONS
    if unknown:
        raise ValueError(
            f"{prefix}.runtime_options desconhecidas: {sorted(unknown)}"
        )

    for key, value in runtime_options.items():
        field = f"{prefix}.{key}"

        if key in {
            "health_failure_threshold",
            "circuit_failure_threshold",
        }:
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
            ):
                raise ValueError(
                    f"{field} precisa ser um inteiro >= 1."
                )
        else:
            _positive_number(value, field)

    return dict(runtime_options)


def _validate_models(models: Any, prefix: str) -> list[dict]:
    if not isinstance(models, list) or not models:
        raise ValueError(f"{prefix}.models precisa ser uma lista não vazia.")

    normalized = []
    seen_ids = set()

    for index, item in enumerate(models):
        item_prefix = f"{prefix}.models[{index}]"

        if not isinstance(item, dict):
            raise ValueError(f"{item_prefix} precisa ser um objeto.")

        unknown = set(item) - _ALLOWED_MODEL_KEYS
        if unknown:
            raise ValueError(
                f"{item_prefix} contém campos desconhecidos: {sorted(unknown)}"
            )

        model_id = item.get("id")
        model_name = item.get("model_name")

        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError(f"{item_prefix}.id precisa ser uma string não vazia.")

        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError(
                f"{item_prefix}.model_name precisa ser uma string não vazia."
            )

        model_id = model_id.strip()
        model_name = model_name.strip()

        if model_id in seen_ids:
            raise ValueError(
                f"{prefix}.models contém alias duplicado: {model_id!r}."
            )

        capabilities = item.get("capabilities", {})
        if not isinstance(capabilities, dict):
            raise ValueError(
                f"{item_prefix}.capabilities precisa ser um objeto."
            )

        unknown_capabilities = set(capabilities) - _ALLOWED_CAPABILITY_KEYS
        if unknown_capabilities:
            raise ValueError(
                f"{item_prefix}.capabilities contém campos desconhecidos: "
                f"{sorted(unknown_capabilities)}"
            )

        try:
            validated = ModelCapabilities(**capabilities)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{item_prefix}.capabilities inválidas: {exc}"
            ) from exc

        seen_ids.add(model_id)
        normalized.append({
            "id": model_id,
            "model_name": model_name,
            "capabilities": {
                "streaming": validated.streaming,
                "tool_calling": validated.tool_calling,
                "max_context_tokens": validated.max_context_tokens,
                "max_output_tokens": validated.max_output_tokens,
            },
        })

    return normalized


def validate_token_capacity(
    value: Any,
    field: str = "token_capacity",
) -> int | None:
    """Validate an optional shared token capacity."""

    if value is None:
        return None

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 1
    ):
        raise ValueError(f"{field} must be a positive integer")

    return value


def _validate_worker(config: Any, index: int) -> dict:
    prefix = f"workers[{index}]"

    if not isinstance(config, dict):
        raise ValueError(f"{prefix} precisa ser um objeto JSON.")

    unknown = set(config) - _ALLOWED_WORKER_KEYS
    if unknown:
        raise ValueError(
            f"{prefix} contem campos desconhecidos: {sorted(unknown)}"
        )

    worker_id = config.get("worker_id")
    if not isinstance(worker_id, str) or not worker_id.strip():
        raise ValueError(f"{prefix}.worker_id precisa ser uma string nao vazia.")

    provider = config.get("provider")
    if not isinstance(provider, str) or not provider_registry.supports(provider):
        raise ValueError(
            f"{prefix}.provider invalido: {provider!r}. "
            f"Valores aceitos: {list(provider_registry.names())}."
        )

    max_concurrency = config.get("max_concurrency", 1)
    if (
        isinstance(max_concurrency, bool)
        or not isinstance(max_concurrency, int)
        or max_concurrency < 1
    ):
        raise ValueError(
            f"{prefix}.max_concurrency precisa ser um inteiro >= 1."
        )

    token_capacity = validate_token_capacity(
        config.get("token_capacity"),
        f"{prefix}.token_capacity",
    )

    provider_options = config.get("provider_options", {})
    runtime_options = config.get("runtime_options", {})
    models = (
        _validate_models(config["models"], prefix)
        if "models" in config
        else None
    )

    if not isinstance(provider_options, dict):
        raise ValueError(f"{prefix}.provider_options precisa ser um objeto.")

    if not isinstance(runtime_options, dict):
        raise ValueError(f"{prefix}.runtime_options precisa ser um objeto.")

    provider_registry.validate_options(
        provider,
        provider_options,
        f"{prefix}.provider_options",
    )

    runtime_options = validate_runtime_options(
        runtime_options,
        prefix,
    )

    result = {
        "worker_id": worker_id.strip(),
        "provider": provider,
        "max_concurrency": max_concurrency,
        "provider_options": dict(provider_options),
        "runtime_options": dict(runtime_options),
    }

    # Legacy configurations retain their original format.
    if models is not None:
        result["models"] = models

    if token_capacity is not None:
        result["token_capacity"] = token_capacity

    return result


def load_worker_configs(
    environ: Mapping[str, str] | None = None,
) -> list[dict]:
    """Loads the JSON pool or converts legacy configuration into one worker."""

    env = os.environ if environ is None else environ
    raw = env.get("ARCSPOT_WORKERS_JSON", "").strip()

    if not raw:
        provider = env.get("ARCSPOT_PROVIDER", "mock").strip().lower()

        legacy = {
            "worker_id": env.get("ARCSPOT_WORKER_ID", "llama_cpp-local"),
            "provider": provider,
            "max_concurrency": int(
                env.get(
                    "ARCSPOT_WORKER_MAX_CONCURRENCY",
                    env.get("ARCSPOT_MAX_CONCURRENCY", "2"),
                )
            ),
            "provider_options": {},
            "runtime_options": {},
        }

        raw_token_capacity = env.get(
            "ARCSPOT_WORKER_TOKEN_CAPACITY"
        )

        if raw_token_capacity is not None:
            value = raw_token_capacity.strip()

            if not value.isascii() or not value.isdecimal():
                raise ValueError(
                    "ARCSPOT_WORKER_TOKEN_CAPACITY must be a positive integer"
                )

            legacy["token_capacity"] = validate_token_capacity(
                int(value),
                "ARCSPOT_WORKER_TOKEN_CAPACITY",
            )

        workers = [_validate_worker(legacy, 0)]
    else:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "ARCSPOT_WORKERS_JSON contem JSON invalido."
            ) from exc

        if not isinstance(parsed, list) or not parsed:
            raise ValueError(
                "ARCSPOT_WORKERS_JSON precisa ser uma lista nao vazia."
            )

        workers = [
            _validate_worker(item, index)
            for index, item in enumerate(parsed)
        ]

    worker_ids = [worker["worker_id"] for worker in workers]

    if len(worker_ids) != len(set(worker_ids)):
        raise ValueError("ARCSPOT_WORKERS_JSON contem worker_id duplicado.")

    return workers
