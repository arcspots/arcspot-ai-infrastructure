import json
import os
from typing import Any, Mapping


_ALLOWED_WORKER_KEYS = {
    "worker_id",
    "provider",
    "max_concurrency",
    "provider_options",
    "runtime_options",
}

_ALLOWED_PROVIDERS = {"mock", "llama_cpp"}

_ALLOWED_PROVIDER_OPTIONS = {
    "mock": set(),
    "llama_cpp": {
        "base_url",
        "model",
        "timeout",
        "stream_include_usage",
    },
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

    if value <= 0:
        raise ValueError(f"{field} precisa ser maior que zero.")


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
    if provider not in _ALLOWED_PROVIDERS:
        raise ValueError(
            f"{prefix}.provider invalido: {provider!r}. "
            f"Valores aceitos: {sorted(_ALLOWED_PROVIDERS)}."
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

    provider_options = config.get("provider_options", {})
    runtime_options = config.get("runtime_options", {})

    if not isinstance(provider_options, dict):
        raise ValueError(f"{prefix}.provider_options precisa ser um objeto.")

    if not isinstance(runtime_options, dict):
        raise ValueError(f"{prefix}.runtime_options precisa ser um objeto.")

    unknown_provider = (
        set(provider_options) - _ALLOWED_PROVIDER_OPTIONS[provider]
    )
    if unknown_provider:
        raise ValueError(
            f"{prefix}.provider_options invalidas para {provider}: "
            f"{sorted(unknown_provider)}"
        )

    unknown_runtime = set(runtime_options) - _ALLOWED_RUNTIME_OPTIONS
    if unknown_runtime:
        raise ValueError(
            f"{prefix}.runtime_options desconhecidas: "
            f"{sorted(unknown_runtime)}"
        )

    for key, value in runtime_options.items():
        if key in {
            "health_failure_threshold",
            "circuit_failure_threshold",
        }:
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{prefix}.{key} precisa ser um inteiro >= 1.")
        else:
            _positive_number(value, f"{prefix}.{key}")

    if provider == "llama_cpp":
        if "base_url" in provider_options:
            value = provider_options["base_url"]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{prefix}.provider_options.base_url invalida.")

        if "model" in provider_options:
            value = provider_options["model"]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{prefix}.provider_options.model invalido.")

        if "timeout" in provider_options:
            _positive_number(
                provider_options["timeout"],
                f"{prefix}.provider_options.timeout",
            )

        if "stream_include_usage" in provider_options:
            if not isinstance(provider_options["stream_include_usage"], bool):
                raise ValueError(
                    f"{prefix}.provider_options.stream_include_usage "
                    "precisa ser booleano."
                )

    return {
        "worker_id": worker_id.strip(),
        "provider": provider,
        "max_concurrency": max_concurrency,
        "provider_options": dict(provider_options),
        "runtime_options": dict(runtime_options),
    }


def load_worker_configs(
    environ: Mapping[str, str] | None = None,
) -> list[dict]:
    """Carrega o pool JSON ou converte a configuracao legada em um worker."""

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
