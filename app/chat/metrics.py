"""Prometheus metrics and per-request diagnostics for chat completions."""

import json
import logging
import math

from prometheus_client import Counter, Histogram

logger = logging.getLogger("uvicorn.error")


REQUESTS = Counter(
    "arcspot_http_requests_total",
    "Total chat completion requests",
    ["provider", "streaming", "status"],
)

INFERENCE_OUTCOMES = Counter(
    "arcspot_inference_outcomes_total",
    "Total inference outcomes, separated from HTTP response status",
    ["provider", "outcome"],
)

WORKER_INFERENCE_ATTEMPTS = Counter(
    "arcspot_worker_inference_attempts_total",
    "Total inference attempts executed by each worker",
    ["provider", "worker_id", "outcome"],
)

DURATION = Histogram(
    "arcspot_http_request_duration_seconds",
    "End-to-end chat completion request duration",
    ["provider", "streaming"],
)

TTFT = Histogram(
    "arcspot_time_to_first_chunk_seconds",
    "Gateway-observed time from request start until the first non-empty content chunk",
    ["provider"],
)

CHUNK_INTERVAL = Histogram(
    "arcspot_stream_chunk_interarrival_seconds",
    "Gateway-observed interval between non-empty content chunks; includes delivery delays; chunks are not necessarily tokens",
    ["provider"],
)

GENERATION_DURATION = Histogram(
    "arcspot_generation_duration_seconds",
    "Gateway-observed stream duration after first content; may include client backpressure",
    ["provider", "streaming"],
)

PROVIDER_GENERATION_DURATION = Histogram(
    "arcspot_provider_generation_duration_seconds",
    "Native generation duration reported by the inference provider",
    ["provider", "streaming"],
)

PROVIDER_GENERATION_TOKENS_PER_SECOND = Histogram(
    "arcspot_provider_generation_tokens_per_second",
    "Completion tokens divided by native provider generation duration",
    ["provider", "streaming"],
    buckets=(5, 10, 20, 30, 35, 38, 40, 42, 45, 48, 50, 55, 60, 75, 100),
)

GENERATED_TOKENS = Counter(
    "arcspot_generation_tokens_total",
    "Completion tokens reported by the inference provider",
    ["provider"],
)

STREAM_CHUNKS = Counter(
    "arcspot_stream_chunks_total",
    "Content chunks received from inference providers; not necessarily tokens",
    ["provider"],
)

GENERATION_TOKENS_PER_SECOND = Histogram(
    "arcspot_generation_tokens_per_second",
    "Completion tokens divided by gateway-observed stream duration; may include client backpressure",
    ["provider", "streaming"],
    buckets=(5, 10, 20, 30, 35, 38, 40, 42, 45, 48, 50, 55, 60, 75, 100),
)


def record_request(
    *,
    provider: str,
    streaming: bool,
    status: str,
    duration_seconds: float,
) -> None:
    """Record the client-visible status and duration of one request."""
    streaming_label = str(streaming).lower()

    REQUESTS.labels(
        provider=provider,
        streaming=streaming_label,
        status=status,
    ).inc()

    DURATION.labels(
        provider=provider,
        streaming=streaming_label,
    ).observe(duration_seconds)


def record_worker_attempt(
    *,
    provider: str,
    worker_id: str,
    outcome: str,
) -> None:
    """Record one inference attempt executed by a worker."""
    WORKER_INFERENCE_ATTEMPTS.labels(
        provider=provider,
        worker_id=worker_id,
        outcome=outcome,
    ).inc()


def record_provider_generation(
    *,
    provider: str,
    streaming: bool,
    duration_seconds: float,
    completion_tokens,
) -> None:
    """Record native generation timing and, with real usage, throughput."""
    streaming_label = str(streaming).lower()

    PROVIDER_GENERATION_DURATION.labels(
        provider=provider,
        streaming=streaming_label,
    ).observe(duration_seconds)

    if (
        isinstance(completion_tokens, int)
        and not isinstance(completion_tokens, bool)
        and completion_tokens > 0
    ):
        PROVIDER_GENERATION_TOKENS_PER_SECOND.labels(
            provider=provider,
            streaming=streaming_label,
        ).observe(completion_tokens / duration_seconds)


def is_valid_generation_duration(value) -> bool:
    """Accept only positive finite numbers reported by a provider."""
    try:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value > 0
        )
    except (OverflowError, TypeError):
        return False


def log_inference_diagnostics(
    *,
    diagnostic_id,
    provider,
    worker_id,
    streaming,
    outcome,
    admission_wait_seconds,
    routing_seconds,
    ttft_seconds,
    generation_seconds,
    inference_seconds,
    total_seconds,
):
    try:
        event = {
            "diagnostic_id": diagnostic_id,
            "provider": provider,
            "worker_id": worker_id,
            "streaming": streaming,
            "outcome": outcome,
            "admission_wait_ms": admission_wait_seconds * 1000.0,
            "routing_ms": routing_seconds * 1000.0,
            "ttft_ms": (
                ttft_seconds * 1000.0
                if ttft_seconds is not None
                else None
            ),
            "generation_ms": (
                generation_seconds * 1000.0
                if generation_seconds is not None
                else None
            ),
            "inference_ms": inference_seconds * 1000.0,
            "total_ms": total_seconds * 1000.0,
        }

        logger.info(
            "inference_request_completed %s",
            json.dumps(event, ensure_ascii=False),
        )
    except Exception:
        # Diagnostics must never prevent resource release.
        pass
