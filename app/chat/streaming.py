"""Streaming execution: SSE events, pre-content failover and finalisation."""

import asyncio
import json
import logging
import time
from typing import AsyncIterator

from app.chat.execution import ChatExecution
from app.chat.metrics import (
    CHUNK_INTERVAL,
    GENERATED_TOKENS,
    GENERATION_DURATION,
    GENERATION_TOKENS_PER_SECOND,
    STREAM_CHUNKS,
    TTFT,
    is_valid_generation_duration,
    record_provider_generation,
)

logger = logging.getLogger("uvicorn.error")

DONE_EVENT = "data: [DONE]\n\n"


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


class ChatCompletionStream:
    """One client-visible stream, possibly served by several attempts."""

    def __init__(self, execution: ChatExecution):
        self._execution = execution

        self._chunk_count = 0
        self._first_chunk_at = None
        self._previous_chunk_at = None

        # The current attempt was already recorded as a worker failure.
        self._attempt_recorded = False
        self._reset_attempt()

    def _reset_attempt(self) -> None:
        """Discard everything reported by the previous attempt."""
        self._provider_wait_elapsed = 0.0
        self._usage = None
        self._finish_reason = "stop"
        self._provider_generation_seconds = None

    async def events(self) -> AsyncIterator[str]:
        """Yield SSE events and release all resources when the stream ends."""
        execution = self._execution
        status = "200"
        inference_started_at = time.perf_counter()
        inference_outcome = "cancelled"

        try:
            async for event in self._provider_events():
                self._capture_metadata(event)
                content = event.get("content") or ""

                if content:
                    self._observe_chunk()
                    yield self._chunk(
                        choices=[
                            {
                                "index": 0,
                                "delta": {"content": content},
                                "finish_reason": None,
                            }
                        ]
                    )

            # The provider completed generation normally.
            inference_outcome = "success"
            await execution.assignment.circuit_permit.success()

            if self._usage:
                yield self._chunk(choices=[], usage=self._usage)

            yield self._chunk(
                choices=[
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": self._finish_reason,
                    }
                ]
            )
            yield DONE_EVENT

        except asyncio.CancelledError:
            inference_outcome = "cancelled"
            await execution.assignment.circuit_permit.abandon()
            raise

        except Exception:
            inference_outcome = "failure"
            await execution.assignment.circuit_permit.failure()

            # HTTP 200 headers may already have been sent.
            # Report the error within the SSE stream.
            status = "stream_error"

            yield _sse(
                {
                    "error": {
                        "message": "Inference provider failed.",
                        "type": "inference_provider_error",
                    }
                }
            )
            yield DONE_EVENT

        finally:
            finished_at = time.perf_counter()

            # A failure before any content gave the client nothing to pay for.
            if inference_outcome != "failure" or self._chunk_count:
                execution.charge_tokens(
                    self._usage,
                    completion_estimate=self._chunk_count,
                )

            execution.record_outcome(
                inference_outcome,
                inference_started_at=inference_started_at,
                finished_at=finished_at,
                first_chunk_at=self._first_chunk_at,
            )
            self._record_attempt_outcome(inference_outcome)
            self._record_generation(inference_outcome, finished_at)
            execution.record_response(
                status,
                finished_at - execution.started_at,
            )

            # Ensure release even when the stream is cancelled.
            await execution.release_all()

    async def _provider_events(self) -> AsyncIterator[dict]:
        """Yield provider events, retrying until content arrives.

        Once content was received the client may have seen it, so a later
        failure propagates instead of being replayed elsewhere.
        """
        execution = self._execution

        while True:
            content_received = False
            assignment = execution.assignment

            try:
                # Providers with metadata support may supply usage and
                # finish_reason during streaming.
                generate_with_metadata = getattr(
                    assignment.provider,
                    "generate_with_metadata",
                    None,
                )

                if generate_with_metadata is not None:
                    stream = generate_with_metadata(
                        assignment.provider_request
                    )
                else:
                    stream = assignment.provider.generate(
                        assignment.provider_request
                    )

                async for item in self._timed(stream):
                    event = (
                        item
                        if generate_with_metadata is not None
                        else {"content": item}
                    )

                    if event.get("content"):
                        content_received = True

                    yield event

                return

            except Exception:
                if content_received:
                    raise

                # Count the failure before trying another worker.
                execution.record_worker_failure(self._provider_wait_elapsed)
                execution.record_attempt("failure")
                self._attempt_recorded = True
                await assignment.circuit_permit.failure()

                try:
                    switched = await execution.switch_to_next_worker()
                except Exception:
                    # The client still needs a terminal SSE event.
                    logger.exception("Streaming failover failed.")
                    switched = False

                if not switched:
                    raise

            self._attempt_recorded = False
            self._reset_attempt()

    async def _timed(self, stream):
        """Accumulate only the time spent waiting for the provider."""
        iterator = stream.__aiter__()

        while True:
            wait_started_at = time.perf_counter()

            try:
                item = await anext(iterator)
            except StopAsyncIteration:
                return
            finally:
                self._provider_wait_elapsed += max(
                    0.0,
                    time.perf_counter() - wait_started_at,
                )

            yield item

    def _capture_metadata(self, event: dict) -> None:
        """Keep the usage, timing and finish reason the provider reports."""
        if event.get("usage"):
            self._usage = event["usage"]

        generation_seconds = event.get("generation_duration_seconds")

        if is_valid_generation_duration(generation_seconds):
            self._provider_generation_seconds = float(generation_seconds)

        if event.get("finish_reason"):
            self._finish_reason = event["finish_reason"]

    def _observe_chunk(self) -> None:
        now = time.perf_counter()
        provider_name = self._execution.assignment.provider_name

        if self._first_chunk_at is None:
            self._first_chunk_at = now
            TTFT.labels(provider=provider_name).observe(
                now - self._execution.started_at
            )
        else:
            CHUNK_INTERVAL.labels(provider=provider_name).observe(
                now - self._previous_chunk_at
            )

        self._previous_chunk_at = now
        self._chunk_count += 1

    def _chunk(self, **fields) -> str:
        return _sse(
            {
                "id": self._execution.completion_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": self._execution.request.model,
                **fields,
            }
        )

    def _record_attempt_outcome(self, outcome: str) -> None:
        # A failure before any content was recorded when it happened.
        if not self._attempt_recorded:
            self._execution.record_attempt(outcome)

        if outcome == "success":
            self._execution.record_worker_success(self._provider_wait_elapsed)
        elif outcome == "failure" and not self._attempt_recorded:
            self._execution.record_worker_failure(self._provider_wait_elapsed)

    def _record_generation(self, outcome: str, finished_at: float) -> None:
        provider_name = self._execution.assignment.provider_name

        # Number of chunks, not tokens.
        if self._chunk_count:
            STREAM_CHUNKS.labels(provider=provider_name).inc(
                self._chunk_count
            )

        # Actual tokens reported by the provider.
        completion_tokens = (self._usage or {}).get("completion_tokens")

        if isinstance(completion_tokens, int) and completion_tokens >= 0:
            GENERATED_TOKENS.labels(provider=provider_name).inc(
                completion_tokens
            )

        # Generation duration after the first chunk.
        if self._first_chunk_at is not None:
            generation_seconds = max(0.0, finished_at - self._first_chunk_at)

            GENERATION_DURATION.labels(
                provider=provider_name,
                streaming="true",
            ).observe(generation_seconds)

            # Report throughput only when actual usage is available.
            if (
                isinstance(completion_tokens, int)
                and completion_tokens > 0
                and generation_seconds > 0
            ):
                GENERATION_TOKENS_PER_SECOND.labels(
                    provider=provider_name,
                    streaming="true",
                ).observe(completion_tokens / generation_seconds)

        if (
            outcome == "success"
            and self._provider_generation_seconds is not None
        ):
            record_provider_generation(
                provider=provider_name,
                streaming=True,
                duration_seconds=self._provider_generation_seconds,
                completion_tokens=completion_tokens,
            )
