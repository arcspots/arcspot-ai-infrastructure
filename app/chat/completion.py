"""Non-streaming execution with failover between workers."""

import asyncio
import time

from app.chat.errors import ChatRequestError
from app.chat.execution import ChatExecution
from app.chat.metrics import (
    GENERATED_TOKENS,
    is_valid_generation_duration,
    record_provider_generation,
)
from app.schemas import ChatCompletionResponse


async def complete_chat(execution: ChatExecution) -> ChatCompletionResponse:
    """Run the request to completion and release its resources.

    Raises ChatRequestError when no worker produced a usable response.
    """
    inference_started_at = time.perf_counter()
    inference_outcome = "cancelled"

    try:
        # Each worker can be attempted only once for this request.
        while True:
            attempt_started_at = time.perf_counter()
            assignment = execution.assignment

            try:
                result = await assignment.provider.complete(
                    assignment.provider_request
                )

            except asyncio.CancelledError:
                # The worker was generating and will not report its usage.
                execution.charge_tokens(None)
                execution.record_attempt("cancelled")
                await assignment.circuit_permit.abandon()
                raise

            except Exception as provider_exc:
                execution.record_worker_failure(
                    max(0.0, time.perf_counter() - attempt_started_at)
                )
                inference_outcome = "failure"
                execution.record_attempt("failure")

                # Count the failure before trying another worker.
                await assignment.circuit_permit.failure()

                if not await execution.switch_to_next_worker():
                    raise ChatRequestError(
                        502,
                        "Inference provider failed.",
                    ) from provider_exc

                continue

            execution.charge_tokens(result.get("usage"))

            # Success: record only the attempt that returned a response.
            execution.record_worker_success(
                max(0.0, time.perf_counter() - attempt_started_at)
            )
            inference_outcome = "success"
            execution.record_attempt("success")
            await assignment.circuit_permit.success()

            break

        elapsed, response = _build_response(execution, result)
        execution.record_response("200", elapsed)

        return response

    except asyncio.CancelledError:
        inference_outcome = "cancelled"
        await execution.assignment.circuit_permit.abandon()
        raise

    except ChatRequestError as exc:
        execution.record_response(
            str(exc.status_code),
            execution.elapsed_seconds(),
        )
        raise

    except Exception as exc:
        if inference_outcome not in ("failure", "success"):
            execution.record_worker_failure(
                max(0.0, time.perf_counter() - inference_started_at)
            )
            inference_outcome = "failure"
            await execution.assignment.circuit_permit.failure()

        execution.record_response("502", execution.elapsed_seconds())

        raise ChatRequestError(502, "Inference provider failed.") from exc

    finally:
        execution.record_outcome(
            inference_outcome,
            inference_started_at=inference_started_at,
            finished_at=time.perf_counter(),
        )
        await execution.release_leases()


def _build_response(
    execution: ChatExecution,
    result: dict,
) -> tuple[float, ChatCompletionResponse]:
    """Record generation metrics and build the client response.

    Returns the request duration, measured before the response is built.
    """
    provider_name = execution.assignment.provider_name
    usage = result.get("usage") or {}
    completion_tokens = usage.get("completion_tokens")

    if (
        isinstance(completion_tokens, int)
        and completion_tokens >= 0
        and not usage.get("synthetic", False)
    ):
        GENERATED_TOKENS.labels(provider=provider_name).inc(completion_tokens)

    elapsed = execution.elapsed_seconds()
    generation_seconds = result.get("generation_duration_seconds")

    if is_valid_generation_duration(generation_seconds):
        record_provider_generation(
            provider=provider_name,
            streaming=False,
            duration_seconds=generation_seconds,
            completion_tokens=completion_tokens,
        )

    response = ChatCompletionResponse(
        id=execution.completion_id,
        model=execution.request.model,
        choices=[
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": result["content"],
                },
                "finish_reason": result.get("finish_reason", "stop"),
            }
        ],
        usage=usage,
    )

    return elapsed, response
