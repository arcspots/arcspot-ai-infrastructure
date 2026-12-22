"""State shared by the streaming and non-streaming execution paths."""

from dataclasses import dataclass
import time
from typing import Any

from app.chat.metrics import (
    INFERENCE_OUTCOMES,
    log_inference_diagnostics,
    record_request,
    record_worker_attempt,
)
from app.chat.routing import WorkerAssignment, WorkerRouter


@dataclass
class ChatExecution:
    """An admitted request with a reserved worker, ready to run.

    Whoever runs the execution must release its resources.
    """

    request: Any
    diagnostic_id: str
    started_at: float
    admission_lease: Any
    admission_wait_seconds: float
    routing_seconds: float
    router: WorkerRouter
    # The worker serving the current attempt; failover replaces it.
    assignment: WorkerAssignment
    performance_tracker: Any
    # Tokens held from the daily limit of the client's API key, if it has one.
    token_reservation: Any = None

    @property
    def completion_id(self) -> str:
        return f"chatcmpl-{self.request.request_id}"

    async def switch_to_next_worker(self) -> bool:
        """Replace a failed worker, keeping the global admission lease.

        Returns False when no other worker can take the request.
        """
        assignment = await self.router.switch_from(self.assignment)

        if assignment is None:
            return False

        self.assignment = assignment
        return True

    def record_attempt(self, outcome: str) -> None:
        record_worker_attempt(
            provider=self.assignment.provider_name,
            worker_id=self.assignment.worker_id,
            outcome=outcome,
        )

    def record_worker_success(self, elapsed_seconds: float) -> None:
        self.performance_tracker.record_success(
            self.assignment.worker_id,
            self.assignment.provider_name,
            elapsed_seconds,
        )

    def record_worker_failure(self, elapsed_seconds: float) -> None:
        self.performance_tracker.record_failure(
            self.assignment.worker_id,
            self.assignment.provider_name,
            elapsed_seconds,
        )

    def record_response(self, status: str, duration_seconds: float) -> None:
        record_request(
            provider=self.assignment.provider_name,
            streaming=self.request.stream,
            status=status,
            duration_seconds=duration_seconds,
        )

    def record_outcome(
        self,
        outcome: str,
        *,
        inference_started_at: float,
        finished_at: float,
        first_chunk_at: float | None = None,
    ) -> None:
        """Log diagnostics and count the final inference outcome."""
        log_inference_diagnostics(
            diagnostic_id=self.diagnostic_id,
            provider=self.assignment.provider_name,
            worker_id=self.assignment.worker_id,
            streaming=self.request.stream,
            outcome=outcome,
            admission_wait_seconds=self.admission_wait_seconds,
            routing_seconds=self.routing_seconds,
            ttft_seconds=(
                first_chunk_at - self.started_at
                if first_chunk_at is not None
                else None
            ),
            generation_seconds=(
                finished_at - first_chunk_at
                if first_chunk_at is not None
                else None
            ),
            inference_seconds=max(0.0, finished_at - inference_started_at),
            total_seconds=max(0.0, finished_at - self.started_at),
        )

        INFERENCE_OUTCOMES.labels(
            provider=self.assignment.provider_name,
            outcome=outcome,
        ).inc()

    def charge_tokens(
        self,
        usage: Any,
        *,
        completion_estimate: int | None = None,
    ) -> None:
        """Charge the client's key for a request that consumed tokens."""
        if self.token_reservation is not None:
            self.token_reservation.charge(
                usage,
                completion_estimate=completion_estimate,
            )

    def elapsed_seconds(self) -> float:
        return time.perf_counter() - self.started_at

    async def release_leases(self) -> None:
        """Release worker capacity first, then global admission."""
        # Has no effect when the request was already charged.
        if self.token_reservation is not None:
            self.token_reservation.release()

        try:
            await self.assignment.lease.release()
        finally:
            await self.admission_lease.release()

    async def release_all(self) -> None:
        """Release every resource even if one cleanup step fails."""
        try:
            await self.assignment.circuit_permit.abandon()
        finally:
            await self.release_leases()
