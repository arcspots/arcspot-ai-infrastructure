"""Admission of chat completion requests: from request to reserved worker."""

import math
import time

from app.admission import AdmissionRejected, AdmissionTimeout
from app.chat.errors import ChatRequestError
from app.chat.execution import ChatExecution
from app.chat.metrics import record_request
from app.chat.routing import DeploymentView, WorkerRouter
from app.model_registry import UnknownModelError
from app.orchestration import NoAvailableWorker
from app.token_quota import TokenLimitExceeded


class ChatCompletionService:
    """Runs the stages every request passes before inference starts."""

    def __init__(
        self,
        *,
        default_provider_name: str,
        rate_limiter,
        admission_controller,
        orchestrator,
        worker_manager,
        performance_tracker,
        model_registry=None,
        token_quota=None,
    ):
        self._default_provider_name = default_provider_name
        self._rate_limiter = rate_limiter
        self._admission_controller = admission_controller
        self._orchestrator = orchestrator
        self._worker_manager = worker_manager
        self._performance_tracker = performance_tracker
        self._model_registry = model_registry
        self._token_quota = token_quota

    async def prepare(
        self,
        request,
        *,
        client_id: str,
        diagnostic_id: str,
    ) -> ChatExecution:
        """Admit the request and reserve a worker for it.

        Raises ChatRequestError when the request is rejected. No capacity
        stays reserved when this method raises.
        """
        started_at = time.perf_counter()

        # Resolve the public alias before reserving capacity.
        deployments = self._resolve_deployments(request, started_at)
        await self._check_rate_limit(request, client_id, started_at)
        token_reservation = await self._reserve_tokens(request, started_at)

        try:
            return await self._reserve_worker(
                request,
                deployments=deployments,
                diagnostic_id=diagnostic_id,
                started_at=started_at,
                token_reservation=token_reservation,
            )
        except BaseException:
            if token_reservation is not None:
                token_reservation.release()
            raise

    async def _reserve_worker(
        self,
        request,
        *,
        deployments: DeploymentView,
        diagnostic_id: str,
        started_at: float,
        token_reservation,
    ) -> ChatExecution:
        # Reserve global capacity and the bounded queue before a worker.
        admission_started_at = time.perf_counter()
        admission_lease = await self._admit(request, started_at)
        admission_wait_seconds = max(
            0.0, time.perf_counter() - admission_started_at
        )

        try:
            routing_started_at = time.perf_counter()
            router = WorkerRouter(
                request=request,
                deployments=deployments,
                orchestrator=self._orchestrator,
                worker_manager=self._worker_manager,
                default_provider_name=self._default_provider_name,
            )
            assignment = await router.select()

        except NoAvailableWorker as exc:
            try:
                await admission_lease.release()
            finally:
                self._record_rejection(
                    request,
                    503,
                    started_at,
                    provider_name=router.last_candidate_provider_name,
                )

            retry_after = router.open_circuit_retry_after

            raise ChatRequestError(
                503,
                "No healthy inference worker with available capacity is currently available.",
                headers={
                    "Retry-After": str(
                        max(1, math.ceil(retry_after))
                        if retry_after is not None
                        else 1
                    )
                },
            ) from exc

        except BaseException:
            await admission_lease.release()
            raise

        return ChatExecution(
            request=request,
            diagnostic_id=diagnostic_id,
            started_at=started_at,
            admission_lease=admission_lease,
            admission_wait_seconds=admission_wait_seconds,
            routing_seconds=max(
                0.0, time.perf_counter() - routing_started_at
            ),
            router=router,
            assignment=assignment,
            performance_tracker=self._performance_tracker,
            token_reservation=token_reservation,
        )

    def _resolve_deployments(self, request, started_at) -> DeploymentView:
        deployments = DeploymentView(self._model_registry, request)

        try:
            deployments.resolve()
        except UnknownModelError as exc:
            self._record_rejection(request, 404, started_at)
            raise ChatRequestError(
                404,
                f"Unknown model: {request.model}",
            ) from exc

        # None means legacy routing; an empty set means nothing is compatible.
        if deployments.eligible_worker_ids == set():
            self._record_rejection(request, 503, started_at)
            raise ChatRequestError(
                503,
                f"No deployment of model '{request.model}' "
                "supports the requested capabilities.",
                headers={"Retry-After": "1"},
            )

        return deployments

    async def _check_rate_limit(self, request, client_id, started_at) -> None:
        allowed, retry_after = await self._rate_limiter.allow(client_id)

        if not allowed:
            self._record_rejection(request, 429, started_at)
            raise ChatRequestError(
                429,
                "Rate limit exceeded. Try again later.",
                headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
            )

    async def _reserve_tokens(self, request, started_at):
        """Hold tokens of the client's daily limit, or None without a quota."""
        if self._token_quota is None:
            return None

        try:
            return await self._token_quota.acquire(request)
        except TokenLimitExceeded as exc:
            self._record_rejection(request, 429, started_at)
            raise ChatRequestError(
                429,
                "Daily token limit exceeded.",
                headers={"Retry-After": str(math.ceil(exc.retry_after))},
            ) from exc

    async def _admit(self, request, started_at):
        try:
            return await self._admission_controller.acquire()
        except (AdmissionRejected, AdmissionTimeout) as exc:
            self._record_rejection(request, 503, started_at)
            raise ChatRequestError(
                503,
                (
                    "Admission queue timeout."
                    if isinstance(exc, AdmissionTimeout)
                    else "Capacity exhausted"
                ),
                headers={"Retry-After": "1"},
            ) from exc

    def _record_rejection(
        self,
        request,
        status_code: int,
        started_at: float,
        *,
        provider_name: str | None = None,
    ) -> None:
        record_request(
            provider=(
                provider_name
                if provider_name is not None
                else self._default_provider_name
            ),
            streaming=request.stream,
            status=str(status_code),
            duration_seconds=time.perf_counter() - started_at,
        )
