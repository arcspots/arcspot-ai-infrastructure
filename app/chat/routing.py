"""Worker selection and failover for a single chat completion request."""

from dataclasses import dataclass
from typing import Any

from app.circuit_breaker import CircuitOpenError
from app.model_registry import ModelCapabilities, UnknownModelError
from app.orchestration import NoAvailableWorker


class DeploymentView:
    """The deployments of one model alias that can serve one request.

    Workers may be removed or registered again while a request waits, so the
    view is refreshed around every routing decision. ``eligible_worker_ids``
    is ``None`` when no deployments are registered (legacy routing).
    """

    def __init__(self, model_registry, request):
        self._model_registry = model_registry
        self._model_id = request.model
        self._requirements = ModelCapabilities(
            streaming=request.stream,
            max_output_tokens=request.max_tokens,
        )
        self.by_worker = {}
        self.eligible_worker_ids = None

    def resolve(self) -> None:
        """Load the initial view. Raises UnknownModelError for a bad alias."""
        if (
            self._model_registry is None
            or not self._model_registry.list_models()
        ):
            return

        self._replace(self._model_registry.resolve(self._model_id))

    def refresh(self) -> bool:
        """Reload the view and report whether it changed."""
        if self._model_registry is None or self.eligible_worker_ids is None:
            return False

        try:
            deployments = self._model_registry.resolve(self._model_id)
        except UnknownModelError:
            deployments = ()

        previous = self.by_worker
        self._replace(deployments)

        return self.by_worker != previous

    def _replace(self, deployments) -> None:
        self.by_worker = {
            deployment.worker_id: deployment
            for deployment in deployments
            if deployment.capabilities.supports(self._requirements)
        }
        self.eligible_worker_ids = set(self.by_worker)


@dataclass(frozen=True)
class WorkerAssignment:
    """A reserved worker and the circuit permit for one attempt."""

    lease: Any
    circuit_permit: Any
    provider_request: Any

    @property
    def worker_id(self) -> str:
        return self.lease.worker.worker_id

    @property
    def provider(self):
        return self.lease.worker.provider

    @property
    def provider_name(self) -> str:
        return self.provider.name


class WorkerRouter:
    """Selects workers for one request, trying each failed worker only once."""

    def __init__(
        self,
        *,
        request,
        deployments: DeploymentView,
        orchestrator,
        worker_manager,
        default_provider_name: str,
    ):
        self._request = request
        self._deployments = deployments
        self._orchestrator = orchestrator
        self._worker_manager = worker_manager
        self._excluded_worker_ids = set()

        # Allow normal worker traversal plus bounded deployment retries.
        self._attempts_remaining = max(
            8,
            len(orchestrator.registry.list_workers()) + 4,
        )

        # Labels a request rejected before any worker was assigned.
        self.last_candidate_provider_name = default_provider_name
        # Shortest wait reported by the open circuits that were skipped.
        self.open_circuit_retry_after = None

    async def select(self) -> WorkerAssignment:
        """Reserve a healthy worker whose circuit breaker admits the request.

        Raises NoAvailableWorker when no worker can take the request. No worker
        capacity stays reserved when this method raises.
        """
        while True:
            try:
                if self._attempts_remaining <= 0:
                    raise NoAvailableWorker(
                        "Routing attempt budget exhausted."
                    )

                self._attempts_remaining -= 1
                routed_deployments = dict(self._deployments.by_worker)

                lease = await self._orchestrator.acquire_for_request(
                    request=self._request,
                    exclude_worker_ids=self._excluded_worker_ids,
                    eligible_worker_ids=self._deployments.eligible_worker_ids,
                    deployments=routed_deployments,
                )

            except NoAvailableWorker:
                if self._can_retry_with_new_deployments():
                    continue
                raise

            try:
                assignment = await self._assign(lease, routed_deployments)

            except CircuitOpenError as exc:
                self._excluded_worker_ids.add(lease.worker.worker_id)
                self.open_circuit_retry_after = (
                    exc.retry_after
                    if self.open_circuit_retry_after is None
                    else min(self.open_circuit_retry_after, exc.retry_after)
                )

                # Release capacity before trying another worker.
                await lease.release()
                continue

            except BaseException:
                await lease.release()
                raise

            if assignment is not None:
                return assignment

    async def switch_from(
        self,
        failed: WorkerAssignment,
    ) -> WorkerAssignment | None:
        """Replace a failed worker, or return None when no other can serve."""
        self._excluded_worker_ids.add(failed.worker_id)
        await failed.lease.release()

        try:
            return await self.select()
        except NoAvailableWorker:
            return None

    def _can_retry_with_new_deployments(self) -> bool:
        changed = self._deployments.refresh()
        eligible = self._deployments.eligible_worker_ids

        return bool(
            self._attempts_remaining > 0
            and changed
            and eligible
            and eligible - self._excluded_worker_ids
        )

    async def _assign(
        self,
        lease,
        routed_deployments,
    ) -> WorkerAssignment | None:
        """Validate a reserved worker, or release it and return None."""
        worker = lease.worker
        worker_id = worker.worker_id

        # Revalidate the alias after acquiring the lease: the worker may have
        # been removed and re-registered while waiting.
        self._deployments.refresh()
        deployment = self._deployments.by_worker.get(worker_id)

        if (
            self._deployments.eligible_worker_ids is not None
            and deployment is None
        ):
            self._excluded_worker_ids.add(worker_id)
            await lease.release()
            return None

        # A native token count must match the selected deployment.
        if (
            worker.token_budget is not None
            and deployment != routed_deployments.get(worker_id)
        ):
            await lease.release()
            return None

        runtime = self._worker_manager.get_worker(worker_id)
        self.last_candidate_provider_name = worker.provider.name

        provider_request = (
            self._request.model_copy(update={"model": deployment.model_name})
            if deployment is not None
            else self._request
        )

        permit = await runtime.circuit_breaker.acquire()

        if not await self._deployment_still_valid(worker, deployment, permit):
            await lease.release()
            return None

        return WorkerAssignment(
            lease=lease,
            circuit_permit=permit,
            provider_request=provider_request,
        )

    async def _deployment_still_valid(
        self,
        worker,
        expected_deployment,
        permit,
    ) -> bool:
        """Revalidate the tokenized deployment after circuit acquisition."""
        if worker.token_budget is None:
            return True

        valid = False

        try:
            self._deployments.refresh()
            current = self._deployments.by_worker.get(worker.worker_id)
            valid = current == expected_deployment
            return valid
        finally:
            if not valid:
                await permit.abandon()
