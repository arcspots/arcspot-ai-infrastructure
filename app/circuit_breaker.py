import asyncio
import math
import time
from dataclasses import dataclass, field
from enum import Enum

from prometheus_client import Counter, Gauge


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


CIRCUIT_STATE = Gauge(
    "arcspot_circuit_breaker_state",
    "Current circuit breaker state (one active state per provider)",
    ["provider", "state"],
)

CIRCUIT_TRANSITIONS = Counter(
    "arcspot_circuit_breaker_transitions_total",
    "Circuit breaker state transitions",
    ["provider", "from_state", "to_state"],
)

CIRCUIT_REJECTIONS = Counter(
    "arcspot_circuit_breaker_rejected_total",
    "Requests rejected because the circuit is open or probing",
    ["provider"],
)


def _safe_metric_update(operation) -> None:
    """Keep observability failures isolated from circuit operations."""
    try:
        operation()
    except Exception:
        pass


class CircuitOpenError(Exception):
    """Raised when the circuit does not permit a new inference."""

    def __init__(self, retry_after: float, state: CircuitState) -> None:
        self.retry_after = max(0.0, retry_after)
        self.state = state
        super().__init__(
            f"Circuit breaker is {state.value}; retry after "
            f"{self.retry_after:.2f} seconds."
        )


@dataclass
class CircuitBreakerPermit:
    """Permission associated with one inference attempt."""

    _breaker: "CircuitBreaker"
    _generation: int
    _is_probe: bool
    _completed: bool = False
    _completion_task: asyncio.Task | None = field(
        default=None,
        init=False,
        repr=False,
    )

    async def _complete(self, outcome: str) -> None:
        if self._completion_task is None:
            operations = {
                "success": self._breaker._record_success,
                "failure": self._breaker._record_failure,
                "abandon": self._breaker._record_abandon,
            }

            operation = operations[outcome]
            self._completed = True
            self._completion_task = asyncio.create_task(operation(self))

        await asyncio.shield(self._completion_task)

    async def success(self) -> None:
        await self._complete("success")

    async def failure(self) -> None:
        await self._complete("failure")

    async def abandon(self) -> None:
        """Releases a cancelled attempt without counting a failure."""
        await self._complete("abandon")

class CircuitBreaker:
    """Asynchronous circuit breaker with a single HALF_OPEN probe."""

    def __init__(
        self,
        provider: str,
        failure_threshold: int = 5,
        recovery_timeout_seconds: float = 30.0,
    ) -> None:
        if not provider.strip():
            raise ValueError("provider must not be empty")

        if (
            isinstance(failure_threshold, bool)
            or not isinstance(failure_threshold, int)
            or failure_threshold < 1
        ):
            raise ValueError("failure_threshold must be a positive integer")

        if (
            isinstance(recovery_timeout_seconds, bool)
            or not isinstance(recovery_timeout_seconds, (int, float))
        ):
            raise ValueError(
                "recovery_timeout_seconds must be finite and positive"
            )

        try:
            valid_recovery_timeout = (
                math.isfinite(recovery_timeout_seconds)
                and recovery_timeout_seconds > 0
            )
        except (OverflowError, TypeError):
            valid_recovery_timeout = False

        if not valid_recovery_timeout:
            raise ValueError(
                "recovery_timeout_seconds must be finite and positive"
            )

        self.provider = provider
        self.failure_threshold = failure_threshold
        self.recovery_timeout_seconds = recovery_timeout_seconds

        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.opened_at: float | None = None
        self._probe_in_flight = False
        self._generation = 0
        self._lock = asyncio.Lock()

        self._publish_state()

    def _publish_state(self) -> None:
        for state in CircuitState:
            _safe_metric_update(
                lambda state=state: CIRCUIT_STATE.labels(
                    provider=self.provider,
                    state=state.value,
                ).set(1 if state == self.state else 0)
            )

    def _transition(self, new_state: CircuitState) -> None:
        old_state = self.state

        if old_state == new_state:
            return

        self.state = new_state
        self._generation += 1

        if new_state == CircuitState.OPEN:
            self.opened_at = time.monotonic()
            self._probe_in_flight = False
        elif new_state == CircuitState.HALF_OPEN:
            self._probe_in_flight = False
        else:
            self.opened_at = None
            self._probe_in_flight = False
            self.failure_count = 0

        _safe_metric_update(
            lambda: CIRCUIT_TRANSITIONS.labels(
                provider=self.provider,
                from_state=old_state.value,
                to_state=new_state.value,
            ).inc()
        )

        self._publish_state()

    async def acquire(self) -> CircuitBreakerPermit:
        async with self._lock:
            now = time.monotonic()

            if self.state == CircuitState.OPEN:
                elapsed = (
                    now - self.opened_at
                    if self.opened_at is not None
                    else 0.0
                )
                remaining = self.recovery_timeout_seconds - elapsed

                if remaining > 0:
                    _safe_metric_update(
                        lambda: CIRCUIT_REJECTIONS.labels(
                            provider=self.provider
                        ).inc()
                    )
                    raise CircuitOpenError(remaining, self.state)

                self._transition(CircuitState.HALF_OPEN)

            if self.state == CircuitState.HALF_OPEN:
                if self._probe_in_flight:
                    _safe_metric_update(
                        lambda: CIRCUIT_REJECTIONS.labels(
                            provider=self.provider
                        ).inc()
                    )
                    raise CircuitOpenError(0.0, self.state)

                self._probe_in_flight = True

                return CircuitBreakerPermit(
                    _breaker=self,
                    _generation=self._generation,
                    _is_probe=True,
                )

            return CircuitBreakerPermit(
                _breaker=self,
                _generation=self._generation,
                _is_probe=False,
            )

    async def _record_success(
        self,
        permit: CircuitBreakerPermit,
    ) -> None:
        async with self._lock:
            if permit._generation != self._generation:
                return

            if self.state == CircuitState.HALF_OPEN and permit._is_probe:
                self._transition(CircuitState.CLOSED)
                return

            if self.state == CircuitState.CLOSED:
                self.failure_count = 0

    async def _record_failure(
        self,
        permit: CircuitBreakerPermit,
    ) -> None:
        async with self._lock:
            if permit._generation != self._generation:
                return

            if self.state == CircuitState.HALF_OPEN and permit._is_probe:
                self._transition(CircuitState.OPEN)
                return

            if self.state == CircuitState.CLOSED:
                self.failure_count += 1

                if self.failure_count >= self.failure_threshold:
                    self._transition(CircuitState.OPEN)


    async def _record_abandon(
        self,
        permit: CircuitBreakerPermit,
    ) -> None:
        async with self._lock:
            if permit._generation != self._generation:
                return

            # A cancelled probe must not leave HALF_OPEN blocked.
            # Restart the recovery period without counting a failure.
            if self.state == CircuitState.HALF_OPEN and permit._is_probe:
                self._transition(CircuitState.OPEN)
