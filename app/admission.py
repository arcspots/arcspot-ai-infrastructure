import asyncio
import time

from prometheus_client import Counter, Gauge, Histogram


# ============================================================
# PROMETHEUS METRICS — CAPACITY CONTROL
# ============================================================

ACTIVE_REQUESTS = Gauge(
    "arcspot_inference_active_requests",
    "Number of inference requests currently executing",
)

WAITING_REQUESTS = Gauge(
    "arcspot_inference_waiting_requests",
    "Number of inference requests waiting for an available slot",
)

QUEUE_REJECTED = Counter(
    "arcspot_inference_queue_rejected_total",
    "Total requests rejected because the inference queue is full",
)

QUEUE_TIMEOUTS = Counter(
    "arcspot_inference_queue_timeouts_total",
    "Total requests that exceeded the inference queue wait timeout",
)

QUEUE_WAIT_DURATION = Histogram(
    "arcspot_inference_queue_wait_seconds",
    "Time requests spend waiting for an inference slot",
)


# ============================================================
# ADMISSION EXCEPTIONS
# ============================================================

class AdmissionRejected(Exception):
    """The queue has reached its maximum capacity."""


class AdmissionTimeout(Exception):
    """The request exceeded the maximum queue wait time."""


# ============================================================
# ADMISSION CONTROLLER
# ============================================================

class AdmissionController:
    """
    Controls concurrent inference requests and the queue.

    The queue is bounded and protected by asyncio.Condition.
    The active request counter is updated
    atomically while holding the lock.
    """

    def __init__(
        self,
        max_concurrency: int = 2,
        max_queue_size: int = 10,
        queue_timeout_seconds: float = 30.0,
    ):
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")

        if max_queue_size < 0:
            raise ValueError("max_queue_size cannot be negative")

        if queue_timeout_seconds <= 0:
            raise ValueError("queue_timeout_seconds must be positive")

        self.max_concurrency = max_concurrency
        self.max_queue_size = max_queue_size
        self.queue_timeout_seconds = queue_timeout_seconds

        self._active = 0
        self._waiting = 0

        self._condition = asyncio.Condition()

    @property
    def active(self) -> int:
        return self._active

    @property
    def waiting(self) -> int:
        return self._waiting

    async def acquire(self):
        """
        Reserves a slot immediately or waits in the queue.

        Capacity checks and counter updates
        happen within the same critical section.
        """

        started_at = time.perf_counter()

        async with self._condition:

            # Prevent new requests from overtaking
            # requests that are already waiting.
            if (
                self._active < self.max_concurrency
                and self._waiting == 0
            ):
                self._active += 1
                ACTIVE_REQUESTS.set(self._active)

                QUEUE_WAIT_DURATION.observe(0)

                return AdmissionLease(self)

            # The queue has already reached its limit.
            if self._waiting >= self.max_queue_size:
                QUEUE_REJECTED.inc()

                raise AdmissionRejected(
                    "Inference capacity exhausted. Queue is full."
                )

            # Record entry into the queue.
            self._waiting += 1
            WAITING_REQUESTS.set(self._waiting)

            try:

                # Wait for a slot within the timeout.
                await asyncio.wait_for(
                    self._condition.wait_for(
                        lambda: self._active < self.max_concurrency
                    ),
                    timeout=self.queue_timeout_seconds,
                )

                # Reserve the slot while still holding the lock.
                self._active += 1
                ACTIVE_REQUESTS.set(self._active)

            except asyncio.TimeoutError as exc:

                QUEUE_TIMEOUTS.inc()

                raise AdmissionTimeout(
                    "Inference queue wait timeout exceeded."
                ) from exc

            finally:

                # Run on success, timeout or cancellation.
                self._waiting -= 1
                WAITING_REQUESTS.set(self._waiting)

            QUEUE_WAIT_DURATION.observe(
                time.perf_counter() - started_at
            )

            return AdmissionLease(self)

    async def release(self):
        """Releases a slot and wakes waiting requests."""

        async with self._condition:

            if self._active <= 0:
                raise RuntimeError(
                    "Admission controller released without an active slot."
                )

            self._active -= 1
            ACTIVE_REQUESTS.set(self._active)

            self._condition.notify_all()


# ============================================================
# LEASE — SAFE RELEASE
# ============================================================

class AdmissionLease:
    """
    Represents a slot reserved in the controller.

    Release is idempotent: calling release more than once
    does not release the same slot again.
    """

    def __init__(self, controller: AdmissionController):
        self._controller = controller
        self._released = False
        self._release_task: asyncio.Task | None = None

    async def release(self):
        if self._release_task is None:
            self._released = True
            self._release_task = asyncio.create_task(
                self._controller.release()
            )

        await asyncio.shield(self._release_task)
