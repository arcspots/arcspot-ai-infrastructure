import asyncio
import math

import pytest

from app.circuit_breaker import (
    CircuitBreaker,
    CircuitOpenError,
    CircuitState,
)


@pytest.mark.parametrize(
    "config",
    [
        {"failure_threshold": True},
        {"failure_threshold": 1.5},
        {"recovery_timeout_seconds": True},
        {"recovery_timeout_seconds": math.nan},
        {"recovery_timeout_seconds": math.inf},
    ],
)
def test_circuit_breaker_rejects_invalid_numeric_configuration(config):
    with pytest.raises(ValueError):
        CircuitBreaker("test-invalid-config", **config)


@pytest.mark.asyncio
async def test_starts_closed_and_allows_requests():
    breaker = CircuitBreaker("test-start")

    permit = await breaker.acquire()

    assert breaker.state == CircuitState.CLOSED

    await permit.success()

    assert breaker.failure_count == 0


@pytest.mark.asyncio
async def test_opens_after_consecutive_failures():
    breaker = CircuitBreaker(
        "test-threshold",
        failure_threshold=2,
        recovery_timeout_seconds=10,
    )

    first = await breaker.acquire()
    await first.failure()

    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 1

    second = await breaker.acquire()
    await second.failure()

    assert breaker.state == CircuitState.OPEN

    with pytest.raises(CircuitOpenError):
        await breaker.acquire()


@pytest.mark.asyncio
async def test_success_resets_consecutive_failures():
    breaker = CircuitBreaker(
        "test-reset",
        failure_threshold=2,
    )

    first = await breaker.acquire()
    await first.failure()

    successful = await breaker.acquire()
    await successful.success()

    assert breaker.failure_count == 0
    assert breaker.state == CircuitState.CLOSED

    final = await breaker.acquire()
    await final.failure()

    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 1


@pytest.mark.asyncio
async def test_transitions_to_half_open_after_recovery_timeout():
    breaker = CircuitBreaker(
        "test-recovery",
        failure_threshold=1,
        recovery_timeout_seconds=0.05,
    )

    permit = await breaker.acquire()
    await permit.failure()

    assert breaker.state == CircuitState.OPEN

    await asyncio.sleep(0.07)

    probe = await breaker.acquire()

    assert breaker.state == CircuitState.HALF_OPEN
    assert probe._is_probe is True


@pytest.mark.asyncio
async def test_only_one_probe_is_allowed_in_half_open():
    breaker = CircuitBreaker(
        "test-single-probe",
        failure_threshold=1,
        recovery_timeout_seconds=0.05,
    )

    permit = await breaker.acquire()
    await permit.failure()

    await asyncio.sleep(0.07)

    probe = await breaker.acquire()

    with pytest.raises(CircuitOpenError):
        await breaker.acquire()

    await probe.success()

    assert breaker.state == CircuitState.CLOSED


@pytest.mark.asyncio
async def test_failed_probe_reopens_circuit():
    breaker = CircuitBreaker(
        "test-failed-probe",
        failure_threshold=1,
        recovery_timeout_seconds=0.05,
    )

    permit = await breaker.acquire()
    await permit.failure()

    await asyncio.sleep(0.07)

    probe = await breaker.acquire()
    await probe.failure()

    assert breaker.state == CircuitState.OPEN


@pytest.mark.asyncio
async def test_old_permit_cannot_close_newly_opened_circuit():
    breaker = CircuitBreaker(
        "test-generation",
        failure_threshold=1,
        recovery_timeout_seconds=10,
    )

    old_permit = await breaker.acquire()
    failing_permit = await breaker.acquire()

    await failing_permit.failure()

    assert breaker.state == CircuitState.OPEN

    await old_permit.success()

    assert breaker.state == CircuitState.OPEN


@pytest.mark.asyncio
async def test_permit_completion_is_idempotent():
    breaker = CircuitBreaker("test-idempotent")

    permit = await breaker.acquire()

    await permit.failure()
    await permit.failure()
    await permit.success()

    assert breaker.failure_count == 1


@pytest.mark.asyncio
async def test_permit_failure_survives_caller_cancellation():
    breaker = CircuitBreaker(
        "test-cancellation-safety",
        failure_threshold=1,
        recovery_timeout_seconds=10,
    )
    permit = await breaker.acquire()

    await breaker._lock.acquire()
    task = asyncio.create_task(permit.failure())
    await asyncio.sleep(0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    breaker._lock.release()
    await asyncio.shield(permit._completion_task)

    assert breaker.state == CircuitState.OPEN
    assert permit._completed is True

    await permit.failure()
    assert breaker.state == CircuitState.OPEN


@pytest.mark.asyncio
async def test_transition_metrics_failure_does_not_break_circuit_state(
    monkeypatch,
):
    import app.circuit_breaker as circuit_module

    breaker = CircuitBreaker(
        "test-transition-metrics-failure",
        failure_threshold=1,
        recovery_timeout_seconds=10,
    )
    permit = await breaker.acquire()

    def fail_transition_metric(*args, **kwargs):
        raise RuntimeError("simulated Prometheus failure")

    monkeypatch.setattr(
        circuit_module.CIRCUIT_TRANSITIONS,
        "labels",
        fail_transition_metric,
    )

    await permit.failure()

    assert breaker.state == CircuitState.OPEN
    assert breaker.failure_count == 1


@pytest.mark.asyncio
async def test_state_gauge_failure_does_not_break_transition(monkeypatch):
    import app.circuit_breaker as circuit_module

    breaker = CircuitBreaker(
        "test-state-gauge-failure",
        failure_threshold=1,
        recovery_timeout_seconds=10,
    )
    permit = await breaker.acquire()

    def fail_gauge_metric(*args, **kwargs):
        raise RuntimeError("simulated Prometheus gauge failure")

    monkeypatch.setattr(
        circuit_module.CIRCUIT_STATE,
        "labels",
        fail_gauge_metric,
    )

    await permit.failure()

    assert breaker.state == CircuitState.OPEN
    assert breaker.failure_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("rejection_state", ["open", "half_open"])
async def test_rejection_metrics_failure_preserves_circuit_rejection(
    monkeypatch,
    rejection_state,
):
    import time
    import app.circuit_breaker as circuit_module

    breaker = CircuitBreaker(
        f"test-rejection-metrics-{rejection_state}",
        failure_threshold=1,
        recovery_timeout_seconds=10,
    )

    initial_permit = await breaker.acquire()
    await initial_permit.failure()

    if rejection_state == "half_open":
        breaker.opened_at = time.monotonic() - 11
        probe = await breaker.acquire()
        assert breaker.state == CircuitState.HALF_OPEN
        assert probe._is_probe is True

    def fail_rejection_metric(*args, **kwargs):
        raise RuntimeError("simulated Prometheus rejection failure")

    monkeypatch.setattr(
        circuit_module.CIRCUIT_REJECTIONS,
        "labels",
        fail_rejection_metric,
    )

    with pytest.raises(CircuitOpenError) as exc_info:
        await breaker.acquire()

    assert exc_info.value.state == (
        CircuitState.OPEN
        if rejection_state == "open"
        else CircuitState.HALF_OPEN
    )

@pytest.mark.asyncio
async def test_abandoned_half_open_probe_reopens_circuit_without_counting_failure():
    import time

    breaker = CircuitBreaker(
        "test-abandoned-half-open-probe",
        failure_threshold=1,
        recovery_timeout_seconds=10,
    )

    initial_permit = await breaker.acquire()
    await initial_permit.failure()

    assert breaker.state == CircuitState.OPEN
    assert breaker.failure_count == 1

    expired_opened_at = time.monotonic() - 11
    breaker.opened_at = expired_opened_at

    probe = await breaker.acquire()

    assert breaker.state == CircuitState.HALF_OPEN
    assert breaker._probe_in_flight is True
    assert probe._is_probe is True

    await probe.abandon()

    assert breaker.state == CircuitState.OPEN
    assert breaker._probe_in_flight is False
    assert breaker.opened_at > expired_opened_at
    assert breaker.failure_count == 1

    with pytest.raises(CircuitOpenError) as exc_info:
        await breaker.acquire()

    assert exc_info.value.state == CircuitState.OPEN

@pytest.mark.asyncio
async def test_concurrent_half_open_acquisitions_allow_exactly_one_probe():
    import time

    breaker = CircuitBreaker(
        "test-concurrent-half-open-probes",
        failure_threshold=1,
        recovery_timeout_seconds=10,
    )

    initial_permit = await breaker.acquire()
    await initial_permit.failure()

    assert breaker.state == CircuitState.OPEN

    breaker.opened_at = time.monotonic() - 11

    results = await asyncio.gather(
        *(breaker.acquire() for _ in range(20)),
        return_exceptions=True,
    )

    permits = [
        result for result in results
        if not isinstance(result, BaseException)
    ]
    rejections = [
        result for result in results
        if isinstance(result, CircuitOpenError)
    ]

    assert len(permits) == 1
    assert len(rejections) == 19
    assert permits[0]._is_probe is True
    assert breaker.state == CircuitState.HALF_OPEN
    assert breaker._probe_in_flight is True

    await permits[0].success()

    assert breaker.state == CircuitState.CLOSED
    assert breaker._probe_in_flight is False

def test_circuit_breaker_rejects_empty_provider():
    with pytest.raises(ValueError, match="provider must not be empty"):
        CircuitBreaker("   ")


def test_circuit_breaker_rejects_oversized_recovery_timeout():
    with pytest.raises(
        ValueError,
        match="recovery_timeout_seconds must be finite and positive",
    ):
        CircuitBreaker(
            "test-oversized-timeout",
            recovery_timeout_seconds=10**10000,
        )


@pytest.mark.asyncio
async def test_stale_permit_failure_cannot_modify_new_circuit_generation():
    breaker = CircuitBreaker(
        "test-stale-failure",
        failure_threshold=1,
        recovery_timeout_seconds=10,
    )

    old_permit = await breaker.acquire()
    triggering_permit = await breaker.acquire()

    await triggering_permit.failure()

    assert breaker.state == CircuitState.OPEN
    opened_at = breaker.opened_at

    await old_permit.failure()

    assert breaker.state == CircuitState.OPEN
    assert breaker.failure_count == 1
    assert breaker.opened_at == opened_at


@pytest.mark.asyncio
async def test_stale_permit_abandon_cannot_modify_new_circuit_generation():
    breaker = CircuitBreaker(
        "test-stale-abandon",
        failure_threshold=1,
        recovery_timeout_seconds=10,
    )

    old_permit = await breaker.acquire()
    triggering_permit = await breaker.acquire()

    await triggering_permit.failure()

    assert breaker.state == CircuitState.OPEN
    opened_at = breaker.opened_at

    await old_permit.abandon()

    assert breaker.state == CircuitState.OPEN
    assert breaker.failure_count == 1
    assert breaker.opened_at == opened_at


@pytest.mark.asyncio
async def test_abandon_regular_permit_does_not_count_as_failure():
    breaker = CircuitBreaker(
        "test-abandon-regular-permit",
        failure_threshold=2,
    )

    permit = await breaker.acquire()
    await permit.abandon()

    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 0
    assert breaker._probe_in_flight is False
