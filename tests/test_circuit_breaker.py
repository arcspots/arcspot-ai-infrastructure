import asyncio

import pytest

from app.circuit_breaker import (
    CircuitBreaker,
    CircuitOpenError,
    CircuitState,
)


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
