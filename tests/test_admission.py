import asyncio

import pytest

from app.admission import (
    AdmissionController,
    AdmissionRejected,
    AdmissionTimeout,
)


@pytest.mark.asyncio
async def test_acquire_and_release_slot():
    controller = AdmissionController(
        max_concurrency=1,
        max_queue_size=2,
        queue_timeout_seconds=1,
    )

    lease = await controller.acquire()

    assert controller.active == 1
    assert controller.waiting == 0

    await lease.release()

    assert controller.active == 0


@pytest.mark.asyncio
async def test_queue_accepts_waiting_request():
    controller = AdmissionController(
        max_concurrency=1,
        max_queue_size=1,
        queue_timeout_seconds=2,
    )

    first = await controller.acquire()

    async def waiting_request():
        lease = await controller.acquire()
        return lease

    task = asyncio.create_task(waiting_request())

    await asyncio.sleep(0.05)

    assert controller.active == 1
    assert controller.waiting == 1

    await first.release()

    second = await task

    assert controller.active == 1
    assert controller.waiting == 0

    await second.release()

    assert controller.active == 0


@pytest.mark.asyncio
async def test_queue_rejects_when_full():
    controller = AdmissionController(
        max_concurrency=1,
        max_queue_size=1,
        queue_timeout_seconds=2,
    )

    first = await controller.acquire()

    task = asyncio.create_task(controller.acquire())

    await asyncio.sleep(0.05)

    with pytest.raises(AdmissionRejected):
        await controller.acquire()

    await first.release()

    second = await task
    await second.release()

    assert controller.active == 0
    assert controller.waiting == 0


@pytest.mark.asyncio
async def test_queue_timeout():
    controller = AdmissionController(
        max_concurrency=1,
        max_queue_size=1,
        queue_timeout_seconds=0.1,
    )

    first = await controller.acquire()

    with pytest.raises(AdmissionTimeout):
        await controller.acquire()

    assert controller.active == 1
    assert controller.waiting == 0

    await first.release()


@pytest.mark.asyncio
async def test_lease_release_is_idempotent():
    controller = AdmissionController(
        max_concurrency=1,
        max_queue_size=0,
    )

    lease = await controller.acquire()

    await lease.release()
    await lease.release()

    assert controller.active == 0


@pytest.mark.asyncio
async def test_cancelled_waiter_is_removed_from_queue():
    controller = AdmissionController(
        max_concurrency=1,
        max_queue_size=2,
        queue_timeout_seconds=2,
    )

    first = await controller.acquire()

    task = asyncio.create_task(controller.acquire())

    await asyncio.sleep(0.05)

    assert controller.waiting == 1

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert controller.waiting == 0
    assert controller.active == 1

    await first.release()

    assert controller.active == 0


@pytest.mark.asyncio
async def test_admission_release_survives_caller_cancellation():
    controller = AdmissionController(
        max_concurrency=1,
        max_queue_size=1,
        queue_timeout_seconds=1,
    )
    lease = await controller.acquire()

    await controller._condition.acquire()
    task = asyncio.create_task(lease.release())
    await asyncio.sleep(0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    controller._condition.release()
    await asyncio.shield(lease._release_task)

    assert controller.active == 0

    await lease.release()
    assert controller.active == 0


@pytest.mark.parametrize(
    ("configuration", "message"),
    [
        ({"max_concurrency": 0}, "max_concurrency must be at least 1"),
        ({"max_queue_size": -1}, "max_queue_size cannot be negative"),
        ({"queue_timeout_seconds": 0}, "queue_timeout_seconds must be positive"),
    ],
)
def test_admission_rejects_invalid_configuration(configuration, message):
    with pytest.raises(ValueError, match=message):
        AdmissionController(**configuration)


@pytest.mark.asyncio
async def test_release_without_active_slot_raises_runtime_error():
    controller = AdmissionController(
        max_concurrency=1,
        max_queue_size=0,
    )

    with pytest.raises(
        RuntimeError,
        match="Admission controller released without an active slot",
    ):
        await controller.release()

    assert controller.active == 0
    assert controller.waiting == 0
