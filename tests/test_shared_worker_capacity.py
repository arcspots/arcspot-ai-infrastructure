"""Worker capacity shared by several gateways through Redis."""

import asyncio

import fakeredis
import pytest
import pytest_asyncio
from prometheus_client import REGISTRY

from app.coordination import (
    CoordinationUnavailable,
    RedisCoordinator,
    SharedWorkerCapacity,
    load_coordinator,
    load_shared_worker_capacity,
)
from app.orchestration import (
    InferenceOrchestrator,
    NoAvailableWorker,
    WorkerRecord,
    WorkerRegistry,
)


class FakeProvider:
    name = "mock"


def sample(name, labels=None):
    return REGISTRY.get_sample_value(name, labels or {}) or 0


async def until(condition):
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.005)


@pytest.fixture
def server():
    return fakeredis.FakeServer()


@pytest_asyncio.fixture
async def gateway(server):
    """Create the coordinator of one more gateway on the same Redis."""
    created = []

    async def create(lease_ttl_seconds=60.0):
        coordinator = RedisCoordinator(
            fakeredis.FakeAsyncRedis(server=server),
            timeout_seconds=2,
            retry_seconds=0.01,
            worker_lease_ttl_seconds=lease_ttl_seconds,
        )
        await coordinator.start()
        created.append(coordinator)
        return coordinator

    yield create

    for coordinator in created:
        await coordinator.close()


def orchestrator(coordinator, *workers):
    """One gateway that knows the same workers as the others."""
    registry = WorkerRegistry()

    for worker_id, slots, tokens in workers:
        registry.register(
            WorkerRecord(
                worker_id,
                FakeProvider(),
                max_concurrency=slots,
                health_status="HEALTHY",
                token_capacity=tokens,
            )
        )

    return InferenceOrchestrator(
        registry, shared_capacity=SharedWorkerCapacity(coordinator)
    )


async def flushed(*coordinators):
    await until(lambda: not any(c.pending_settlements for c in coordinators))


# --------------------------------------------------------------- shared leases


@pytest.mark.asyncio
async def test_gateways_share_the_slots_of_a_worker(gateway):
    one = SharedWorkerCapacity(await gateway())
    two = SharedWorkerCapacity(await gateway())
    full = sample("arcspot_shared_worker_capacity_full_total", {"worker_id": "a"})

    first = await one.reserve("a", slots=2, token_limit=None, tokens=0)
    second = await two.reserve("a", slots=2, token_limit=None, tokens=0)

    assert first is not None and second is not None
    assert await one.reserve("a", slots=2, token_limit=None, tokens=0) is None
    assert await two.reserve("b", slots=2, token_limit=None, tokens=0) is not None
    assert (
        sample("arcspot_shared_worker_capacity_full_total", {"worker_id": "a"})
        == full + 1
    )


@pytest.mark.asyncio
async def test_gateways_share_the_token_budget_of_a_worker(gateway):
    one = SharedWorkerCapacity(await gateway())
    two = SharedWorkerCapacity(await gateway())

    assert await one.reserve("a", slots=10, token_limit=100, tokens=60)
    assert await two.reserve("a", slots=10, token_limit=100, tokens=50) is None
    assert await two.reserve("a", slots=10, token_limit=100, tokens=40)


@pytest.mark.asyncio
async def test_concurrent_gateways_cannot_exceed_the_slots(gateway):
    gateways = [SharedWorkerCapacity(await gateway()) for _ in range(3)]

    leases = await asyncio.gather(
        *(
            shared.reserve("a", slots=4, token_limit=None, tokens=0)
            for shared in gateways
            for _ in range(5)
        )
    )

    assert sum(lease is not None for lease in leases) == 4


@pytest.mark.asyncio
async def test_released_lease_frees_the_slot_for_another_gateway(gateway):
    first_coordinator = await gateway()
    one = SharedWorkerCapacity(first_coordinator)
    two = SharedWorkerCapacity(await gateway())
    lease = await one.reserve("a", slots=1, token_limit=None, tokens=0)

    assert await two.reserve("a", slots=1, token_limit=None, tokens=0) is None

    one.release(lease)
    await flushed(first_coordinator)

    assert await two.reserve("a", slots=1, token_limit=None, tokens=0)


@pytest.mark.asyncio
async def test_lease_of_a_crashed_gateway_expires(gateway, server):
    # A gateway that stops renewing: its coordinator never started.
    crashed = RedisCoordinator(
        fakeredis.FakeAsyncRedis(server=server),
        timeout_seconds=2,
        worker_lease_ttl_seconds=0.2,
    )
    other = SharedWorkerCapacity(await gateway())

    assert await SharedWorkerCapacity(crashed).reserve(
        "a", slots=1, token_limit=None, tokens=0
    )
    assert await other.reserve("a", slots=1, token_limit=None, tokens=0) is None

    await asyncio.sleep(0.3)

    assert await other.reserve("a", slots=1, token_limit=None, tokens=0)
    await crashed._client.aclose()


@pytest.mark.asyncio
async def test_running_gateway_keeps_its_lease_alive(gateway):
    one = SharedWorkerCapacity(await gateway(lease_ttl_seconds=0.2))
    two = SharedWorkerCapacity(await gateway(lease_ttl_seconds=0.2))

    assert await one.reserve("a", slots=1, token_limit=None, tokens=0)

    # Several lease lifetimes: only the renewal keeps the slot taken.
    await asyncio.sleep(0.6)

    assert await two.reserve("a", slots=1, token_limit=None, tokens=0) is None


@pytest.mark.asyncio
async def test_release_is_not_undone_by_a_late_renewal(gateway, server):
    coordinator = await gateway()
    shared = SharedWorkerCapacity(coordinator)
    lease = await shared.reserve("a", slots=1, token_limit=None, tokens=0)

    shared.release(lease)
    await flushed(coordinator)
    await coordinator._call(
        coordinator._renew_worker, [lease.key], [60_000, lease.member]
    )

    assert await shared.reserve("a", slots=1, token_limit=None, tokens=0)


@pytest.mark.asyncio
async def test_lost_answer_releases_the_lease(gateway, server):
    coordinator = await gateway()
    coordinator._timeout_seconds = 0.05
    original = coordinator._reserve_worker

    async def slow(*args):
        result = await original(*args)
        await asyncio.sleep(1)
        return result

    coordinator._reserve_worker = slow

    with pytest.raises(CoordinationUnavailable):
        await SharedWorkerCapacity(coordinator).reserve(
            "a", slots=1, token_limit=None, tokens=0
        )

    coordinator._reserve_worker = original
    await until(lambda: not coordinator.degraded)
    await flushed(coordinator)

    assert await SharedWorkerCapacity(await gateway()).reserve(
        "a", slots=1, token_limit=None, tokens=0
    )


@pytest.mark.asyncio
async def test_unavailable_redis_raises_for_the_local_fallback(gateway, server):
    coordinator = await gateway()
    server.connected = False

    with pytest.raises(CoordinationUnavailable):
        await SharedWorkerCapacity(coordinator).reserve(
            "a", slots=1, token_limit=None, tokens=0
        )

    # Once degraded, requests do not wait for Redis at all.
    with pytest.raises(CoordinationUnavailable):
        await SharedWorkerCapacity(coordinator).reserve(
            "a", slots=1, token_limit=None, tokens=0
        )
    assert coordinator.pending_settlements <= 1


# ---------------------------------------------------------------- orchestrator


@pytest.mark.asyncio
async def test_second_gateway_routes_around_a_worker_busy_elsewhere(gateway):
    workers = [("a", 1, None), ("b", 1, None)]
    one = orchestrator(await gateway(), *workers)
    two = orchestrator(await gateway(), *workers)

    first = await one.acquire()
    second = await two.acquire()

    # Locally both workers are idle in the second gateway, and "a" sorts
    # first; the shared count sends it to "b".
    assert first.worker.worker_id == "a"
    assert second.worker.worker_id == "b"

    with pytest.raises(NoAvailableWorker):
        await one.acquire()


@pytest.mark.asyncio
async def test_released_request_frees_the_worker_for_other_gateways(gateway):
    first_coordinator = await gateway()
    one = orchestrator(first_coordinator, ("a", 1, None))
    two = orchestrator(await gateway(), ("a", 1, None))
    lease = await one.acquire()

    with pytest.raises(NoAvailableWorker):
        await two.acquire()

    await lease.release()
    await flushed(first_coordinator)

    assert (await two.acquire()).worker.worker_id == "a"
    assert one.registry.get("a").active_requests == 0


@pytest.mark.asyncio
async def test_token_budget_is_shared_between_gateways(gateway):
    workers = [("a", 4, 100), ("b", 4, 100)]
    one = orchestrator(await gateway(), *workers)
    two = orchestrator(await gateway(), *workers)

    assert (await one.acquire(token_count=70)).worker.worker_id == "a"
    assert (await two.acquire(token_count=70)).worker.worker_id == "b"

    with pytest.raises(NoAvailableWorker):
        await two.acquire(token_count=70)

    # Locally the second gateway still has 100 tokens for "a".
    assert two.registry.get("a").token_budget.available == 100
    assert (await two.acquire(token_count=30)).worker.worker_id == "a"


@pytest.mark.asyncio
async def test_lower_health_worker_is_used_when_healthy_ones_are_busy(gateway):
    workers = [("a", 1, None), ("b", 1, None)]
    one = orchestrator(await gateway(), *workers)
    two = orchestrator(await gateway(), *workers)
    await two.set_health_status("b", "DEGRADED")
    await one.set_health_status("b", "DEGRADED")

    assert (await one.acquire()).worker.worker_id == "a"
    assert (await two.acquire()).worker.worker_id == "b"


@pytest.mark.asyncio
async def test_gateway_without_redis_keeps_routing_with_local_limits(
    gateway, server
):
    one = orchestrator(await gateway(), ("a", 1, None))
    server.connected = False

    lease = await one.acquire()

    assert lease.worker.worker_id == "a"
    with pytest.raises(NoAvailableWorker):
        await one.acquire()

    await lease.release()
    assert one.registry.get("a").active_requests == 0


@pytest.mark.asyncio
async def test_cancelled_routing_does_not_hold_a_shared_slot(gateway):
    first_coordinator = await gateway()
    one = orchestrator(first_coordinator, ("a", 1, None))
    original = first_coordinator._reserve_worker
    started = asyncio.Event()

    async def slow(*args):
        result = await original(*args)
        started.set()
        await asyncio.sleep(1)
        return result

    first_coordinator._reserve_worker = slow
    task = asyncio.create_task(one.acquire())
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    first_coordinator._reserve_worker = original
    await flushed(first_coordinator)

    two = orchestrator(await gateway(), ("a", 1, None))
    assert (await two.acquire()).worker.worker_id == "a"
    assert one.registry.get("a").active_requests == 0


# ----------------------------------------------------------------- settings


def test_worker_capacity_is_shared_only_when_asked():
    coordinator = load_coordinator({"ARCSPOT_REDIS_URL": "redis://localhost:1"})

    assert load_shared_worker_capacity(coordinator, {}) is None
    assert (
        load_shared_worker_capacity(
            coordinator, {"ARCSPOT_SHARE_WORKER_CAPACITY": "false"}
        )
        is None
    )
    assert isinstance(
        load_shared_worker_capacity(
            coordinator, {"ARCSPOT_SHARE_WORKER_CAPACITY": "true"}
        ),
        SharedWorkerCapacity,
    )


def test_sharing_worker_capacity_needs_redis_and_a_valid_flag():
    with pytest.raises(ValueError, match="ARCSPOT_REDIS_URL"):
        load_shared_worker_capacity(None, {"ARCSPOT_SHARE_WORKER_CAPACITY": "1"})

    coordinator = load_coordinator({"ARCSPOT_REDIS_URL": "redis://localhost:1"})
    with pytest.raises(ValueError, match="true or false"):
        load_shared_worker_capacity(
            coordinator, {"ARCSPOT_SHARE_WORKER_CAPACITY": "maybe"}
        )
