"""Client limits shared by several gateways through Redis."""

import asyncio
import json
from types import SimpleNamespace

import fakeredis
import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

import app.coordination as coordination
from app.api_keys import hash_api_key, load_api_keys
from app.coordination import (
    CoordinationUnavailable,
    RedisCoordinator,
    SharedRateLimiter,
    SharedTokenQuota,
    load_coordinator,
)
from app.main import app
from app.rate_limit import TokenBucketRateLimiter
from app.token_quota import SECONDS_PER_DAY, DailyTokenQuota, TokenLimitExceeded

# 10 estimated prompt tokens + 10 output.
REQUEST = SimpleNamespace(
    messages=[SimpleNamespace(content="x" * 40)], max_tokens=10
)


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

    async def create():
        coordinator = RedisCoordinator(
            fakeredis.FakeAsyncRedis(server=server),
            timeout_seconds=2,
            retry_seconds=0.01,
        )
        await coordinator.start()
        created.append(coordinator)
        return coordinator

    yield create

    for coordinator in created:
        await coordinator.close()


def limiter(coordinator, capacity=3, refill_rate=0.001, scope="key"):
    return SharedRateLimiter(
        coordinator,
        TokenBucketRateLimiter(capacity=capacity, refill_rate=refill_rate),
        scope=scope,
    )


async def flushed(*coordinators):
    await until(lambda: not any(c.pending_settlements for c in coordinators))


# ------------------------------------------------------------------- rate limit


@pytest.mark.asyncio
async def test_gateways_draw_from_one_bucket(gateway):
    first, second = limiter(await gateway()), limiter(await gateway())
    rejections = sample("arcspot_rate_limit_rejected_total")

    results = [
        await turn.allow("a") for turn in (first, second, first, second)
    ]

    assert [allowed for allowed, _ in results] == [True, True, True, False]
    assert results[0][1] == 0
    assert 900 < results[3][1] <= 1000
    assert sample("arcspot_rate_limit_rejected_total") == rejections + 1


@pytest.mark.asyncio
async def test_concurrent_requests_cannot_exceed_the_shared_bucket(gateway):
    first = limiter(await gateway(), capacity=10)
    second = limiter(await gateway(), capacity=10)

    results = await asyncio.gather(
        *(turn.allow("a") for turn in (first, second) for _ in range(15))
    )

    assert sum(allowed for allowed, _ in results) == 10


@pytest.mark.asyncio
async def test_shared_bucket_refills_up_to_its_capacity(gateway):
    shared = limiter(await gateway(), capacity=2, refill_rate=20)

    assert [(await shared.allow("a"))[0] for _ in range(3)] == [
        True, True, False,
    ]
    await asyncio.sleep(0.3)
    assert [(await shared.allow("a"))[0] for _ in range(3)] == [
        True, True, False,
    ]


@pytest.mark.asyncio
async def test_clients_and_scopes_have_separate_buckets(gateway):
    coordinator = await gateway()
    keys = limiter(coordinator, capacity=1)
    addresses = limiter(coordinator, capacity=1, scope="address")

    assert (await keys.allow("a"))[0]
    assert (await keys.allow("b"))[0]
    assert (await addresses.allow("a"))[0]
    assert not (await keys.allow("a"))[0]


# ------------------------------------------------------------------ token quota


@pytest.mark.asyncio
async def test_gateways_share_reserved_and_used_tokens(gateway):
    one, two = await gateway(), await gateway()
    first, second = (SharedTokenQuota(c, "a", 39) for c in (one, two))
    rejected = "arcspot_api_key_token_limit_rejected_total"
    rejections = sample(rejected, {"key_id": "a"})

    reservation = await first.acquire(REQUEST)

    # Blocked only by a request in flight on the other gateway.
    with pytest.raises(TokenLimitExceeded) as exc:
        await second.acquire(REQUEST)
    assert exc.value.retry_after == 1.0
    assert second.reserved_tokens == 0

    reservation.charge({"prompt_tokens": 10, "completion_tokens": 9})
    await flushed(one)
    (await second.acquire(REQUEST)).charge(None)
    await flushed(two)

    # Blocked by used tokens, although this gateway served only 19 of them.
    with pytest.raises(TokenLimitExceeded) as exc:
        await first.acquire(REQUEST)
    assert exc.value.retry_after > 1
    assert first.used_tokens == 19
    assert sample(rejected, {"key_id": "a"}) == rejections + 2


@pytest.mark.asyncio
async def test_released_reservation_frees_the_shared_tokens(gateway):
    one, two = await gateway(), await gateway()

    (await SharedTokenQuota(one, "a", 20).acquire(REQUEST)).release()
    await flushed(one)

    await SharedTokenQuota(two, "a", 20).acquire(REQUEST)


@pytest.mark.asyncio
async def test_usage_starts_again_the_next_day(gateway):
    now = [5 * SECONDS_PER_DAY + 1]
    coordinator = await gateway()
    quota = SharedTokenQuota(coordinator, "a", 20, clock=lambda: now[0])
    (await quota.acquire(REQUEST)).charge(None)
    await flushed(coordinator)

    with pytest.raises(TokenLimitExceeded):
        await quota.acquire(REQUEST)

    now[0] += SECONDS_PER_DAY
    await quota.acquire(REQUEST)


@pytest.mark.asyncio
async def test_reservation_of_a_crashed_gateway_expires(gateway, monkeypatch):
    monkeypatch.setattr(coordination, "RESERVATION_TTL_SECONDS", 1)
    crashed, alive = await gateway(), await gateway()
    await SharedTokenQuota(crashed, "a", 20).acquire(REQUEST)
    quota = SharedTokenQuota(alive, "a", 20)

    with pytest.raises(TokenLimitExceeded):
        await quota.acquire(REQUEST)

    await asyncio.sleep(2.1)
    await quota.acquire(REQUEST)


@pytest.mark.asyncio
async def test_repeated_settlement_is_charged_once(gateway):
    coordinator = await gateway()
    keys = ["used", "reserved", "settled"]

    for _ in range(3):
        coordinator.settle_tokens(keys, member="r:20", tokens=20)
    await flushed(coordinator)

    assert await coordinator._client.get("used") == b"20"


@pytest.mark.asyncio
async def test_cancelled_reservation_is_returned_in_any_order(
    gateway, monkeypatch
):
    coordinator = await gateway()
    quota = SharedTokenQuota(coordinator, "a", 20)
    reserve = coordinator.reserve_tokens
    late = []

    async def cancelled(*args, **kwargs):
        late.append((args, kwargs))
        raise asyncio.CancelledError

    monkeypatch.setattr(coordinator, "reserve_tokens", cancelled)
    with pytest.raises(asyncio.CancelledError):
        await quota.acquire(REQUEST)
    monkeypatch.undo()

    assert quota.reserved_tokens == 0
    await flushed(coordinator)

    # The command of the cancelled request reaches Redis after its release.
    args, kwargs = late[0]
    await reserve(*args, **kwargs)
    await quota.acquire(REQUEST)


# --------------------------------------------------------------------- failures


@pytest.mark.asyncio
async def test_without_redis_each_gateway_applies_its_own_limits(
    gateway, server
):
    coordinator = await gateway()
    shared = limiter(coordinator, capacity=2)
    quota = SharedTokenQuota(coordinator, "a", 20)
    errors = sample("arcspot_coordination_errors_total")
    server.connected = False

    assert [(await shared.allow("a"))[0] for _ in range(3)] == [
        True, True, False,
    ]
    (await quota.acquire(REQUEST)).charge(None)
    with pytest.raises(TokenLimitExceeded):
        await quota.acquire(REQUEST)

    assert coordinator.degraded
    assert sample("arcspot_coordination_degraded") == 1
    assert sample("arcspot_coordination_errors_total") > errors


@pytest.mark.asyncio
async def test_usage_during_an_outage_is_shared_after_recovery(
    gateway, server
):
    one = await gateway()
    server.connected = False
    (await SharedTokenQuota(one, "a", 20).acquire(REQUEST)).charge(None)
    assert one.pending_settlements == 1
    assert sample("arcspot_coordination_pending_settlements") == 1

    # Recovery needs no request.
    server.connected = True
    await until(lambda: not one.degraded)
    await flushed(one)
    assert sample("arcspot_coordination_degraded") == 0

    with pytest.raises(TokenLimitExceeded):
        await SharedTokenQuota(await gateway(), "a", 20).acquire(REQUEST)


@pytest.mark.asyncio
async def test_slow_redis_delays_only_the_first_request(gateway):
    coordinator = await gateway()
    coordinator._timeout_seconds = 0.05
    coordinator._retry_seconds = 60
    calls = []

    async def hang(*args):
        calls.append(args)
        await asyncio.sleep(60)

    coordinator._take_token = hang
    shared = limiter(coordinator)

    assert (await shared.allow("a"))[0]
    assert (await shared.allow("a"))[0]
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_unavailable_redis_does_not_stop_startup_or_shutdown(server):
    server.connected = False
    coordinator = RedisCoordinator(fakeredis.FakeAsyncRedis(server=server))
    await coordinator.start()
    coordinator.settle_tokens(["u", "r", "s"], member="r:1", tokens=1)

    with pytest.raises(CoordinationUnavailable):
        await coordinator.take_token("k", 1, 1)

    async with asyncio.timeout(1):
        await coordinator.close()
    assert sample("arcspot_coordination_degraded") == 0


@pytest.mark.asyncio
async def test_close_sends_the_remaining_usage(gateway, server):
    one = await gateway()
    (await SharedTokenQuota(one, "a", 20).acquire(REQUEST)).charge(None)
    await one.close()

    with pytest.raises(TokenLimitExceeded):
        await SharedTokenQuota(await gateway(), "a", 20).acquire(REQUEST)


# ---------------------------------------------------------------- configuration


@pytest.mark.parametrize("environ", [{}, {"ARCSPOT_REDIS_URL": "  "}])
def test_coordination_is_off_by_default(environ):
    assert load_coordinator(environ) is None


@pytest.mark.parametrize(
    "environ",
    [
        {"ARCSPOT_REDIS_URL": "http://user:hunter2@host"},
        {"ARCSPOT_REDIS_URL": "redis://user:hunter2@host:port"},
        {
            "ARCSPOT_REDIS_URL": "redis://user:hunter2@host",
            "ARCSPOT_REDIS_TIMEOUT_SECONDS": "0",
        },
        {
            "ARCSPOT_REDIS_URL": "redis://user:hunter2@host",
            "ARCSPOT_REDIS_TIMEOUT_SECONDS": "soon",
        },
    ],
)
def test_invalid_configuration_stops_startup_without_leaking(environ):
    with pytest.raises(ValueError, match="ARCSPOT_REDIS_") as exc:
        load_coordinator(environ)

    assert "hunter2" not in str(exc.value)


def test_only_keys_with_a_daily_limit_share_a_quota():
    coordinator = load_coordinator({"ARCSPOT_REDIS_URL": "redis://localhost"})
    entries = [
        {"id": "a", "key_sha256": hash_api_key("a"), "daily_token_limit": 5},
        {"id": "b", "key_sha256": hash_api_key("b")},
    ]
    registry = load_api_keys(
        {"ARCSPOT_API_KEYS_JSON": json.dumps(entries)}, coordinator=coordinator
    )

    a, b = registry.authenticate("a"), registry.authenticate("b")
    assert isinstance(a.token_quota, SharedTokenQuota)
    assert type(b.token_quota) is DailyTokenQuota
    assert isinstance(a.rate_limiter, SharedRateLimiter)
    assert isinstance(b.rate_limiter, SharedRateLimiter)


# ------------------------------------------------------------------------- HTTP


@pytest.mark.parametrize("stream", [False, True])
def test_daily_usage_survives_a_gateway_restart(monkeypatch, server, stream):
    monkeypatch.setenv("ARCSPOT_MOCK_TOKEN_DELAY_MS", "0")
    monkeypatch.setenv(
        "ARCSPOT_API_KEYS_JSON",
        json.dumps(
            [
                {
                    "id": "a",
                    "key_sha256": hash_api_key("secret"),
                    "daily_token_limit": 13,
                }
            ]
        ),
    )
    monkeypatch.setattr(
        "app.main.load_coordinator",
        lambda: RedisCoordinator(
            fakeredis.FakeAsyncRedis(server=server), timeout_seconds=2
        ),
    )

    def send():
        # Reserves 10 prompt + 2 output tokens.
        with TestClient(app) as client:
            return client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer secret"},
                json={
                    "model": "arcspot-mock",
                    "messages": [{"role": "user", "content": "x" * 40}],
                    "max_tokens": 2,
                    "stream": stream,
                },
            )

    assert send().status_code == 200
    rejected = send()
    assert rejected.status_code == 429
    assert rejected.json()["detail"] == "Daily token limit exceeded."


def test_address_limit_is_shared_without_api_keys(monkeypatch, server):
    monkeypatch.setenv("ARCSPOT_RATE_LIMIT_CAPACITY", "2")
    monkeypatch.setenv("ARCSPOT_RATE_LIMIT_REFILL_RATE", "0.001")
    monkeypatch.setenv("ARCSPOT_MOCK_TOKEN_DELAY_MS", "0")
    monkeypatch.setattr(
        "app.main.load_coordinator",
        lambda: RedisCoordinator(
            fakeredis.FakeAsyncRedis(server=server), timeout_seconds=2
        ),
    )
    body = {
        "model": "arcspot-mock",
        "messages": [{"role": "user", "content": "hi"}],
    }
    statuses = []

    for _ in range(3):
        with TestClient(app) as client:
            statuses.append(
                client.post("/v1/chat/completions", json=body).status_code
            )

    assert statuses == [200, 200, 429]
