"""Client limits and worker capacity shared by several gateways through Redis.

Optional. Without ARCSPOT_REDIS_URL nothing here is used and every limit stays
in the memory of one gateway. Worker capacity is shared only when
ARCSPOT_SHARE_WORKER_CAPACITY is also set. While Redis cannot be reached, each
gateway falls back to its own limits instead of rejecting requests.
"""

import asyncio
from collections import deque
from functools import partial
import logging
import math
import os
import time
from typing import Any, Mapping, NamedTuple
from uuid import uuid4

from prometheus_client import Counter, Gauge
from redis.asyncio import BlockingConnectionPool, Redis

from app.rate_limit import RATE_LIMIT_REJECTIONS, TokenBucketRateLimiter
from app.token_quota import (
    API_KEY_TOKEN_LIMIT_REJECTIONS,
    SECONDS_PER_DAY,
    DailyTokenQuota,
    TokenLimitExceeded,
    TokenReservation,
)


REDIS_URL_ENV = "ARCSPOT_REDIS_URL"
REDIS_TIMEOUT_ENV = "ARCSPOT_REDIS_TIMEOUT_SECONDS"
SHARE_WORKER_CAPACITY_ENV = "ARCSPOT_SHARE_WORKER_CAPACITY"

# Frees what a crashed gateway had reserved. A request that runs for longer is
# still charged in full when it ends.
RESERVATION_TTL_SECONDS = 900

# How long a settled reservation is remembered, so that repeating a settlement
# whose answer was lost does not charge it twice.
SETTLED_TTL_SECONDS = 3600

MAX_PENDING_SETTLEMENTS = 100_000

# A worker lease that its gateway stops renewing, because the gateway crashed
# or lost Redis, frees its slot after this time. Renewal runs three times
# within it, so a long stream keeps its slot.
WORKER_LEASE_TTL_SECONDS = 60.0

logger = logging.getLogger(__name__)

COORDINATION_DEGRADED = Gauge(
    "arcspot_coordination_degraded",
    "Whether Redis is configured but unreachable, so limits apply per gateway",
)

COORDINATION_ERRORS = Counter(
    "arcspot_coordination_errors_total",
    "Total failed or timed out calls to Redis",
)

COORDINATION_PENDING = Gauge(
    "arcspot_coordination_pending_settlements",
    "Finished requests whose token usage or worker lease has not reached Redis yet",
)

SHARED_WORKER_CAPACITY_FULL = Counter(
    "arcspot_shared_worker_capacity_full_total",
    "Workers skipped because the leases of every gateway filled their capacity",
    ["worker_id"],
)


# Same token bucket as TokenBucketRateLimiter, on the clock of the Redis server.
_TAKE_TOKEN = """
local time = redis.call('TIME')
local now = tonumber(time[1]) + tonumber(time[2]) / 1000000
local capacity = tonumber(ARGV[1])
local refill_rate = tonumber(ARGV[2])
local bucket = redis.call('HMGET', KEYS[1], 'tokens', 'updated_at')
local tokens = capacity

if bucket[1] then
    local elapsed = math.max(0, now - tonumber(bucket[2]))
    tokens = math.min(capacity, tonumber(bucket[1]) + elapsed * refill_rate)
end

local allowed = 0
local retry_after = 0

if tokens >= 1 then
    tokens = tokens - 1
    allowed = 1
else
    retry_after = (1 - tokens) / refill_rate
end

redis.call('HSET', KEYS[1],
    'tokens', string.format('%.17g', tokens),
    'updated_at', string.format('%.6f', now))

-- A full bucket is the same as no bucket.
local full_in_ms = math.ceil((capacity - tokens) / refill_rate * 1000) + 1000
redis.call('PEXPIRE', KEYS[1], string.format('%.0f', math.min(full_in_ms, 1e12)))

return {allowed, string.format('%.17g', retry_after)}
"""

# KEYS: used tokens, reservations, settled marker.
# Returns whether it fits, and whether it would fit without the reservations.
_RESERVE_TOKENS = """
-- The request was cancelled and its settlement arrived first.
if redis.call('EXISTS', KEYS[3]) == 1 then
    return {1, 1}
end

local limit = tonumber(ARGV[1])
local demand = tonumber(ARGV[2])
local ttl = tonumber(ARGV[4])
local now = tonumber(redis.call('TIME')[1])

redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', now)

local used = tonumber(redis.call('GET', KEYS[1]) or '0')
local reserved = 0

for _, member in ipairs(redis.call('ZRANGE', KEYS[2], 0, -1)) do
    reserved = reserved + tonumber(string.match(member, ':(%d+)$'))
end

if used + reserved + demand > limit then
    return {0, used + demand <= limit and 1 or 0}
end

redis.call('ZADD', KEYS[2], now + ttl, ARGV[3])
redis.call('EXPIRE', KEYS[2], ttl)

return {1, 1}
"""

_SETTLE_TOKENS = """
if not redis.call('SET', KEYS[3], '1', 'NX', 'EX', ARGV[3]) then
    return 0
end

redis.call('ZREM', KEYS[2], ARGV[1])

if tonumber(ARGV[2]) > 0 then
    redis.call('INCRBY', KEYS[1], ARGV[2])
    redis.call('EXPIRE', KEYS[1], ARGV[4])
end

return 1
"""


# KEYS: leases of one worker, a sorted set scored by expiry in milliseconds.
# ARGV: slot limit, token limit (0 for none), tokens, member, lease TTL in ms.
_RESERVE_WORKER = """
local time = redis.call('TIME')
local now = tonumber(time[1]) * 1000 + math.floor(tonumber(time[2]) / 1000)
local ttl = tonumber(ARGV[5])

redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)

local leases = redis.call('ZRANGE', KEYS[1], 0, -1)

if #leases + 1 > tonumber(ARGV[1]) then
    return 0
end

local token_limit = tonumber(ARGV[2])

if token_limit > 0 then
    local reserved = tonumber(ARGV[3])

    for _, member in ipairs(leases) do
        reserved = reserved + tonumber(string.match(member, ':(%d+)$'))
    end

    if reserved > token_limit then
        return 0
    end
end

redis.call('ZADD', KEYS[1], now + ttl, ARGV[4])
redis.call('PEXPIRE', KEYS[1], ttl)

return 1
"""

# Extends leases that still exist. XX never brings back a lease that was
# released while this renewal was on its way.
_RENEW_WORKER = """
local time = redis.call('TIME')
local now = tonumber(time[1]) * 1000 + math.floor(tonumber(time[2]) / 1000)
local ttl = tonumber(ARGV[1])

for i = 2, #ARGV do
    redis.call('ZADD', KEYS[1], 'XX', now + ttl, ARGV[i])
end

redis.call('PEXPIRE', KEYS[1], ttl)

return 1
"""

_RELEASE_WORKER = """
redis.call('ZREM', KEYS[1], ARGV[1])
return 1
"""


class CoordinationUnavailable(Exception):
    """Redis did not answer, so the caller has to use its local limits."""


class _Settlement(NamedTuple):
    script: Any
    keys: list[str]
    args: list[Any]


class RedisCoordinator:
    """Runs the shared operations and tracks whether Redis is reachable.

    After a failure, requests stop calling Redis. A background task tries it
    again and then sends the token usage that was recorded in the meantime.
    """

    def __init__(
        self,
        client: Redis,
        *,
        timeout_seconds: float = 0.25,
        retry_seconds: float = 2.0,
        worker_lease_ttl_seconds: float = WORKER_LEASE_TTL_SECONDS,
    ):
        self._client = client
        self._timeout_seconds = timeout_seconds
        self._retry_seconds = retry_seconds
        self._take_token = client.register_script(_TAKE_TOKEN)
        self._reserve_tokens = client.register_script(_RESERVE_TOKENS)
        self._settle_tokens = client.register_script(_SETTLE_TOKENS)
        self._reserve_worker = client.register_script(_RESERVE_WORKER)
        self._renew_worker = client.register_script(_RENEW_WORKER)
        self._release_worker = client.register_script(_RELEASE_WORKER)
        self._worker_lease_ttl_ms = max(1, round(worker_lease_ttl_seconds * 1000))
        # Worker leases this gateway holds, by Redis key.
        self._worker_leases: dict[str, set[str]] = {}
        self._degraded = False
        self._pending: deque[_Settlement] = deque()
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._renew_task: asyncio.Task | None = None

    @property
    def degraded(self) -> bool:
        return self._degraded

    @property
    def pending_settlements(self) -> int:
        return len(self._pending)

    async def start(self) -> None:
        """Check the connection. An unreachable Redis does not stop the gateway."""
        await self._probe()
        self._task = asyncio.create_task(
            self._run(), name="arcspot-coordination"
        )
        self._renew_task = asyncio.create_task(
            self._renew_worker_leases(), name="arcspot-worker-lease-renewal"
        )

    async def close(self) -> None:
        """Send the remaining usage, for a short time, and disconnect."""
        if self._renew_task is not None:
            self._renew_task.cancel()
            await asyncio.gather(self._renew_task, return_exceptions=True)
            self._renew_task = None

        if self._task is not None:
            deadline = time.monotonic() + 2.0

            while (
                self._pending
                and not self._degraded
                and time.monotonic() < deadline
            ):
                await asyncio.sleep(0.01)

            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

        if self._pending:
            logger.warning(
                "Token usage of %d requests was not sent to Redis.",
                len(self._pending),
            )

        self._pending.clear()
        COORDINATION_PENDING.set(0)
        COORDINATION_DEGRADED.set(0)
        await self._client.aclose()

    async def take_token(
        self, key: str, capacity: int, refill_rate: float
    ) -> tuple[bool, float]:
        allowed, retry_after = await self._request(
            self._take_token, [key], [capacity, refill_rate]
        )
        return bool(allowed), float(retry_after)

    async def reserve_tokens(
        self, keys: list[str], *, limit: int, demand: int, member: str
    ) -> tuple[bool, bool]:
        fits, fits_later = await self._request(
            self._reserve_tokens,
            keys,
            [limit, demand, member, RESERVATION_TTL_SECONDS],
        )
        return bool(fits), bool(fits_later)

    def settle_tokens(
        self, keys: list[str], *, member: str, tokens: int
    ) -> None:
        """Queue the end of a reservation. Never waits, so it cannot be cancelled."""
        self._queue(
            _Settlement(
                self._settle_tokens,
                keys,
                [member, tokens, SETTLED_TTL_SECONDS, 2 * SECONDS_PER_DAY],
            )
        )

    async def reserve_worker(
        self,
        key: str,
        *,
        slots: int,
        token_limit: int,
        tokens: int,
        member: str,
    ) -> bool:
        """Take a slot and tokens of a worker if every gateway together has room."""
        if self._degraded:
            raise CoordinationUnavailable

        try:
            fits = await self._call(
                self._reserve_worker,
                [key],
                [slots, token_limit, tokens, member, self._worker_lease_ttl_ms],
            )
        except BaseException:
            # The lease may exist even though the answer was lost.
            self.release_worker(key, member)
            raise

        if fits:
            self._worker_leases.setdefault(key, set()).add(member)

        return bool(fits)

    def release_worker(self, key: str, member: str) -> None:
        """Queue the end of a worker lease. Never waits, so it cannot be cancelled."""
        leases = self._worker_leases.get(key)

        if leases is not None:
            leases.discard(member)

            if not leases:
                del self._worker_leases[key]

        self._queue(_Settlement(self._release_worker, [key], [member]))

    def _queue(self, settlement: _Settlement) -> None:
        if len(self._pending) >= MAX_PENDING_SETTLEMENTS:
            return

        self._pending.append(settlement)
        COORDINATION_PENDING.set(len(self._pending))
        self._wake.set()

    async def _renew_worker_leases(self) -> None:
        interval = self._worker_lease_ttl_ms / 3000

        while True:
            await asyncio.sleep(interval)

            if self._degraded:
                continue

            for key, members in list(self._worker_leases.items()):
                if not members:
                    continue

                try:
                    await self._call(
                        self._renew_worker,
                        [key],
                        [self._worker_lease_ttl_ms, *sorted(members)],
                    )
                except CoordinationUnavailable:
                    break

    async def _request(self, script, keys: list[str], args: list[Any]) -> Any:
        if self._degraded:
            raise CoordinationUnavailable

        return await self._call(script, keys, args)

    async def _call(self, operation, *args) -> Any:
        try:
            async with asyncio.timeout(self._timeout_seconds):
                result = await operation(*args)
        except Exception as exc:
            # Includes errors answered by Redis, such as a read-only replica.
            COORDINATION_ERRORS.inc()
            self._set_degraded(True, exc)
            raise CoordinationUnavailable from exc

        return result

    async def _probe(self) -> None:
        try:
            await self._call(self._client.ping)
        except CoordinationUnavailable:
            return

        self._set_degraded(False)

    def _set_degraded(self, degraded: bool, exc: Exception | None = None) -> None:
        if degraded and not self._degraded:
            # The message of the error could contain connection details.
            logger.warning(
                "Redis is unavailable (%s). Client limits apply per gateway.",
                type(exc).__name__,
            )
        elif self._degraded and not degraded:
            logger.warning("Redis is available. Client limits are shared again.")

        self._degraded = degraded
        COORDINATION_DEGRADED.set(int(degraded))

        if degraded:
            self._wake.set()

    async def _run(self) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()

            while self._degraded or self._pending:
                if self._degraded:
                    await asyncio.sleep(self._retry_seconds)
                    await self._probe()
                    continue

                settlement = self._pending[0]

                try:
                    await self._call(
                        settlement.script, settlement.keys, settlement.args
                    )
                except CoordinationUnavailable:
                    continue

                self._pending.popleft()
                COORDINATION_PENDING.set(len(self._pending))


class SharedRateLimiter:
    """A token bucket per client that every gateway draws from."""

    def __init__(
        self,
        coordinator: RedisCoordinator,
        local: TokenBucketRateLimiter,
        *,
        scope: str,
    ):
        self._coordinator = coordinator
        self._local = local
        self._scope = scope

    @property
    def capacity(self) -> int:
        return self._local.capacity

    @property
    def refill_rate(self) -> float:
        return self._local.refill_rate

    async def allow(self, client_id: str) -> tuple[bool, float]:
        try:
            allowed, retry_after = await self._coordinator.take_token(
                f"arcspot:rate:{self._scope}:{client_id or 'unknown'}",
                self.capacity,
                self.refill_rate,
            )
        except CoordinationUnavailable:
            return await self._local.allow(client_id)

        if allowed:
            return True, 0.0

        RATE_LIMIT_REJECTIONS.inc()
        return False, max(retry_after, 0.001)


class SharedTokenQuota(DailyTokenQuota):
    """A daily token limit that counts the usage of every gateway.

    This gateway's own usage is still counted locally. It is part of the shared
    usage, so the local limit never rejects more than the shared one, and it
    keeps applying while Redis is unavailable.
    """

    def __init__(self, coordinator: RedisCoordinator, key_id: str, limit: int, **options):
        super().__init__(key_id, limit, **options)
        self._coordinator = coordinator

    async def acquire(self, request: Any) -> TokenReservation:
        reservation = self.reserve(request)
        demand = reservation.tokens
        reservation_id = uuid4().hex
        member = f"{reservation_id}:{demand}"

        # From here on, ending the reservation also ends it in Redis, even if
        # this call is cancelled or its answer is lost.
        reservation.on_close = partial(
            self._settle_shared, reservation_id, member
        )

        try:
            fits, fits_later = await self._coordinator.reserve_tokens(
                self._keys(reservation_id),
                limit=self.limit,
                demand=demand,
                member=member,
            )
        except CoordinationUnavailable:
            return reservation
        except BaseException:
            reservation.release()
            raise

        if fits:
            return reservation

        reservation.on_close = None
        reservation.release()
        API_KEY_TOKEN_LIMIT_REJECTIONS.labels(key_id=self.key_id).inc()
        raise TokenLimitExceeded(
            1.0 if fits_later else self._seconds_until_tomorrow()
        )

    def _settle_shared(
        self, reservation_id: str, member: str, tokens: int
    ) -> None:
        self._coordinator.settle_tokens(
            self._keys(reservation_id), member=member, tokens=tokens
        )

    def _keys(self, reservation_id: str) -> list[str]:
        prefix = f"arcspot:quota:{self.key_id}"
        return [
            f"{prefix}:used:{self._today()}",
            f"{prefix}:reserved",
            f"{prefix}:settled:{reservation_id}",
        ]


class SharedWorkerLease(NamedTuple):
    key: str
    member: str


class SharedWorkerCapacity:
    """Worker slots and token budgets that every gateway draws from.

    Each gateway still keeps its own count. The shared count decides only
    whether a worker that has room locally also has room across all gateways,
    so the local limits keep applying while Redis is unavailable.
    """

    def __init__(self, coordinator: RedisCoordinator):
        self._coordinator = coordinator

    async def reserve(
        self,
        worker_id: str,
        *,
        slots: int,
        token_limit: int | None,
        tokens: int,
    ) -> SharedWorkerLease | None:
        """Return a lease, or None when the worker is full across all gateways.

        Raises CoordinationUnavailable when Redis cannot decide.
        """
        lease = SharedWorkerLease(
            f"arcspot:worker:{worker_id}:leases", f"{uuid4().hex}:{tokens}"
        )
        fits = await self._coordinator.reserve_worker(
            lease.key,
            slots=slots,
            token_limit=token_limit or 0,
            tokens=tokens,
            member=lease.member,
        )

        if fits:
            return lease

        SHARED_WORKER_CAPACITY_FULL.labels(worker_id=worker_id).inc()
        return None

    def release(self, lease: SharedWorkerLease) -> None:
        self._coordinator.release_worker(lease.key, lease.member)


def load_shared_worker_capacity(
    coordinator: RedisCoordinator | None,
    environ: Mapping[str, str] | None = None,
) -> SharedWorkerCapacity | None:
    """Share worker capacity when ARCSPOT_SHARE_WORKER_CAPACITY asks for it."""
    env = os.environ if environ is None else environ
    value = env.get(SHARE_WORKER_CAPACITY_ENV, "").strip().lower()

    if value in {"", "0", "false", "no", "off"}:
        return None

    if value not in {"1", "true", "yes", "on"}:
        raise ValueError(f"{SHARE_WORKER_CAPACITY_ENV} must be true or false.")

    if coordinator is None:
        raise ValueError(
            f"{SHARE_WORKER_CAPACITY_ENV} needs {REDIS_URL_ENV}."
        )

    return SharedWorkerCapacity(coordinator)


def load_coordinator(
    environ: Mapping[str, str] | None = None,
) -> RedisCoordinator | None:
    """Create the coordinator, or None when no Redis is configured."""
    env = os.environ if environ is None else environ
    url = env.get(REDIS_URL_ENV, "").strip()

    if not url:
        return None

    try:
        timeout_seconds = float(env.get(REDIS_TIMEOUT_ENV, "").strip() or "0.25")
    except ValueError:
        timeout_seconds = math.nan

    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError(f"{REDIS_TIMEOUT_ENV} must be a finite number above 0.")

    try:
        pool = BlockingConnectionPool.from_url(
            url, max_connections=50, timeout=timeout_seconds
        )
    except ValueError:
        # The original error could repeat the password in the URL.
        raise ValueError(
            f"{REDIS_URL_ENV} must be a redis:// or rediss:// URL."
        ) from None

    return RedisCoordinator(
        Redis.from_pool(pool), timeout_seconds=timeout_seconds
    )
