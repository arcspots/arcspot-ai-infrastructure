import asyncio

import pytest

from app.rate_limit import TokenBucketRateLimiter


def test_rejects_capacity_below_one():
    with pytest.raises(ValueError, match="capacity must be at least 1"):
        TokenBucketRateLimiter(capacity=0)


def test_rejects_non_positive_refill_rate():
    with pytest.raises(ValueError, match="refill_rate must be positive"):
        TokenBucketRateLimiter(refill_rate=0)

    with pytest.raises(ValueError, match="refill_rate must be positive"):
        TokenBucketRateLimiter(refill_rate=-1)


def test_rejects_max_clients_below_one():
    with pytest.raises(ValueError, match="max_clients must be at least 1"):
        TokenBucketRateLimiter(max_clients=0)


@pytest.mark.asyncio
async def test_empty_client_id_uses_unknown_bucket():
    limiter = TokenBucketRateLimiter(capacity=1, refill_rate=1)

    assert (await limiter.allow("")) == (True, 0.0)
    allowed, retry_after = await limiter.allow("unknown")

    assert allowed is False
    assert retry_after > 0
    assert limiter.tracked_clients == 1


@pytest.mark.asyncio
async def test_allows_requests_within_capacity():
    limiter = TokenBucketRateLimiter(capacity=2, refill_rate=1)

    assert (await limiter.allow("client-a"))[0] is True
    assert (await limiter.allow("client-a"))[0] is True


@pytest.mark.asyncio
async def test_rejects_requests_when_bucket_is_empty():
    limiter = TokenBucketRateLimiter(capacity=1, refill_rate=0.1)

    assert (await limiter.allow("client-a"))[0] is True

    allowed, retry_after = await limiter.allow("client-a")

    assert allowed is False
    assert retry_after > 0


@pytest.mark.asyncio
async def test_clients_have_independent_buckets():
    limiter = TokenBucketRateLimiter(capacity=1, refill_rate=0.1)

    assert (await limiter.allow("client-a"))[0] is True
    assert (await limiter.allow("client-a"))[0] is False
    assert (await limiter.allow("client-b"))[0] is True


@pytest.mark.asyncio
async def test_bucket_refills_over_time(monkeypatch):
    import app.rate_limit as rate_limit_module

    current_time = 100.0
    monkeypatch.setattr(
        rate_limit_module.time,
        "monotonic",
        lambda: current_time,
    )

    limiter = TokenBucketRateLimiter(capacity=1, refill_rate=20)

    assert (await limiter.allow("client-a"))[0] is True
    assert (await limiter.allow("client-a"))[0] is False

    current_time += 0.06

    assert (await limiter.allow("client-a"))[0] is True


@pytest.mark.asyncio
async def test_client_storage_is_bounded():
    limiter = TokenBucketRateLimiter(
        capacity=2,
        refill_rate=1,
        max_clients=2,
    )

    await limiter.allow("client-a")
    await limiter.allow("client-b")
    await limiter.allow("client-c")

    assert limiter.tracked_clients == 2


@pytest.mark.asyncio
async def test_concurrent_requests_respect_capacity():
    limiter = TokenBucketRateLimiter(capacity=5, refill_rate=0.1)

    results = await asyncio.gather(
        *(limiter.allow("client-a") for _ in range(10))
    )

    allowed_count = sum(1 for allowed, _ in results if allowed)

    assert allowed_count == 5