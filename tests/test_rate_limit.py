import asyncio

import pytest

from app.rate_limit import TokenBucketRateLimiter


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
async def test_bucket_refills_over_time():
    limiter = TokenBucketRateLimiter(capacity=1, refill_rate=20)

    assert (await limiter.allow("client-a"))[0] is True
    assert (await limiter.allow("client-a"))[0] is False

    await asyncio.sleep(0.06)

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