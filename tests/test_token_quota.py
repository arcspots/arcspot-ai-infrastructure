from types import SimpleNamespace

import pytest

from app.token_quota import (
    SECONDS_PER_DAY,
    DailyTokenQuota,
    TokenLimitExceeded,
    estimate_prompt_tokens,
)


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


def make_request(*contents, max_tokens=10):
    return SimpleNamespace(
        messages=[SimpleNamespace(content=content) for content in contents],
        max_tokens=max_tokens,
    )


REQUEST = make_request("x" * 40)  # 10 estimated prompt tokens + 10 output.


def test_prompt_estimate_counts_utf8_bytes_and_never_a_free_message():
    assert estimate_prompt_tokens(make_request("abcde", "", "ação")) == 2 + 1 + 2


@pytest.mark.parametrize(
    ("usage", "estimate", "charged"),
    [
        ({"prompt_tokens": 7, "completion_tokens": 3}, None, 10),
        ({"prompt_tokens": 7, "completion_tokens": 3}, 1, 10),
        ({"prompt_tokens": 0, "completion_tokens": 0}, None, 0),
        ({"completion_tokens": 3}, None, 13),
        ({"prompt_tokens": 7}, 4, 11),
        ({"prompt_tokens": -1, "completion_tokens": True}, None, 20),
        ({}, None, 20),
        (None, 0, 10),
        ("invalid", None, 20),
    ],
)
def test_charge_uses_reported_usage_and_estimates_the_rest(
    usage, estimate, charged
):
    quota = DailyTokenQuota("k", 100)
    quota.reserve(REQUEST).charge(usage, completion_estimate=estimate)

    assert (quota.used_tokens, quota.reserved_tokens) == (charged, 0)


def test_reservation_ends_once():
    quota = DailyTokenQuota("k", 100)
    first = quota.reserve(REQUEST)
    second = quota.reserve(REQUEST)

    first.charge({"prompt_tokens": 1, "completion_tokens": 1})
    first.charge({"prompt_tokens": 9, "completion_tokens": 9})
    first.release()
    assert (quota.used_tokens, quota.reserved_tokens) == (2, 20)

    second.release()
    second.charge(None)
    assert (quota.used_tokens, quota.reserved_tokens) == (2, 0)


def test_reserved_tokens_block_concurrent_requests_only_briefly():
    quota = DailyTokenQuota("k", 39)
    reservation = quota.reserve(REQUEST)

    with pytest.raises(TokenLimitExceeded) as exc:
        quota.reserve(REQUEST)
    assert exc.value.retry_after == 1.0

    reservation.release()
    quota.reserve(REQUEST)


def test_used_tokens_block_until_the_next_utc_day():
    clock = Clock(5 * SECONDS_PER_DAY - 90)
    quota = DailyTokenQuota("k", 20, clock=clock)
    quota.reserve(REQUEST).charge(None)

    with pytest.raises(TokenLimitExceeded) as exc:
        quota.reserve(REQUEST)
    assert exc.value.retry_after == 90

    clock.now += 90
    assert quota.used_tokens == 0
    quota.reserve(REQUEST)


def test_request_running_at_midnight_is_charged_to_the_next_day():
    clock = Clock(SECONDS_PER_DAY - 1)
    quota = DailyTokenQuota("k", 100, clock=clock)
    reservation = quota.reserve(REQUEST)

    clock.now += 2
    assert quota.reserved_tokens == 20
    reservation.charge(None)

    assert (quota.used_tokens, quota.reserved_tokens) == (20, 0)


def test_clock_moving_back_does_not_reset_usage():
    clock = Clock(3 * SECONDS_PER_DAY)
    quota = DailyTokenQuota("k", 100, clock=clock)
    quota.reserve(REQUEST).charge(None)

    clock.now -= SECONDS_PER_DAY

    assert quota.used_tokens == 20


def test_usage_is_counted_without_a_limit():
    quota = DailyTokenQuota("k")

    for _ in range(50):
        quota.reserve(REQUEST).charge(None)

    assert quota.used_tokens == 1000


def test_limit_must_be_positive():
    with pytest.raises(ValueError):
        DailyTokenQuota("k", 0)
