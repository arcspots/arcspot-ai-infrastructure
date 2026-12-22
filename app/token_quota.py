"""Daily token accounting for one API key."""

import math
import time
from typing import Any, Callable

from prometheus_client import Counter


SECONDS_PER_DAY = 86_400

API_KEY_TOKENS = Counter(
    "arcspot_api_key_tokens_total",
    "Prompt and completion tokens charged to each API key; estimated when the provider reports no usage",
    ["key_id"],
)

API_KEY_TOKEN_LIMIT_REJECTIONS = Counter(
    "arcspot_api_key_token_limit_rejected_total",
    "Total requests rejected because an API key reached its daily token limit",
    ["key_id"],
)


class TokenLimitExceeded(Exception):
    """The request does not fit in what is left of the daily limit."""

    def __init__(self, retry_after: float):
        super().__init__("Daily token limit exceeded.")
        self.retry_after = retry_after


def estimate_prompt_tokens(request: Any) -> int:
    """Approximate the prompt size as one token per four UTF-8 bytes."""
    return sum(
        max(1, math.ceil(len(message.content.encode("utf-8", "replace")) / 4))
        for message in request.messages
    )


def _token_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None

    return value


class TokenReservation:
    """Tokens held for one request until its actual usage is known.

    It ends exactly once, either charged or released. Later calls are ignored.
    """

    def __init__(self, quota: "DailyTokenQuota", prompt: int, completion: int):
        self._quota = quota
        self._prompt = prompt
        self._completion = completion
        self._open = True

        # Called once with the charged tokens when the reservation ends.
        self.on_close: Callable[[int], None] | None = None

    @property
    def tokens(self) -> int:
        return self._prompt + self._completion

    def charge(
        self,
        usage: Any,
        *,
        completion_estimate: int | None = None,
    ) -> None:
        """Charge the reported usage, estimating whatever is missing.

        Without an estimate, missing completion tokens count as the output
        limit of the request.
        """
        usage = usage if isinstance(usage, dict) else {}
        prompt = _token_count(usage.get("prompt_tokens"))
        completion = _token_count(usage.get("completion_tokens"))

        if prompt is None:
            prompt = self._prompt

        if completion is None:
            completion = (
                completion_estimate
                if completion_estimate is not None
                else self._completion
            )

        self._close(prompt + completion)

    def release(self) -> None:
        """Return the tokens of a request that was not served."""
        self._close(0)

    def _close(self, tokens: int) -> None:
        if self._open:
            self._open = False
            self._quota._settle(self.tokens, tokens)

            if self.on_close is not None:
                self.on_close(tokens)


class DailyTokenQuota:
    """Counts the tokens of one key per UTC day and enforces its limit.

    Methods never await, so each one is atomic within the event loop. A
    request still running at midnight is charged to the day it finishes.
    """

    def __init__(
        self,
        key_id: str,
        limit: int | None = None,
        *,
        clock: Callable[[], float] = time.time,
    ):
        if limit is not None and limit < 1:
            raise ValueError("limit must be at least 1")

        self.key_id = key_id
        self.limit = limit
        self._clock = clock
        self._day = self._today()
        self._used = 0
        self._reserved = 0

    @property
    def used_tokens(self) -> int:
        self._roll_over()
        return self._used

    @property
    def reserved_tokens(self) -> int:
        return self._reserved

    async def acquire(self, request: Any) -> TokenReservation:
        """Reserve for a request. A shared quota also asks the other gateways."""
        return self.reserve(request)

    def reserve(self, request: Any) -> TokenReservation:
        """Hold the estimated prompt plus the output limit of a request.

        Raises TokenLimitExceeded when they do not fit in the daily limit.
        """
        self._roll_over()
        prompt = estimate_prompt_tokens(request)
        completion = request.max_tokens
        demand = prompt + completion

        if (
            self.limit is not None
            and self._used + self._reserved + demand > self.limit
        ):
            API_KEY_TOKEN_LIMIT_REJECTIONS.labels(key_id=self.key_id).inc()

            # Requests in flight may use less than they reserved, so waiting
            # for the next day is only needed when used tokens block this one.
            raise TokenLimitExceeded(
                1.0
                if self._used + demand <= self.limit
                else self._seconds_until_tomorrow()
            )

        self._reserved += demand
        return TokenReservation(self, prompt, completion)

    def _settle(self, reserved: int, charged: int) -> None:
        self._roll_over()
        self._reserved -= reserved
        self._used += charged

        if charged:
            API_KEY_TOKENS.labels(key_id=self.key_id).inc(charged)

    def _today(self) -> int:
        return int(self._clock() // SECONDS_PER_DAY)

    def _seconds_until_tomorrow(self) -> float:
        return max(1.0, (self._day + 1) * SECONDS_PER_DAY - self._clock())

    def _roll_over(self) -> None:
        today = self._today()

        if today > self._day:
            self._day = today
            self._used = 0
