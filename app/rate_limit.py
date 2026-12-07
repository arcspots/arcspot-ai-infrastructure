import asyncio
import math
import time
from collections import OrderedDict
from dataclasses import dataclass

from prometheus_client import Counter


# ============================================================
# PROMETHEUS METRICS — RATE LIMITING
# ============================================================

RATE_LIMIT_REJECTIONS = Counter(
    "arcspot_rate_limit_rejected_total",
    "Total requests rejected by the rate limiter",
)


# ============================================================
# PER-CLIENT STATE
# ============================================================

@dataclass
class ClientBucket:
    """Stores available tokens and the time of the last update."""

    tokens: float
    updated_at: float


# ============================================================
# TOKEN BUCKET RATE LIMITER
# ============================================================

class TokenBucketRateLimiter:
    """
    Limits the request rate per client.

    Each client has a bucket with a maximum token capacity.
    Each request consumes one token; tokens are replenished
    gradually at the configured refill rate.

    Client storage is bounded to prevent
    unbounded memory growth.
    """

    def __init__(
        self,
        capacity: int = 60,
        refill_rate: float = 1.0,
        max_clients: int = 10_000,
    ):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")

        if refill_rate <= 0:
            raise ValueError("refill_rate must be positive")

        if max_clients < 1:
            raise ValueError("max_clients must be at least 1")

        self.capacity = capacity
        self.refill_rate = refill_rate
        self.max_clients = max_clients

        # OrderedDict allows eviction of the least recently used client.
        self._clients: OrderedDict[str, ClientBucket] = OrderedDict()

        # Protect concurrent bucket updates.
        self._lock = asyncio.Lock()

    @property
    def tracked_clients(self) -> int:
        """Number of clients currently stored."""
        return len(self._clients)

    async def allow(self, client_id: str) -> tuple[bool, float]:
        """
        Checks whether the client may make a request.

        Returns:
            (True, 0): request allowed.
            (False, seconds): request rejected and estimated time
                               until a token becomes available.
        """

        if not client_id:
            client_id = "unknown"

        now = time.monotonic()

        async with self._lock:

            bucket = self._clients.get(client_id)

            # First access: create a full bucket.
            if bucket is None:

                # Evict the least recently used client
                # when storage reaches its capacity.
                if len(self._clients) >= self.max_clients:
                    self._clients.popitem(last=False)

                bucket = ClientBucket(
                    tokens=float(self.capacity),
                    updated_at=now,
                )

                self._clients[client_id] = bucket

            else:

                # Replenish tokens based on elapsed time.
                elapsed = max(0.0, now - bucket.updated_at)

                bucket.tokens = min(
                    float(self.capacity),
                    bucket.tokens + elapsed * self.refill_rate,
                )

                bucket.updated_at = now

                # Update the client's LRU position.
                self._clients.move_to_end(client_id)

            # Consume one token when capacity is available.
            if bucket.tokens >= 1.0:

                bucket.tokens -= 1.0

                return True, 0.0

            # Calculate the time needed to replenish one token.
            missing_tokens = 1.0 - bucket.tokens

            retry_after = missing_tokens / self.refill_rate

            RATE_LIMIT_REJECTIONS.inc()

            return False, max(retry_after, 0.001)