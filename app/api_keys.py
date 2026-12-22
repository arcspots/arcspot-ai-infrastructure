"""API keys for the inference routes, each with its own limits."""

from dataclasses import dataclass
import hashlib
import json
import math
import os
import re
from typing import Annotated, Any, Mapping

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import Counter

from app.admin.security import ADMIN_TOKEN_ENV
from app.coordination import (
    RedisCoordinator,
    SharedRateLimiter,
    SharedTokenQuota,
)
from app.rate_limit import TokenBucketRateLimiter
from app.token_quota import DailyTokenQuota


API_KEYS_ENV = "ARCSPOT_API_KEYS_JSON"

_ALLOWED_KEYS = {
    "id",
    "key_sha256",
    "rate_limit_capacity",
    "rate_limit_refill_rate",
    "daily_token_limit",
}
_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")

API_KEY_AUTH_FAILURES = Counter(
    "arcspot_api_key_auth_failures_total",
    "Total inference API requests rejected for a missing or unknown API key",
)


@dataclass(frozen=True)
class ApiKey:
    """An authenticated client and the state of its limits."""

    key_id: str
    rate_limiter: TokenBucketRateLimiter | SharedRateLimiter
    token_quota: DailyTokenQuota


class ApiKeyRegistry:
    """The configured keys, looked up by the SHA-256 digest of the secret."""

    def __init__(self, keys_by_digest: Mapping[str, ApiKey]):
        self._keys_by_digest = dict(keys_by_digest)

    def __len__(self) -> int:
        return len(self._keys_by_digest)

    def authenticate(self, secret: str) -> ApiKey | None:
        # Lookup time depends on the digest, which a client cannot steer
        # towards a configured one, so it reveals nothing about valid keys.
        return self._keys_by_digest.get(hash_api_key(secret))


def hash_api_key(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8", "replace")).hexdigest()


def load_api_keys(
    environ: Mapping[str, str] | None = None,
    *,
    default_capacity: int = 60,
    default_refill_rate: float = 1.0,
    coordinator: RedisCoordinator | None = None,
) -> ApiKeyRegistry | None:
    """Load the configured keys, or None when the variable is unset or blank.

    With a coordinator, the limits of each key are shared between gateways.

    Any mistake raises ValueError, so a gateway meant to require keys never
    starts without them. Messages do not repeat the configured digests.
    """
    env = os.environ if environ is None else environ
    raw = env.get(API_KEYS_ENV, "").strip()

    if not raw:
        return None

    try:
        entries = json.loads(raw)
    except json.JSONDecodeError:
        # The original error carries the whole document.
        raise ValueError(f"{API_KEYS_ENV} contains invalid JSON.") from None

    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{API_KEYS_ENV} must be a non-empty list.")

    admin_token = env.get(ADMIN_TOKEN_ENV, "")
    admin_digest = hash_api_key(admin_token) if admin_token else None
    keys_by_digest: dict[str, ApiKey] = {}
    seen_ids = set()

    for index, entry in enumerate(entries):
        prefix = f"{API_KEYS_ENV}[{index}]"
        digest, key = _parse_entry(
            entry,
            prefix,
            default_capacity=default_capacity,
            default_refill_rate=default_refill_rate,
            coordinator=coordinator,
        )

        if key.key_id in seen_ids:
            raise ValueError(f"{prefix}.id is duplicated: {key.key_id!r}.")

        if digest in keys_by_digest:
            raise ValueError(f"{prefix}.key_sha256 is duplicated.")

        if digest == admin_digest:
            raise ValueError(
                f"{prefix} must not reuse the {ADMIN_TOKEN_ENV} secret."
            )

        seen_ids.add(key.key_id)
        keys_by_digest[digest] = key

    return ApiKeyRegistry(keys_by_digest)


def _parse_entry(
    entry: Any,
    prefix: str,
    *,
    default_capacity: int,
    default_refill_rate: float,
    coordinator: RedisCoordinator | None,
) -> tuple[str, ApiKey]:
    if not isinstance(entry, dict):
        raise ValueError(f"{prefix} must be an object.")

    unknown = set(entry) - _ALLOWED_KEYS
    if unknown:
        raise ValueError(f"{prefix} has unknown fields: {sorted(unknown)}")

    key_id = entry.get("id")
    if not isinstance(key_id, str) or not _ID_PATTERN.fullmatch(key_id):
        raise ValueError(
            f"{prefix}.id must be 1 to 128 letters, digits, '_', '.' or '-', "
            "starting with a letter or digit."
        )

    digest = entry.get("key_sha256")
    if not isinstance(digest, str) or not _SHA256_PATTERN.fullmatch(digest):
        raise ValueError(
            f"{prefix}.key_sha256 must be 64 lowercase hexadecimal digits."
        )

    capacity = entry.get("rate_limit_capacity", default_capacity)
    _require_positive_integer(capacity, f"{prefix}.rate_limit_capacity")

    refill_rate = entry.get("rate_limit_refill_rate", default_refill_rate)
    _require_positive_number(refill_rate, f"{prefix}.rate_limit_refill_rate")

    daily_token_limit = entry.get("daily_token_limit")
    if daily_token_limit is not None:
        _require_positive_integer(
            daily_token_limit, f"{prefix}.daily_token_limit"
        )

    rate_limiter = TokenBucketRateLimiter(
        capacity=capacity,
        refill_rate=refill_rate,
        max_clients=1,
    )
    token_quota = DailyTokenQuota(key_id, daily_token_limit)

    if coordinator is not None:
        rate_limiter = SharedRateLimiter(
            coordinator, rate_limiter, scope="key"
        )

        if daily_token_limit is not None:
            token_quota = SharedTokenQuota(
                coordinator, key_id, daily_token_limit
            )

    return digest, ApiKey(
        key_id=key_id,
        rate_limiter=rate_limiter,
        token_quota=token_quota,
    )


def _require_positive_integer(value: Any, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field} must be an integer of at least 1.")


def _require_positive_number(value: Any, field: str) -> None:
    try:
        valid = (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
            and value > 0
        )
    except OverflowError:
        valid = False

    if not valid:
        raise ValueError(f"{field} must be a finite number above 0.")


api_key_bearer = HTTPBearer(
    auto_error=False,
    scheme_name="ArcspotApiKey",
    description=(
        "Inference API key. Required only when the gateway has keys configured."
    ),
)


async def require_api_key(
    request: Request,
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(api_key_bearer),
    ],
) -> ApiKey | None:
    """Identify the client by its key, or return None when keys are not in use."""
    registry = getattr(request.app.state, "api_keys", None)

    if registry is None:
        return None

    key = (
        registry.authenticate(credentials.credentials)
        if credentials is not None
        else None
    )

    if key is None:
        API_KEY_AUTH_FAILURES.inc()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return key
