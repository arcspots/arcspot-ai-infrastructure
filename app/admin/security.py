"""Authentication boundary for the administrative control plane."""

import os
import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer


ADMIN_TOKEN_ENV = "ARCSPOT_ADMIN_TOKEN"
MIN_ADMIN_TOKEN_LENGTH = 32

admin_bearer = HTTPBearer(
    auto_error=False,
    scheme_name="ArcspotAdminBearer",
    description="Administrative control plane authentication.",
)


async def require_admin(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(admin_bearer),
    ],
) -> None:
    """Reject administrative access unless explicitly authorized."""

    configured_token = os.getenv(ADMIN_TOKEN_ENV, "")

    if (
        len(configured_token) < MIN_ADMIN_TOKEN_LENGTH
        or not configured_token.isascii()
        or any(char.isspace() for char in configured_token)
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Administrative control plane is disabled.",
        )

    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not secrets.compare_digest(
            credentials.credentials.encode("utf-8"),
            configured_token.encode("utf-8"),
        )
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid administrative credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )