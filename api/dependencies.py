"""FastAPI authentication and RBAC dependencies (`T1.3`, Diagram 12).

Purpose:
    Provide reusable FastAPI dependencies that extract and validate Bearer JWT
    access tokens (`401 Unauthorized`) and enforce role-based access control
    for `CUSTOMER`, `SUPPORT_AGENT`, and `ADMIN` (`403 Forbidden`), formatted
    automatically through the `T0.3` error envelope handlers.

Inputs:
    `Authorization: Bearer <token>` HTTP header and permitted `UserRole` values.

Outputs:
    `AuthenticatedUser` principal DTO (`id`, `role`) and reusable FastAPI
    dependency callables returned by `require_roles(*allowed_roles)`.

Side effects:
    None. Performs stateless JWT verification with zero database round-trips
    and never logs raw bearer tokens.

Errors:
    Raises `fastapi.HTTPException(status_code=401)` with
    `WWW-Authenticate: Bearer` when credentials are missing, malformed,
    expired, or carry an invalid signature.
    Raises `fastapi.HTTPException(status_code=403)` when an authenticated user
    lacks a required role.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from domain.entities import UserRole
from infrastructure.security.auth import (
    ExpiredTokenError,
    InvalidTokenError,
    decode_access_token,
)

# `auto_error=False` ensures missing/malformed Bearer headers return 401 via
# the T0.3 error envelope instead of FastAPI's default 403.
_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True, slots=True)
class AuthenticatedUser:
    """Authenticated principal extracted from a validated JWT access token."""

    id: uuid.UUID
    role: UserRole


def _unauthorized(detail: str) -> HTTPException:
    """Build a consistent `401 Unauthorized` exception with Bearer challenge."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)
    ],
) -> AuthenticatedUser:
    """Extract and validate a Bearer JWT and return the authenticated principal.

    Inputs:
        credentials: Parsed `Authorization` header from FastAPI `HTTPBearer`.

    Outputs:
        `AuthenticatedUser` containing `id` (`sub`) and `role`.

    Side effects:
        None. Never logs bearer tokens or secrets.

    Errors:
        Raises `HTTPException(401)` if the header is missing, uses a non-Bearer
        scheme, or contains a malformed, expired, or invalid-signature token.
    """
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized("Missing or invalid bearer authentication token.")

    try:
        payload = decode_access_token(credentials.credentials)
    except ExpiredTokenError as exc:
        raise _unauthorized("Access token has expired.") from exc
    except InvalidTokenError as exc:
        raise _unauthorized("Invalid authentication token.") from exc

    return AuthenticatedUser(id=payload.user_id, role=payload.role)


def require_roles(
    *allowed_roles: UserRole,
) -> Callable[[AuthenticatedUser], AuthenticatedUser]:
    """Create a FastAPI dependency enforcing membership in `allowed_roles`.

    Inputs:
        allowed_roles: One or more permitted `UserRole` values.

    Outputs:
        FastAPI dependency callable that returns the validated
        `AuthenticatedUser` when authorized.

    Side effects:
        None.

    Errors:
        Raises `ValueError` if called with zero allowed roles.
        The returned dependency raises `HTTPException(401)` (via
        `get_current_user`) for unauthenticated requests and `HTTPException(403)`
        for authenticated requests whose role is not in `allowed_roles`.
    """
    if not allowed_roles:
        raise ValueError("require_roles() requires at least one allowed role.")

    allowed_set = frozenset(allowed_roles)

    def _role_dependency(
        current_user: Annotated[AuthenticatedUser, Depends(get_current_user)],
    ) -> AuthenticatedUser:
        """Verify that the authenticated principal holds an allowed role."""
        if current_user.role not in allowed_set:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to access this resource.",
            )
        return current_user

    return _role_dependency


__all__ = [
    "AuthenticatedUser",
    "get_current_user",
    "require_roles",
]
