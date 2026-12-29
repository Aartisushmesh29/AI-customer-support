"""Authentication router exposing registration, JWT login, and identity inspection.

Purpose:
    Provide `POST /auth/register` for self-service `CUSTOMER` account creation,
    `POST /auth/login` to authenticate users against `users.password_hash`
    using constant-time `scrypt` verification and issue short-lived signed JWT
    access tokens, plus `GET /auth/me` as a minimal protected endpoint verifying
    Bearer JWT authentication.

Inputs:
    `RegisterRequest` / `LoginRequest` JSON bodies and SQLAlchemy `Session`;
    `Authorization: Bearer <token>` header (for `/auth/me`).

Outputs:
    `RegisterResponse` (`201 Created`) on registration; `TokenResponse`
    (`200 OK`) on valid login; `AuthenticatedUserResponse` (`200 OK`) on valid
    token inspection.

Side effects:
    Issues parameterized `SELECT`/`INSERT` queries against `users`. Never logs
    passwords, password hashes, or bearer tokens.

Errors:
    Returns `409 Conflict` for duplicate emails on registration, `422` for
    invalid registration payloads, and `401 Unauthorized` via the `T0.3` error
    envelope for unknown emails, mismatched passwords, or invalid tokens.
"""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from api.dependencies import AuthenticatedUser, get_current_user
from api.schemas.auth import (
    AuthenticatedUserResponse,
    LoginRequest,
    RegisterRequest,
    RegisterResponse,
    TokenResponse,
)
from domain.entities import UserRole
from infrastructure.db.models import User
from infrastructure.db.session import get_db_session
from infrastructure.security.auth import (
    create_access_token,
    hash_password,
    verify_password,
)

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post(
    "/register",
    response_model=RegisterResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new self-service CUSTOMER account",
)
def register(
    payload: RegisterRequest,
    session: Annotated[Session, Depends(get_db_session)],
) -> RegisterResponse:
    """Create a new `CUSTOMER` account with a salted `scrypt` password hash.

    Inputs:
        payload: `RegisterRequest` with validated email and password (no `role`).
        session: Scoped SQLAlchemy `Session` injected via `get_db_session`.

    Outputs:
        `RegisterResponse` (`201 Created`) containing `id`, `email`, `role`,
        and `created_at` (never `password_hash`).

    Side effects:
        Inserts a new `users` row with hardcoded `UserRole.CUSTOMER` inside a
        nested savepoint and commits the transaction. Never logs credentials or
        password hashes.

    Errors:
        Raises `HTTPException(409)` when an account with the normalized email
        already exists (including concurrent unique-constraint races).
    """
    normalized_email = payload.email.strip().lower()
    existing = session.execute(
        select(User).where(User.email == normalized_email)
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user = User(
        id=uuid.uuid4(),
        email=normalized_email,
        role=UserRole.CUSTOMER,
        password_hash=hash_password(payload.password),
    )
    try:
        with session.begin_nested():
            session.add(user)
            session.flush()
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        ) from exc

    session.refresh(user)
    return RegisterResponse(
        id=user.id,
        email=user.email,
        role=user.role,
        created_at=user.created_at,
    )


@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate and issue a JWT access token",
)
def login(
    payload: LoginRequest,
    session: Annotated[Session, Depends(get_db_session)],
) -> TokenResponse:
    """Verify email/password credentials and return a signed Bearer JWT.

    Inputs:
        payload: `LoginRequest` containing `email` and `password`.
        session: Scoped SQLAlchemy `Session` injected via `get_db_session`.

    Outputs:
        `TokenResponse` with `access_token`, `token_type="bearer"`,
        `expires_in`, `user_id`, and `role`.

    Side effects:
        Executes a parameterized `SELECT` on `users`. Never logs credentials,
        hashes, or issued tokens.

    Errors:
        Raises `HTTPException(401)` with a generic message on unknown user or
        invalid password (preventing account enumeration).
    """
    normalized_email = payload.email.strip().lower()
    user = session.execute(
        select(User).where(User.email == normalized_email)
    ).scalar_one_or_none()

    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token, expires_in = create_access_token(
        user_id=user.id,
        role=user.role,
    )
    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        expires_in=expires_in,
        user_id=user.id,
        role=user.role,
    )


@router.get(
    "/me",
    response_model=AuthenticatedUserResponse,
    status_code=status.HTTP_200_OK,
    summary="Return the authenticated principal from the Bearer JWT",
)
def get_me(
    current_user: Annotated[AuthenticatedUser, Depends(get_current_user)],
) -> AuthenticatedUserResponse:
    """Return the authenticated user ID and role extracted from the JWT.

    Inputs:
        current_user: Principal resolved by `get_current_user`.

    Outputs:
        `AuthenticatedUserResponse` with `user_id` and `role`.

    Side effects:
        None.

    Errors:
        Returns `401 Unauthorized` via `get_current_user` when unauthenticated.
    """
    return AuthenticatedUserResponse(
        user_id=current_user.id,
        role=current_user.role,
    )
