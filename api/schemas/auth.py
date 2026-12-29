"""Pydantic v2 request and response schemas for authentication (`T1.3`).

Purpose:
    Define explicit API contracts for `POST /auth/register`, `POST /auth/login`,
    and `GET /auth/me` without ever exposing password hashes or signing secrets.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from domain.entities import UserRole

_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class RegisterRequest(BaseModel):
    """Self-service customer registration payload for `POST /auth/register`.

    Intentionally forbids extra fields (including `role`) so callers cannot
    self-assign elevated privileges during registration.
    """

    model_config = ConfigDict(extra="forbid")

    email: str = Field(
        min_length=3,
        max_length=320,
        description="Customer email address (trimmed and lowercased).",
    )
    password: str = Field(
        min_length=8,
        max_length=256,
        description="Plaintext password (minimum 8 characters, stored as scrypt hash).",
    )

    @field_validator("email")
    @classmethod
    def _normalize_and_validate_email(cls, value: str) -> str:
        """Trim, lowercase, and validate basic email structure."""
        normalized = value.strip().lower()
        if not normalized or not _EMAIL_PATTERN.match(normalized):
            raise ValueError("Must be a valid email address.")
        return normalized

    @field_validator("password")
    @classmethod
    def _reject_blank_password(cls, value: str) -> str:
        """Reject whitespace-only passwords."""
        if not value.strip():
            raise ValueError("Password must not be blank.")
        return value


class RegisterResponse(BaseModel):
    """Public user summary returned by `POST /auth/register` (`201 Created`)."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID = Field(
        description="Newly registered user's UUID.",
    )
    email: str = Field(
        description="Normalized lowercase email address.",
    )
    role: UserRole = Field(
        description="Assigned RBAC role (always `CUSTOMER` for self-registration).",
    )
    created_at: datetime = Field(
        description="UTC timestamp when the account was created.",
    )


class LoginRequest(BaseModel):
    """Credentials payload accepted by `POST /auth/login`."""

    email: str = Field(
        min_length=3,
        max_length=320,
        description="User email address (matched case-insensitively).",
    )
    password: str = Field(
        min_length=1,
        max_length=256,
        description="Plaintext user password verified against stored scrypt hash.",
    )


class TokenResponse(BaseModel):
    """Bearer JWT access token response returned by `POST /auth/login`."""

    access_token: str = Field(
        description="Signed short-lived JWT access token.",
    )
    token_type: Literal["bearer"] = Field(
        default="bearer",
        description="OAuth2/HTTP authentication scheme (`bearer`).",
    )
    expires_in: int = Field(
        gt=0,
        description="Access token lifetime in seconds.",
    )
    user_id: uuid.UUID = Field(
        description="Authenticated user's UUID (`sub` claim).",
    )
    role: UserRole = Field(
        description="Authenticated user's RBAC role.",
    )


class AuthenticatedUserResponse(BaseModel):
    """Identity summary returned by `GET /auth/me`."""

    user_id: uuid.UUID = Field(
        description="Authenticated user's UUID extracted from JWT `sub` claim.",
    )
    role: UserRole = Field(
        description="Authenticated user's RBAC role extracted from JWT `role` claim.",
    )
