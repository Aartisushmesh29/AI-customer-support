"""Shared API response schemas (`T0.2` healthcheck; `T0.3` error envelope).

Purpose:
    Define shared Pydantic v2 response models reused across API routers,
    including the healthcheck payload and standard error response envelope.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response payload returned by `GET /health` (`T0.2`).

    Exposes only non-sensitive service metadata and database reachability so
    credentials, DSNs, and internal error traces are never leaked.
    """

    status: Literal["ok", "degraded"] = Field(
        description="Overall service health status (`ok` or `degraded`).",
    )
    database: Literal["ok", "unavailable"] = Field(
        description="Database connectivity status from `SELECT 1` probe.",
    )
    app_name: str = Field(description="Configured application identifier.")
    app_env: str = Field(description="Configured runtime environment label.")


class ErrorDetail(BaseModel):
    """Structured error body nested inside `ErrorEnvelope` (`T0.3`)."""

    code: str = Field(
        description="Stable machine-readable error code (e.g., `NOT_FOUND`, `VALIDATION_ERROR`).",
    )
    message: str = Field(
        description="Human-readable summary safe to return to API clients.",
    )
    request_id: str = Field(
        description="Correlation ID matching the `X-Correlation-ID` response header.",
    )
    details: Any | None = Field(
        default=None,
        description="Optional structured context (e.g., sanitized 422 validation errors).",
    )


class ErrorEnvelope(BaseModel):
    """Standard JSON error response envelope returned by all error handlers (`T0.3`)."""

    error: ErrorDetail = Field(description="Structured error payload.")
