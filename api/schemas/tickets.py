"""Pydantic v2 request and response schemas for the Tickets API (`T2.4`, Diagrams 07, 12).

Purpose:
    Define strict input validation contracts for `POST /tickets` and typed
    output envelopes for both ticket creation (`201 Created`) and role-scoped
    `GET /tickets` listings (including optional agent/admin queue artifact
    summaries: classification, draft with cited chunks, and pending approvals).

Inputs / Outputs:
    Pure Pydantic v2 data models; no database, LLM, or HTTP side effects.

Side effects:
    None.

Errors:
    Raises `pydantic.ValidationError` (mapped to HTTP `422` via `api/errors.py`)
    on malformed or out-of-range request fields.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from domain.entities import (
    ApprovalStatus,
    ContextFlag,
    Sentiment,
    TicketStatus,
    Urgency,
)


class TicketCreateRequest(BaseModel):
    """Request body for `POST /tickets`."""

    model_config = ConfigDict(extra="forbid")

    subject: str = Field(
        ...,
        min_length=1,
        max_length=255,
        description="Short summary of the customer support issue.",
    )
    body: str = Field(
        ...,
        min_length=1,
        max_length=10_000,
        description=(
            "Raw issue description (PII is scrubbed before persisting "
            "`body_redacted` per `OD-002`)."
        ),
    )
    order_ref: str | None = Field(
        default=None,
        max_length=64,
        description="Optional mock order reference (e.g. `ORD-1001`).",
    )

    @field_validator("subject")
    @classmethod
    def _strip_subject(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank subjects."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("subject must not be blank.")
        return cleaned

    @field_validator("body")
    @classmethod
    def _strip_body(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank ticket bodies."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("body must not be blank.")
        return cleaned

    @field_validator("order_ref")
    @classmethod
    def _normalize_order_ref(cls, value: str | None) -> str | None:
        """Trim `order_ref` and normalize blank strings to `None`."""
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None


class TicketCreateResponse(BaseModel):
    """Response payload returned by `POST /tickets` (`201 Created`)."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    customer_id: uuid.UUID
    order_ref: str | None = None
    request_id: str
    subject: str
    body_redacted: str
    status: TicketStatus
    version: int
    idempotency_key: str
    replayed: bool = Field(
        default=False,
        description="`True` when replayed safely from a prior `Idempotency-Key`.",
    )
    triage_execution_mode: str = Field(
        description="Configured triage execution mode (`OD-009`).",
    )
    created_at: datetime
    updated_at: datetime


class TicketClassificationSummary(BaseModel):
    """Latest AI or fallback classification attached to a queue item."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    category: str
    urgency: Urgency
    sentiment: Sentiment
    confidence_score: float
    prompt_version: str
    is_fallback: bool
    created_at: datetime


class TicketDraftSummary(BaseModel):
    """Latest grounded (or `INSUFFICIENT_CONTEXT`) draft for a queue item."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    body: str
    context_flag: ContextFlag
    cited_chunk_ids: list[str] = Field(default_factory=list)
    prompt_version: str
    created_at: datetime


class PendingApprovalSummary(BaseModel):
    """Pending HITL gated-tool approval attached to a queue item."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    tool_name: str
    tool_args: dict[str, Any] = Field(default_factory=dict)
    status: ApprovalStatus
    idempotency_key: str


class TicketItemResponse(BaseModel):
    """Single ticket representation returned by `GET /tickets`."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    customer_id: uuid.UUID
    order_ref: str | None = None
    request_id: str
    subject: str
    body_redacted: str
    status: TicketStatus
    version: int
    idempotency_key: str
    created_at: datetime
    updated_at: datetime
    classification: TicketClassificationSummary | None = None
    draft: TicketDraftSummary | None = None
    pending_approvals: list[PendingApprovalSummary] = Field(default_factory=list)


class TicketListResponse(BaseModel):
    """Paginated response envelope returned by `GET /tickets`."""

    items: list[TicketItemResponse] = Field(default_factory=list)
    count: int
    limit: int
    offset: int
    status_filter: TicketStatus | None = None


__all__ = [
    "PendingApprovalSummary",
    "TicketClassificationSummary",
    "TicketCreateRequest",
    "TicketCreateResponse",
    "TicketDraftSummary",
    "TicketItemResponse",
    "TicketListResponse",
]
