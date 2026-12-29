"""Pydantic v2 schemas for HITL approvals endpoints (`T5.3`, Diagram 08, 12).

Purpose:
    Define strict request/response contracts for:
    - `POST /approvals/{id}/approve`
    - `POST /approvals/{id}/reject`
    - `POST /approvals/{id}/request-redraft`

Inputs / Outputs:
    Pure Pydantic v2 models; zero database, FastAPI router, or LLM imports.

Side effects:
    None.

Errors:
    Raises `pydantic.ValidationError` (mapped to `422` via `T0.3` error
    envelope) on missing required fields, unknown extra keys, or invalid bounds.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from domain.entities import ApprovalStatus, TicketStatus


class ApproveRequest(BaseModel):
    """Payload for `POST /approvals/{id}/approve`."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    version: int = Field(
        ge=1,
        description="Expected current ticket `version` for optimistic locking.",
    )
    decision_reason: str | None = Field(
        default=None,
        max_length=1000,
        description="Optional approval rationale (PII-redacted before storage/logs).",
    )
    edited_reply: str | None = Field(
        default=None,
        max_length=5000,
        description="Optional agent-edited final reply text (PII-redacted).",
    )


class RejectRequest(BaseModel):
    """Payload for `POST /approvals/{id}/reject`."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    version: int = Field(
        ge=1,
        description="Expected current ticket `version` for optimistic locking.",
    )
    decision_reason: str = Field(
        min_length=1,
        max_length=1000,
        description="Required rejection/escalation reason (PII-redacted).",
    )


class RequestRedraftRequest(BaseModel):
    """Payload for `POST /approvals/{id}/request-redraft`."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    version: int = Field(
        ge=1,
        description="Expected current ticket `version` for optimistic locking.",
    )
    edit_notes: str = Field(
        min_length=1,
        max_length=1000,
        description="Agent instructions/notes for re-drafting (PII-redacted).",
    )


class ApprovalDecisionResponse(BaseModel):
    """Standard response payload returned by HITL approval actions."""

    model_config = ConfigDict(extra="forbid")

    approval_id: uuid.UUID
    ticket_id: uuid.UUID
    tool_name: str
    approval_status: ApprovalStatus
    ticket_status: TicketStatus
    ticket_version: int
    approver_id: uuid.UUID | None = None
    decision_reason: str | None = None
    decided_at: datetime | None = None
    request_id: str
    replayed: bool = False
    action: str
    audit_log_id: uuid.UUID | None = None


__all__ = [
    "ApprovalDecisionResponse",
    "ApproveRequest",
    "RejectRequest",
    "RequestRedraftRequest",
]