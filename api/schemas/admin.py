"""Pydantic v2 request and response schemas for admin endpoints (`T4.1`, `T6.1`).

Purpose:
    Define typed, validated contracts for the `ADMIN`-only KB re-index endpoint
    (`POST /admin/kb/reindex`) and operational/AI-quality metrics endpoint
    (`GET /admin/metrics`).

Inputs / Outputs:
    JSON request payloads (`KBReindexRequest`) and response payloads
    (`KBReindexResponse`, `AdminMetricsResponse`).

Side effects:
    None.

Errors:
    Raises `pydantic.ValidationError` (mapped to HTTP `422` by `T0.3` error
    handlers) when inputs violate field bounds or chunk overlap constraints.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class KBReindexRequest(BaseModel):
    """Request payload for `POST /admin/kb/reindex`."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(
        min_length=1,
        max_length=128,
        description="Logical KB document identifier (e.g., 'refund-policy').",
    )
    title: str = Field(
        min_length=1,
        max_length=255,
        description="Human-readable title for the KB document.",
    )
    doc_version: str = Field(
        min_length=1,
        max_length=64,
        description="Version label to ingest and activate (e.g., 'v3').",
    )
    content: str = Field(
        min_length=1,
        description="Versioned Markdown KB content or anonymized resolved ticket text.",
    )
    category: str = Field(
        default="general",
        min_length=1,
        max_length=100,
        description="Category label attached to every indexed chunk.",
    )
    source_type: Literal["markdown", "resolved_ticket"] = Field(
        default="markdown",
        description="Content origin type for chunk provenance metadata.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional non-sensitive metadata persisted on document & chunks.",
    )
    chunk_size: int | None = Field(
        default=None,
        ge=50,
        le=4000,
        description="Optional per-request chunk size override (defaults to `Settings`).",
    )
    chunk_overlap: int | None = Field(
        default=None,
        ge=0,
        le=2000,
        description="Optional per-request chunk overlap override (defaults to `Settings`).",
    )
    audit_ticket_id: uuid.UUID | None = Field(
        default=None,
        description="Optional existing ticket UUID for `audit_logs.ticket_id` correlation.",
    )

    @field_validator("doc_id", "title", "doc_version", "category")
    @classmethod
    def _reject_blank_strings(cls, value: str) -> str:
        """Ensure trimmed identifier/label fields are non-empty."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be blank.")
        return stripped

    @field_validator("content")
    @classmethod
    def _reject_blank_content(cls, value: str) -> str:
        """Ensure document content contains non-whitespace text."""
        if not value.strip():
            raise ValueError("content must not be blank.")
        return value

    @model_validator(mode="after")
    def _validate_chunk_bounds(self) -> KBReindexRequest:
        """Ensure explicit `chunk_overlap` is strictly smaller than `chunk_size`."""
        if (
            self.chunk_size is not None
            and self.chunk_overlap is not None
            and self.chunk_overlap >= self.chunk_size
        ):
            raise ValueError("chunk_overlap must be smaller than chunk_size.")
        return self


class KBReindexResponse(BaseModel):
    """Response payload returned by `POST /admin/kb/reindex`."""

    model_config = ConfigDict(frozen=True)

    document_id: uuid.UUID
    doc_id: str
    title: str
    doc_version: str
    category: str
    source_type: Literal["markdown", "resolved_ticket"]
    is_active: bool
    chunks_indexed: int
    deactivated_versions_count: int
    embedding_dimensions: int
    content_hash: str
    request_id: str
    audit_log_id: uuid.UUID | None
    replayed: bool


class MetricsFilters(BaseModel):
    """Echo of validated query filters applied to `GET /admin/metrics`."""

    model_config = ConfigDict(frozen=True)

    since: datetime | None = None
    until: datetime | None = None
    prompt_version: str | None = None
    doc_version: str | None = None


class ResolutionMetrics(BaseModel):
    """Ticket resolution, escalation, and turnaround time aggregates."""

    model_config = ConfigDict(frozen=True)

    total_tickets: int = Field(ge=0)
    resolved_count: int = Field(ge=0)
    escalated_count: int = Field(ge=0)
    manual_triage_count: int = Field(ge=0)
    avg_resolution_seconds: float | None = Field(default=None, ge=0.0)
    p50_resolution_seconds: float | None = Field(default=None, ge=0.0)
    p95_resolution_seconds: float | None = Field(default=None, ge=0.0)


class ApprovalEditMetrics(BaseModel):
    """HITL approval queue counts and AI edit/rejection rates."""

    model_config = ConfigDict(frozen=True)

    PENDING: int = Field(ge=0)
    APPROVED: int = Field(ge=0)
    REJECTED: int = Field(ge=0)
    approved_as_is_count: int = Field(ge=0)
    approved_with_edit_count: int = Field(ge=0)
    redraft_requested_count: int = Field(ge=0)
    rejected_count: int = Field(ge=0)
    rejection_rate: float = Field(ge=0.0, le=1.0)
    edit_rate: float = Field(ge=0.0, le=1.0)


class ClassificationMetrics(BaseModel):
    """Ticket classification volume and `MANUAL_TRIAGE` fallback rate."""

    model_config = ConfigDict(frozen=True)

    total_classifications: int = Field(ge=0)
    fallback_count: int = Field(ge=0)
    fallback_rate: float = Field(ge=0.0, le=1.0)


class LatencySummary(BaseModel):
    """Summary statistics (milliseconds) across recorded LLM/tool latency samples."""

    model_config = ConfigDict(frozen=True)

    sample_count: int = Field(ge=0)
    avg_ms: float | None = Field(default=None, ge=0.0)
    min_ms: float | None = Field(default=None, ge=0.0)
    max_ms: float | None = Field(default=None, ge=0.0)
    p50_ms: float | None = Field(default=None, ge=0.0)
    p95_ms: float | None = Field(default=None, ge=0.0)


class LLMTelemetryMetrics(BaseModel):
    """LLM latency, resilience counters, and pinned `OD-003` model metadata."""

    model_config = ConfigDict(frozen=True)

    llm_provider: str
    llm_model: str
    embedding_provider: str
    embedding_model: str
    embedding_dimensions: int = Field(ge=1)
    latency_ms: LatencySummary
    timeout_count: int = Field(ge=0)
    rate_limit_429_count: int = Field(ge=0)
    circuit_open_count: int = Field(ge=0)
    fallback_count: int = Field(ge=0)


class RAGCoverageMetrics(BaseModel):
    """Draft grounding, citation coverage, and `INSUFFICIENT_CONTEXT` metrics."""

    model_config = ConfigDict(frozen=True)

    total_drafts: int = Field(ge=0)
    ok_count: int = Field(ge=0)
    insufficient_context_count: int = Field(ge=0)
    cited_draft_count: int = Field(ge=0)
    citation_coverage_rate: float = Field(ge=0.0, le=1.0)
    insufficient_context_rate: float = Field(ge=0.0, le=1.0)
    avg_cited_chunks: float = Field(ge=0.0)


class AdminMetricsResponse(BaseModel):
    """Response payload returned by `GET /admin/metrics` (`T6.1`)."""

    model_config = ConfigDict(frozen=True)

    request_id: str
    generated_at: datetime
    filters: MetricsFilters
    tickets_by_status: dict[str, int]
    resolution: ResolutionMetrics
    approvals: ApprovalEditMetrics
    classifications: ClassificationMetrics
    llm_telemetry: LLMTelemetryMetrics
    tool_calls: dict[str, int]
    rag_coverage: RAGCoverageMetrics


__all__ = [
    "AdminMetricsResponse",
    "ApprovalEditMetrics",
    "ClassificationMetrics",
    "KBReindexRequest",
    "KBReindexResponse",
    "LLMTelemetryMetrics",
    "LatencySummary",
    "MetricsFilters",
    "RAGCoverageMetrics",
    "ResolutionMetrics",
]
