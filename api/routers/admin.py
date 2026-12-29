"""Admin API router (`T4.1` KB re-index, `T6.1` metrics; Diagrams 03, 09, 12, 15).

Purpose:
    Expose thin, `ADMIN`-only operational endpoints:
    - `POST /admin/kb/reindex`: atomically ingest/chunk/embed a versioned
      Markdown KB document (or anonymized resolved ticket), deactivate prior
      active versions (`is_active=false`), persist new `kb_documents` /
      `kb_chunks` rows with `384`-dim embeddings, and append an immutable
      `audit_logs` record correlated by `request_id`.
    - `GET /admin/metrics`: return SQL-backed operational and AI-quality
      aggregates across `tickets`, `ticket_classifications`, `ticket_drafts`,
      `approval_requests`, `tool_call_logs`, and `audit_logs`, correlated by
      `request_id` with zero PII leakage.

Inputs:
    Authenticated `ADMIN` Bearer JWT, `X-Correlation-ID` (resolved by
    middleware), validated request/query payloads, and SQLAlchemy `Session`.

Outputs:
    `KBReindexResponse` (`200 OK`) or `AdminMetricsResponse` (`200 OK`).

Side effects:
    Delegates chunking, embedding, atomic version swap, and audit logging to
    `application.kb_ingestion.KBIngestionService`, and read-only SQL metrics
    aggregation to `application.metrics.AdminMetricsService`. Never logs raw
    secrets, bearer tokens, or unredacted PII.

Errors:
    Returns `400` (invalid filter bounds / chunking inputs), `401`
    (missing/invalid JWT), `403` (`CUSTOMER` / `SUPPORT_AGENT`), `409`
    (`KB_VERSION_CONFLICT` when reusing `(doc_id, doc_version)` with different
    content), or `422` (validation failure) via the `T0.3` error envelope.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.orm import Session

from api.dependencies import AuthenticatedUser, require_roles
from api.schemas.admin import AdminMetricsResponse, KBReindexRequest, KBReindexResponse
from application.kb_ingestion import (
    KBDocumentVersionConflictError,
    KBIngestionService,
)
from application.metrics import AdminMetricsService
from core.config import get_settings
from core.context import (
    CORRELATION_ID_HEADER,
    get_request_id,
    sanitize_or_generate_request_id,
)
from domain.entities import UserRole
from infrastructure.db.session import get_db_session
from infrastructure.llm.adapters import build_embedding_adapter
from infrastructure.llm.ports import EmbeddingDimensionError
from infrastructure.security.pii_redaction import PIIRedactionService

router = APIRouter(prefix="/admin", tags=["admin"])


def _resolve_request_id(request: Request) -> str:
    """Return active correlation ID from context or derive one from headers."""
    active = get_request_id()
    if active:
        return active
    return sanitize_or_generate_request_id(request.headers.get(CORRELATION_ID_HEADER))


def _build_kb_ingestion_service(session: Session) -> KBIngestionService:
    """Construct `KBIngestionService` wired from cached `Settings`."""
    settings = get_settings()
    redactor = PIIRedactionService(enabled=settings.pii_redaction_enabled)
    embedding_adapter = build_embedding_adapter(settings, redactor=redactor)
    return KBIngestionService(
        session=session,
        embedding_adapter=embedding_adapter,
        pii_redactor=redactor,
        chunk_size=settings.rag_chunk_size,
        chunk_overlap=settings.rag_chunk_overlap,
        embedding_dimensions=settings.embedding_dimensions,
    )


@router.post(
    "/kb/reindex",
    response_model=KBReindexResponse,
    status_code=status.HTTP_200_OK,
    summary="Atomically ingest and activate a versioned KB document (`ADMIN` only)",
)
def reindex_kb_document(
    request: Request,
    payload: KBReindexRequest,
    current_user: Annotated[
        AuthenticatedUser,
        Depends(require_roles(UserRole.ADMIN)),
    ],
    session: Annotated[Session, Depends(get_db_session)],
) -> KBReindexResponse:
    """Ingest, chunk, embed, and atomically activate a KB document version.

    Inputs:
        request: Active FastAPI `Request` for correlation ID extraction.
        payload: Validated `KBReindexRequest` with document text and metadata.
        current_user: Authenticated `ADMIN` principal (`401`/`403` otherwise).
        session: Scoped SQLAlchemy 2.x `Session`.

    Outputs:
        `KBReindexResponse` (`200 OK`) containing version swap counts,
        embedding dimensions, `request_id`, `audit_log_id`, and `replayed`.

    Side effects:
        Delegates persistence and immutable audit logging to
        `KBIngestionService.reindex()`.

    Errors:
        Returns `400` on invalid chunking/input bounds, `401` when
        unauthenticated, `403` for non-`ADMIN` callers, `409` on conflicting
        `(doc_id, doc_version)` content reuse, or `502` on embedding dimension
        mismatch.
    """
    service = _build_kb_ingestion_service(session)
    request_id = _resolve_request_id(request)
    try:
        result = service.reindex(
            doc_id=payload.doc_id,
            title=payload.title,
            doc_version=payload.doc_version,
            content=payload.content,
            category=payload.category,
            source_type=payload.source_type,
            metadata=payload.metadata,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
            actor_id=current_user.id,
            request_id=request_id,
            audit_ticket_id=payload.audit_ticket_id,
            commit=True,
        )
    except KBDocumentVersionConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except EmbeddingDimensionError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=(
                f"Embedding dimension mismatch: expected {exc.expected_dimensions}, "
                f"got {exc.actual_dimensions}."
            ),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return KBReindexResponse(
        document_id=result.document_id,
        doc_id=result.doc_id,
        title=result.title,
        doc_version=result.doc_version,
        category=result.category,
        source_type=result.source_type,
        is_active=result.is_active,
        chunks_indexed=result.chunks_indexed,
        deactivated_versions_count=result.deactivated_versions_count,
        embedding_dimensions=result.embedding_dimensions,
        content_hash=result.content_hash,
        request_id=result.request_id,
        audit_log_id=result.audit_log_id,
        replayed=result.replayed,
    )


@router.get(
    "/metrics",
    response_model=AdminMetricsResponse,
    status_code=status.HTTP_200_OK,
    summary="Query SQL-backed operational and AI-quality metrics (`ADMIN` only)",
)
def get_admin_metrics(
    request: Request,
    current_user: Annotated[
        AuthenticatedUser,
        Depends(require_roles(UserRole.ADMIN)),
    ],
    session: Annotated[Session, Depends(get_db_session)],
    since: Annotated[
        datetime | None,
        Query(description="Inclusive ISO-8601 start timestamp (UTC)."),
    ] = None,
    until: Annotated[
        datetime | None,
        Query(description="Inclusive ISO-8601 end timestamp (UTC)."),
    ] = None,
    prompt_version: Annotated[
        str | None,
        Query(
            min_length=1,
            max_length=64,
            description="Optional prompt version filter (e.g., 'v1').",
        ),
    ] = None,
    doc_version: Annotated[
        str | None,
        Query(
            min_length=1,
            max_length=64,
            description="Optional KB document version filter (e.g., 'v3').",
        ),
    ] = None,
) -> AdminMetricsResponse:
    """Return SQL-backed operational and AI-quality metrics for `ADMIN` callers.

    Inputs:
        request: Active FastAPI `Request` for correlation ID extraction.
        current_user: Authenticated `ADMIN` principal (`401`/`403` otherwise).
        session: Scoped SQLAlchemy 2.x `Session`.
        since: Optional inclusive start timestamp filter.
        until: Optional inclusive end timestamp filter.
        prompt_version: Optional prompt version filter.
        doc_version: Optional KB document version filter.

    Outputs:
        `AdminMetricsResponse` (`200 OK`) containing aggregated metrics and
        pinned `OD-003` model/embedding configuration metadata.

    Side effects:
        Delegates read-only SQL aggregation and PII-redacted logging to
        `AdminMetricsService.get_metrics()`.

    Errors:
        Returns `400` when `since > until` or string filters are blank, `401`
        when unauthenticated, `403` for non-`ADMIN` callers, or `422` on
        malformed query parameters.
    """
    settings = get_settings()
    redactor = PIIRedactionService(enabled=settings.pii_redaction_enabled)
    service = AdminMetricsService.from_session(
        session,
        settings=settings,
        pii_redactor=redactor,
    )
    request_id = _resolve_request_id(request)
    try:
        payload = service.get_metrics(
            request_id=request_id,
            actor_id=current_user.id,
            since=since,
            until=until,
            prompt_version=prompt_version,
            doc_version=doc_version,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return AdminMetricsResponse.model_validate(payload)


__all__ = ["router"]
