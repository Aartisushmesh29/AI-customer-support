"""Tickets API router (`T2.4`, Diagrams 01, 03, 05, 07, 12).

Purpose:
    Expose thin, JWT/RBAC-protected endpoints:
    - `POST /tickets`: customer/admin ticket intake with `Idempotency-Key`
      replay/conflict handling (`T2.3`), PII redaction (`T2.1`, `OD-002`),
      immutable `audit_logs` entry, and `201 Created` response.
    - `GET /tickets`: role-scoped, status-filterable listing (`CUSTOMER` sees
      only own tickets; `SUPPORT_AGENT` / `ADMIN` see queue items with
      classification, cited draft, and pending tool args where available).

Inputs:
    Authenticated Bearer JWT, `Idempotency-Key` header (for `POST`),
    `X-Correlation-ID` (resolved by middleware), validated Pydantic payloads,
    and SQLAlchemy `Session`.

Outputs:
    `TicketCreateResponse` (`201 Created`) and `TicketListResponse` (`200 OK`).

Side effects:
    Delegates ticket creation/audit logging to `application.tickets.TicketService`.
    Never logs raw passwords, bearer tokens, or unredacted PII.

Errors:
    Returns `400` (`INVALID_IDEMPOTENCY_KEY`), `401` (missing/invalid JWT),
    `403` (RBAC denial), `409` (`IDEMPOTENCY_KEY_CONFLICT`), or `422`
    (validation error) via the `T0.3` `ErrorEnvelope`.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Header, Query, Request, status
from sqlalchemy.orm import Session

from api.dependencies import AuthenticatedUser, get_current_user, require_roles
from api.schemas.tickets import (
    PendingApprovalSummary,
    TicketClassificationSummary,
    TicketCreateRequest,
    TicketCreateResponse,
    TicketDraftSummary,
    TicketItemResponse,
    TicketListResponse,
)
from application.tickets import TicketService
from core.config import get_settings
from core.context import (
    CORRELATION_ID_HEADER,
    get_request_id,
    sanitize_or_generate_request_id,
)
from domain.entities import TicketStatus, UserRole
from domain.guards import IDEMPOTENCY_KEY_HEADER
from infrastructure.db.session import get_db_session
from infrastructure.security.pii_redaction import PIIRedactionService

router = APIRouter(prefix="/tickets", tags=["tickets"])


def _resolve_request_id(request: Request) -> str:
    """Return active correlation ID from context or derive one from headers."""
    active = get_request_id()
    if active:
        return active
    return sanitize_or_generate_request_id(request.headers.get(CORRELATION_ID_HEADER))


def _build_ticket_service(session: Session) -> TicketService:
    """Construct `TicketService` configured from cached `Settings`."""
    settings = get_settings()
    return TicketService(
        session=session,
        pii_redactor=PIIRedactionService(enabled=settings.pii_redaction_enabled),
        triage_execution_mode=settings.triage_execution_mode,
    )


@router.post(
    "",
    response_model=TicketCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit a new customer support ticket (idempotent, PII-redacted)",
)
def create_ticket(
    request: Request,
    payload: TicketCreateRequest,
    current_user: Annotated[
        AuthenticatedUser,
        Depends(require_roles(UserRole.CUSTOMER, UserRole.ADMIN)),
    ],
    session: Annotated[Session, Depends(get_db_session)],
    idempotency_key: Annotated[
        str | None,
        Header(alias=IDEMPOTENCY_KEY_HEADER),
    ] = None,
) -> TicketCreateResponse:
    """Create an `OPEN` ticket (`version=1`) with PII scrubbing and idempotency.

    Inputs:
        request: Active FastAPI `Request` for correlation ID extraction.
        payload: Validated `TicketCreateRequest` (`subject`, `body`, optional `order_ref`).
        current_user: Authenticated `CUSTOMER` or `ADMIN` principal.
        session: Scoped SQLAlchemy 2.x `Session`.
        idempotency_key: Required `Idempotency-Key` header.

    Outputs:
        `TicketCreateResponse` (`201 Created`) including `request_id`,
        `body_redacted`, `version`, `replayed`, and `triage_execution_mode`.

    Side effects:
        Delegates persistence and immutable audit logging to `TicketService`.

    Errors:
        Returns `400` on missing/invalid `Idempotency-Key`, `401` when
        unauthenticated, `403` for `SUPPORT_AGENT`, `409` on conflicting
        `Idempotency-Key` payload reuse, or `422` on invalid payload fields.
    """
    service = _build_ticket_service(session)
    request_id = _resolve_request_id(request)
    result = service.create_ticket(
        customer_id=current_user.id,
        actor_id=current_user.id,
        subject=payload.subject,
        raw_body=payload.body,
        order_ref=payload.order_ref,
        idempotency_key=idempotency_key,
        request_id=request_id,
    )
    ticket = result.ticket
    return TicketCreateResponse(
        id=ticket.id,
        customer_id=ticket.customer_id,
        order_ref=ticket.order_ref,
        request_id=ticket.request_id,
        subject=ticket.subject,
        body_redacted=ticket.body_redacted,
        status=ticket.status,
        version=ticket.version,
        idempotency_key=ticket.idempotency_key,
        replayed=result.replayed,
        triage_execution_mode=result.triage_execution_mode,
        created_at=ticket.created_at,
        updated_at=ticket.updated_at,
    )


@router.get(
    "",
    response_model=TicketListResponse,
    status_code=status.HTTP_200_OK,
    summary="List tickets scoped by caller role with optional status filter",
)
def list_tickets(
    current_user: Annotated[AuthenticatedUser, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    status_filter: Annotated[
        TicketStatus | None,
        Query(alias="status", description="Optional ticket status filter."),
    ] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> TicketListResponse:
    """Return role-scoped tickets with queue artifacts for agents/admins.

    Inputs:
        current_user: Authenticated `CUSTOMER`, `SUPPORT_AGENT`, or `ADMIN`.
        session: Scoped SQLAlchemy 2.x `Session`.
        status_filter: Optional `status` query parameter (e.g. `PENDING_APPROVAL`).
        limit: Pagination page size (`1..200`, default `50`).
        offset: Pagination offset (`>= 0`, default `0`).

    Outputs:
        `TicketListResponse` containing matching `TicketItemResponse` entries.

    Side effects:
        Executes read-only parameterized SQLAlchemy queries.

    Errors:
        Returns `401` when unauthenticated or `422` on invalid query params.
    """
    service = _build_ticket_service(session)
    queue_items = service.list_tickets(
        viewer_id=current_user.id,
        viewer_role=current_user.role,
        status=status_filter,
        limit=limit,
        offset=offset,
    )
    items = [
        TicketItemResponse(
            id=q.ticket.id,
            customer_id=q.ticket.customer_id,
            order_ref=q.ticket.order_ref,
            request_id=q.ticket.request_id,
            subject=q.ticket.subject,
            body_redacted=q.ticket.body_redacted,
            status=q.ticket.status,
            version=q.ticket.version,
            idempotency_key=q.ticket.idempotency_key,
            created_at=q.ticket.created_at,
            updated_at=q.ticket.updated_at,
            classification=(
                TicketClassificationSummary.model_validate(q.classification)
                if q.classification is not None
                else None
            ),
            draft=(
                TicketDraftSummary.model_validate(q.draft)
                if q.draft is not None
                else None
            ),
            pending_approvals=[
                PendingApprovalSummary.model_validate(a)
                for a in q.pending_approvals
            ],
        )
        for q in queue_items
    ]
    return TicketListResponse(
        items=items,
        count=len(items),
        limit=limit,
        offset=offset,
        status_filter=status_filter,
    )


__all__ = ["router"]
