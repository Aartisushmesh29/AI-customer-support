"""Approvals (HITL) API router (`T5.3`, Diagrams 03, 06, 08, 12, 13, 14).

Purpose:
    Expose thin, JWT/RBAC-protected endpoints restricted to `SUPPORT_AGENT`
    and `ADMIN`:
    - `POST /approvals/{id}/approve` (`PENDING_APPROVAL -> RESOLVED`)
    - `POST /approvals/{id}/reject` (`PENDING_APPROVAL -> ESCALATED`)
    - `POST /approvals/{id}/request-redraft` (`PENDING_APPROVAL -> TRIAGED`)

Inputs:
    Authenticated Bearer JWT, required `Idempotency-Key` header, validated
    Pydantic request body containing `version`, correlation header
    `X-Correlation-ID`, and SQLAlchemy `Session`.

Outputs:
    `ApprovalDecisionResponse` (`200 OK`).

Side effects:
    Delegates atomic state transitions, approval decisions, mock tool-call
    logging, PII redaction, and immutable `audit_logs` appends to
    `application.approvals.ApprovalService`.

Errors:
    Returns `400` (`INVALID_IDEMPOTENCY_KEY`), `401` (missing/invalid JWT),
    `403` (`CUSTOMER` role), `404` (unknown approval/ticket), `409`
    (stale `version`, invalid state jump, already-decided approval, or
    conflicting `Idempotency-Key` reuse), or `422` (schema validation error)
    via the `T0.3` `ErrorEnvelope`.
"""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from sqlalchemy.orm import Session

from api.dependencies import AuthenticatedUser, require_roles
from api.schemas.approvals import (
    ApprovalDecisionResponse,
    ApproveRequest,
    RejectRequest,
    RequestRedraftRequest,
)
from application.approvals import ApprovalDecisionOutcome, ApprovalService
from core.config import get_settings
from core.context import (
    CORRELATION_ID_HEADER,
    get_request_id,
    sanitize_or_generate_request_id,
)
from domain.entities import UserRole
from domain.guards import IDEMPOTENCY_KEY_HEADER
from infrastructure.db.repositories import EntityNotFoundError
from infrastructure.db.session import get_db_session
from infrastructure.security.pii_redaction import PIIRedactionService

router = APIRouter(prefix="/approvals", tags=["approvals"])


def _resolve_request_id(request: Request) -> str:
    """Return active correlation ID from context or derive one from headers."""
    active = get_request_id()
    if active:
        return active
    return sanitize_or_generate_request_id(request.headers.get(CORRELATION_ID_HEADER))


def _build_approval_service(session: Session) -> ApprovalService:
    """Construct `ApprovalService` configured from cached `Settings`."""
    settings = get_settings()
    return ApprovalService(
        session=session,
        pii_redactor=PIIRedactionService(enabled=settings.pii_redaction_enabled),
        prompt_version=settings.prompt_version,
    )


def _to_response(outcome: ApprovalDecisionOutcome) -> ApprovalDecisionResponse:
    """Map an `ApprovalDecisionOutcome` into its HTTP response schema."""
    return ApprovalDecisionResponse(
        approval_id=outcome.approval.id,
        ticket_id=outcome.ticket.id,
        tool_name=outcome.approval.tool_name,
        approval_status=outcome.approval.status,
        ticket_status=outcome.ticket.status,
        ticket_version=outcome.ticket.version,
        approver_id=outcome.approval.approver_id,
        decision_reason=outcome.approval.decision_reason,
        decided_at=outcome.approval.decided_at,
        request_id=outcome.request_id,
        replayed=outcome.replayed,
        action=outcome.action,
        audit_log_id=outcome.audit_log.id if outcome.audit_log is not None else None,
    )


@router.post(
    "/{approval_id}/approve",
    response_model=ApprovalDecisionResponse,
    status_code=status.HTTP_200_OK,
    summary="Approve a pending HITL request and resolve the ticket",
)
def approve_request(
    approval_id: uuid.UUID,
    request: Request,
    payload: ApproveRequest,
    current_user: Annotated[
        AuthenticatedUser,
        Depends(require_roles(UserRole.SUPPORT_AGENT, UserRole.ADMIN)),
    ],
    session: Annotated[Session, Depends(get_db_session)],
    idempotency_key: Annotated[
        str | None,
        Header(alias=IDEMPOTENCY_KEY_HEADER),
    ] = None,
) -> ApprovalDecisionResponse:
    """Approve a pending request (`PENDING_APPROVAL -> RESOLVED`)."""
    service = _build_approval_service(session)
    try:
        outcome = service.approve(
            approval_id=approval_id,
            approver_id=current_user.id,
            expected_version=payload.version,
            idempotency_key=idempotency_key,
            request_id=_resolve_request_id(request),
            decision_reason=payload.decision_reason,
            edited_reply=payload.edited_reply,
        )
    except EntityNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return _to_response(outcome)


@router.post(
    "/{approval_id}/reject",
    response_model=ApprovalDecisionResponse,
    status_code=status.HTTP_200_OK,
    summary="Reject a pending HITL request and escalate the ticket",
)
def reject_request(
    approval_id: uuid.UUID,
    request: Request,
    payload: RejectRequest,
    current_user: Annotated[
        AuthenticatedUser,
        Depends(require_roles(UserRole.SUPPORT_AGENT, UserRole.ADMIN)),
    ],
    session: Annotated[Session, Depends(get_db_session)],
    idempotency_key: Annotated[
        str | None,
        Header(alias=IDEMPOTENCY_KEY_HEADER),
    ] = None,
) -> ApprovalDecisionResponse:
    """Reject a pending request (`PENDING_APPROVAL -> ESCALATED`)."""
    service = _build_approval_service(session)
    try:
        outcome = service.reject(
            approval_id=approval_id,
            approver_id=current_user.id,
            expected_version=payload.version,
            idempotency_key=idempotency_key,
            request_id=_resolve_request_id(request),
            decision_reason=payload.decision_reason,
        )
    except EntityNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return _to_response(outcome)


@router.post(
    "/{approval_id}/request-redraft",
    response_model=ApprovalDecisionResponse,
    status_code=status.HTTP_200_OK,
    summary="Send a pending approval ticket back to TRIAGED for re-drafting",
)
def request_redraft(
    approval_id: uuid.UUID,
    request: Request,
    payload: RequestRedraftRequest,
    current_user: Annotated[
        AuthenticatedUser,
        Depends(require_roles(UserRole.SUPPORT_AGENT, UserRole.ADMIN)),
    ],
    session: Annotated[Session, Depends(get_db_session)],
    idempotency_key: Annotated[
        str | None,
        Header(alias=IDEMPOTENCY_KEY_HEADER),
    ] = None,
) -> ApprovalDecisionResponse:
    """Loop ticket back to `TRIAGED` for re-drafting with agent edit notes."""
    service = _build_approval_service(session)
    try:
        outcome = service.request_redraft(
            approval_id=approval_id,
            approver_id=current_user.id,
            expected_version=payload.version,
            idempotency_key=idempotency_key,
            request_id=_resolve_request_id(request),
            edit_notes=payload.edit_notes,
        )
    except EntityNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return _to_response(outcome)


__all__ = ["router"]