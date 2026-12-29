"""Application service for ticket intake and role-scoped listing (`T2.4`, Diagrams 03, 05, 07, 12).

Purpose:
    Keep `api/routers/tickets.py` thin by coordinating:
    - `create_ticket`: PII scrubbing (`T2.1`, `OD-002`), idempotent insert via
      `IdempotencyGuard.execute_ticket_create()` (`T2.3`), `OPEN` / `version=1`
      persistence with correlated `request_id`, immutable `audit_logs` append
      (only on first creation, never on replay), and explicit `triage_execution_mode`
      propagation (`OD-009`) without coupling to `T5.2` orchestrator internals.
    - `list_tickets`: Role-scoped listing (`CUSTOMER` sees only their own
      tickets without internal queue artifacts; `SUPPORT_AGENT` / `ADMIN` see
      status-filterable queues enriched with latest classification, draft +
      `cited_chunk_ids`, and `PENDING` approval requests).

Inputs / Outputs:
    Accepts an active SQLAlchemy `Session`, `PIIRedactor`, and optional
    `triage_execution_mode`. Returns `TicketIntakeResult` or
    `list[TicketQueueItem]`.

Side effects:
    On first ticket creation, inserts one `tickets` row and one append-only
    `audit_logs` row inside a single savepoint/transaction (`commit=True`).
    Never persists raw PII or emits duplicate audit rows on replay.

Errors:
    Propagates `InvalidIdempotencyKeyError` (`400`),
    `IdempotencyPayloadMismatchError` (`409`), and `ValueError` on invalid
    pagination bounds.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from core.context import set_ticket_id
from domain.entities import ApprovalStatus, TicketStatus, UserRole
from domain.privacy import PIIRedactor
from infrastructure.db.guards import IdempotencyGuard
from infrastructure.db.models import (
    ApprovalRequest,
    AuditLog,
    Ticket,
    TicketClassification,
    TicketDraft,
)
from infrastructure.db.repositories import (
    ApprovalRequestRepository,
    ImmutableAuditLogRepository,
    TicketClassificationRepository,
    TicketDraftRepository,
    TicketRepository,
)

TICKET_CREATED_ACTION = "TICKET_CREATED"


@dataclass(frozen=True, slots=True)
class TicketIntakeResult:
    """Outcome of `TicketService.create_ticket()`."""

    ticket: Ticket
    replayed: bool
    audit_log: AuditLog | None
    triage_execution_mode: str


@dataclass(frozen=True, slots=True)
class TicketQueueItem:
    """Ticket plus optional agent/admin queue artifact details."""

    ticket: Ticket
    classification: TicketClassification | None = None
    draft: TicketDraft | None = None
    pending_approvals: list[ApprovalRequest] = field(default_factory=list)


class TicketService:
    """Coordinates idempotent ticket intake and role-scoped queue listing."""

    def __init__(
        self,
        *,
        session: Session,
        pii_redactor: PIIRedactor,
        triage_execution_mode: str = "sync",
        orchestrator_callback: Callable[[uuid.UUID, str], Any] | None = None,
    ) -> None:
        """Bind repositories, idempotency guard, and `T2.1` PII redactor.

        Inputs:
            session: Active SQLAlchemy 2.x `Session`.
            pii_redactor: Privacy gate scrubbing ticket text before persistence.
            triage_execution_mode: Explicit `OD-009` execution mode label.
            orchestrator_callback: Optional `(ticket_id, request_id)` hook
                invoked once on first ticket creation when
                `triage_execution_mode == "sync"`. Never invoked on replay.

        Outputs:
            Configured `TicketService` instance.

        Side effects:
            None.

        Errors:
            None.
        """
        self._session = session
        self._pii_redactor = pii_redactor
        self._triage_execution_mode = triage_execution_mode
        self._orchestrator_callback = orchestrator_callback
        self._idempotency_guard = IdempotencyGuard(session)
        self._ticket_repo = TicketRepository(session)
        self._audit_repo = ImmutableAuditLogRepository(session)
        self._approval_repo = ApprovalRequestRepository(session)
        self._classification_repo = TicketClassificationRepository(session)
        self._draft_repo = TicketDraftRepository(session)

    def create_ticket(
        self,
        *,
        customer_id: uuid.UUID,
        subject: str,
        raw_body: str,
        idempotency_key: str | None,
        request_id: str,
        order_ref: str | None = None,
        actor_id: uuid.UUID | None = None,
    ) -> TicketIntakeResult:
        """Scrub PII, persist an `OPEN` ticket idempotently, and append audit log.

        Inputs:
            customer_id: Owning customer UUID bound from the authenticated JWT.
            subject: Validated ticket subject.
            raw_body: Raw ticket description (never persisted directly).
            idempotency_key: Raw caller `Idempotency-Key` header value.
            request_id: Correlation ID propagated from request context.
            order_ref: Optional mock order reference.
            actor_id: Optional acting user UUID (defaults to `customer_id`).

        Outputs:
            `TicketIntakeResult` containing the persisted/replayed `Ticket`,
            `replayed` flag, optional created `AuditLog`, and configured
            `triage_execution_mode`.

        Side effects:
            On first creation, inserts `tickets` (`status=OPEN`, `version=1`,
            `body_redacted`) and appends one immutable `audit_logs` row inside
            the same savepoint, then commits. Binds `ticket_id` into request
            logging context.

        Errors:
            Raises `InvalidIdempotencyKeyError` (`400`) or
            `IdempotencyPayloadMismatchError` (`409`).
        """
        subject_redaction = self._pii_redactor.redact_with_metadata(subject)
        body_redaction = self._pii_redactor.redact_with_metadata(raw_body)
        created_audit: AuditLog | None = None

        def _build_ticket(validated_key: str) -> Ticket:
            return Ticket(
                id=uuid.uuid4(),
                customer_id=customer_id,
                order_ref=order_ref,
                request_id=request_id,
                subject=subject_redaction.redacted_text,
                body_redacted=body_redaction.redacted_text,
                status=TicketStatus.OPEN,
                version=1,
                idempotency_key=validated_key,
            )

        def _record_audit(created: Ticket) -> None:
            nonlocal created_audit
            details: dict[str, object] = {
                "idempotency_key": created.idempotency_key,
                "triage_execution_mode": self._triage_execution_mode,
            }
            if body_redaction.was_redacted or subject_redaction.was_redacted:
                details["pii_redacted"] = True
                details["redaction_counts"] = body_redaction.redaction_counts
            entry = AuditLog(
                id=uuid.uuid4(),
                ticket_id=created.id,
                actor_id=actor_id or customer_id,
                action=TICKET_CREATED_ACTION,
                from_status=None,
                to_status=TicketStatus.OPEN.value,
                request_id=request_id,
                details=details,
            )
            created_audit = self._audit_repo.append(entry, commit=False)

        outcome = self._idempotency_guard.execute_ticket_create(
            idempotency_key=idempotency_key,
            customer_id=customer_id,
            subject=subject_redaction.redacted_text,
            body_redacted=body_redaction.redacted_text,
            order_ref=order_ref,
            create_ticket=_build_ticket,
            on_create=_record_audit,
            commit=True,
        )
        set_ticket_id(str(outcome.value.id))

        persisted_ticket = outcome.value
        if (
            not outcome.replayed
            and self._orchestrator_callback is not None
            and self._triage_execution_mode == "sync"
        ):
            self._orchestrator_callback(persisted_ticket.id, request_id)
            refreshed = self._ticket_repo.get_by_id(persisted_ticket.id)
            if refreshed is not None:
                persisted_ticket = refreshed

        return TicketIntakeResult(
            ticket=persisted_ticket,
            replayed=outcome.replayed,
            audit_log=created_audit,
            triage_execution_mode=self._triage_execution_mode,
        )

    def list_tickets(
        self,
        *,
        viewer_id: uuid.UUID,
        viewer_role: UserRole,
        status: TicketStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[TicketQueueItem]:
        """Return role-scoped tickets with optional queue artifact enrichment.

        Inputs:
            viewer_id: Authenticated user UUID.
            viewer_role: Authenticated user `UserRole`.
            status: Optional `TicketStatus` filter (e.g. `PENDING_APPROVAL`).
            limit: Maximum number of tickets to return (`>= 1`).
            offset: Pagination offset (`>= 0`).

        Outputs:
            List of `TicketQueueItem`. For `CUSTOMER`, `customer_id` is pinned
            to `viewer_id` and internal queue artifacts remain empty/`None`.
            For `SUPPORT_AGENT` and `ADMIN`, latest classification, latest
            draft (including `cited_chunk_ids`), and `PENDING` approval
            requests are attached where available.

        Side effects:
            Executes parameterized `SELECT` queries only.

        Errors:
            Raises `ValueError` if `limit < 1` or `offset < 0`.
        """
        is_staff = viewer_role in (UserRole.SUPPORT_AGENT, UserRole.ADMIN)
        scoped_customer_id = None if is_staff else viewer_id
        tickets = self._ticket_repo.list_tickets(
            customer_id=scoped_customer_id,
            status=status,
            limit=limit,
            offset=offset,
        )

        if not is_staff:
            return [TicketQueueItem(ticket=t) for t in tickets]

        items: list[TicketQueueItem] = []
        for ticket in tickets:
            classification = self._classification_repo.get_latest_for_ticket(ticket.id)
            draft = self._draft_repo.get_latest_for_ticket(ticket.id)
            approvals = [
                a
                for a in self._approval_repo.list_by_ticket(ticket.id)
                if a.status == ApprovalStatus.PENDING
            ]
            items.append(
                TicketQueueItem(
                    ticket=ticket,
                    classification=classification,
                    draft=draft,
                    pending_approvals=approvals,
                )
            )
        return items


__all__ = [
    "TICKET_CREATED_ACTION",
    "TicketIntakeResult",
    "TicketQueueItem",
    "TicketService",
]
