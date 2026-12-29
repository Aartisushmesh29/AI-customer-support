"""HITL Approval Service (`T5.3`, Diagrams 03, 06, 08, 12, 13, 14).

Purpose:
    Execute atomic, idempotent, optimistically locked HITL decisions on
    `PENDING_APPROVAL` tickets and `approval_requests`:
    - `approve`: `PENDING_APPROVAL -> RESOLVED`, marks `approval_requests`
      `APPROVED` (`approver_id`, PII-redacted `decision_reason`, `decided_at`),
      records mock gated-tool execution in `tool_call_logs`, optionally stores
      a PII-redacted `edited_reply` draft, and appends one immutable
      `audit_logs` row.
    - `reject`: `PENDING_APPROVAL -> ESCALATED`, marks `approval_requests`
      `REJECTED` (`approver_id`, PII-redacted `decision_reason`, `decided_at`),
      and appends one immutable `audit_logs` row.
    - `request_redraft`: `PENDING_APPROVAL -> TRIAGED` loopback via
      `TicketEvent.AGENT_EDITS_OR_REDRAFT`, keeping the approval row `PENDING`
      for re-review and recording PII-redacted `edit_notes` in `audit_logs`.

    Idempotency replay is enforced without schema changes by recording
    `action_idempotency_key` and canonical SHA-256 `payload_fingerprint` inside
    the immutable `audit_logs.details` JSONB column on each decision.

Inputs:
    SQLAlchemy `Session`, `PIIRedactor`, `approval_id`, `approver_id`,
    `expected_version`, `idempotency_key`, `request_id`, and optional notes /
    edited reply text.

Outputs:
    `ApprovalDecisionOutcome`.

Side effects:
    Updates `approval_requests` and `tickets` (incrementing `version`), writes
    `tool_call_logs` (on approve), optionally inserts `ticket_drafts`, appends
    one immutable `audit_logs` row, commits atomically (unless `commit=False`),
    and emits PII-safe structured JSON telemetry.

Errors:
    - `EntityNotFoundError`: unknown `approval_id` or `ticket_id` (`404`).
    - `InvalidIdempotencyKeyError`: missing/invalid `Idempotency-Key` (`400`).
    - `IdempotencyPayloadMismatchError`: reused key with different payload (`409`).
    - `OptimisticLockError` / `OptimisticLockConflictError`: stale `version`
      or already-decided approval (`409`).
    - `InvalidStateTransitionError`: ticket not in `PENDING_APPROVAL` (`409`).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from application.state_transitions import TicketTransitionService
from core.config import get_settings
from core.context import bind_request_context, reset_request_context
from core.logging import get_logger
from domain.entities import (
    ApprovalStatus,
    ContextFlag,
    TicketStatus,
    ToolCallStatus,
)
from domain.guards import (
    assert_payload_fingerprint_match,
    compute_payload_fingerprint,
    validate_idempotency_key,
)
from domain.privacy import PIIRedactor
from domain.state_machine import TicketEvent
from infrastructure.db.models import (
    ApprovalRequest,
    AuditLog,
    Ticket,
    TicketDraft,
    ToolCallLog,
)
from infrastructure.db.repositories import (
    ApprovalRequestRepository,
    EntityNotFoundError,
    ImmutableAuditLogRepository,
    OptimisticLockConflictError,
    TicketDraftRepository,
    TicketRepository,
    ToolCallLogRepository,
)
from infrastructure.security.pii_redaction import PIIRedactionService

_logger = get_logger("application.approvals")

ACTION_APPROVED = "APPROVAL_APPROVED"
ACTION_REJECTED = "APPROVAL_REJECTED"
ACTION_REDRAFT_REQUESTED = "APPROVAL_REDRAFT_REQUESTED"


@dataclass(frozen=True, slots=True)
class ApprovalDecisionOutcome:
    """Result DTO returned by `ApprovalService` mutating methods."""

    approval: ApprovalRequest
    ticket: Ticket
    audit_log: AuditLog | None
    action: str
    request_id: str
    replayed: bool = False


def _decision_fingerprint(
    *,
    approval_id: uuid.UUID,
    action: str,
    version: int,
    reason: str | None,
    edited_reply: str | None = None,
) -> str:
    """Compute canonical SHA-256 fingerprint for HITL action idempotency."""
    return compute_payload_fingerprint(
        {
            "approval_id": str(approval_id),
            "action": action,
            "version": version,
            "reason": reason or "",
            "edited_reply": edited_reply or "",
        }
    )


def _coerce_approval_status(status: ApprovalStatus | str) -> ApprovalStatus:
    """Convert raw approval status strings to `ApprovalStatus`."""
    return status if isinstance(status, ApprovalStatus) else ApprovalStatus(status)


def _coerce_ticket_status(status: TicketStatus | str) -> TicketStatus:
    """Convert raw ticket status strings to `TicketStatus`."""
    return status if isinstance(status, TicketStatus) else TicketStatus(status)


class ApprovalService:
    """Coordinates atomic, audited HITL approval, rejection, and re-draft actions."""

    def __init__(
        self,
        *,
        session: Session,
        pii_redactor: PIIRedactor | None = None,
        prompt_version: str | None = None,
    ) -> None:
        """Bind repositories, transition coordinator, and PII redactor.

        Inputs:
            session: Active SQLAlchemy 2.x `Session`.
            pii_redactor: Optional `PIIRedactor` (`T2.1`).
            prompt_version: Optional prompt version recorded in `audit_logs`.

        Outputs:
            Configured `ApprovalService`.

        Side effects:
            None.

        Errors:
            None.
        """
        settings = get_settings()
        self._session = session
        self._pii_redactor = pii_redactor or PIIRedactionService(
            enabled=settings.pii_redaction_enabled
        )
        self._prompt_version = prompt_version or settings.prompt_version
        self._ticket_repo = TicketRepository(session)
        self._approval_repo = ApprovalRequestRepository(session)
        self._audit_repo = ImmutableAuditLogRepository(session)
        self._tool_log_repo = ToolCallLogRepository(session)
        self._draft_repo = TicketDraftRepository(session)
        self._transition_service = TicketTransitionService(
            ticket_repo=self._ticket_repo,
            audit_repo=self._audit_repo,
            pii_redactor=self._pii_redactor,
        )

    def approve(
        self,
        *,
        approval_id: uuid.UUID,
        approver_id: uuid.UUID,
        expected_version: int,
        idempotency_key: str | None,
        request_id: str,
        decision_reason: str | None = None,
        edited_reply: str | None = None,
        commit: bool = True,
    ) -> ApprovalDecisionOutcome:
        """Approve a `PENDING` request and transition `PENDING_APPROVAL -> RESOLVED`.

        Inputs:
            approval_id: Target `approval_requests.id`.
            approver_id: Authenticated `SUPPORT_AGENT` or `ADMIN` UUID.
            expected_version: Expected current `tickets.version`.
            idempotency_key: Required `Idempotency-Key` header.
            request_id: Correlation ID propagated to logs and `audit_logs`.
            decision_reason: Optional rationale (PII-scrubbed).
            edited_reply: Optional final edited reply text (PII-scrubbed).
            commit: Commit the atomic transaction when `True`.

        Outputs:
            `ApprovalDecisionOutcome`.

        Side effects:
            Records mock execution in `tool_call_logs`, updates
            `approval_requests` (`APPROVED`), optionally inserts a human-edited
            `ticket_drafts` row, transitions ticket to `RESOLVED` (incrementing
            `version`), and appends one immutable `audit_logs` row.

        Errors:
            `EntityNotFoundError`, `InvalidIdempotencyKeyError`,
            `IdempotencyPayloadMismatchError`, `OptimisticLockConflictError`,
            or `InvalidStateTransitionError`.
        """
        key = validate_idempotency_key(idempotency_key)
        safe_reason = (
            self._pii_redactor.redact(decision_reason)
            if decision_reason is not None
            else None
        )
        safe_edited_reply = (
            self._pii_redactor.redact(edited_reply)
            if edited_reply is not None
            else None
        )
        fingerprint = _decision_fingerprint(
            approval_id=approval_id,
            action=ACTION_APPROVED,
            version=expected_version,
            reason=safe_reason,
            edited_reply=safe_edited_reply,
        )

        approval, ticket = self._load_pair(approval_id)
        tokens = bind_request_context(request_id, str(ticket.id))
        try:
            replay = self._check_replay(
                approval=approval,
                ticket=ticket,
                idempotency_key=key,
                action=ACTION_APPROVED,
                fingerprint=fingerprint,
                request_id=request_id,
            )
            if replay is not None:
                return replay

            self._assert_approval_pending(approval)
            decided_at = datetime.now(UTC)

            audit_details: dict[str, Any] = {
                "approval_id": str(approval.id),
                "tool_name": approval.tool_name,
                "approver_id": str(approver_id),
                "decision_reason": safe_reason,
                "decided_at": decided_at.isoformat(),
                "mock_execution": True,
                "edited_reply_provided": bool(safe_edited_reply),
                "action_idempotency_key": key,
                "payload_fingerprint": fingerprint,
            }

            transition_outcome = self._transition_service.transition(
                ticket_id=ticket.id,
                event=TicketEvent.APPROVED_AND_EXECUTED,
                request_id=request_id,
                expected_version=expected_version,
                actor_id=approver_id,
                prompt_version=self._prompt_version,
                action=ACTION_APPROVED,
                details=audit_details,
            )

            updated_approval = self._approval_repo.record_decision(
                approval_id=approval.id,
                status=ApprovalStatus.APPROVED,
                approver_id=approver_id,
                decision_reason=safe_reason,
                decided_at=decided_at,
                commit=False,
            )

            self._tool_log_repo.create(
                ToolCallLog(
                    ticket_id=ticket.id,
                    tool_name=approval.tool_name,
                    input_payload=self._pii_redactor.redact_payload(
                        dict(approval.tool_args or {})
                    ),
                    output_payload={
                        "mode": "mock_mvp",
                        "approval_id": str(approval.id),
                        "approved_by": str(approver_id),
                        "executed": True,
                    },
                    status=ToolCallStatus.EXECUTED,
                ),
                commit=False,
            )

            if safe_edited_reply:
                self._draft_repo.create(
                    TicketDraft(
                        id=uuid.uuid4(),
                        ticket_id=ticket.id,
                        body=safe_edited_reply,
                        context_flag=ContextFlag.OK,
                        cited_chunk_ids=[],
                        prompt_version="human_edit",
                    ),
                    commit=False,
                )

            if commit:
                self._session.commit()

            self._emit_log(
                "approval_approved",
                approval_id=updated_approval.id,
                ticket_id=ticket.id,
                approver_id=approver_id,
                request_id=request_id,
                replayed=False,
                new_status=_coerce_ticket_status(transition_outcome.ticket.status),
            )
            return ApprovalDecisionOutcome(
                approval=updated_approval,
                ticket=transition_outcome.ticket,
                audit_log=transition_outcome.audit_log,
                action=ACTION_APPROVED,
                request_id=request_id,
                replayed=False,
            )
        finally:
            reset_request_context(tokens)

    def reject(
        self,
        *,
        approval_id: uuid.UUID,
        approver_id: uuid.UUID,
        expected_version: int,
        idempotency_key: str | None,
        request_id: str,
        decision_reason: str,
        commit: bool = True,
    ) -> ApprovalDecisionOutcome:
        """Reject a `PENDING` request and transition `PENDING_APPROVAL -> ESCALATED`.

        Inputs:
            approval_id: Target `approval_requests.id`.
            approver_id: Authenticated `SUPPORT_AGENT` or `ADMIN` UUID.
            expected_version: Expected current `tickets.version`.
            idempotency_key: Required `Idempotency-Key` header.
            request_id: Correlation ID propagated to logs and `audit_logs`.
            decision_reason: Required rationale (PII-scrubbed).
            commit: Commit the atomic transaction when `True`.

        Outputs:
            `ApprovalDecisionOutcome`.

        Side effects:
            Updates `approval_requests` (`REJECTED`), transitions ticket to
            `ESCALATED` (incrementing `version`), and appends one immutable
            `audit_logs` row.

        Errors:
            `EntityNotFoundError`, `InvalidIdempotencyKeyError`,
            `IdempotencyPayloadMismatchError`, `OptimisticLockConflictError`,
            or `InvalidStateTransitionError`.
        """
        key = validate_idempotency_key(idempotency_key)
        safe_reason = self._pii_redactor.redact(decision_reason)
        fingerprint = _decision_fingerprint(
            approval_id=approval_id,
            action=ACTION_REJECTED,
            version=expected_version,
            reason=safe_reason,
        )

        approval, ticket = self._load_pair(approval_id)
        tokens = bind_request_context(request_id, str(ticket.id))
        try:
            replay = self._check_replay(
                approval=approval,
                ticket=ticket,
                idempotency_key=key,
                action=ACTION_REJECTED,
                fingerprint=fingerprint,
                request_id=request_id,
            )
            if replay is not None:
                return replay

            self._assert_approval_pending(approval)
            decided_at = datetime.now(UTC)

            audit_details: dict[str, Any] = {
                "approval_id": str(approval.id),
                "tool_name": approval.tool_name,
                "approver_id": str(approver_id),
                "decision_reason": safe_reason,
                "decided_at": decided_at.isoformat(),
                "action_idempotency_key": key,
                "payload_fingerprint": fingerprint,
            }

            transition_outcome = self._transition_service.transition(
                ticket_id=ticket.id,
                event=TicketEvent.REJECTED_OR_ESCALATED,
                request_id=request_id,
                expected_version=expected_version,
                actor_id=approver_id,
                prompt_version=self._prompt_version,
                action=ACTION_REJECTED,
                details=audit_details,
            )

            updated_approval = self._approval_repo.record_decision(
                approval_id=approval.id,
                status=ApprovalStatus.REJECTED,
                approver_id=approver_id,
                decision_reason=safe_reason,
                decided_at=decided_at,
                commit=False,
            )

            if commit:
                self._session.commit()

            self._emit_log(
                "approval_rejected",
                approval_id=updated_approval.id,
                ticket_id=ticket.id,
                approver_id=approver_id,
                request_id=request_id,
                replayed=False,
                new_status=_coerce_ticket_status(transition_outcome.ticket.status),
            )
            return ApprovalDecisionOutcome(
                approval=updated_approval,
                ticket=transition_outcome.ticket,
                audit_log=transition_outcome.audit_log,
                action=ACTION_REJECTED,
                request_id=request_id,
                replayed=False,
            )
        finally:
            reset_request_context(tokens)

    def request_redraft(
        self,
        *,
        approval_id: uuid.UUID,
        approver_id: uuid.UUID,
        expected_version: int,
        idempotency_key: str | None,
        request_id: str,
        edit_notes: str,
        commit: bool = True,
    ) -> ApprovalDecisionOutcome:
        """Loop a `PENDING_APPROVAL` ticket back to `TRIAGED` for re-drafting.

        Inputs:
            approval_id: Target `approval_requests.id`.
            approver_id: Authenticated `SUPPORT_AGENT` or `ADMIN` UUID.
            expected_version: Expected current `tickets.version`.
            idempotency_key: Required `Idempotency-Key` header.
            request_id: Correlation ID propagated to logs and `audit_logs`.
            edit_notes: Agent edit/re-draft instructions (PII-scrubbed).
            commit: Commit the atomic transaction when `True`.

        Outputs:
            `ApprovalDecisionOutcome` (keeping `approval.status == PENDING`).

        Side effects:
            Transitions ticket `PENDING_APPROVAL -> TRIAGED` (incrementing
            `version`) and appends one immutable `audit_logs` row containing
            redacted `edit_notes`.

        Errors:
            `EntityNotFoundError`, `InvalidIdempotencyKeyError`,
            `IdempotencyPayloadMismatchError`, `OptimisticLockConflictError`,
            or `InvalidStateTransitionError`.
        """
        key = validate_idempotency_key(idempotency_key)
        safe_notes = self._pii_redactor.redact(edit_notes)
        fingerprint = _decision_fingerprint(
            approval_id=approval_id,
            action=ACTION_REDRAFT_REQUESTED,
            version=expected_version,
            reason=safe_notes,
        )

        approval, ticket = self._load_pair(approval_id)
        tokens = bind_request_context(request_id, str(ticket.id))
        try:
            replay = self._check_replay(
                approval=approval,
                ticket=ticket,
                idempotency_key=key,
                action=ACTION_REDRAFT_REQUESTED,
                fingerprint=fingerprint,
                request_id=request_id,
            )
            if replay is not None:
                return replay

            self._assert_approval_pending(approval)

            audit_details: dict[str, Any] = {
                "approval_id": str(approval.id),
                "tool_name": approval.tool_name,
                "approver_id": str(approver_id),
                "edit_notes": safe_notes,
                "action_idempotency_key": key,
                "payload_fingerprint": fingerprint,
            }

            transition_outcome = self._transition_service.transition(
                ticket_id=ticket.id,
                event=TicketEvent.AGENT_EDITS_OR_REDRAFT,
                request_id=request_id,
                expected_version=expected_version,
                actor_id=approver_id,
                prompt_version=self._prompt_version,
                action=ACTION_REDRAFT_REQUESTED,
                details=audit_details,
            )

            if commit:
                self._session.commit()

            self._emit_log(
                "approval_redraft_requested",
                approval_id=approval.id,
                ticket_id=ticket.id,
                approver_id=approver_id,
                request_id=request_id,
                replayed=False,
                new_status=_coerce_ticket_status(transition_outcome.ticket.status),
            )
            return ApprovalDecisionOutcome(
                approval=approval,
                ticket=transition_outcome.ticket,
                audit_log=transition_outcome.audit_log,
                action=ACTION_REDRAFT_REQUESTED,
                request_id=request_id,
                replayed=False,
            )
        finally:
            reset_request_context(tokens)

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _load_pair(self, approval_id: uuid.UUID) -> tuple[ApprovalRequest, Ticket]:
        """Fetch an `ApprovalRequest` and its owning `Ticket` or raise 404."""
        approval = self._approval_repo.get_by_id(approval_id)
        if approval is None:
            raise EntityNotFoundError("approval_request", approval_id)
        ticket = self._ticket_repo.get_by_id(approval.ticket_id)
        if ticket is None:
            raise EntityNotFoundError("ticket", approval.ticket_id)
        return approval, ticket

    def _assert_approval_pending(self, approval: ApprovalRequest) -> None:
        """Raise HTTP `409 Conflict` if an approval was already decided."""
        status_val = _coerce_approval_status(approval.status)
        if status_val is not ApprovalStatus.PENDING:
            raise OptimisticLockConflictError(
                entity_name="approval_request",
                entity_id=approval.id,
                expected_version=0,
                current_version=1,
            )

    def _check_replay(
        self,
        *,
        approval: ApprovalRequest,
        ticket: Ticket,
        idempotency_key: str,
        action: str,
        fingerprint: str,
        request_id: str,
    ) -> ApprovalDecisionOutcome | None:
        """Check immutable `audit_logs` for a prior decision using `idempotency_key`."""
        for entry in self._audit_repo.list_by_ticket(ticket.id):
            details = entry.details or {}
            if details.get("action_idempotency_key") != idempotency_key:
                continue
            stored_fp = str(details.get("payload_fingerprint", ""))
            assert_payload_fingerprint_match(
                idempotency_key=idempotency_key,
                expected_fingerprint=stored_fp,
                actual_fingerprint=fingerprint,
                entity_name="approval_decision",
            )
            self._emit_log(
                "approval_action_replayed",
                approval_id=approval.id,
                ticket_id=ticket.id,
                approver_id=entry.actor_id,
                request_id=request_id,
                replayed=True,
                new_status=_coerce_ticket_status(ticket.status),
            )
            return ApprovalDecisionOutcome(
                approval=approval,
                ticket=ticket,
                audit_log=entry,
                action=entry.action or action,
                request_id=entry.request_id,
                replayed=True,
            )
        return None

    def _emit_log(
        self,
        event: str,
        *,
        approval_id: uuid.UUID,
        ticket_id: uuid.UUID,
        approver_id: uuid.UUID | None,
        request_id: str,
        replayed: bool,
        new_status: TicketStatus,
    ) -> None:
        """Emit a PII-safe structured JSON log line for an approval action."""
        _logger.info(
            event,
            extra={
                "request_id": request_id,
                "ticket_id": str(ticket_id),
                "extra_fields": {
                    "approval_id": str(approval_id),
                    "approver_id": str(approver_id) if approver_id else None,
                    "replayed": replayed,
                    "ticket_status": new_status.value,
                },
            },
        )


__all__ = [
    "ACTION_APPROVED",
    "ACTION_REDRAFT_REQUESTED",
    "ACTION_REJECTED",
    "ApprovalDecisionOutcome",
    "ApprovalService",
]