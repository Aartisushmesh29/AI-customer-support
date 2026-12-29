"""Application-level ticket state transition coordinator (`T2.2`, Diagrams 03, 06, 13).

Purpose:
    Coordinate deterministic ticket state transitions using
    `domain.state_machine`, optimistic version checks via `TicketRepo`,
    PII scrubbing of `audit_logs.details` via `T2.1`'s `PIIRedactor`, and
    immutable `audit_logs` appends inside the caller's database transaction
    boundary.

Inputs / Outputs:
    Accepts `TicketRepoProtocol`, `AuditRepoProtocol`, and `PIIRedactor`
    ports so the application layer stays decoupled from FastAPI and raw SQL.
    Returns `TicketTransitionOutcome` containing the resulting ticket,
    `TransitionResult`, and optional appended `AuditLog` (`None` on `OPEN -> OPEN`
    `rate_limit_429` self-transitions).

Side effects:
    On actual state changes (`from_status != to_status`), flushes an optimistic
    status update to `tickets` and appends one immutable `audit_logs` entry
    within the same transaction boundary.

Errors:
    Raises `EntityNotFoundError` when the ticket does not exist,
    `InvalidStateTransitionError` on disallowed jumps or terminal state exits
    (HTTP `409 Conflict`), and `OptimisticLockConflictError` on stale
    `expected_version` writes (HTTP `409 Conflict`).
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from domain.entities import ContextFlag, TicketStatus
from domain.privacy import PIIRedactor
from domain.state_machine import (
    TicketEvent,
    TransitionResult,
    apply_event,
)
from infrastructure.db.models import AuditLog, Ticket
from infrastructure.db.repositories import (
    AuditRepoProtocol,
    EntityNotFoundError,
    TicketRepoProtocol,
    ensure_version_match,
)

DEFAULT_TRANSITION_ACTION = "STATE_TRANSITION"


@dataclass(frozen=True, slots=True)
class TicketTransitionOutcome:
    """Result returned by `TicketTransitionService.transition()`.

    Attributes:
        ticket: Updated `Ticket` ORM entity (or unchanged ticket for
            `OPEN -> OPEN` `rate_limit_429` retries).
        transition: Domain `TransitionResult` describing the evaluated rule.
        audit_log: Appended immutable `AuditLog` row for real state changes,
            or `None` when no state change occurred (`OPEN -> OPEN`).
    """

    ticket: Ticket
    transition: TransitionResult
    audit_log: AuditLog | None


class TicketTransitionService:
    """Orchestrates validated, optimistically locked, audited ticket transitions."""

    def __init__(
        self,
        *,
        ticket_repo: TicketRepoProtocol,
        audit_repo: AuditRepoProtocol,
        pii_redactor: PIIRedactor,
    ) -> None:
        """Bind repositories and the `T2.1` PII redaction port.

        Inputs:
            ticket_repo: Repository implementing `TicketRepoProtocol`.
            audit_repo: Append-only repository implementing `AuditRepoProtocol`.
            pii_redactor: Privacy gate scrubbing `audit_logs.details`.

        Outputs:
            Configured `TicketTransitionService` instance.

        Side effects:
            None.

        Errors:
            None.
        """
        self._ticket_repo = ticket_repo
        self._audit_repo = audit_repo
        self._pii_redactor = pii_redactor

    def transition(
        self,
        *,
        ticket_id: uuid.UUID,
        event: TicketEvent | str,
        request_id: str,
        expected_version: int | None = None,
        actor_id: uuid.UUID | None = None,
        prompt_version: str | None = None,
        context_flag: ContextFlag | None = None,
        details: Mapping[str, Any] | None = None,
        action: str = DEFAULT_TRANSITION_ACTION,
    ) -> TicketTransitionOutcome:
        """Validate and apply a ticket lifecycle transition atomically.

        Steps:
            1. Load the ticket from `ticket_repo`.
            2. Verify optimistic `expected_version` if supplied.
            3. Evaluate `(current_status, event)` via `domain.state_machine`.
            4. If `not transition.requires_audit` (e.g. `OPEN -> OPEN` on
               `rate_limit_429`), return the untouched ticket with
               `audit_log=None`.
            5. Otherwise, redact `details` through `PIIRedactor`, update ticket
               status via `ticket_repo.update_with_version(..., commit=False)`,
               and append an immutable `AuditLog` via `audit_repo.append(..., commit=False)`
               inside the caller's active transaction boundary.

        Inputs:
            ticket_id: Target ticket UUID.
            event: Canonical `TicketEvent` or matching string.
            request_id: Correlation ID written to `audit_logs.request_id`.
            expected_version: Optional optimistic lock version. Defaults to the
                loaded ticket's current `version` when omitted.
            actor_id: Optional UUID of the acting user (`None` for system/AI).
            prompt_version: Optional prompt version recorded on the audit row.
            context_flag: Optional `ContextFlag` preserved on `DRAFT_READY`.
            details: Optional structured details dict (scrubbed for PII before
                persistence).
            action: Audit action label (defaults to `"STATE_TRANSITION"`).

        Outputs:
            `TicketTransitionOutcome` containing the ticket, `TransitionResult`,
            and optional `AuditLog`.

        Side effects:
            Flushes ticket update and audit log insert in the same transaction
            when `from_status != to_status`. Does NOT commit; the caller owns
            the transaction commit/rollback boundary.

        Errors:
            Raises `EntityNotFoundError`, `OptimisticLockConflictError`, or
            `InvalidStateTransitionError`.
        """
        ticket = self._ticket_repo.get_by_id(ticket_id)
        if ticket is None:
            raise EntityNotFoundError("ticket", ticket_id)

        lock_version = ticket.version if expected_version is None else expected_version
        ensure_version_match(
            current_version=ticket.version,
            expected_version=lock_version,
            entity_name="ticket",
            entity_id=ticket.id,
        )

        current_status = (
            ticket.status
            if isinstance(ticket.status, TicketStatus)
            else TicketStatus(ticket.status)
        )
        transition_result = apply_event(
            current_status,
            event,
            context_flag=context_flag,
        )

        # Self-transitions (e.g. OPEN -> OPEN on 429) preserve the ticket and
        # intentionally emit NO state-change audit row.
        if not transition_result.requires_audit:
            return TicketTransitionOutcome(
                ticket=ticket,
                transition=transition_result,
                audit_log=None,
            )

        raw_details: dict[str, Any] = dict(details) if details is not None else {}
        raw_details.setdefault("event", transition_result.event.value)
        if transition_result.context_flag is not None:
            raw_details["context_flag"] = transition_result.context_flag.value

        redacted_details = self._pii_redactor.redact_payload(raw_details)

        updated_ticket = self._ticket_repo.update_with_version(
            ticket_id=ticket.id,
            expected_version=lock_version,
            new_status=transition_result.to_status,
            commit=False,
        )

        audit_entry = AuditLog(
            id=uuid.uuid4(),
            ticket_id=updated_ticket.id,
            actor_id=actor_id,
            action=action,
            from_status=transition_result.from_status.value,
            to_status=transition_result.to_status.value,
            prompt_version=prompt_version,
            request_id=request_id,
            details=redacted_details,
        )
        persisted_audit = self._audit_repo.append(audit_entry, commit=False)

        return TicketTransitionOutcome(
            ticket=updated_ticket,
            transition=transition_result,
            audit_log=persisted_audit,
        )


__all__ = [
    "DEFAULT_TRANSITION_ACTION",
    "TicketTransitionOutcome",
    "TicketTransitionService",
]
