"""Database-backed idempotency and optimistic-lock guard (`T2.3`, Diagrams 03, 08, 13, 14).

Purpose:
    Wire pure domain guards (`domain.guards`) to the unique `idempotency_key`
    constraints on `tickets` and `approval_requests` and the `tickets.version`
    optimistic-lock column without altering `0001_initial_schema`.

    Provides safe replay semantics:
    - Duplicate `Idempotency-Key` + identical canonical payload fingerprint ->
      returns the prior row (`replayed=True`) without re-executing mutations or
      duplicating `audit_logs`.
    - Duplicate `Idempotency-Key` + different canonical payload fingerprint ->
      raises `IdempotencyPayloadMismatchError` (mapped to HTTP `409 Conflict`).
    - Concurrent insert race on a unique `idempotency_key` -> rolls back only
      the inner savepoint (`begin_nested()`), re-reads the winning row, verifies
      its payload fingerprint, and replays or rejects cleanly.
    - Stale `version` writes -> raises `OptimisticLockConflictError` (subclass
      of `OptimisticLockError`, mapped to HTTP `409 Conflict`).

Inputs:
    An active SQLAlchemy 2.x `Session`, caller-supplied `Idempotency-Key`,
    canonical payload fields (using `body_redacted` for tickets), and optional
    `on_create` side-effect hooks (e.g. initial `audit_logs` append).

Outputs:
    `IdempotencyOutcome[Ticket]` or `IdempotencyOutcome[ApprovalRequest]`, or
    updated `Ticket` instances from `update_ticket_optimistic()`.

Side effects:
    Executes parameterized SQLAlchemy 2.x `SELECT`, `INSERT` (within a nested
    savepoint), and conditional `UPDATE ... WHERE id = :id AND version = :v`.
    Commits only when `commit=True`.

Errors:
    Raises `InvalidIdempotencyKeyError` (`400`), `IdempotencyPayloadMismatchError`
    (`409`), `OptimisticLockConflictError` / `OptimisticLockError` (`409`),
    and `EntityNotFoundError`.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping
from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from domain.entities import TicketStatus
from domain.guards import (
    IdempotencyOutcome,
    assert_expected_version,
    assert_payload_fingerprint_match,
    compute_payload_fingerprint,
    validate_idempotency_key,
)
from infrastructure.db.models import ApprovalRequest, Ticket
from infrastructure.db.repositories import (
    TicketRepository,
    find_by_idempotency_key,
)


def ticket_payload_fingerprint(
    *,
    customer_id: uuid.UUID,
    subject: str,
    body_redacted: str,
    order_ref: str | None = None,
) -> str:
    """Compute a canonical SHA-256 fingerprint for ticket creation payloads.

    Inputs:
        customer_id: Ticket owner UUID.
        subject: Ticket subject string.
        body_redacted: PII-redacted ticket body (`OD-002`).
        order_ref: Optional mock order reference.

    Outputs:
        64-character lowercase SHA-256 hex digest.

    Side effects:
        None.

    Errors:
        None.
    """
    return compute_payload_fingerprint(
        {
            "customer_id": str(customer_id),
            "order_ref": order_ref,
            "subject": subject,
            "body_redacted": body_redacted,
        }
    )


def approval_payload_fingerprint(
    *,
    ticket_id: uuid.UUID,
    tool_name: str,
    tool_args: Mapping[str, Any],
) -> str:
    """Compute a canonical SHA-256 fingerprint for HITL approval requests.

    Inputs:
        ticket_id: Target ticket UUID.
        tool_name: Gated write tool name (`draft_refund` or `escalate_ticket`).
        tool_args: Tool arguments JSON-like mapping.

    Outputs:
        64-character lowercase SHA-256 hex digest.

    Side effects:
        None.

    Errors:
        None.
    """
    return compute_payload_fingerprint(
        {
            "ticket_id": str(ticket_id),
            "tool_name": tool_name,
            "tool_args": dict(tool_args),
        }
    )


class IdempotencyGuard:
    """Enforces `Idempotency-Key` replay/conflict rules and optimistic locking."""

    def __init__(self, session: Session) -> None:
        """Bind the guard to an active SQLAlchemy 2.x `Session`."""
        self._session = session

    def execute_ticket_create(
        self,
        *,
        idempotency_key: str | None,
        customer_id: uuid.UUID,
        subject: str,
        body_redacted: str,
        order_ref: str | None = None,
        create_ticket: Callable[[str], Ticket],
        on_create: Callable[[Ticket], Any] | None = None,
        commit: bool = False,
    ) -> IdempotencyOutcome[Ticket]:
        """Execute an idempotent ticket creation with payload conflict checks.

        If a ticket already exists for `idempotency_key`, compares its stored
        canonical fingerprint against the incoming payload:
        - Matching fingerprint -> returns `IdempotencyOutcome(replayed=True)`
          without calling `create_ticket` or `on_create`.
        - Mismatching fingerprint -> raises `IdempotencyPayloadMismatchError`.

        Inputs:
            idempotency_key: Raw caller `Idempotency-Key` header value.
            customer_id: Ticket owner UUID.
            subject: Ticket subject line.
            body_redacted: PII-redacted ticket body (`OD-002`).
            order_ref: Optional mock order reference.
            create_ticket: Factory receiving the validated key and returning a
                new unsaved `Ticket` ORM instance.
            on_create: Optional callback executed only on first creation inside
                the same savepoint (e.g. append initial `audit_logs` row).
            commit: When `True`, commits the outer transaction after creation.

        Outputs:
            `IdempotencyOutcome[Ticket]` indicating whether the result was
            newly created (`replayed=False`) or replayed (`replayed=True`).

        Side effects:
            On first creation, inserts the ticket and runs `on_create` inside a
            nested savepoint (`begin_nested()`).

        Errors:
            Raises `InvalidIdempotencyKeyError` (`400`) or
            `IdempotencyPayloadMismatchError` (`409`). Re-raises unrelated
            `IntegrityError` exceptions.
        """
        key = validate_idempotency_key(idempotency_key)
        incoming_fp = ticket_payload_fingerprint(
            customer_id=customer_id,
            subject=subject,
            body_redacted=body_redacted,
            order_ref=order_ref,
        )

        existing = find_by_idempotency_key(self._session, Ticket, key)
        if existing is not None:
            self._verify_ticket_fingerprint(key, existing, incoming_fp)
            return IdempotencyOutcome(
                value=existing,
                replayed=True,
                idempotency_key=key,
                payload_fingerprint=incoming_fp,
            )

        try:
            with self._session.begin_nested():
                ticket = create_ticket(key)
                self._session.add(ticket)
                self._session.flush()
                if on_create is not None:
                    on_create(ticket)
        except IntegrityError:
            winner = find_by_idempotency_key(self._session, Ticket, key)
            if winner is None:
                raise
            self._verify_ticket_fingerprint(key, winner, incoming_fp)
            return IdempotencyOutcome(
                value=winner,
                replayed=True,
                idempotency_key=key,
                payload_fingerprint=incoming_fp,
            )

        if commit:
            self._session.commit()
        return IdempotencyOutcome(
            value=ticket,
            replayed=False,
            idempotency_key=key,
            payload_fingerprint=incoming_fp,
        )

    def execute_approval_create(
        self,
        *,
        idempotency_key: str | None,
        ticket_id: uuid.UUID,
        tool_name: str,
        tool_args: Mapping[str, Any],
        create_approval: Callable[[str], ApprovalRequest],
        on_create: Callable[[ApprovalRequest], Any] | None = None,
        commit: bool = False,
    ) -> IdempotencyOutcome[ApprovalRequest]:
        """Execute an idempotent HITL approval creation with conflict checks.

        If an `ApprovalRequest` already exists for `idempotency_key`, compares
        its canonical fingerprint against the incoming payload:
        - Matching fingerprint -> returns `IdempotencyOutcome(replayed=True)`
          without calling `create_approval` or `on_create`.
        - Mismatching fingerprint -> raises `IdempotencyPayloadMismatchError`.

        Inputs:
            idempotency_key: Raw caller `Idempotency-Key` header value.
            ticket_id: Target ticket UUID.
            tool_name: Gated write tool name (`draft_refund` or `escalate_ticket`).
            tool_args: Tool arguments mapping.
            create_approval: Factory receiving the validated key and returning
                an unsaved `ApprovalRequest`.
            on_create: Optional callback executed only on first creation inside
                the same savepoint (e.g. append `audit_logs` / `tool_call_logs`).
            commit: When `True`, commits the outer transaction after creation.

        Outputs:
            `IdempotencyOutcome[ApprovalRequest]`.

        Side effects:
            On first creation, inserts the approval request and runs `on_create`
            inside a nested savepoint.

        Errors:
            Raises `InvalidIdempotencyKeyError` (`400`) or
            `IdempotencyPayloadMismatchError` (`409`). Re-raises unrelated
            `IntegrityError` exceptions.
        """
        key = validate_idempotency_key(idempotency_key)
        incoming_fp = approval_payload_fingerprint(
            ticket_id=ticket_id,
            tool_name=tool_name,
            tool_args=tool_args,
        )

        existing = find_by_idempotency_key(self._session, ApprovalRequest, key)
        if existing is not None:
            self._verify_approval_fingerprint(key, existing, incoming_fp)
            return IdempotencyOutcome(
                value=existing,
                replayed=True,
                idempotency_key=key,
                payload_fingerprint=incoming_fp,
            )

        try:
            with self._session.begin_nested():
                approval = create_approval(key)
                self._session.add(approval)
                self._session.flush()
                if on_create is not None:
                    on_create(approval)
        except IntegrityError:
            winner = find_by_idempotency_key(self._session, ApprovalRequest, key)
            if winner is None:
                raise
            self._verify_approval_fingerprint(key, winner, incoming_fp)
            return IdempotencyOutcome(
                value=winner,
                replayed=True,
                idempotency_key=key,
                payload_fingerprint=incoming_fp,
            )

        if commit:
            self._session.commit()
        return IdempotencyOutcome(
            value=approval,
            replayed=False,
            idempotency_key=key,
            payload_fingerprint=incoming_fp,
        )

    def update_ticket_optimistic(
        self,
        *,
        ticket_id: uuid.UUID,
        expected_version: int,
        new_status: TicketStatus | None = None,
        subject: str | None = None,
        body_redacted: str | None = None,
        order_ref: str | None = None,
        commit: bool = False,
    ) -> Ticket:
        """Apply a ticket mutation guarded by `tickets.version`.

        Inputs:
            ticket_id: Target ticket UUID.
            expected_version: Positive integer version last observed by caller.
            new_status: Optional new `TicketStatus`.
            subject: Optional updated subject.
            body_redacted: Optional updated PII-redacted body.
            order_ref: Optional updated order reference.
            commit: When `True`, commits immediately.

        Outputs:
            Refreshed `Ticket` with incremented `version`.

        Side effects:
            Delegates to `TicketRepository.update_with_version()`.

        Errors:
            Raises `OptimisticLockError` / `OptimisticLockConflictError`
            (`409 Conflict`) on invalid/stale version or `EntityNotFoundError`
            when the ticket does not exist.
        """
        assert_expected_version(
            current_version=expected_version,
            expected_version=expected_version,
            entity_name="ticket",
            entity_id=ticket_id,
        )
        repo = TicketRepository(self._session)
        return repo.update_with_version(
            ticket_id=ticket_id,
            expected_version=expected_version,
            new_status=new_status,
            subject=subject,
            body_redacted=body_redacted,
            order_ref=order_ref,
            commit=commit,
        )

    @staticmethod
    def _verify_ticket_fingerprint(
        key: str,
        existing: Ticket,
        incoming_fp: str,
    ) -> None:
        """Verify incoming ticket payload matches an existing ticket row."""
        existing_fp = ticket_payload_fingerprint(
            customer_id=existing.customer_id,
            subject=existing.subject,
            body_redacted=existing.body_redacted,
            order_ref=existing.order_ref,
        )
        assert_payload_fingerprint_match(
            idempotency_key=key,
            expected_fingerprint=existing_fp,
            actual_fingerprint=incoming_fp,
            entity_name="ticket",
        )

    @staticmethod
    def _verify_approval_fingerprint(
        key: str,
        existing: ApprovalRequest,
        incoming_fp: str,
    ) -> None:
        """Verify incoming approval payload matches an existing approval row."""
        existing_fp = approval_payload_fingerprint(
            ticket_id=existing.ticket_id,
            tool_name=existing.tool_name,
            tool_args=existing.tool_args,
        )
        assert_payload_fingerprint_match(
            idempotency_key=key,
            expected_fingerprint=existing_fp,
            actual_fingerprint=incoming_fp,
            entity_name="approval_request",
        )


__all__ = [
    "IdempotencyGuard",
    "approval_payload_fingerprint",
    "ticket_payload_fingerprint",
]
