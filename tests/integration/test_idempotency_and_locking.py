"""Integration tests for `T2.3` idempotency replay, conflict, and optimistic locking.

Purpose:
    Verify `IdempotencyGuard` against live PostgreSQL (`tickets`,
    `approval_requests`, and append-only `audit_logs`) inside a rolled-back
    transaction. Skipped cleanly when PostgreSQL is unreachable.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy.orm import Session

from domain.entities import ApprovalStatus, TicketStatus, UserRole
from domain.guards import IdempotencyPayloadMismatchError
from infrastructure.db.guards import IdempotencyGuard
from infrastructure.db.models import ApprovalRequest, AuditLog, Ticket, User
from infrastructure.db.repositories import (
    ImmutableAuditLogRepository,
    OptimisticLockConflictError,
)
from infrastructure.db.session import check_database_health, get_engine
from infrastructure.security.auth import hash_password

pytestmark = pytest.mark.skipif(
    not check_database_health(),
    reason="PostgreSQL + pgvector database is not reachable in this environment.",
)


@pytest.fixture
def db_session() -> Iterator[Session]:
    """Yield a transactional SQLAlchemy session that always rolls back on teardown."""
    connection = get_engine().connect()
    transaction = connection.begin()
    session = Session(bind=connection, autoflush=False, expire_on_commit=False)
    try:
        yield session
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()


def test_postgres_duplicate_ticket_idempotency_replays_without_duplicate_audit(
    db_session: Session,
) -> None:
    """Duplicate `Idempotency-Key` replays prior ticket and never duplicates `audit_logs`."""
    suffix = uuid.uuid4().hex[:8]
    customer = User(
        id=uuid.uuid4(),
        email=f"idem-cust-{suffix}@example.com",
        role=UserRole.CUSTOMER,
        password_hash=hash_password("TestPass!123"),
    )
    db_session.add(customer)
    db_session.flush()

    guard = IdempotencyGuard(db_session)
    audit_repo = ImmutableAuditLogRepository(db_session)
    key = f"idem-ticket-{suffix}"
    on_create_calls = 0

    def _create_ticket(validated_key: str) -> Ticket:
        return Ticket(
            id=uuid.uuid4(),
            customer_id=customer.id,
            request_id=f"req-idem-{suffix}",
            subject="Refund delayed",
            body_redacted="Order delayed; contact [EMAIL_REDACTED]",
            status=TicketStatus.OPEN,
            version=1,
            idempotency_key=validated_key,
        )

    def _record_audit(created: Ticket) -> None:
        nonlocal on_create_calls
        on_create_calls += 1
        audit_repo.append(
            AuditLog(
                id=uuid.uuid4(),
                ticket_id=created.id,
                actor_id=customer.id,
                action="TICKET_CREATED",
                from_status=None,
                to_status=TicketStatus.OPEN.value,
                request_id=created.request_id,
                details={"idempotency_key": created.idempotency_key},
            ),
            commit=False,
        )

    first = guard.execute_ticket_create(
        idempotency_key=key,
        customer_id=customer.id,
        subject="Refund delayed",
        body_redacted="Order delayed; contact [EMAIL_REDACTED]",
        create_ticket=_create_ticket,
        on_create=_record_audit,
    )
    assert first.replayed is False
    assert on_create_calls == 1

    # Exact replay must return the same ticket row and must NOT duplicate audit_logs
    second = guard.execute_ticket_create(
        idempotency_key=key,
        customer_id=customer.id,
        subject="Refund delayed",
        body_redacted="Order delayed; contact [EMAIL_REDACTED]",
        create_ticket=_create_ticket,
        on_create=_record_audit,
    )
    assert second.replayed is True
    assert second.value.id == first.value.id
    assert on_create_calls == 1
    assert len(audit_repo.list_by_ticket(first.value.id)) == 1

    # Conflicting payload reuse with the same key must fail with mismatch error
    with pytest.raises(IdempotencyPayloadMismatchError):
        guard.execute_ticket_create(
            idempotency_key=key,
            customer_id=customer.id,
            subject="Completely different subject",
            body_redacted="Order delayed; contact [EMAIL_REDACTED]",
            create_ticket=_create_ticket,
            on_create=_record_audit,
        )
    assert on_create_calls == 1
    assert len(audit_repo.list_by_ticket(first.value.id)) == 1


def test_postgres_approval_idempotency_and_ticket_optimistic_locking(
    db_session: Session,
) -> None:
    """Verify approval replay/conflict and stale `tickets.version` rejection."""
    suffix = uuid.uuid4().hex[:8]
    customer = User(
        id=uuid.uuid4(),
        email=f"lock-cust-{suffix}@example.com",
        role=UserRole.CUSTOMER,
        password_hash=hash_password("TestPass!123"),
    )
    db_session.add(customer)
    db_session.flush()

    guard = IdempotencyGuard(db_session)
    ticket_outcome = guard.execute_ticket_create(
        idempotency_key=f"idem-lock-ticket-{suffix}",
        customer_id=customer.id,
        subject="Damaged item",
        body_redacted="Item arrived broken.",
        create_ticket=lambda k: Ticket(
            id=uuid.uuid4(),
            customer_id=customer.id,
            request_id=f"req-lock-{suffix}",
            subject="Damaged item",
            body_redacted="Item arrived broken.",
            status=TicketStatus.OPEN,
            version=1,
            idempotency_key=k,
        ),
    )
    ticket = ticket_outcome.value

    # First optimistic update advances version 1 -> 2
    updated = guard.update_ticket_optimistic(
        ticket_id=ticket.id,
        expected_version=1,
        new_status=TicketStatus.TRIAGED,
    )
    assert updated.version == 2
    assert updated.status == TicketStatus.TRIAGED

    # Stale update using version 1 must fail with OptimisticLockConflictError (HTTP 409)
    with pytest.raises(OptimisticLockConflictError) as exc_info:
        guard.update_ticket_optimistic(
            ticket_id=ticket.id,
            expected_version=1,
            new_status=TicketStatus.DRAFT_READY,
        )
    assert exc_info.value.expected_version == 1
    assert exc_info.value.current_version == 2

    # Approval creation idempotency replay & conflict
    approval_key = f"idem-approval-{suffix}"
    a1 = guard.execute_approval_create(
        idempotency_key=approval_key,
        ticket_id=ticket.id,
        tool_name="draft_refund",
        tool_args={"order_id": "ORD-1001", "amount": "49.99"},
        create_approval=lambda k: ApprovalRequest(
            id=uuid.uuid4(),
            ticket_id=ticket.id,
            tool_name="draft_refund",
            tool_args={"order_id": "ORD-1001", "amount": "49.99"},
            status=ApprovalStatus.PENDING,
            idempotency_key=k,
        ),
    )
    assert a1.replayed is False

    a2 = guard.execute_approval_create(
        idempotency_key=approval_key,
        ticket_id=ticket.id,
        tool_name="draft_refund",
        tool_args={"amount": "49.99", "order_id": "ORD-1001"},
        create_approval=lambda k: pytest.fail("Should replay without calling factory"),
    )
    assert a2.replayed is True
    assert a2.value.id == a1.value.id

    with pytest.raises(IdempotencyPayloadMismatchError):
        guard.execute_approval_create(
            idempotency_key=approval_key,
            ticket_id=ticket.id,
            tool_name="draft_refund",
            tool_args={"order_id": "ORD-1001", "amount": "500.00"},
            create_approval=lambda k: pytest.fail("Should reject conflict without calling factory"),
        )
