"""Integration tests for `T2.2` state machine persistence and atomic audit logs.

Purpose:
    Verify `TicketTransitionService` against live PostgreSQL (`tickets` +
    append-only `audit_logs`) inside a rolled-back transaction. Skipped cleanly
    when PostgreSQL is unreachable.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy.orm import Session

from application.state_transitions import TicketTransitionService
from domain.entities import ContextFlag, TicketStatus, UserRole
from domain.state_machine import InvalidStateTransitionError, TicketEvent
from infrastructure.db.models import AuditLogImmutableError, Ticket, User
from infrastructure.db.repositories import (
    ImmutableAuditLogRepository,
    OptimisticLockConflictError,
    TicketRepository,
)
from infrastructure.db.session import check_database_health, get_engine
from infrastructure.security.auth import hash_password
from infrastructure.security.pii_redaction import PIIRedactionService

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


def test_postgres_lifecycle_transitions_audit_atomicity_and_429_skip(
    db_session: Session,
) -> None:
    """Verify full lifecycle transitions, 429 audit skip, PII redaction, and immutability."""
    suffix = uuid.uuid4().hex[:8]
    customer = User(
        id=uuid.uuid4(),
        email=f"sm-cust-{suffix}@example.com",
        role=UserRole.CUSTOMER,
        password_hash=hash_password("TestPass!123"),
    )
    agent = User(
        id=uuid.uuid4(),
        email=f"sm-agent-{suffix}@example.com",
        role=UserRole.SUPPORT_AGENT,
        password_hash=hash_password("TestPass!123"),
    )
    db_session.add_all([customer, agent])
    db_session.flush()

    ticket_repo = TicketRepository(db_session)
    audit_repo = ImmutableAuditLogRepository(db_session)
    service = TicketTransitionService(
        ticket_repo=ticket_repo,
        audit_repo=audit_repo,
        pii_redactor=PIIRedactionService(enabled=True),
    )

    ticket = ticket_repo.create(
        Ticket(
            id=uuid.uuid4(),
            customer_id=customer.id,
            request_id=f"req-sm-{suffix}",
            subject="Refund help",
            body_redacted="Need refund.",
            status=TicketStatus.OPEN,
            version=1,
            idempotency_key=f"idem-sm-{suffix}",
        )
    )

    # 1. OPEN -> OPEN (rate_limit_429): no version bump, no audit log row
    r429 = service.transition(
        ticket_id=ticket.id,
        event=TicketEvent.RATE_LIMIT_429,
        request_id=f"req-429-{suffix}",
    )
    assert r429.ticket.status == TicketStatus.OPEN
    assert r429.ticket.version == 1
    assert r429.audit_log is None
    assert audit_repo.list_by_ticket(ticket.id) == []

    # 2. OPEN -> MANUAL_TRIAGE -> TRIAGED -> DRAFT_READY (INSUFFICIENT_CONTEXT)
    r1 = service.transition(
        ticket_id=ticket.id,
        event=TicketEvent.INVALID_JSON_OR_TIMEOUT,
        expected_version=1,
        request_id=f"req-1-{suffix}",
        prompt_version="v1",
        details={"reason": "timeout contacting alice@example.com"},
    )
    assert r1.ticket.status == TicketStatus.MANUAL_TRIAGE
    assert r1.ticket.version == 2
    assert r1.audit_log is not None
    assert "alice@example.com" not in r1.audit_log.details["reason"]
    assert "[EMAIL_REDACTED]" in r1.audit_log.details["reason"]

    r2 = service.transition(
        ticket_id=ticket.id,
        event=TicketEvent.AGENT_REQUEUED,
        expected_version=2,
        actor_id=agent.id,
        request_id=f"req-2-{suffix}",
    )
    assert r2.ticket.status == TicketStatus.TRIAGED
    assert r2.ticket.version == 3

    r3 = service.transition(
        ticket_id=ticket.id,
        event=TicketEvent.RAG_AND_TOOLS_OK_OR_INSUFFICIENT_CONTEXT,
        expected_version=3,
        request_id=f"req-3-{suffix}",
        prompt_version="v1",
        context_flag=ContextFlag.INSUFFICIENT_CONTEXT,
    )
    assert r3.ticket.status == TicketStatus.DRAFT_READY
    assert r3.ticket.version == 4
    assert r3.audit_log is not None
    assert r3.audit_log.details["context_flag"] == "INSUFFICIENT_CONTEXT"

    # 3. Stale version does not append an audit row
    with pytest.raises(OptimisticLockConflictError):
        service.transition(
            ticket_id=ticket.id,
            event=TicketEvent.REQUIRES_HITL,
            expected_version=2,
            request_id=f"req-stale-{suffix}",
        )
    assert len(audit_repo.list_by_ticket(ticket.id)) == 3

    # 4. DRAFT_READY -> PENDING_APPROVAL -> TRIAGED (edit/redraft) -> DRAFT_READY
    #    -> PENDING_APPROVAL -> RESOLVED
    r4 = service.transition(
        ticket_id=ticket.id,
        event=TicketEvent.REQUIRES_HITL,
        expected_version=4,
        request_id=f"req-4-{suffix}",
    )
    assert r4.ticket.status == TicketStatus.PENDING_APPROVAL
    r5 = service.transition(
        ticket_id=ticket.id,
        event=TicketEvent.AGENT_EDITS_OR_REDRAFT,
        expected_version=5,
        actor_id=agent.id,
        request_id=f"req-5-{suffix}",
    )
    assert r5.ticket.status == TicketStatus.TRIAGED
    r6 = service.transition(
        ticket_id=ticket.id,
        event=TicketEvent.RAG_AND_TOOLS_OK_OR_INSUFFICIENT_CONTEXT,
        expected_version=6,
        request_id=f"req-6-{suffix}",
        context_flag=ContextFlag.OK,
    )
    assert r6.ticket.status == TicketStatus.DRAFT_READY
    r7 = service.transition(
        ticket_id=ticket.id,
        event=TicketEvent.REQUIRES_HITL,
        expected_version=7,
        request_id=f"req-7-{suffix}",
    )
    assert r7.ticket.status == TicketStatus.PENDING_APPROVAL
    r8 = service.transition(
        ticket_id=ticket.id,
        event=TicketEvent.APPROVED_AND_EXECUTED,
        expected_version=8,
        actor_id=agent.id,
        request_id=f"req-8-{suffix}",
    )
    assert r8.ticket.status == TicketStatus.RESOLVED
    assert r8.ticket.version == 9
    assert (
        r4.transition.to_status,
        r5.transition.to_status,
        r6.transition.to_status,
        r7.transition.to_status,
        r8.transition.to_status,
    ) == (
        TicketStatus.PENDING_APPROVAL,
        TicketStatus.TRIAGED,
        TicketStatus.DRAFT_READY,
        TicketStatus.PENDING_APPROVAL,
        TicketStatus.RESOLVED,
    )

    logs = audit_repo.list_by_ticket(ticket.id)
    assert len(logs) == 8

    # 5. Terminal state rejects further transitions without adding audit rows
    with pytest.raises(InvalidStateTransitionError):
        service.transition(
            ticket_id=ticket.id,
            event=TicketEvent.AGENT_EDITS_OR_REDRAFT,
            expected_version=9,
            request_id=f"req-terminal-{suffix}",
        )
    assert len(audit_repo.list_by_ticket(ticket.id)) == 8

    # 6. Audit logs remain append-only (last assertion since flush failure aborts tx)
    logs[0].action = "TAMPERED"
    with pytest.raises(AuditLogImmutableError):
        db_session.flush()
    db_session.rollback()
