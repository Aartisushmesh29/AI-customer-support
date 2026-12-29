"""Integration tests for `T5.3` `ApprovalService` against PostgreSQL + `pgvector`."""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy.orm import Session

from application.approvals import ApprovalService
from domain.entities import ApprovalStatus, TicketStatus, ToolCallStatus, UserRole
from domain.guards import (
    IdempotencyPayloadMismatchError,
    OptimisticLockError,
)
from domain.state_machine import InvalidStateTransitionError
from infrastructure.db.models import ApprovalRequest, Ticket, User
from infrastructure.db.repositories import (
    ImmutableAuditLogRepository,
    ToolCallLogRepository,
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
    """Yield a transactional SQLAlchemy session rolled back on teardown."""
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


def _seed_pending_pair(
    session: Session,
    *,
    ticket_status: TicketStatus = TicketStatus.PENDING_APPROVAL,
) -> tuple[User, Ticket, ApprovalRequest]:
    suffix = uuid.uuid4().hex[:8]
    cust = User(
        id=uuid.uuid4(),
        email=f"t53-cust-{suffix}@example.com",
        role=UserRole.CUSTOMER,
        password_hash=hash_password("Pass!1234"),
    )
    agent = User(
        id=uuid.uuid4(),
        email=f"t53-agent-{suffix}@example.com",
        role=UserRole.SUPPORT_AGENT,
        password_hash=hash_password("Pass!1234"),
    )
    session.add_all([cust, agent])
    session.flush()

    ticket = Ticket(
        id=uuid.uuid4(),
        customer_id=cust.id,
        request_id=f"req-init-{suffix}",
        subject="Refund delayed order",
        body_redacted="Order delayed beyond SLA.",
        status=ticket_status,
        version=4,
        idempotency_key=f"idem-t53-t-{suffix}",
    )
    session.add(ticket)
    session.flush()

    approval = ApprovalRequest(
        id=uuid.uuid4(),
        ticket_id=ticket.id,
        tool_name="draft_refund",
        tool_args={"order_id": "ORD-1001", "amount": "49.99"},
        status=ApprovalStatus.PENDING,
        idempotency_key=f"idem-t53-a-{suffix}",
    )
    session.add(approval)
    session.flush()
    return agent, ticket, approval


def test_postgres_approve_replay_and_pii_redaction(db_session: Session) -> None:
    """Approve resolves ticket, logs mock execution, redacts PII, replays safely."""
    agent, ticket, approval = _seed_pending_pair(db_session)
    service = ApprovalService(
        session=db_session,
        pii_redactor=PIIRedactionService(enabled=True),
    )

    first = service.approve(
        approval_id=approval.id,
        approver_id=agent.id,
        expected_version=ticket.version,
        idempotency_key="idem-hitl-approve-1",
        request_id="req-approve-1",
        decision_reason="Confirmed with alice@example.com",
        edited_reply="Refund issued; contact +91 98765 43210 if needed.",
        commit=False,
    )
    assert first.replayed is False
    assert first.ticket.status is TicketStatus.RESOLVED
    assert first.ticket.version == 2
    assert first.approval.status is ApprovalStatus.APPROVED
    assert first.approval.approver_id == agent.id
    assert "alice@example.com" not in (first.approval.decision_reason or "")

    tool_logs = ToolCallLogRepository(db_session).list_for_ticket(ticket.id)
    assert len(tool_logs) == 1
    assert tool_logs[0].status is ToolCallStatus.EXECUTED

    audits = ImmutableAuditLogRepository(db_session).list_by_ticket(ticket.id)
    assert len(audits) == 1
    assert audits[0].request_id == "req-approve-1"
    assert audits[0].actor_id == agent.id
    assert "alice@example.com" not in str(audits[0].details)

    replay = service.approve(
        approval_id=approval.id,
        approver_id=agent.id,
        expected_version=1,
        idempotency_key="idem-hitl-approve-1",
        request_id="req-approve-replay",
        decision_reason="Confirmed with alice@example.com",
        edited_reply="Refund issued; contact +91 98765 43210 if needed.",
        commit=False,
    )
    assert replay.replayed is True
    assert len(ImmutableAuditLogRepository(db_session).list_by_ticket(ticket.id)) == 1
    assert len(ToolCallLogRepository(db_session).list_for_ticket(ticket.id)) == 1

    with pytest.raises(IdempotencyPayloadMismatchError):
        service.approve(
            approval_id=approval.id,
            approver_id=agent.id,
            expected_version=1,
            idempotency_key="idem-hitl-approve-1",
            request_id="req-approve-mismatch",
            decision_reason="Different reason",
            commit=False,
        )


def test_postgres_reject_redraft_and_409_guards(db_session: Session) -> None:
    """Verify reject (`ESCALATED`), redraft (`TRIAGED`), stale `version`, bad state."""
    agent_r, ticket_r, approval_r = _seed_pending_pair(db_session)
    service = ApprovalService(
        session=db_session,
        pii_redactor=PIIRedactionService(enabled=True),
    )

    rej = service.reject(
        approval_id=approval_r.id,
        approver_id=agent_r.id,
        expected_version=ticket_r.version,
        idempotency_key="idem-hitl-rej-1",
        request_id="req-rej-1",
        decision_reason="Escalate to fraud team",
        commit=False,
    )
    assert rej.ticket.status is TicketStatus.ESCALATED
    assert rej.approval.status is ApprovalStatus.REJECTED

    # Already decided approval rejects further actions with 409 conflict.
    with pytest.raises(OptimisticLockError):
        service.reject(
            approval_id=approval_r.id,
            approver_id=agent_r.id,
            expected_version=rej.ticket.version,
            idempotency_key="idem-hitl-rej-2",
            request_id="req-rej-2",
            decision_reason="Duplicate reject",
            commit=False,
        )

    agent_d, ticket_d, approval_d = _seed_pending_pair(db_session)
    rd = service.request_redraft(
        approval_id=approval_d.id,
        approver_id=agent_d.id,
        expected_version=ticket_d.version,
        idempotency_key="idem-hitl-rd-1",
        request_id="req-rd-1",
        edit_notes="Cite policy v3 clearly",
        commit=False,
    )
    assert rd.ticket.status is TicketStatus.TRIAGED
    assert rd.approval.status is ApprovalStatus.PENDING

    # Invalid state (`TRIAGED` cannot be approved directly).
    with pytest.raises(InvalidStateTransitionError):
        service.approve(
            approval_id=approval_d.id,
            approver_id=agent_d.id,
            expected_version=rd.ticket.version,
            idempotency_key="idem-hitl-bad-state",
            request_id="req-bad-state",
            commit=False,
        )