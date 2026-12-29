"""Integration tests for `T1.4` repositories against live PostgreSQL + `pgvector`.

Purpose:
    Exercise real SQLAlchemy 2.x round-trips against the migrated 10-table
    schema when PostgreSQL + `pgvector` is running locally (skipped cleanly when
    unavailable so offline CI/local runs remain green).
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from decimal import Decimal

import pytest
from sqlalchemy.orm import Session

from domain.entities import (
    ApprovalStatus,
    ContextFlag,
    Sentiment,
    TicketStatus,
    ToolCallStatus,
    Urgency,
    UserRole,
)
from infrastructure.db.models import (
    EMBEDDING_DIMENSIONS,
    ApprovalRequest,
    AuditLog,
    AuditLogImmutableError,
    Order,
    Ticket,
    TicketClassification,
    TicketDraft,
    ToolCallLog,
    User,
)
from infrastructure.db.repositories import (
    AdminMetricsRepository,
    ApprovalRequestRepository,
    IdempotencyConflictError,
    ImmutableAuditLogRepository,
    KBChunkInput,
    MockOrdersRepository,
    OptimisticLockConflictError,
    PgVectorEmbeddingsRepository,
    TicketClassificationRepository,
    TicketDraftRepository,
    TicketRepository,
    ToolCallLogRepository,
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


def _unit_vec(index: int) -> list[float]:
    vec = [0.0] * EMBEDDING_DIMENSIONS
    vec[index] = 1.0
    return vec


def test_postgres_ticket_locking_idempotency_and_children(db_session: Session) -> None:
    """Verify optimistic locking, idempotency uniqueness, audit immutability, and children."""
    suffix = uuid.uuid4().hex[:8]
    customer_a = User(
        id=uuid.uuid4(),
        email=f"repo-a-{suffix}@example.com",
        role=UserRole.CUSTOMER,
        password_hash=hash_password("TestPass!123"),
    )
    customer_b = User(
        id=uuid.uuid4(),
        email=f"repo-b-{suffix}@example.com",
        role=UserRole.CUSTOMER,
        password_hash=hash_password("TestPass!123"),
    )
    agent = User(
        id=uuid.uuid4(),
        email=f"repo-agent-{suffix}@example.com",
        role=UserRole.SUPPORT_AGENT,
        password_hash=hash_password("TestPass!123"),
    )
    db_session.add_all([customer_a, customer_b, agent])
    db_session.flush()

    order = Order(
        order_id=f"ORD-T-{suffix}",
        customer_id=customer_a.id,
        status="DELIVERED",
        amount=Decimal("75.00"),
    )
    db_session.add(order)
    db_session.flush()

    # Ownership scoping
    order_repo = MockOrdersRepository(db_session)
    assert order_repo.get_for_customer(order_id=order.order_id, customer_id=customer_a.id)
    assert (
        order_repo.get_for_customer(order_id=order.order_id, customer_id=customer_b.id)
        is None
    )

    # Ticket creation + duplicate idempotency_key conflict
    ticket_repo = TicketRepository(db_session)
    ticket = Ticket(
        id=uuid.uuid4(),
        customer_id=customer_a.id,
        order_ref=order.order_id,
        request_id=f"req-{suffix}",
        subject="Damaged item",
        body_redacted="Item arrived damaged.",
        status=TicketStatus.OPEN,
        version=1,
        idempotency_key=f"idem-t-{suffix}",
    )
    ticket_repo.create(ticket)

    dup = Ticket(
        id=uuid.uuid4(),
        customer_id=customer_a.id,
        request_id=f"req-dup-{suffix}",
        subject="Damaged item",
        body_redacted="Item arrived damaged.",
        status=TicketStatus.OPEN,
        version=1,
        idempotency_key=ticket.idempotency_key,
    )
    with pytest.raises(IdempotencyConflictError):
        ticket_repo.create(dup)

    # Optimistic locking
    updated = ticket_repo.update_with_version(
        ticket_id=ticket.id,
        expected_version=1,
        new_status=TicketStatus.TRIAGED,
    )
    assert updated.version == 2
    assert updated.status == TicketStatus.TRIAGED

    with pytest.raises(OptimisticLockConflictError):
        ticket_repo.update_with_version(
            ticket_id=ticket.id,
            expected_version=1,
            new_status=TicketStatus.DRAFT_READY,
        )

    # Approval idempotency & decision
    approval_repo = ApprovalRequestRepository(db_session)
    approval = ApprovalRequest(
        id=uuid.uuid4(),
        ticket_id=ticket.id,
        tool_name="draft_refund",
        tool_args={"order_id": order.order_id, "amount": "75.00"},
        status=ApprovalStatus.PENDING,
        idempotency_key=f"idem-a-{suffix}",
    )
    approval_repo.create(approval)
    decided = approval_repo.record_decision(
        approval_id=approval.id,
        status=ApprovalStatus.APPROVED,
        approver_id=agent.id,
        decision_reason="Verified damage",
    )
    assert decided.status == ApprovalStatus.APPROVED

    # Child helpers
    TicketClassificationRepository(db_session).create(
        TicketClassification(
            id=uuid.uuid4(),
            ticket_id=ticket.id,
            category="damaged_goods",
            urgency=Urgency.HIGH,
            sentiment=Sentiment.NEGATIVE,
            confidence_score=0.95,
            prompt_version="v1",
            is_fallback=False,
        )
    )
    TicketDraftRepository(db_session).create(
        TicketDraft(
            id=uuid.uuid4(),
            ticket_id=ticket.id,
            body="Sorry for the damage.",
            context_flag=ContextFlag.OK,
            cited_chunk_ids=["c1"],
            prompt_version="v1",
        )
    )
    ToolCallLogRepository(db_session).create(
        ToolCallLog(
            id=uuid.uuid4(),
            ticket_id=ticket.id,
            tool_name="get_order_status",
            input_payload={"order_id": order.order_id},
            output_payload={"status": "DELIVERED"},
            status=ToolCallStatus.EXECUTED,
        )
    )

    # Append-only audit log
    audit_repo = ImmutableAuditLogRepository(db_session)
    entry = audit_repo.append(
        AuditLog(
            id=uuid.uuid4(),
            ticket_id=ticket.id,
            actor_id=agent.id,
            action="TRANSITION",
            from_status="OPEN",
            to_status="TRIAGED",
            request_id=ticket.request_id,
            details={},
        )
    )
    assert len(audit_repo.list_by_ticket(ticket.id)) == 1

    # Admin metrics aggregate query executes cleanly against PostgreSQL
    snapshot = AdminMetricsRepository(db_session).get_metrics_snapshot()
    assert snapshot["resolution"]["total_tickets"] >= 1

    # Verify append-only ORM guardrail last (flush failure rolls back and detaches `entry`).
    entry.action = "TAMPERED"
    with pytest.raises(AuditLogImmutableError):
        db_session.flush()
    db_session.rollback()


def test_postgres_pgvector_active_version_swap_and_similarity(db_session: Session) -> None:
    """Verify deactivated KB versions are excluded and cosine similarity orders results."""
    doc_id = f"policy-{uuid.uuid4().hex[:8]}"
    vec_repo = PgVectorEmbeddingsRepository(db_session)

    vec_repo.swap_document_version(
        doc_id=doc_id,
        title="Refund Policy v1",
        doc_version="v1",
        chunks=[KBChunkInput(content="Old 7-day refund.", embedding=_unit_vec(0))],
    )
    vec_repo.swap_document_version(
        doc_id=doc_id,
        title="Refund Policy v2",
        doc_version="v2",
        chunks=[
            KBChunkInput(content="New 30-day refund.", embedding=_unit_vec(0)),
            KBChunkInput(content="Shipping FAQ.", embedding=_unit_vec(1)),
        ],
    )

    results = vec_repo.search_similar(query_embedding=_unit_vec(0), top_k=5)
    matching = [r for r in results if r.doc_id == doc_id]
    assert len(matching) == 2
    assert all(r.chunk.doc_version == "v2" for r in matching)
    assert all(r.chunk.is_active is True for r in matching)
    assert matching[0].chunk.content == "New 30-day refund."
    assert matching[0].similarity >= matching[1].similarity
