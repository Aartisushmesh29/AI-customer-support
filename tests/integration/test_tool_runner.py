"""Integration tests for `T5.1` `ToolRunner` against PostgreSQL + `pgvector`."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from decimal import Decimal

import pytest
from sqlalchemy.orm import Session

from application.rag_retriever import RAGRetrievalResult, RetrievedChunk
from domain.entities import ApprovalStatus, ContextFlag, TicketStatus, ToolCallStatus, UserRole
from infrastructure.db.models import Order, Ticket, User
from infrastructure.db.repositories import (
    ApprovalRequestRepository,
    ImmutableAuditLogRepository,
    ToolCallLogRepository,
)
from infrastructure.db.session import check_database_health, get_engine
from infrastructure.security.auth import hash_password
from infrastructure.security.pii_redaction import PIIRedactionService
from infrastructure.tools import ToolExecutionContext, ToolRunner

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


class _StubRAG:
    """Deterministic stub matching `RAGSearchPort` for Postgres runner tests."""

    def retrieve(
        self,
        query: str,
        *,
        doc_version: str | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        request_id: str | None = None,
        ticket_id: uuid.UUID | None = None,
    ) -> RAGRetrievalResult:
        chunk_id = uuid.uuid4()
        return RAGRetrievalResult(
            chunks=(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    document_id=uuid.uuid4(),
                    doc_id="refund-policy",
                    document_title="Refund Policy",
                    doc_version=doc_version or "v3",
                    similarity=0.91,
                    distance=0.09,
                    content="Delayed orders qualify for refund review.",
                    metadata={},
                ),
            ),
            context_flag=ContextFlag.OK,
            top_k=top_k or 4,
            similarity_threshold=0.72,
            doc_version=doc_version or "v3",
            top_similarity=0.91,
            cited_chunk_ids=(str(chunk_id),),
            request_id=request_id or "req-stub",
            ticket_id=ticket_id,
        )


def test_postgres_tool_runner_ownership_denial_and_hitl_gating(
    db_session: Session,
) -> None:
    """Verify real Postgres writes for `EXECUTED`, `DENIED`, and `GATED` tool calls."""
    suffix = uuid.uuid4().hex[:8]
    cust_a = User(
        id=uuid.uuid4(),
        email=f"t51-a-{suffix}@example.com",
        role=UserRole.CUSTOMER,
        password_hash=hash_password("Pass!1234"),
    )
    cust_b = User(
        id=uuid.uuid4(),
        email=f"t51-b-{suffix}@example.com",
        role=UserRole.CUSTOMER,
        password_hash=hash_password("Pass!1234"),
    )
    db_session.add_all([cust_a, cust_b])
    db_session.flush()

    ord_a = Order(
        order_id=f"ORD-T51A-{suffix}",
        customer_id=cust_a.id,
        status="DELAYED",
        amount=Decimal("75.00"),
    )
    ord_b = Order(
        order_id=f"ORD-T51B-{suffix}",
        customer_id=cust_b.id,
        status="SHIPPED",
        amount=Decimal("250.00"),
    )
    db_session.add_all([ord_a, ord_b])
    db_session.flush()

    ticket = Ticket(
        id=uuid.uuid4(),
        customer_id=cust_a.id,
        order_ref=ord_a.order_id,
        request_id=f"req-t51-{suffix}",
        subject="Refund delayed order",
        body_redacted="Order delayed, requesting refund.",
        status=TicketStatus.TRIAGED,
        version=2,
        idempotency_key=f"idem-t51-{suffix}",
    )
    db_session.add(ticket)
    db_session.flush()

    runner = ToolRunner.from_session(
        db_session,
        rag_retriever=_StubRAG(),
        pii_redactor=PIIRedactionService(enabled=True),
        max_steps=5,
        max_json_retries=1,
    )
    ctx = ToolExecutionContext(
        ticket_id=ticket.id,
        ticket_customer_id=cust_a.id,
        actor_id=cust_a.id,
        actor_role=UserRole.CUSTOMER,
        request_id=f"req-t51-{suffix}",
    )

    own_res = runner.execute(
        tool_name="get_order_status",
        args={"order_id": ord_a.order_id},
        context=ctx,
    )
    assert own_res.status is ToolCallStatus.EXECUTED
    assert own_res.data["order_id"] == ord_a.order_id
    assert own_res.data["amount"] == "75.00"

    denied_res = runner.execute(
        tool_name="get_order_status",
        args={"order_id": ord_b.order_id},
        context=ctx,
    )
    assert denied_res.status is ToolCallStatus.DENIED
    assert denied_res.data == {}

    gated_res = runner.execute(
        tool_name="draft_refund",
        args={
            "order_id": ord_a.order_id,
            "amount": 75.0,
            "reason": "Delayed delivery per policy v3",
        },
        context=ctx,
    )
    assert gated_res.status is ToolCallStatus.GATED
    assert gated_res.paused_for_hitl is True
    assert gated_res.approval_request_id is not None

    # Re-running the same gated tool replays safely via `IdempotencyGuard`.
    replay_res = runner.execute(
        tool_name="draft_refund",
        args={
            "order_id": ord_a.order_id,
            "amount": 75.0,
            "reason": "Delayed delivery per policy v3",
        },
        context=ctx,
    )
    assert replay_res.approval_replayed is True
    assert replay_res.approval_request_id == gated_res.approval_request_id

    approvals = ApprovalRequestRepository(db_session).list_by_ticket(ticket.id)
    assert len(approvals) == 1
    assert approvals[0].status is ApprovalStatus.PENDING

    tool_logs = ToolCallLogRepository(db_session).list_for_ticket(ticket.id)
    assert [log.status for log in tool_logs] == [
        ToolCallStatus.EXECUTED,
        ToolCallStatus.DENIED,
        ToolCallStatus.GATED,
    ]

    audits = ImmutableAuditLogRepository(db_session).list_by_ticket(ticket.id)
    assert [entry.action for entry in audits] == [
        "TOOL_ACCESS_DENIED",
        "TOOL_EXECUTION_GATED",
    ]