"""Integration tests for `T5.2` `TriageDraftOrchestrator` on PostgreSQL + `pgvector`."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from decimal import Decimal

import pytest
from sqlalchemy.orm import Session

from application.orchestrator import TriageDraftOrchestrator
from domain.entities import ApprovalStatus, ContextFlag, TicketStatus, ToolCallStatus, UserRole
from infrastructure.db.models import Order, Ticket, User
from infrastructure.db.repositories import (
    ApprovalRequestRepository,
    ImmutableAuditLogRepository,
    TicketClassificationRepository,
    TicketDraftRepository,
    ToolCallLogRepository,
)
from infrastructure.db.session import check_database_health, get_engine
from infrastructure.llm.adapters import MockEmbeddingAdapter, MockLLMAdapter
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


def test_postgres_end_to_end_orchestration_to_pending_approval(
    db_session: Session,
) -> None:
    """Verify full DB-backed pipeline persists classification, draft, logs, approval."""
    suffix = uuid.uuid4().hex[:8]
    user = User(
        id=uuid.uuid4(),
        email=f"t52-{suffix}@example.com",
        role=UserRole.CUSTOMER,
        password_hash=hash_password("Pass!1234"),
    )
    db_session.add(user)
    db_session.flush()

    order = Order(
        order_id=f"ORD-T52-{suffix}",
        customer_id=user.id,
        status="DELAYED",
        amount=Decimal("64.00"),
    )
    db_session.add(order)
    db_session.flush()

    ticket = Ticket(
        id=uuid.uuid4(),
        customer_id=user.id,
        order_ref=order.order_id,
        request_id=f"req-t52-{suffix}",
        subject="Delayed package refund request",
        body_redacted="My order is delayed; please help with a refund.",
        status=TicketStatus.OPEN,
        version=1,
        idempotency_key=f"idem-t52-{suffix}",
    )
    db_session.add(ticket)
    db_session.flush()

    def _llm(req) -> str:
        if req.metadata.get("task") == "reply_drafting":
            return "We have queued a refund request for review."
        return json.dumps(
            {
                "category": "delivery_delay",
                "urgency": "HIGH",
                "sentiment": "NEGATIVE",
                "confidence_score": 0.91,
            }
        )

    orchestrator = TriageDraftOrchestrator.from_session(
        db_session,
        llm_adapter=MockLLMAdapter(response_fn=_llm),
        embedding_adapter=MockEmbeddingAdapter(dimensions=384),
        pii_redactor=PIIRedactionService(enabled=True),
        max_steps=5,
        prompt_version="v1",
    )

    result = orchestrator.run(
        ticket.id,
        f"req-t52-{suffix}",
        actor_id=user.id,
        actor_role=UserRole.CUSTOMER,
        proposed_tool_calls=[
            {"tool_name": "get_order_status", "args": {"order_id": order.order_id}},
            {
                "tool_name": "draft_refund",
                "args": {
                    "order_id": order.order_id,
                    "amount": 64.0,
                    "reason": "Order delayed beyond SLA",
                },
            },
        ],
    )

    assert result.final_status is TicketStatus.PENDING_APPROVAL
    assert result.paused_for_hitl is True
    assert result.steps_taken == 2

    cls_rows = TicketClassificationRepository(db_session).list_for_ticket(ticket.id)
    assert len(cls_rows) == 1
    assert cls_rows[0].is_fallback is False

    draft_rows = TicketDraftRepository(db_session).list_for_ticket(ticket.id)
    assert len(draft_rows) == 1
    assert draft_rows[0].context_flag in (ContextFlag.OK, ContextFlag.INSUFFICIENT_CONTEXT)

    approvals = ApprovalRequestRepository(db_session).list_by_ticket(ticket.id)
    assert len(approvals) == 1
    assert approvals[0].status is ApprovalStatus.PENDING

    tool_logs = ToolCallLogRepository(db_session).list_for_ticket(ticket.id)
    assert [t.status for t in tool_logs] == [
        ToolCallStatus.EXECUTED,
        ToolCallStatus.GATED,
    ]

    audits = ImmutableAuditLogRepository(db_session).list_by_ticket(ticket.id)
    assert all(a.request_id == f"req-t52-{suffix}" for a in audits)
    assert len(audits) >= 3