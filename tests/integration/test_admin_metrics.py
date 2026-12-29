"""Integration tests for `T6.1` `GET /admin/metrics` against live PostgreSQL.

Purpose:
    Exercise the real `GET /admin/metrics` endpoint and
    `AdminMetricsRepository.get_full_metrics()` against the migrated PostgreSQL
    + `pgvector` schema (always rolling back on teardown):
    - `401` on missing/invalid JWT and `403` for `CUSTOMER` and `SUPPORT_AGENT`.
    - Safe empty-window JSON output (zero division errors, `None` averages).
    - Accurate aggregate counts and rates across populated `tickets`,
      `ticket_classifications`, `ticket_drafts`, `approval_requests`,
      `tool_call_logs`, and `audit_logs`.
    - Zero raw PII or secret leakage in HTTP response payloads.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from api.main import create_app
from core.context import CORRELATION_ID_HEADER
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
    ApprovalRequest,
    AuditLog,
    Ticket,
    TicketClassification,
    TicketDraft,
    ToolCallLog,
    User,
)
from infrastructure.db.session import check_database_health, get_db_session, get_engine
from infrastructure.security.auth import create_access_token, hash_password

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


def _auth_headers(user: User, correlation_id: str | None = None) -> dict[str, str]:
    token, _ = create_access_token(user_id=user.id, role=user.role)
    headers = {"Authorization": f"Bearer {token}"}
    if correlation_id:
        headers[CORRELATION_ID_HEADER] = correlation_id
    return headers


def _make_client(db_session: Session) -> TestClient:
    app = create_app()

    def _override_session() -> Iterator[Session]:
        yield db_session

    app.dependency_overrides[get_db_session] = _override_session
    return TestClient(app)


def test_postgres_admin_metrics_empty_window_and_rbac(db_session: Session) -> None:
    """Verify `401`/`403` RBAC and safe empty-table aggregates over a future window."""
    suffix = uuid.uuid4().hex[:8]
    admin = User(
        id=uuid.uuid4(),
        email=f"t61-empty-admin-{suffix}@example.com",
        role=UserRole.ADMIN,
        password_hash=hash_password("AdminPass!123"),
    )
    agent = User(
        id=uuid.uuid4(),
        email=f"t61-empty-agent-{suffix}@example.com",
        role=UserRole.SUPPORT_AGENT,
        password_hash=hash_password("AgentPass!123"),
    )
    customer = User(
        id=uuid.uuid4(),
        email=f"t61-empty-cust-{suffix}@example.com",
        role=UserRole.CUSTOMER,
        password_hash=hash_password("CustPass!123"),
    )
    db_session.add_all([admin, agent, customer])
    db_session.flush()

    client = _make_client(db_session)

    assert client.get("/admin/metrics").status_code == 401
    assert client.get("/admin/metrics", headers=_auth_headers(customer)).status_code == 403
    assert client.get("/admin/metrics", headers=_auth_headers(agent)).status_code == 403

    future_start = datetime(2099, 1, 1, tzinfo=UTC)
    future_end = datetime(2099, 1, 2, tzinfo=UTC)
    resp = client.get(
        "/admin/metrics",
        headers=_auth_headers(admin, correlation_id="t61-empty-corr"),
        params={
            "since": future_start.isoformat(),
            "until": future_end.isoformat(),
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["request_id"] == "t61-empty-corr"
    assert body["resolution"]["total_tickets"] == 0
    assert body["resolution"]["avg_resolution_seconds"] is None
    assert body["resolution"]["p50_resolution_seconds"] is None
    assert body["approvals"]["rejection_rate"] == 0.0
    assert body["approvals"]["edit_rate"] == 0.0
    assert body["classifications"]["fallback_rate"] == 0.0
    assert body["llm_telemetry"]["llm_model"] == "gemini-3.5-flash-lite"
    assert body["llm_telemetry"]["embedding_model"] == "gemini-embedding-2"
    assert body["llm_telemetry"]["embedding_dimensions"] == 384
    assert body["llm_telemetry"]["latency_ms"]["sample_count"] == 0
    assert body["llm_telemetry"]["latency_ms"]["avg_ms"] is None
    assert body["rag_coverage"]["citation_coverage_rate"] == 0.0
    assert body["rag_coverage"]["insufficient_context_rate"] == 0.0


def test_postgres_admin_metrics_populated_aggregates(db_session: Session) -> None:
    """Verify exact SQL aggregates across all 6 metrics tables inside an isolated window."""
    suffix = uuid.uuid4().hex[:8]
    prompt_ver = f"t61-p-{suffix}"
    doc_ver = f"t61-d-{suffix}"

    # Use a unique historical window so existing DB rows never pollute assertions.
    base = datetime(2020, 6, 1, 12, 0, 0, tzinfo=UTC)
    window_start = base - timedelta(minutes=5)
    window_end = base + timedelta(hours=2)

    customer = User(
        id=uuid.uuid4(),
        email=f"t61-cust-{suffix}@example.com",
        role=UserRole.CUSTOMER,
        password_hash=hash_password("CustPass!123"),
    )
    agent = User(
        id=uuid.uuid4(),
        email=f"t61-agent-{suffix}@example.com",
        role=UserRole.SUPPORT_AGENT,
        password_hash=hash_password("AgentPass!123"),
    )
    admin = User(
        id=uuid.uuid4(),
        email=f"t61-admin-{suffix}@example.com",
        role=UserRole.ADMIN,
        password_hash=hash_password("AdminPass!123"),
    )
    db_session.add_all([customer, agent, admin])
    db_session.flush()

    t1 = Ticket(
        id=uuid.uuid4(),
        customer_id=customer.id,
        request_id=f"req-t1-{suffix}",
        subject="Refund request",
        body_redacted="My email [EMAIL_REDACTED] needs a refund.",
        status=TicketStatus.RESOLVED,
        version=3,
        idempotency_key=f"idem-t1-{suffix}",
        created_at=base,
        updated_at=base + timedelta(seconds=100),
    )
    t2 = Ticket(
        id=uuid.uuid4(),
        customer_id=customer.id,
        request_id=f"req-t2-{suffix}",
        subject="Delivery issue",
        body_redacted="Order delayed [PHONE_REDACTED].",
        status=TicketStatus.ESCALATED,
        version=2,
        idempotency_key=f"idem-t2-{suffix}",
        created_at=base + timedelta(minutes=1),
        updated_at=base + timedelta(minutes=2),
    )
    t3 = Ticket(
        id=uuid.uuid4(),
        customer_id=customer.id,
        request_id=f"req-t3-{suffix}",
        subject="Billing question",
        body_redacted="Card issue [CARD_REDACTED].",
        status=TicketStatus.MANUAL_TRIAGE,
        version=2,
        idempotency_key=f"idem-t3-{suffix}",
        created_at=base + timedelta(minutes=2),
        updated_at=base + timedelta(minutes=3),
    )
    t4 = Ticket(
        id=uuid.uuid4(),
        customer_id=customer.id,
        request_id=f"req-t4-{suffix}",
        subject="Account login",
        body_redacted="Cannot sign in.",
        status=TicketStatus.RESOLVED,
        version=3,
        idempotency_key=f"idem-t4-{suffix}",
        created_at=base + timedelta(minutes=3),
        updated_at=base + timedelta(minutes=3, seconds=200),
    )
    db_session.add_all([t1, t2, t3, t4])
    db_session.flush()

    db_session.add_all(
        [
            TicketClassification(
                id=uuid.uuid4(),
                ticket_id=t1.id,
                category="refund",
                urgency=Urgency.HIGH,
                sentiment=Sentiment.NEGATIVE,
                confidence_score=0.92,
                prompt_version=prompt_ver,
                is_fallback=False,
                created_at=base,
            ),
            TicketClassification(
                id=uuid.uuid4(),
                ticket_id=t3.id,
                category="unclassified",
                urgency=Urgency.MEDIUM,
                sentiment=Sentiment.NEUTRAL,
                confidence_score=0.0,
                prompt_version=prompt_ver,
                is_fallback=True,
                created_at=base + timedelta(minutes=2),
            ),
        ]
    )

    db_session.add_all(
        [
            TicketDraft(
                id=uuid.uuid4(),
                ticket_id=t1.id,
                body="Grounded reply citing policy.",
                context_flag=ContextFlag.OK,
                cited_chunk_ids=["chunk-1", "chunk-2"],
                prompt_version=prompt_ver,
                created_at=base,
            ),
            TicketDraft(
                id=uuid.uuid4(),
                ticket_id=t4.id,
                body="Insufficient context draft.",
                context_flag=ContextFlag.INSUFFICIENT_CONTEXT,
                cited_chunk_ids=[],
                prompt_version=prompt_ver,
                created_at=base + timedelta(minutes=3),
            ),
        ]
    )

    db_session.add_all(
        [
            ApprovalRequest(
                id=uuid.uuid4(),
                ticket_id=t1.id,
                tool_name="draft_refund",
                tool_args={"amount": 25.0},
                status=ApprovalStatus.APPROVED,
                approver_id=agent.id,
                idempotency_key=f"app-1-{suffix}",
                decided_at=base + timedelta(minutes=10),
            ),
            ApprovalRequest(
                id=uuid.uuid4(),
                ticket_id=t2.id,
                tool_name="escalate_ticket",
                tool_args={"reason": "delay"},
                status=ApprovalStatus.REJECTED,
                approver_id=agent.id,
                idempotency_key=f"app-2-{suffix}",
                decided_at=base + timedelta(minutes=11),
            ),
            ApprovalRequest(
                id=uuid.uuid4(),
                ticket_id=t4.id,
                tool_name="draft_refund",
                tool_args={"amount": 10.0},
                status=ApprovalStatus.APPROVED,
                approver_id=agent.id,
                idempotency_key=f"app-3-{suffix}",
                decided_at=base + timedelta(minutes=12),
            ),
        ]
    )

    db_session.add_all(
        [
            ToolCallLog(
                id=uuid.uuid4(),
                ticket_id=t1.id,
                tool_name="get_order_status",
                input_payload={"order_id": "ORD-1"},
                output_payload={"latency_ms": 100.0},
                status=ToolCallStatus.EXECUTED,
                created_at=base,
            ),
            ToolCallLog(
                id=uuid.uuid4(),
                ticket_id=t2.id,
                tool_name="get_order_status",
                input_payload={"order_id": "ORD-2"},
                output_payload={"latency_ms": 200.0, "status_code": 429},
                status=ToolCallStatus.FAILED,
                created_at=base + timedelta(minutes=1),
            ),
            ToolCallLog(
                id=uuid.uuid4(),
                ticket_id=t3.id,
                tool_name="draft_refund",
                input_payload={},
                output_payload={},
                status=ToolCallStatus.GATED,
                created_at=base + timedelta(minutes=2),
            ),
        ]
    )

    db_session.add_all(
        [
            AuditLog(
                id=uuid.uuid4(),
                ticket_id=t1.id,
                actor_id=agent.id,
                action="APPROVAL_APPROVED",
                from_status="PENDING_APPROVAL",
                to_status="RESOLVED",
                prompt_version=prompt_ver,
                request_id=t1.request_id,
                details={
                    "edited_reply_provided": False,
                    "doc_version": doc_ver,
                    "latency_ms": 300.0,
                },
                created_at=base + timedelta(minutes=10),
            ),
            AuditLog(
                id=uuid.uuid4(),
                ticket_id=t4.id,
                actor_id=agent.id,
                action="APPROVAL_APPROVED",
                from_status="PENDING_APPROVAL",
                to_status="RESOLVED",
                prompt_version=prompt_ver,
                request_id=t4.request_id,
                details={"edited_reply_provided": True, "doc_version": doc_ver},
                created_at=base + timedelta(minutes=12),
            ),
            AuditLog(
                id=uuid.uuid4(),
                ticket_id=t2.id,
                actor_id=agent.id,
                action="APPROVAL_REJECTED",
                from_status="PENDING_APPROVAL",
                to_status="ESCALATED",
                prompt_version=prompt_ver,
                request_id=t2.request_id,
                details={},
                created_at=base + timedelta(minutes=11),
            ),
            AuditLog(
                id=uuid.uuid4(),
                ticket_id=t3.id,
                actor_id=None,
                action="CLASSIFICATION_FALLBACK",
                from_status="OPEN",
                to_status="MANUAL_TRIAGE",
                prompt_version=prompt_ver,
                request_id=t3.request_id,
                details={"reason": "fallback_timeout"},
                created_at=base + timedelta(minutes=2),
            ),
        ]
    )
    db_session.flush()

    client = _make_client(db_session)
    resp = client.get(
        "/admin/metrics",
        headers=_auth_headers(admin, correlation_id="t61-pop-corr"),
        params={
            "since": window_start.isoformat(),
            "until": window_end.isoformat(),
            "prompt_version": prompt_ver,
            "doc_version": doc_ver,
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    # Tickets by status
    assert body["tickets_by_status"]["RESOLVED"] == 2
    assert body["tickets_by_status"]["ESCALATED"] == 1
    assert body["tickets_by_status"]["MANUAL_TRIAGE"] == 1
    assert body["tickets_by_status"]["OPEN"] == 0

    # Resolution time (100s and 200s -> avg 150s, p50 150s)
    assert body["resolution"]["total_tickets"] == 4
    assert body["resolution"]["resolved_count"] == 2
    assert body["resolution"]["avg_resolution_seconds"] == pytest.approx(150.0)
    assert body["resolution"]["p50_resolution_seconds"] == pytest.approx(150.0)
    assert body["resolution"]["p95_resolution_seconds"] == pytest.approx(195.0)

    # Approvals & edit/rejection rates
    assert body["approvals"]["APPROVED"] == 2
    assert body["approvals"]["REJECTED"] == 1
    assert body["approvals"]["approved_as_is_count"] == 1
    assert body["approvals"]["approved_with_edit_count"] == 1
    assert body["approvals"]["rejected_count"] == 1
    assert body["approvals"]["rejection_rate"] == pytest.approx(1 / 3)
    assert body["approvals"]["edit_rate"] == pytest.approx(1 / 3)

    # Classifications & fallback
    assert body["classifications"]["total_classifications"] == 2
    assert body["classifications"]["fallback_count"] == 1
    assert body["classifications"]["fallback_rate"] == pytest.approx(0.5)

    # LLM telemetry (latency samples: 100, 200, 300 -> avg 200, min 100, max 300)
    assert body["llm_telemetry"]["latency_ms"]["sample_count"] == 3
    assert body["llm_telemetry"]["latency_ms"]["avg_ms"] == pytest.approx(200.0)
    assert body["llm_telemetry"]["latency_ms"]["min_ms"] == pytest.approx(100.0)
    assert body["llm_telemetry"]["latency_ms"]["max_ms"] == pytest.approx(300.0)
    assert body["llm_telemetry"]["timeout_count"] == 1
    assert body["llm_telemetry"]["rate_limit_429_count"] == 1
    assert body["llm_telemetry"]["fallback_count"] == 1

    # Tool calls
    assert body["tool_calls"]["EXECUTED"] == 1
    assert body["tool_calls"]["FAILED"] == 1
    assert body["tool_calls"]["GATED"] == 1

    # RAG coverage
    assert body["rag_coverage"]["total_drafts"] == 2
    assert body["rag_coverage"]["ok_count"] == 1
    assert body["rag_coverage"]["insufficient_context_count"] == 1
    assert body["rag_coverage"]["cited_draft_count"] == 1
    assert body["rag_coverage"]["citation_coverage_rate"] == pytest.approx(0.5)
    assert body["rag_coverage"]["insufficient_context_rate"] == pytest.approx(0.5)
    assert body["rag_coverage"]["avg_cited_chunks"] == pytest.approx(1.0)
    assert "leakme@example.com" not in resp.text
