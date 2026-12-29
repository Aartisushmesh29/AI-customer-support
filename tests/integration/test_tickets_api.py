"""Integration tests for `T2.4` Tickets API against live PostgreSQL.

Purpose:
    Verify end-to-end `POST /tickets` and `GET /tickets` flows over FastAPI
    `TestClient` backed by a real PostgreSQL + `pgvector` session that always
    rolls back on teardown:
    - `201 Created`, `OPEN`, `version=1`, `request_id`, PII redaction in
      `body_redacted` (and `subject`), and immutable `audit_logs` creation.
    - Duplicate `Idempotency-Key` replay without duplicate `audit_logs` entries.
    - Conflicting `Idempotency-Key` payload reuse returning HTTP `409 Conflict`.
    - `GET /tickets` customer ownership isolation (no cross-user leakage and no
      internal queue artifacts exposed to `CUSTOMER`).
    - `SUPPORT_AGENT` / `ADMIN` status-filtered queue reads returning latest
      classification, cited draft, and pending approval requests.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from api.main import create_app
from domain.entities import (
    ApprovalStatus,
    ContextFlag,
    Sentiment,
    TicketStatus,
    Urgency,
    UserRole,
)
from infrastructure.db.models import (
    ApprovalRequest,
    TicketClassification,
    TicketDraft,
    User,
)
from infrastructure.db.repositories import ImmutableAuditLogRepository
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


def _auth_headers(user: User) -> dict[str, str]:
    token, _ = create_access_token(user_id=user.id, role=user.role)
    return {"Authorization": f"Bearer {token}"}


def test_postgres_tickets_intake_idempotency_pii_and_role_scoped_listing(
    db_session: Session,
) -> None:
    """Verify intake, PII redaction, idempotency replay/conflict, and RBAC listing."""
    suffix = uuid.uuid4().hex[:8]
    customer_a = User(
        id=uuid.uuid4(),
        email=f"t24-cust-a-{suffix}@example.com",
        role=UserRole.CUSTOMER,
        password_hash=hash_password("TestPass!123"),
    )
    customer_b = User(
        id=uuid.uuid4(),
        email=f"t24-cust-b-{suffix}@example.com",
        role=UserRole.CUSTOMER,
        password_hash=hash_password("TestPass!123"),
    )
    agent = User(
        id=uuid.uuid4(),
        email=f"t24-agent-{suffix}@example.com",
        role=UserRole.SUPPORT_AGENT,
        password_hash=hash_password("TestPass!123"),
    )
    admin = User(
        id=uuid.uuid4(),
        email=f"t24-admin-{suffix}@example.com",
        role=UserRole.ADMIN,
        password_hash=hash_password("TestPass!123"),
    )
    db_session.add_all([customer_a, customer_b, agent, admin])
    db_session.flush()

    app = create_app()

    # Override get_db_session so requests execute inside the rolled-back tx.
    # Also neutralize outer commit inside test by intercepting session.commit.
    db_session.commit = db_session.flush  # type: ignore[method-assign]

    def _override_session() -> Iterator[Session]:
        yield db_session

    app.dependency_overrides[get_db_session] = _override_session
    client = TestClient(app)

    # 1. Customer A creates a ticket containing raw email, phone, and card digits
    key_a = f"idem-t24-a-{suffix}"
    payload_a = {
        "subject": "Charged twice on card 4111-2222-3333-4444",
        "body": "Call me at +91 98765 43210 or email alice@example.com ASAP.",
    }
    create_resp = client.post(
        "/tickets",
        json=payload_a,
        headers={
            **_auth_headers(customer_a),
            "Idempotency-Key": key_a,
            "X-Correlation-ID": f"corr-t24-{suffix}",
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    ticket_a_id = uuid.UUID(created["id"])
    assert created["status"] == "OPEN"
    assert created["version"] == 1
    assert created["request_id"] == f"corr-t24-{suffix}"
    assert created["replayed"] is False
    assert "alice@example.com" not in created["body_redacted"]
    assert "98765" not in created["body_redacted"]
    assert "4111-2222-3333-4444" not in created["subject"]
    assert "[EMAIL_REDACTED]" in created["body_redacted"]
    assert "[PHONE_REDACTED]" in created["body_redacted"]
    assert "[CARD_REDACTED]" in created["subject"]

    audit_repo = ImmutableAuditLogRepository(db_session)
    assert len(audit_repo.list_by_ticket(ticket_a_id)) == 1

    # 2. Duplicate Idempotency-Key replays safely with zero duplicate audit rows
    replay_resp = client.post(
        "/tickets",
        json=payload_a,
        headers={
            **_auth_headers(customer_a),
            "Idempotency-Key": key_a,
        },
    )
    assert replay_resp.status_code == 201
    replayed = replay_resp.json()
    assert replayed["id"] == created["id"]
    assert replayed["replayed"] is True
    assert len(audit_repo.list_by_ticket(ticket_a_id)) == 1

    # 3. Conflicting payload reuse returns HTTP 409 IDEMPOTENCY_KEY_CONFLICT
    conflict_resp = client.post(
        "/tickets",
        json={"subject": "Different issue", "body": "Completely different text"},
        headers={
            **_auth_headers(customer_a),
            "Idempotency-Key": key_a,
        },
    )
    assert conflict_resp.status_code == 409
    assert conflict_resp.json()["error"]["code"] == "IDEMPOTENCY_KEY_CONFLICT"

    # 4. Customer B creates their own ticket
    create_b_resp = client.post(
        "/tickets",
        json={"subject": "Missing package", "body": "Package has not arrived."},
        headers={
            **_auth_headers(customer_b),
            "Idempotency-Key": f"idem-t24-b-{suffix}",
        },
    )
    assert create_b_resp.status_code == 201
    ticket_b_id = uuid.UUID(create_b_resp.json()["id"])

    # Attach agent/admin artifacts to ticket A and verify customer cannot see them
    db_session.add(
        TicketClassification(
            id=uuid.uuid4(),
            ticket_id=ticket_a_id,
            category="billing",
            urgency=Urgency.HIGH,
            sentiment=Sentiment.NEGATIVE,
            confidence_score=0.95,
            prompt_version="v1",
            is_fallback=False,
        )
    )
    db_session.add(
        TicketDraft(
            id=uuid.uuid4(),
            ticket_id=ticket_a_id,
            body="We verified your duplicate charge per Policy v3.",
            context_flag=ContextFlag.OK,
            cited_chunk_ids=["chunk-v3-1"],
            prompt_version="v1",
        )
    )
    db_session.add(
        ApprovalRequest(
            id=uuid.uuid4(),
            ticket_id=ticket_a_id,
            tool_name="draft_refund",
            tool_args={"order_id": "ORD-1001", "amount": "49.99"},
            status=ApprovalStatus.PENDING,
            idempotency_key=f"idem-t24-app-{suffix}",
        )
    )
    db_session.flush()

    # 5. Customer A sees ONLY ticket A and NO internal queue artifacts
    list_a = client.get("/tickets", headers=_auth_headers(customer_a))
    assert list_a.status_code == 200
    a_items = list_a.json()["items"]
    assert {uuid.UUID(i["id"]) for i in a_items} == {ticket_a_id}
    assert a_items[0]["classification"] is None
    assert a_items[0]["draft"] is None
    assert a_items[0]["pending_approvals"] == []

    # Customer B sees ONLY ticket B (no cross-user leakage)
    list_b = client.get("/tickets", headers=_auth_headers(customer_b))
    assert list_b.status_code == 200
    b_ids = {uuid.UUID(i["id"]) for i in list_b.json()["items"]}
    assert b_ids == {ticket_b_id}

    # 6. Support Agent and Admin see both tickets plus queue artifact details
    for staff_user in (agent, admin):
        staff_resp = client.get(
            "/tickets?status=OPEN",
            headers=_auth_headers(staff_user),
        )
        assert staff_resp.status_code == 200
        staff_items = staff_resp.json()["items"]
        matched = [i for i in staff_items if uuid.UUID(i["id"]) == ticket_a_id]
        assert len(matched) == 1
        assert matched[0]["classification"]["category"] == "billing"
        assert matched[0]["draft"]["cited_chunk_ids"] == ["chunk-v3-1"]
        assert matched[0]["pending_approvals"][0]["tool_name"] == "draft_refund"

    # 7. Status filter excludes non-matching tickets
    empty_resp = client.get(
        "/tickets?status=MANUAL_TRIAGE",
        headers=_auth_headers(agent),
    )
    assert empty_resp.status_code == 200
    matched_manual = [
        i
        for i in empty_resp.json()["items"]
        if uuid.UUID(i["id"]) in (ticket_a_id, ticket_b_id)
    ]
    assert matched_manual == []
    assert TicketStatus.MANUAL_TRIAGE.value == empty_resp.json()["status_filter"]
