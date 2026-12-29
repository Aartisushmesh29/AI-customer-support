"""Unit tests for `T2.4` Tickets API (`POST /tickets`, `GET /tickets`).

Purpose:
    Verify Pydantic v2 validation, JWT/RBAC (`401` vs. `403`), `Idempotency-Key`
    error envelopes (`400` / `409`), PII redaction before persistence, and
    role-scoped listing with mocked DB sessions and dependency overrides.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from application.tickets import TicketIntakeResult, TicketQueueItem
from domain.entities import (
    ApprovalStatus,
    ContextFlag,
    Sentiment,
    TicketStatus,
    Urgency,
    UserRole,
)
from domain.guards import IdempotencyPayloadMismatchError, InvalidIdempotencyKeyError
from infrastructure.db.models import (
    ApprovalRequest,
    Ticket,
    TicketClassification,
    TicketDraft,
)
from infrastructure.db.session import get_db_session
from infrastructure.security.auth import create_access_token


def _auth_headers(user_id: uuid.UUID, role: UserRole) -> dict[str, str]:
    token, _ = create_access_token(user_id=user_id, role=role)
    return {"Authorization": f"Bearer {token}"}


def _make_ticket(
    *,
    customer_id: uuid.UUID,
    request_id: str = "req-t24-1",
    subject: str = "Order delayed",
    body_redacted: str = "Please help [EMAIL_REDACTED]",
    status: TicketStatus = TicketStatus.OPEN,
    version: int = 1,
    idempotency_key: str = "idem-t24-1",
) -> Ticket:
    now = datetime.now(UTC)
    return Ticket(
        id=uuid.uuid4(),
        customer_id=customer_id,
        order_ref="ORD-1001",
        request_id=request_id,
        subject=subject,
        body_redacted=body_redacted,
        status=status,
        version=version,
        idempotency_key=idempotency_key,
        created_at=now,
        updated_at=now,
    )


@pytest.fixture
def client() -> TestClient:
    """Return a TestClient with a dummy DB session dependency override."""
    app = create_app()
    fake_session = MagicMock()

    def _override_session():
        yield fake_session

    app.dependency_overrides[get_db_session] = _override_session
    return TestClient(app)


def test_post_and_get_tickets_require_jwt(client: TestClient) -> None:
    """Unauthenticated callers receive `401 Unauthorized` on both endpoints."""
    post_resp = client.post(
        "/tickets",
        json={"subject": "Help", "body": "Need assistance"},
        headers={"Idempotency-Key": "idem-unauth"},
    )
    assert post_resp.status_code == 401
    assert post_resp.headers["WWW-Authenticate"] == "Bearer"

    get_resp = client.get("/tickets")
    assert get_resp.status_code == 401
    assert get_resp.headers["WWW-Authenticate"] == "Bearer"


def test_post_tickets_forbids_support_agent(client: TestClient) -> None:
    """`SUPPORT_AGENT` receives `403 Forbidden` on `POST /tickets` (Diagram 12)."""
    agent_id = uuid.uuid4()
    resp = client.post(
        "/tickets",
        json={"subject": "Help", "body": "Need assistance"},
        headers={
            **_auth_headers(agent_id, UserRole.SUPPORT_AGENT),
            "Idempotency-Key": "idem-agent-post",
        },
    )
    assert resp.status_code == 403
    assert resp.json()["error"]["code"] == "FORBIDDEN"


def test_post_tickets_validates_payload_strictly(client: TestClient) -> None:
    """Blank fields or unknown extra keys return `422` `VALIDATION_ERROR`."""
    cust_id = uuid.uuid4()
    headers = {
        **_auth_headers(cust_id, UserRole.CUSTOMER),
        "Idempotency-Key": "idem-val",
    }
    blank_resp = client.post(
        "/tickets",
        json={"subject": "   ", "body": "Valid body"},
        headers=headers,
    )
    assert blank_resp.status_code == 422
    assert blank_resp.json()["error"]["code"] == "VALIDATION_ERROR"

    extra_resp = client.post(
        "/tickets",
        json={"subject": "Valid", "body": "Valid body", "customer_id": str(uuid.uuid4())},
        headers=headers,
    )
    assert extra_resp.status_code == 422


def test_post_tickets_returns_201_with_redacted_body_and_mode(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`POST /tickets` returns `201 Created`, `OPEN`, `version=1`, and `request_id`."""
    cust_id = uuid.uuid4()
    ticket = _make_ticket(
        customer_id=cust_id,
        request_id="corr-intake-001",
        body_redacted="Contact [EMAIL_REDACTED] or [PHONE_REDACTED]",
    )
    mock_service = MagicMock()
    mock_service.create_ticket.return_value = TicketIntakeResult(
        ticket=ticket,
        replayed=False,
        audit_log=None,
        triage_execution_mode="sync",
    )
    monkeypatch.setattr("api.routers.tickets._build_ticket_service", lambda _s: mock_service)

    resp = client.post(
        "/tickets",
        json={
            "subject": "Order delayed",
            "body": "Contact alice@example.com or +91 98765 43210",
            "order_ref": " ORD-1001 ",
        },
        headers={
            **_auth_headers(cust_id, UserRole.CUSTOMER),
            "Idempotency-Key": "idem-t24-1",
            "X-Correlation-ID": "corr-intake-001",
        },
    )
    assert resp.status_code == 201
    assert resp.headers["X-Correlation-ID"] == "corr-intake-001"
    body = resp.json()
    assert body["status"] == "OPEN"
    assert body["version"] == 1
    assert body["request_id"] == "corr-intake-001"
    assert body["replayed"] is False
    assert body["triage_execution_mode"] == "sync"
    assert "alice@example.com" not in body["body_redacted"]
    assert mock_service.create_ticket.call_args.kwargs["order_ref"] == "ORD-1001"
    assert mock_service.create_ticket.call_args.kwargs["customer_id"] == cust_id


def test_post_tickets_maps_idempotency_errors_to_400_and_409(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing keys return `400` and conflicting payload reuse returns `409`."""
    cust_id = uuid.uuid4()
    mock_service = MagicMock()
    monkeypatch.setattr("api.routers.tickets._build_ticket_service", lambda _s: mock_service)

    mock_service.create_ticket.side_effect = InvalidIdempotencyKeyError(
        "Idempotency-Key header is required.",
        reason="missing",
    )
    r400 = client.post(
        "/tickets",
        json={"subject": "Help", "body": "Body"},
        headers=_auth_headers(cust_id, UserRole.CUSTOMER),
    )
    assert r400.status_code == 400
    assert r400.json()["error"]["code"] == "INVALID_IDEMPOTENCY_KEY"

    mock_service.create_ticket.side_effect = IdempotencyPayloadMismatchError(
        idempotency_key="idem-dup",
        entity_name="ticket",
    )
    r409 = client.post(
        "/tickets",
        json={"subject": "Help", "body": "Different"},
        headers={
            **_auth_headers(cust_id, UserRole.CUSTOMER),
            "Idempotency-Key": "idem-dup",
        },
    )
    assert r409.status_code == 409
    assert r409.json()["error"]["code"] == "IDEMPOTENCY_KEY_CONFLICT"


def test_get_tickets_returns_queue_artifacts_for_agent(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Agents querying `PENDING_APPROVAL` receive classification, draft, and pending approvals."""
    now = datetime.now(UTC)
    agent_id = uuid.uuid4()
    cust_id = uuid.uuid4()
    ticket = _make_ticket(customer_id=cust_id, status=TicketStatus.PENDING_APPROVAL)
    cls_row = TicketClassification(
        id=uuid.uuid4(),
        ticket_id=ticket.id,
        category="billing",
        urgency=Urgency.HIGH,
        sentiment=Sentiment.NEGATIVE,
        confidence_score=0.91,
        prompt_version="v1",
        is_fallback=False,
        created_at=now,
    )
    draft_row = TicketDraft(
        id=uuid.uuid4(),
        ticket_id=ticket.id,
        body="Per Policy v3, we can refund this order.",
        context_flag=ContextFlag.OK,
        cited_chunk_ids=["chunk-001", "chunk-002"],
        prompt_version="v1",
        created_at=now,
    )
    approval_row = ApprovalRequest(
        id=uuid.uuid4(),
        ticket_id=ticket.id,
        tool_name="draft_refund",
        tool_args={"order_id": "ORD-1001", "amount": "49.99"},
        status=ApprovalStatus.PENDING,
        idempotency_key="idem-app-1",
    )
    mock_service = MagicMock()
    mock_service.list_tickets.return_value = [
        TicketQueueItem(
            ticket=ticket,
            classification=cls_row,
            draft=draft_row,
            pending_approvals=[approval_row],
        )
    ]
    monkeypatch.setattr("api.routers.tickets._build_ticket_service", lambda _s: mock_service)

    resp = client.get(
        "/tickets?status=PENDING_APPROVAL&limit=10&offset=0",
        headers=_auth_headers(agent_id, UserRole.SUPPORT_AGENT),
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert data["status_filter"] == "PENDING_APPROVAL"
    item = data["items"][0]
    assert item["classification"]["category"] == "billing"
    assert item["draft"]["cited_chunk_ids"] == ["chunk-001", "chunk-002"]
    assert item["pending_approvals"][0]["tool_name"] == "draft_refund"
    assert item["pending_approvals"][0]["tool_args"]["amount"] == "49.99"
    assert mock_service.list_tickets.call_args.kwargs["viewer_role"] == UserRole.SUPPORT_AGENT
    assert mock_service.list_tickets.call_args.kwargs["status"] == TicketStatus.PENDING_APPROVAL
