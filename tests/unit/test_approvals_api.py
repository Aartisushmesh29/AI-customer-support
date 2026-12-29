"""Unit tests for `T5.3` HITL Approvals API router and RBAC enforcement."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi.testclient import TestClient

from api.main import create_app
from api.routers import approvals as approvals_router
from application.approvals import (
    ACTION_APPROVED,
    ACTION_REDRAFT_REQUESTED,
    ACTION_REJECTED,
    ApprovalDecisionOutcome,
)
from domain.entities import ApprovalStatus, TicketStatus, UserRole
from domain.guards import (
    IdempotencyPayloadMismatchError,
    InvalidIdempotencyKeyError,
    OptimisticLockError,
)
from domain.state_machine import InvalidStateTransitionError
from infrastructure.db.models import ApprovalRequest, AuditLog, Ticket
from infrastructure.db.session import get_db_session
from infrastructure.security.auth import create_access_token


class _StubApprovalService:
    """Stub `ApprovalService` returning deterministic outcomes for router tests."""

    def __init__(self, *, error: Exception | None = None, replayed: bool = False) -> None:
        self._error = error
        self._replayed = replayed

    def _outcome(
        self,
        *,
        approval_id: uuid.UUID,
        approver_id: uuid.UUID,
        expected_version: int,
        request_id: str,
        action: str,
        approval_status: ApprovalStatus,
        ticket_status: TicketStatus,
        reason: str | None = None,
    ) -> ApprovalDecisionOutcome:
        if self._error is not None:
            raise self._error
        ticket = Ticket(
            id=uuid.uuid4(),
            customer_id=uuid.uuid4(),
            request_id=request_id,
            subject="Delayed order",
            body_redacted="Delayed.",
            status=ticket_status,
            version=expected_version if self._replayed else expected_version + 1,
            idempotency_key=f"idem-t-{uuid.uuid4().hex[:6]}",
        )
        approval = ApprovalRequest(
            id=approval_id,
            ticket_id=ticket.id,
            tool_name="draft_refund",
            tool_args={"order_id": "ORD-1001", "amount": "50.00"},
            status=approval_status,
            approver_id=approver_id if approval_status != ApprovalStatus.PENDING else None,
            idempotency_key=f"idem-a-{uuid.uuid4().hex[:6]}",
            decision_reason=reason,
            decided_at=datetime(2026, 12, 28, 12, 0, tzinfo=UTC)
            if approval_status != ApprovalStatus.PENDING
            else None,
        )
        audit = AuditLog(
            id=uuid.uuid4(),
            ticket_id=ticket.id,
            actor_id=approver_id,
            action=action,
            from_status=TicketStatus.PENDING_APPROVAL.value,
            to_status=ticket_status.value,
            request_id=request_id,
            details={},
        )
        return ApprovalDecisionOutcome(
            approval=approval,
            ticket=ticket,
            audit_log=audit,
            action=action,
            request_id=request_id,
            replayed=self._replayed,
        )

    def approve(self, **kwargs: Any) -> ApprovalDecisionOutcome:
        return self._outcome(
            approval_id=kwargs["approval_id"],
            approver_id=kwargs["approver_id"],
            expected_version=kwargs["expected_version"],
            request_id=kwargs["request_id"],
            action=ACTION_APPROVED,
            approval_status=ApprovalStatus.APPROVED,
            ticket_status=TicketStatus.RESOLVED,
            reason=kwargs.get("decision_reason"),
        )

    def reject(self, **kwargs: Any) -> ApprovalDecisionOutcome:
        return self._outcome(
            approval_id=kwargs["approval_id"],
            approver_id=kwargs["approver_id"],
            expected_version=kwargs["expected_version"],
            request_id=kwargs["request_id"],
            action=ACTION_REJECTED,
            approval_status=ApprovalStatus.REJECTED,
            ticket_status=TicketStatus.ESCALATED,
            reason=kwargs.get("decision_reason"),
        )

    def request_redraft(self, **kwargs: Any) -> ApprovalDecisionOutcome:
        return self._outcome(
            approval_id=kwargs["approval_id"],
            approver_id=kwargs["approver_id"],
            expected_version=kwargs["expected_version"],
            request_id=kwargs["request_id"],
            action=ACTION_REDRAFT_REQUESTED,
            approval_status=ApprovalStatus.PENDING,
            ticket_status=TicketStatus.TRIAGED,
            reason=None,
        )


def _auth_header(role: UserRole, user_id: uuid.UUID | None = None) -> dict[str, str]:
    token, _ = create_access_token(
        user_id=user_id or uuid.uuid4(),
        role=role,
    )
    return {"Authorization": f"Bearer {token}"}


def _client_with_fake_db() -> TestClient:
    app = create_app()

    def _fake_db():
        yield None

    app.dependency_overrides[get_db_session] = _fake_db
    return TestClient(app)


def test_approvals_require_auth_and_forbid_customer(monkeypatch) -> None:
    """Unauthenticated returns `401`; `CUSTOMER` role returns `403`."""
    client = _client_with_fake_db()
    approval_id = uuid.uuid4()
    monkeypatch.setattr(
        approvals_router,
        "_build_approval_service",
        lambda _s: _StubApprovalService(),
    )

    for path, payload in [
        (f"/approvals/{approval_id}/approve", {"version": 4}),
        (f"/approvals/{approval_id}/reject", {"version": 4, "decision_reason": "No"}),
        (f"/approvals/{approval_id}/request-redraft", {"version": 4, "edit_notes": "Fix"}),
    ]:
        r401 = client.post(path, json=payload, headers={"Idempotency-Key": "k-1"})
        assert r401.status_code == 401

        r403 = client.post(
            path,
            json=payload,
            headers={**_auth_header(UserRole.CUSTOMER), "Idempotency-Key": "k-1"},
        )
        assert r403.status_code == 403


def test_approvals_happy_paths_and_replay(monkeypatch) -> None:
    """`SUPPORT_AGENT` / `ADMIN` can approve, reject, and request re-draft."""
    client = _client_with_fake_db()
    approval_id = uuid.uuid4()
    monkeypatch.setattr(
        approvals_router,
        "_build_approval_service",
        lambda _s: _StubApprovalService(),
    )

    headers = {
        **_auth_header(UserRole.SUPPORT_AGENT),
        "Idempotency-Key": "idem-approve-1",
        "X-Correlation-ID": "req-hitl-1",
    }
    res_approve = client.post(
        f"/approvals/{approval_id}/approve",
        json={"version": 4, "decision_reason": "Policy verified", "edited_reply": "Approved."},
        headers=headers,
    )
    assert res_approve.status_code == 200
    body = res_approve.json()
    assert body["approval_status"] == "APPROVED"
    assert body["ticket_status"] == "RESOLVED"
    assert body["ticket_version"] == 5
    assert body["request_id"] == "req-hitl-1"
    assert body["replayed"] is False

    res_reject = client.post(
        f"/approvals/{approval_id}/reject",
        json={"version": 4, "decision_reason": "Outside refund window"},
        headers={**_auth_header(UserRole.ADMIN), "Idempotency-Key": "idem-reject-1"},
    )
    assert res_reject.status_code == 200
    assert res_reject.json()["approval_status"] == "REJECTED"
    assert res_reject.json()["ticket_status"] == "ESCALATED"

    res_redraft = client.post(
        f"/approvals/{approval_id}/request-redraft",
        json={"version": 4, "edit_notes": "Add exact policy citation"},
        headers={**_auth_header(UserRole.SUPPORT_AGENT), "Idempotency-Key": "idem-rd-1"},
    )
    assert res_redraft.status_code == 200
    assert res_redraft.json()["approval_status"] == "PENDING"
    assert res_redraft.json()["ticket_status"] == "TRIAGED"


def test_approvals_error_envelope_mappings(monkeypatch) -> None:
    """`400` invalid key and `409` conflict errors render via `ErrorEnvelope`."""
    client = _client_with_fake_db()
    approval_id = uuid.uuid4()
    headers = {**_auth_header(UserRole.SUPPORT_AGENT), "Idempotency-Key": "idem-err"}

    for exc, expected_status, expected_code in [
        (
            InvalidIdempotencyKeyError("Idempotency-Key header is required.", reason="missing"),
            400,
            "INVALID_IDEMPOTENCY_KEY",
        ),
        (
            OptimisticLockError(
                entity_name="ticket",
                entity_id=uuid.uuid4(),
                expected_version=3,
                current_version=4,
            ),
            409,
            "CONFLICT",
        ),
        (
            InvalidStateTransitionError(
                current_status=TicketStatus.OPEN,
                event="approved_and_executed",
            ),
            409,
            "CONFLICT",
        ),
        (
            IdempotencyPayloadMismatchError(
                idempotency_key="idem-err",
                entity_name="approval_decision",
            ),
            409,
            "IDEMPOTENCY_KEY_CONFLICT",
        ),
    ]:
        monkeypatch.setattr(
            approvals_router,
            "_build_approval_service",
            lambda _s, e=exc: _StubApprovalService(error=e),
        )
        res = client.post(
            f"/approvals/{approval_id}/approve",
            json={"version": 4},
            headers=headers,
        )
        assert res.status_code == expected_status
        assert res.json()["error"]["code"] == expected_code