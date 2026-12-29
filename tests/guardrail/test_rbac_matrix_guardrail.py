"""Guardrail test: Complete RBAC & JWT matrix across all real API endpoints (`T6.2`).

Purpose:
    Verify `401 Unauthorized` (missing, malformed, and expired Bearer JWTs with
    `WWW-Authenticate: Bearer`) and `403 Forbidden` (disallowed role access)
    using the `T0.3` error envelope and `X-Correlation-ID` propagation across
    every protected route in the FastAPI application:
    - `GET /auth/me`
    - `POST /tickets`, `GET /tickets`
    - `POST /approvals/{id}/approve`
    - `POST /approvals/{id}/reject`
    - `POST /approvals/{id}/request-redraft`
    - `POST /admin/kb/reindex`
    - `GET /admin/metrics`
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from core.context import CORRELATION_ID_HEADER
from domain.entities import UserRole
from infrastructure.db.session import get_db_session
from infrastructure.security.auth import create_access_token

_SAMPLE_ID = "00000000-0000-0000-0000-000000000001"

_PROTECTED_ENDPOINTS: list[tuple[str, str, dict[str, object] | None, dict[str, str] | None]] = [
    ("GET", "/auth/me", None, None),
    ("POST", "/tickets", {"subject": "Test", "body": "Body"}, {"Idempotency-Key": "k-1"}),
    ("GET", "/tickets", None, None),
    (
        "POST",
        f"/approvals/{_SAMPLE_ID}/approve",
        {"version": 1},
        {"Idempotency-Key": "k-2"},
    ),
    (
        "POST",
        f"/approvals/{_SAMPLE_ID}/reject",
        {"version": 1, "decision_reason": "Policy"},
        {"Idempotency-Key": "k-3"},
    ),
    (
        "POST",
        f"/approvals/{_SAMPLE_ID}/request-redraft",
        {"version": 1, "edit_notes": "Need details"},
        {"Idempotency-Key": "k-4"},
    ),
    (
        "POST",
        "/admin/kb/reindex",
        {
            "doc_id": "refund-policy",
            "title": "Refund Policy",
            "doc_version": "v1",
            "content": "Refunds within 30 days.",
        },
        None,
    ),
    ("GET", "/admin/metrics", None, None),
]

_FORBIDDEN_MATRIX: list[
    tuple[str, str, dict[str, object] | None, dict[str, str] | None, UserRole]
] = [
    (
        "POST",
        "/tickets",
        {"subject": "Test", "body": "Body"},
        {"Idempotency-Key": "k-1"},
        UserRole.SUPPORT_AGENT,
    ),
    (
        "POST",
        f"/approvals/{_SAMPLE_ID}/approve",
        {"version": 1},
        {"Idempotency-Key": "k-2"},
        UserRole.CUSTOMER,
    ),
    (
        "POST",
        f"/approvals/{_SAMPLE_ID}/reject",
        {"version": 1, "decision_reason": "No"},
        {"Idempotency-Key": "k-3"},
        UserRole.CUSTOMER,
    ),
    (
        "POST",
        f"/approvals/{_SAMPLE_ID}/request-redraft",
        {"version": 1, "edit_notes": "Retry"},
        {"Idempotency-Key": "k-4"},
        UserRole.CUSTOMER,
    ),
    (
        "POST",
        "/admin/kb/reindex",
        {
            "doc_id": "refund-policy",
            "title": "Refund Policy",
            "doc_version": "v1",
            "content": "Refunds within 30 days.",
        },
        None,
        UserRole.CUSTOMER,
    ),
    (
        "POST",
        "/admin/kb/reindex",
        {
            "doc_id": "refund-policy",
            "title": "Refund Policy",
            "doc_version": "v1",
            "content": "Refunds within 30 days.",
        },
        None,
        UserRole.SUPPORT_AGENT,
    ),
    ("GET", "/admin/metrics", None, None, UserRole.CUSTOMER),
    ("GET", "/admin/metrics", None, None, UserRole.SUPPORT_AGENT),
]


def _make_client() -> TestClient:
    """Build a `TestClient` backed by a mocked SQLAlchemy session."""
    app = create_app()
    fake_session = MagicMock()

    def _override_session():
        yield fake_session

    app.dependency_overrides[get_db_session] = _override_session
    return TestClient(app)


def _auth_headers(
    role: UserRole,
    *,
    expired: bool = False,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build Authorization + optional extra headers for a given role."""
    now = datetime.now(UTC)
    if expired:
        token, _ = create_access_token(
            user_id=uuid.uuid4(),
            role=role,
            now=int((now - timedelta(hours=2)).timestamp()),
            expires_in_seconds=60,
        )
    else:
        token, _ = create_access_token(user_id=uuid.uuid4(), role=role)
    headers = {"Authorization": f"Bearer {token}"}
    if extra:
        headers.update(extra)
    return headers


@pytest.mark.parametrize("method,path,payload,extra_headers", _PROTECTED_ENDPOINTS)
def test_guardrail_all_protected_endpoints_reject_missing_malformed_expired_jwt(
    method: str,
    path: str,
    payload: dict[str, object] | None,
    extra_headers: dict[str, str] | None,
) -> None:
    """Every protected route returns `401` with `T0.3` envelope for invalid auth."""
    client = _make_client()

    # 1. Missing Authorization header
    r_missing = client.request(method, path, json=payload, headers=extra_headers)
    assert r_missing.status_code == 401
    assert r_missing.headers.get("www-authenticate") == "Bearer"
    assert r_missing.headers.get(CORRELATION_ID_HEADER)
    assert "error" in r_missing.json()

    # 2. Malformed Bearer token
    bad_headers = {"Authorization": "Bearer not.a.valid.jwt", **(extra_headers or {})}
    r_bad = client.request(method, path, json=payload, headers=bad_headers)
    assert r_bad.status_code == 401
    assert r_bad.headers.get("www-authenticate") == "Bearer"
    assert "error" in r_bad.json()

    # 3. Expired Bearer token
    exp_headers = _auth_headers(UserRole.ADMIN, expired=True, extra=extra_headers)
    r_exp = client.request(method, path, json=payload, headers=exp_headers)
    assert r_exp.status_code == 401
    assert r_exp.headers.get("www-authenticate") == "Bearer"
    assert "error" in r_exp.json()


@pytest.mark.parametrize("method,path,payload,extra_headers,role", _FORBIDDEN_MATRIX)
def test_guardrail_rbac_matrix_returns_403_envelope(
    method: str,
    path: str,
    payload: dict[str, object] | None,
    extra_headers: dict[str, str] | None,
    role: UserRole,
) -> None:
    """Every disallowed `(endpoint, role)` pair returns `403` with `T0.3` envelope."""
    client = _make_client()
    resp = client.request(
        method,
        path,
        json=payload,
        headers=_auth_headers(role, extra=extra_headers),
    )
    assert resp.status_code == 403
    assert resp.headers.get(CORRELATION_ID_HEADER)
    body = resp.json()
    assert "error" in body
    assert body["error"]["request_id"] == resp.headers[CORRELATION_ID_HEADER]
