"""Unit and API tests for `T1.3` JWT authentication and RBAC dependencies.

Purpose:
    Verify `scrypt` password verification compatibility with `T1.2` seeded
    users, HMAC JWT issuance/validation, `POST /auth/login` and `GET /auth/me`,
    T0.3 error envelope formatting with `X-Correlation-ID`, and strict
    distinction between `401 Unauthorized` and `403 Forbidden` across
    `CUSTOMER`, `SUPPORT_AGENT`, and `ADMIN`.
"""

from __future__ import annotations

import base64
import json
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Annotated, Any

import pytest
from fastapi import Depends
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError

from api.dependencies import AuthenticatedUser, require_roles
from api.main import create_app
from core.config import Settings
from core.context import CORRELATION_ID_HEADER
from domain.entities import UserRole
from infrastructure.db.models import User
from infrastructure.db.seed import DEFAULT_SEED_USERS, hash_password, seed_database
from infrastructure.db.session import get_db_session
from infrastructure.security.auth import (
    ExpiredTokenError,
    InvalidTokenError,
    create_access_token,
    decode_access_token,
    verify_password,
)

_SEED_PASSWORD = "SeedTestPassword!2026"


class _ScalarResult:
    """Minimal stand-in for SQLAlchemy's `Result.scalar_one_or_none()`."""

    def __init__(self, value: Any) -> None:
        self._value = value

    def scalar_one_or_none(self) -> Any:
        return self._value


class _FakeAuthSession:
    """In-memory fake SQLAlchemy session supporting `User.email` lookups."""

    def __init__(self, *, fail_flush_integrity: bool = False) -> None:
        self.users_by_email: dict[str, User] = {}
        self.pending: list[Any] = []
        self.fail_flush_integrity = fail_flush_integrity

    def execute(self, statement: Any) -> _ScalarResult:
        params = statement.compile().params
        key = next(iter(params.values()))
        entity = statement.column_descriptions[0]["entity"]
        if entity is User:
            return _ScalarResult(self.users_by_email.get(key))
        return _ScalarResult(None)

    @contextmanager
    def begin_nested(self) -> Any:
        snapshot = dict(self.users_by_email)
        try:
            yield
        except Exception:
            self.users_by_email = snapshot
            self.pending.clear()
            raise

    def add(self, obj: Any) -> None:
        self.pending.append(obj)

    def flush(self) -> None:
        if self.fail_flush_integrity:
            raise IntegrityError("INSERT INTO users ...", {}, Exception("unique violation"))
        self._persist()

    def commit(self) -> None:
        self._persist()

    def refresh(self, obj: Any) -> None:
        if isinstance(obj, User) and getattr(obj, "created_at", None) is None:
            obj.created_at = datetime.now(tz=UTC)

    def rollback(self) -> None:
        self.pending.clear()

    def close(self) -> None:
        pass

    def _persist(self) -> None:
        for obj in self.pending:
            if isinstance(obj, User):
                if getattr(obj, "created_at", None) is None:
                    obj.created_at = datetime.now(tz=UTC)
                self.users_by_email[obj.email] = obj
        self.pending.clear()


def _build_seeded_session() -> _FakeAuthSession:
    session = _FakeAuthSession()
    seed_database(session, password=_SEED_PASSWORD)  # type: ignore[arg-type]
    return session


def _build_test_client(session: _FakeAuthSession) -> TestClient:
    """Build a FastAPI TestClient wired to an in-memory DB session and RBAC probes."""
    app = create_app()

    def _override_db():
        yield session

    app.dependency_overrides[get_db_session] = _override_db

    @app.get("/_probe/customer-or-admin")
    def _probe_customer_or_admin(
        user: Annotated[
            AuthenticatedUser,
            Depends(require_roles(UserRole.CUSTOMER, UserRole.ADMIN)),
        ],
    ) -> dict[str, str]:
        return {"user_id": str(user.id), "role": user.role.value}

    @app.get("/_probe/agent-or-admin")
    def _probe_agent_or_admin(
        user: Annotated[
            AuthenticatedUser,
            Depends(require_roles(UserRole.SUPPORT_AGENT, UserRole.ADMIN)),
        ],
    ) -> dict[str, str]:
        return {"user_id": str(user.id), "role": user.role.value}

    @app.get("/_probe/admin-only")
    def _probe_admin_only(
        user: Annotated[AuthenticatedUser, Depends(require_roles(UserRole.ADMIN))],
    ) -> dict[str, str]:
        return {"user_id": str(user.id), "role": user.role.value}

    return TestClient(app)


def _assert_error_envelope(
    response: Any,
    *,
    expected_status: int,
    expected_code: str,
    correlation_id: str | None = None,
) -> dict[str, Any]:
    assert response.status_code == expected_status
    header_id = response.headers.get(CORRELATION_ID_HEADER)
    assert header_id
    if correlation_id is not None:
        assert header_id == correlation_id

    body = response.json()
    assert "error" in body
    err = body["error"]
    assert err["code"] == expected_code
    assert err["request_id"] == header_id
    assert isinstance(err["message"], str) and err["message"]
    return err


def test_password_verify_matches_seeded_scrypt_hash() -> None:
    """`verify_password` must accept matching scrypt hashes and reject mismatches."""
    stored = hash_password(_SEED_PASSWORD)
    assert verify_password(_SEED_PASSWORD, stored) is True
    assert verify_password("wrong-password", stored) is False
    assert verify_password("", stored) is False
    assert verify_password(_SEED_PASSWORD, "") is False
    assert verify_password(_SEED_PASSWORD, "not-a-valid-hash") is False


def test_jwt_create_and_decode_roundtrip() -> None:
    """Issued JWT must contain `sub`, `role`, `iat`, `exp` and decode cleanly."""
    uid = uuid.uuid4()
    now = 1_700_000_000
    token, expires_in = create_access_token(
        user_id=uid,
        role=UserRole.SUPPORT_AGENT,
        expires_in_seconds=900,
        now=now,
    )

    assert expires_in == 900
    decoded = decode_access_token(token, now=now + 10)
    assert decoded.user_id == uid
    assert decoded.role == UserRole.SUPPORT_AGENT
    assert decoded.iat == now
    assert decoded.exp == now + 900


def test_jwt_decode_rejects_expired_tampered_wrong_secret_and_none_alg() -> None:
    """Decoder must reject expired, tampered, wrong-secret, and `alg=none` tokens."""
    uid = uuid.uuid4()
    now = int(time.time())

    expired_token, _ = create_access_token(
        user_id=uid,
        role=UserRole.CUSTOMER,
        expires_in_seconds=10,
        now=now - 60,
    )
    with pytest.raises(ExpiredTokenError):
        decode_access_token(expired_token, now=now)

    valid_token, _ = create_access_token(
        user_id=uid,
        role=UserRole.CUSTOMER,
        expires_in_seconds=600,
        now=now,
    )
    header_b64, payload_b64, sig_b64 = valid_token.split(".")

    # Tampered payload (privilege escalation attempt to ADMIN).
    forged_payload = base64.urlsafe_b64encode(
        json.dumps(
            {
                "sub": str(uid),
                "role": UserRole.ADMIN.value,
                "iat": now,
                "exp": now + 600,
            }
        ).encode("utf-8")
    ).rstrip(b"=").decode("ascii")
    with pytest.raises(InvalidTokenError):
        decode_access_token(f"{header_b64}.{forged_payload}.{sig_b64}", now=now)

    # Wrong signing secret.
    other_settings = Settings(jwt_secret_key="different-secret-key-at-least-32-chars")
    with pytest.raises(InvalidTokenError):
        decode_access_token(valid_token, settings=other_settings, now=now)

    # `alg: "none"` downgrade attempt.
    none_header = base64.urlsafe_b64encode(
        json.dumps({"alg": "none", "typ": "JWT"}).encode("utf-8")
    ).rstrip(b"=").decode("ascii")
    with pytest.raises(InvalidTokenError):
        decode_access_token(f"{none_header}.{payload_b64}.{sig_b64}", now=now)

    # Malformed token shapes.
    for bad in ("", "not-a-jwt", "a.b", "a.b.c.d", "!!!.@@@.###"):
        with pytest.raises(InvalidTokenError):
            decode_access_token(bad, now=now)


def test_require_roles_rejects_empty_role_list() -> None:
    """`require_roles()` must fail fast when given zero permitted roles."""
    with pytest.raises(ValueError, match="at least one allowed role"):
        require_roles()


@pytest.mark.parametrize(
    ("email", "expected_role"),
    [(spec.email, spec.role) for spec in DEFAULT_SEED_USERS],
)
def test_login_succeeds_for_all_seeded_roles(
    email: str,
    expected_role: UserRole,
) -> None:
    """All seeded CUSTOMER, SUPPORT_AGENT, and ADMIN accounts can log in."""
    session = _build_seeded_session()
    client = _build_test_client(session)

    # Verify case-insensitive email matching as well.
    response = client.post(
        "/auth/login",
        json={"email": email.upper(), "password": _SEED_PASSWORD},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] > 0
    assert body["role"] == expected_role.value
    assert body["access_token"]
    assert _SEED_PASSWORD not in response.text

    me_response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {body['access_token']}"},
    )
    assert me_response.status_code == 200
    assert me_response.json() == {
        "user_id": body["user_id"],
        "role": expected_role.value,
    }


def test_login_returns_401_envelope_for_bad_password_and_unknown_user() -> None:
    """Invalid credentials must return `401` using the T0.3 error envelope."""
    session = _build_seeded_session()
    client = _build_test_client(session)

    bad_pw = client.post(
        "/auth/login",
        json={"email": "admin@example.com", "password": "wrong-password"},
        headers={CORRELATION_ID_HEADER: "req-bad-pw-123"},
    )
    err_pw = _assert_error_envelope(
        bad_pw,
        expected_status=401,
        expected_code="UNAUTHORIZED",
        correlation_id="req-bad-pw-123",
    )
    assert bad_pw.headers.get("WWW-Authenticate") == "Bearer"

    unknown = client.post(
        "/auth/login",
        json={"email": "nobody@example.com", "password": _SEED_PASSWORD},
        headers={CORRELATION_ID_HEADER: "req-unknown-456"},
    )
    err_unknown = _assert_error_envelope(
        unknown,
        expected_status=401,
        expected_code="UNAUTHORIZED",
        correlation_id="req-unknown-456",
    )
    assert unknown.headers.get("WWW-Authenticate") == "Bearer"

    # Generic message avoids account enumeration.
    assert err_pw["message"] == err_unknown["message"]


def test_protected_endpoint_returns_401_for_missing_malformed_or_expired_tokens() -> None:
    """Missing, non-Bearer, malformed, and expired tokens must return `401`."""
    session = _build_seeded_session()
    client = _build_test_client(session)

    expired_token, _ = create_access_token(
        user_id=uuid.uuid4(),
        role=UserRole.CUSTOMER,
        expires_in_seconds=5,
        now=int(time.time()) - 120,
    )

    cases: list[tuple[str, dict[str, str]]] = [
        ("missing", {}),
        ("non-bearer", {"Authorization": "Basic dXNlcjpwYXNz"}),
        ("malformed", {"Authorization": "Bearer not-a-valid-jwt"}),
        ("expired", {"Authorization": f"Bearer {expired_token}"}),
    ]

    for label, headers in cases:
        req_id = f"req-401-{label}"
        merged_headers = {**headers, CORRELATION_ID_HEADER: req_id}
        response = client.get("/auth/me", headers=merged_headers)
        _assert_error_envelope(
            response,
            expected_status=401,
            expected_code="UNAUTHORIZED",
            correlation_id=req_id,
        )
        assert response.headers.get("WWW-Authenticate") == "Bearer"


@pytest.mark.parametrize(
    ("email", "path", "expected_status"),
    [
        ("customer_a@example.com", "/_probe/customer-or-admin", 200),
        ("customer_a@example.com", "/_probe/agent-or-admin", 403),
        ("customer_a@example.com", "/_probe/admin-only", 403),
        ("agent@example.com", "/_probe/customer-or-admin", 403),
        ("agent@example.com", "/_probe/agent-or-admin", 200),
        ("agent@example.com", "/_probe/admin-only", 403),
        ("admin@example.com", "/_probe/customer-or-admin", 200),
        ("admin@example.com", "/_probe/agent-or-admin", 200),
        ("admin@example.com", "/_probe/admin-only", 200),
    ],
)
def test_rbac_matrix_returns_200_for_allowed_and_403_for_disallowed_roles(
    email: str,
    path: str,
    expected_status: int,
) -> None:
    """Role checks must return `200` when allowed and `403` (not `401`) when denied."""
    session = _build_seeded_session()
    client = _build_test_client(session)

    login_response = client.post(
        "/auth/login",
        json={"email": email, "password": _SEED_PASSWORD},
    )
    assert login_response.status_code == 200
    token = login_response.json()["access_token"]

    req_id = f"req-rbac-{expected_status}"
    response = client.get(
        path,
        headers={
            "Authorization": f"Bearer {token}",
            CORRELATION_ID_HEADER: req_id,
        },
    )
    if expected_status == 200:
        assert response.status_code == 200
        assert response.headers.get(CORRELATION_ID_HEADER) == req_id
    else:
        _assert_error_envelope(
            response,
            expected_status=403,
            expected_code="FORBIDDEN",
            correlation_id=req_id,
        )


def test_register_creates_customer_omits_hash_and_allows_login() -> None:
    """`POST /auth/register` creates a CUSTOMER, omits secrets, and enables login."""
    session = _build_seeded_session()
    client = _build_test_client(session)
    password = "NewCustomerPass!2026"

    reg_response = client.post(
        "/auth/register",
        json={"email": "  New.Customer@Example.COM  ", "password": password},
        headers={CORRELATION_ID_HEADER: "req-register-ok"},
    )
    assert reg_response.status_code == 201
    assert reg_response.headers.get(CORRELATION_ID_HEADER) == "req-register-ok"
    reg_body = reg_response.json()
    assert reg_body["email"] == "new.customer@example.com"
    assert reg_body["role"] == UserRole.CUSTOMER.value
    assert reg_body["id"]
    assert reg_body["created_at"]
    assert "password_hash" not in reg_body
    assert password not in reg_response.text

    stored_user = session.users_by_email["new.customer@example.com"]
    assert stored_user.role == UserRole.CUSTOMER
    assert stored_user.password_hash != password
    assert verify_password(password, stored_user.password_hash) is True

    login_response = client.post(
        "/auth/login",
        json={"email": "new.customer@example.com", "password": password},
    )
    assert login_response.status_code == 200
    token = login_response.json()["access_token"]

    me_response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert me_response.status_code == 200
    assert me_response.json() == {
        "user_id": reg_body["id"],
        "role": UserRole.CUSTOMER.value,
    }

    # Newly registered CUSTOMER must still get 403 on privileged routes.
    for path in ("/_probe/agent-or-admin", "/_probe/admin-only", "/admin/metrics"):
        forbidden = client.get(
            path,
            headers={
                "Authorization": f"Bearer {token}",
                CORRELATION_ID_HEADER: "req-register-rbac",
            },
        )
        _assert_error_envelope(
            forbidden,
            expected_status=403,
            expected_code="FORBIDDEN",
            correlation_id="req-register-rbac",
        )


def test_register_duplicate_email_returns_409_error_envelope() -> None:
    """Duplicate email (case-insensitive) returns `409 Conflict` with T0.3 envelope."""
    session = _build_seeded_session()
    client = _build_test_client(session)

    response = client.post(
        "/auth/register",
        json={"email": "  CUSTOMER_A@EXAMPLE.COM ", "password": "ValidPassword!2026"},
        headers={CORRELATION_ID_HEADER: "req-dup-409"},
    )
    _assert_error_envelope(
        response,
        expected_status=409,
        expected_code="CONFLICT",
        correlation_id="req-dup-409",
    )


def test_register_unique_constraint_race_returns_409_error_envelope() -> None:
    """Concurrent insert hitting DB unique constraint returns `409 Conflict`."""
    session = _FakeAuthSession(fail_flush_integrity=True)
    client = _build_test_client(session)

    response = client.post(
        "/auth/register",
        json={"email": "race@example.com", "password": "ValidPassword!2026"},
        headers={CORRELATION_ID_HEADER: "req-race-409"},
    )
    _assert_error_envelope(
        response,
        expected_status=409,
        expected_code="CONFLICT",
        correlation_id="req-race-409",
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"email": "not-an-email", "password": "ValidPassword!2026"},
        {"email": "missing-domain@", "password": "ValidPassword!2026"},
        {"email": "   ", "password": "ValidPassword!2026"},
        {"email": "valid@example.com", "password": ""},
        {"email": "valid@example.com", "password": "short"},
        {"email": "valid@example.com", "password": "        "},
        {"email": "evil@example.com", "password": "ValidPassword!2026", "role": "ADMIN"},
    ],
)
def test_register_rejects_invalid_or_role_escalation_payloads(
    payload: dict[str, Any],
) -> None:
    """Invalid email/password and `role` injection attempts return `422` envelope."""
    session = _build_seeded_session()
    client = _build_test_client(session)

    response = client.post(
        "/auth/register",
        json=payload,
        headers={CORRELATION_ID_HEADER: "req-reg-422"},
    )
    _assert_error_envelope(
        response,
        expected_status=422,
        expected_code="VALIDATION_ERROR",
        correlation_id="req-reg-422",
    )


def test_docs_and_openapi_remain_accessible_without_auth() -> None:
    """Swagger UI (`/docs`) and OpenAPI schema must remain public."""
    app = create_app()
    client = TestClient(app)

    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json")
    assert schema.status_code == 200
    paths = schema.json()["paths"]
    assert "/health" in paths
    assert "/auth/register" in paths
    assert "/auth/login" in paths
    assert "/auth/me" in paths
