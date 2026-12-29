"""Unit tests for `T6.1` Admin Metrics (`GET /admin/metrics` & `AdminMetricsService`).

Purpose:
    Verify RBAC enforcement (`401` unauthenticated, `403` `CUSTOMER` /
    `SUPPORT_AGENT`), filter validation (`since > until`, blank labels),
    SQLAlchemy PostgreSQL compilation of all `get_full_metrics` queries,
    pinned `OD-003` model metadata enrichment, `X-Correlation-ID`
    propagation, and zero raw PII/secret leakage in responses and logs.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.dialects import postgresql

from api.main import create_app
from application.metrics import AdminMetricsService
from core.config import Settings
from core.context import CORRELATION_ID_HEADER
from domain.entities import ApprovalStatus, TicketStatus, ToolCallStatus, UserRole
from infrastructure.db.repositories import AdminMetricsRepository
from infrastructure.db.session import get_db_session
from infrastructure.security.auth import create_access_token


def _compile_pg(stmt: object) -> str:
    """Compile a SQLAlchemy statement under the PostgreSQL dialect."""
    return str(stmt.compile(dialect=postgresql.dialect()))  # type: ignore[attr-defined]


def _auth_header(role: UserRole, user_id: uuid.UUID | None = None) -> dict[str, str]:
    """Generate a valid Bearer JWT header for the requested role."""
    token, _ = create_access_token(user_id=user_id or uuid.uuid4(), role=role)
    return {"Authorization": f"Bearer {token}"}


def _stub_full_metrics() -> dict[str, object]:
    """Return a valid stub payload matching `AdminMetricsRepository.get_full_metrics()`."""
    return {
        "tickets_by_status": {status.value: 0 for status in TicketStatus},
        "resolution": {
            "total_tickets": 0,
            "resolved_count": 0,
            "escalated_count": 0,
            "manual_triage_count": 0,
            "avg_resolution_seconds": None,
            "p50_resolution_seconds": None,
            "p95_resolution_seconds": None,
        },
        "approvals": {
            "PENDING": 0,
            "APPROVED": 0,
            "REJECTED": 0,
            "approved_as_is_count": 0,
            "approved_with_edit_count": 0,
            "redraft_requested_count": 0,
            "rejected_count": 0,
            "rejection_rate": 0.0,
            "edit_rate": 0.0,
        },
        "classifications": {
            "total_classifications": 0,
            "fallback_count": 0,
            "fallback_rate": 0.0,
        },
        "llm_telemetry": {
            "latency_ms": {
                "sample_count": 0,
                "avg_ms": None,
                "min_ms": None,
                "max_ms": None,
                "p50_ms": None,
                "p95_ms": None,
            },
            "timeout_count": 0,
            "rate_limit_429_count": 0,
            "circuit_open_count": 0,
            "fallback_count": 0,
        },
        "tool_calls": {status.value: 0 for status in ToolCallStatus},
        "rag_coverage": {
            "total_drafts": 0,
            "ok_count": 0,
            "insufficient_context_count": 0,
            "cited_draft_count": 0,
            "citation_coverage_rate": 0.0,
            "insufficient_context_rate": 0.0,
            "avg_cited_chunks": 0.0,
        },
    }


def _make_client() -> TestClient:
    """Create a FastAPI `TestClient` with a mocked DB session."""
    app = create_app()
    fake_session = MagicMock()

    def _override_session():
        yield fake_session

    app.dependency_overrides[get_db_session] = _override_session
    return TestClient(app)


def test_admin_metrics_rbac_returns_401_and_403() -> None:
    """Enforce `401` on missing/invalid JWT and `403` for non-`ADMIN` roles."""
    client = _make_client()

    # Missing token -> 401 with T0.3 error envelope
    r_missing = client.get("/admin/metrics")
    assert r_missing.status_code == 401
    assert "error" in r_missing.json()
    assert r_missing.headers.get(CORRELATION_ID_HEADER)

    # Malformed token -> 401
    r_bad = client.get("/admin/metrics", headers={"Authorization": "Bearer invalid.jwt"})
    assert r_bad.status_code == 401
    assert "error" in r_bad.json()

    # CUSTOMER -> 403
    r_cust = client.get("/admin/metrics", headers=_auth_header(UserRole.CUSTOMER))
    assert r_cust.status_code == 403
    assert "error" in r_cust.json()

    # SUPPORT_AGENT -> 403
    r_agent = client.get("/admin/metrics", headers=_auth_header(UserRole.SUPPORT_AGENT))
    assert r_agent.status_code == 403
    assert "error" in r_agent.json()


def test_admin_metrics_service_validates_window_and_enriches_od003() -> None:
    """Validate `since <= until`, blank labels, and pinned `OD-003` config metadata."""
    repo = MagicMock()
    repo.get_full_metrics.return_value = _stub_full_metrics()
    settings = Settings(
        llm_provider="mock",
        embedding_provider="mock",
        llm_mock_model="gemini-3.5-flash-lite",
        embedding_mock_model="gemini-embedding-2",
        embedding_dimensions=384,
    )
    service = AdminMetricsService(metrics_repo=repo, settings=settings)

    now = datetime.now(UTC)
    with pytest.raises(ValueError, match="since"):
        service.get_metrics(
            request_id="req-bad-window",
            since=now,
            until=now - timedelta(hours=1),
        )

    with pytest.raises(ValueError, match="prompt_version"):
        service.get_metrics(request_id="req-blank-prompt", prompt_version="   ")

    with pytest.raises(ValueError, match="doc_version"):
        service.get_metrics(request_id="req-blank-doc", doc_version="   ")

    result = service.get_metrics(
        request_id="req-ok-123",
        actor_id=uuid.uuid4(),
        since=now - timedelta(days=1),
        until=now,
        prompt_version=" v1 ",
        doc_version=" v3 ",
    )
    assert result["request_id"] == "req-ok-123"
    assert result["filters"]["prompt_version"] == "v1"
    assert result["filters"]["doc_version"] == "v3"
    assert result["llm_telemetry"]["llm_model"] == "gemini-3.5-flash-lite"
    assert result["llm_telemetry"]["embedding_model"] == "gemini-embedding-2"
    assert result["llm_telemetry"]["embedding_dimensions"] == 384


def test_admin_metrics_endpoint_rejects_inverted_window_with_400() -> None:
    """Return HTTP `400` via T0.3 error envelope when `since > until`."""
    client = _make_client()
    now = datetime.now(UTC)
    resp = client.get(
        "/admin/metrics",
        headers=_auth_header(UserRole.ADMIN),
        params={
            "since": now.isoformat(),
            "until": (now - timedelta(hours=2)).isoformat(),
        },
    )
    assert resp.status_code == 400
    assert "error" in resp.json()


def test_admin_metrics_repository_full_queries_compile_under_postgres() -> None:
    """Every parameterized query in `get_full_metrics()` compiles cleanly under PostgreSQL."""
    session = MagicMock()

    r_res = MagicMock()
    r_res.one.return_value = SimpleNamespace(
        total_tickets=4,
        resolved_count=2,
        escalated_count=1,
        manual_triage_count=1,
        avg_resolution_seconds=90.0,
    )
    r_pct = MagicMock()
    r_pct.one.return_value = SimpleNamespace(
        p50_seconds=80.0,
        p95_seconds=110.0,
    )
    r_app = MagicMock()
    r_app.all.return_value = [
        (ApprovalStatus.PENDING, 1),
        (ApprovalStatus.APPROVED, 2),
        (ApprovalStatus.REJECTED, 1),
    ]
    r_app_audit = MagicMock()
    r_app_audit.one.return_value = SimpleNamespace(
        approved_as_is_count=1,
        approved_with_edit_count=1,
        redraft_requested_count=1,
        rejected_count=1,
    )
    r_cls = MagicMock()
    r_cls.one.return_value = SimpleNamespace(total=4, fallback_count=1)
    r_audit_err = MagicMock()
    r_audit_err.one.return_value = SimpleNamespace(
        timeout_count=1,
        rate_limit_429_count=2,
        circuit_open_count=1,
    )
    r_tool_err = MagicMock()
    r_tool_err.one.return_value = SimpleNamespace(
        timeout_count=0,
        rate_limit_429_count=1,
        circuit_open_count=0,
    )
    r_lat = MagicMock()
    r_lat.one.return_value = SimpleNamespace(
        sample_count=3,
        avg_ms=150.0,
        min_ms=100.0,
        max_ms=200.0,
        p50_ms=150.0,
        p95_ms=195.0,
    )
    r_rag = MagicMock()
    r_rag.one.return_value = SimpleNamespace(
        total_drafts=4,
        ok_count=3,
        insufficient_context_count=1,
        avg_cited_chunks=1.5,
    )
    r_cited = MagicMock()
    r_cited.scalar_one.return_value = 3
    r_status = MagicMock()
    r_status.all.return_value = [(TicketStatus.RESOLVED, 2), (TicketStatus.OPEN, 2)]
    r_tools = MagicMock()
    r_tools.all.return_value = [(ToolCallStatus.EXECUTED, 5)]

    session.execute.side_effect = [
        r_res,
        r_pct,
        r_app,
        r_app_audit,
        r_cls,
        r_audit_err,
        r_tool_err,
        r_lat,
        r_rag,
        r_cited,
        r_status,
        r_tools,
    ]

    now = datetime.now(UTC)
    metrics = AdminMetricsRepository(session).get_full_metrics(
        since=now - timedelta(days=7),
        until=now,
        prompt_version="v1",
        doc_version="v3",
    )

    assert metrics["resolution"]["avg_resolution_seconds"] == pytest.approx(90.0)
    assert metrics["resolution"]["p50_resolution_seconds"] == pytest.approx(80.0)
    assert metrics["resolution"]["p95_resolution_seconds"] == pytest.approx(110.0)
    assert metrics["approvals"]["rejection_rate"] == pytest.approx(1 / 3)
    assert metrics["approvals"]["edit_rate"] == pytest.approx(0.5)
    assert metrics["llm_telemetry"]["timeout_count"] == 1
    assert metrics["llm_telemetry"]["rate_limit_429_count"] == 3
    assert metrics["llm_telemetry"]["circuit_open_count"] == 1
    assert metrics["llm_telemetry"]["fallback_count"] == 1
    assert metrics["llm_telemetry"]["latency_ms"]["sample_count"] == 3
    assert metrics["rag_coverage"]["cited_draft_count"] == 3
    assert metrics["rag_coverage"]["citation_coverage_rate"] == pytest.approx(0.75)
    assert metrics["rag_coverage"]["insufficient_context_rate"] == pytest.approx(0.25)

    for call in session.execute.call_args_list:
        sql = _compile_pg(call.args[0])
        assert "SELECT" in sql


def test_admin_metrics_log_redacts_pii_and_omits_secrets(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify logs emitted on `GET /admin/metrics` redact PII and omit bearer tokens."""
    repo = MagicMock()
    repo.get_full_metrics.return_value = _stub_full_metrics()
    app = create_app()
    fake_session = MagicMock()

    def _override_session():
        yield fake_session

    app.dependency_overrides[get_db_session] = _override_session
    client = TestClient(app)

    secret_token, _ = create_access_token(user_id=uuid.uuid4(), role=UserRole.ADMIN)
    raw_email = "leakme@example.com"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            AdminMetricsRepository,
            "get_full_metrics",
            lambda self, **kwargs: _stub_full_metrics(),
        )
        resp = client.get(
            "/admin/metrics",
            headers={
                "Authorization": f"Bearer {secret_token}",
                CORRELATION_ID_HEADER: "corr-pii-check-01",
            },
            params={"prompt_version": f"v1-{raw_email}"},
        )

    assert resp.status_code == 200
    assert resp.json()["request_id"] == "corr-pii-check-01"
    assert secret_token not in resp.text

    out = capsys.readouterr().out
    assert secret_token not in out
    assert raw_email not in out
    # Confirm emitted lines are valid JSON
    for line in out.strip().splitlines():
        json.loads(line)
