"""Unit tests for T0.3 correlation middleware, JSON logging, error envelope, and rate limit hook.

Purpose:
    Verify:
    - Generated, echoed, and sanitized `X-Correlation-ID` headers on `200` and error responses.
    - Standard `ErrorEnvelope` JSON structure on `404`, `422`, `429`, and unhandled `500`
      with zero stack-trace or secret leakage.
    - Single-line structured JSON logs written to `stdout` with `request_id`, `ticket_id`,
      `status_code`, `latency_ms`, and masked sensitive keys (`Authorization`, tokens, secrets).
    - Default `REDIS_ENABLED=false` returns `NoOpRateLimiter` and keeps `/health` unaffected.
    - OpenAPI docs (`/docs` and `/openapi.json`) load cleanly.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import uuid

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.middleware.rate_limit import (
    NoOpRateLimiter,
    RateLimitDecision,
    RedisRateLimiter,
    build_rate_limiter,
)
from api.routers import health as health_router
from core.config import Settings
from core.context import CORRELATION_ID_HEADER, sanitize_or_generate_request_id, set_ticket_id
from core.logging import REDACTED_PLACEHOLDER, get_logger, redact_log_payload, register_log_redactor


def _parse_json_lines(raw_stdout: str) -> list[dict]:
    """Parse non-empty single-line JSON log records from captured stdout."""
    records: list[dict] = []
    for line in raw_stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("{") and line.endswith("}"):
            records.append(json.loads(line))
    return records


def test_correlation_id_generated_and_logged_on_200(monkeypatch, capsys) -> None:
    """Missing `X-Correlation-ID` must generate UUIDv4, return it, and emit JSON access log."""
    monkeypatch.setattr(health_router, "check_database_health", lambda: True)
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    request_id = response.headers.get(CORRELATION_ID_HEADER)
    assert request_id is not None
    # Valid UUIDv4 generated
    parsed = uuid.UUID(request_id)
    assert parsed.version == 4

    records = _parse_json_lines(capsys.readouterr().out)
    access_logs = [r for r in records if r.get("message") == "request_completed"]
    assert len(access_logs) >= 1
    log = access_logs[-1]
    assert log["request_id"] == request_id
    assert log["method"] == "GET"
    assert log["path"] == "/health"
    assert log["status_code"] == 200
    assert isinstance(log["latency_ms"], int | float)
    assert log["latency_ms"] >= 0
    assert "timestamp" in log
    assert log["level"] == "INFO"


def test_correlation_id_echoed_when_valid(monkeypatch) -> None:
    """Valid incoming `X-Correlation-ID` must be echoed verbatim on response."""
    monkeypatch.setattr(health_router, "check_database_health", lambda: True)
    client = TestClient(create_app())
    incoming = "req-abc_123.45:ok"

    response = client.get("/health", headers={CORRELATION_ID_HEADER: incoming})

    assert response.status_code == 200
    assert response.headers[CORRELATION_ID_HEADER] == incoming


@pytest.mark.parametrize(
    "bad_value",
    [
        "",
        "   ",
        "bad id with spaces",
        "bad\r\nid",
        "a" * 65,
        "<script>alert(1)</script>",
    ],
)
def test_sanitize_or_generate_request_id_replaces_invalid_values(bad_value: str) -> None:
    """Invalid or oversized correlation IDs must be replaced with a fresh UUIDv4."""
    result = sanitize_or_generate_request_id(bad_value)
    assert result != bad_value
    assert uuid.UUID(result).version == 4


def test_404_error_envelope_and_correlation_id() -> None:
    """Unknown routes must return HTTP 404 in the standard error envelope."""
    client = TestClient(create_app())
    incoming = "trace-404-check"

    response = client.get("/does-not-exist", headers={CORRELATION_ID_HEADER: incoming})

    assert response.status_code == 404
    assert response.headers[CORRELATION_ID_HEADER] == incoming
    body = response.json()
    assert "error" in body
    assert body["error"]["code"] == "NOT_FOUND"
    assert body["error"]["request_id"] == incoming
    assert isinstance(body["error"]["message"], str)


def test_422_validation_error_envelope_and_correlation_id() -> None:
    """Invalid request payloads must return 422 in the standard error envelope."""
    app = create_app()

    @app.get("/_test_validate/{item_id}")
    def _validate(item_id: int) -> dict:
        return {"item_id": item_id}

    client = TestClient(app)
    incoming = "trace-422-check"

    response = client.get("/_test_validate/not-an-int", headers={CORRELATION_ID_HEADER: incoming})

    assert response.status_code == 422
    assert response.headers[CORRELATION_ID_HEADER] == incoming
    body = response.json()
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert body["error"]["request_id"] == incoming
    assert isinstance(body["error"]["details"], list)
    assert len(body["error"]["details"]) >= 1
    assert "loc" in body["error"]["details"][0]


def test_500_unhandled_exception_envelope_hides_stack_trace(capsys) -> None:
    """Unhandled exceptions must return a safe 500 envelope with no trace or secret leak."""
    app = create_app()

    @app.get("/_test_boom")
    def _boom() -> dict:
        raise RuntimeError("super-secret-db-password-leak")

    client = TestClient(app, raise_server_exceptions=False)
    incoming = "trace-500-check"

    response = client.get("/_test_boom", headers={CORRELATION_ID_HEADER: incoming})

    assert response.status_code == 500
    assert response.headers[CORRELATION_ID_HEADER] == incoming
    assert "super-secret-db-password-leak" not in response.text
    assert "Traceback" not in response.text
    body = response.json()
    assert body["error"]["code"] == "INTERNAL_SERVER_ERROR"
    assert body["error"]["request_id"] == incoming

    records = _parse_json_lines(capsys.readouterr().out)
    err_logs = [r for r in records if r.get("level") == "ERROR"]
    assert len(err_logs) >= 1
    assert err_logs[0]["request_id"] == incoming
    assert err_logs[0]["exception_type"] == "RuntimeError"
    assert "super-secret-db-password-leak" not in json.dumps(err_logs[0])


def test_json_logger_masks_sensitive_keys_and_supports_redactor_hook(capsys) -> None:
    """Sensitive fields must be masked and custom redactor hook must run on strings."""
    try:
        app = create_app()
        register_log_redactor(lambda text: text.replace("user@example.com", "[EMAIL]"))

        @app.get("/_test_log")
        def _log_endpoint() -> dict:
            token = set_ticket_id("TKT-42")
            try:
                get_logger("test").info(
                    "contacted user@example.com",
                    extra={
                        "extra_fields": {
                            "Authorization": "Bearer super-secret-jwt",
                            "nested": {"password": "my-password", "api_key": "sk-123"},
                        }
                    },
                )
            finally:
                set_ticket_id(None)
                del token
            return {"ok": True}

        client = TestClient(app)
        response = client.get(
            "/_test_log",
            headers={
                CORRELATION_ID_HEADER: "trace-redact-1",
                "Authorization": "Bearer header-secret-jwt",
            },
        )
        assert response.status_code == 200

        raw_out = capsys.readouterr().out
        assert "super-secret-jwt" not in raw_out
        assert "header-secret-jwt" not in raw_out
        assert "my-password" not in raw_out
        assert "sk-123" not in raw_out
        assert "user@example.com" not in raw_out

        records = _parse_json_lines(raw_out)
        custom = [r for r in records if r.get("message") == "contacted [EMAIL]"]
        assert len(custom) == 1
        assert custom[0]["request_id"] == "trace-redact-1"
        assert custom[0]["ticket_id"] == "TKT-42"
        assert custom[0]["Authorization"] == REDACTED_PLACEHOLDER
        assert custom[0]["nested"]["password"] == REDACTED_PLACEHOLDER
        assert custom[0]["nested"]["api_key"] == REDACTED_PLACEHOLDER
    finally:
        register_log_redactor(None)


def test_redact_log_payload_does_not_mutate_input() -> None:
    """`redact_log_payload()` must return a redacted copy without mutating the source dict."""
    source = {"authorization": "Bearer abc", "safe": "hello"}
    result = redact_log_payload(source)
    assert result["authorization"] == REDACTED_PLACEHOLDER
    assert result["safe"] == "hello"
    assert source["authorization"] == "Bearer abc"


def test_default_redis_disabled_uses_noop_rate_limiter() -> None:
    """When `REDIS_ENABLED=false` (default OD-001), builder must return `NoOpRateLimiter`."""
    settings = Settings(_env_file=None)
    assert settings.redis_enabled is False
    limiter = build_rate_limiter(settings)
    assert isinstance(limiter, NoOpRateLimiter)
    decision = asyncio.run(limiter.check("127.0.0.1"))
    assert decision.allowed is True


def test_rate_limiter_returns_429_envelope_and_exempts_health(monkeypatch) -> None:
    """Denied rate-limit decision must return 429 envelope, while `/health` stays exempt."""
    monkeypatch.setattr(health_router, "check_database_health", lambda: True)

    class _DenyLimiter:
        async def check(self, key: str) -> RateLimitDecision:
            return RateLimitDecision(
                allowed=False,
                retry_after_seconds=30,
                reason="rate_limit_exceeded",
            )

    app = create_app(rate_limiter=_DenyLimiter())
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200

    limited_resp = client.get("/missing-route", headers={CORRELATION_ID_HEADER: "trace-429"})
    assert limited_resp.status_code == 429
    assert limited_resp.headers[CORRELATION_ID_HEADER] == "trace-429"
    assert limited_resp.headers["retry-after"] == "30"
    body = limited_resp.json()
    assert body["error"]["code"] == "TOO_MANY_REQUESTS"
    assert body["error"]["request_id"] == "trace-429"


def test_redis_rate_limiter_fails_open_when_unavailable() -> None:
    """When `fail_open=True`, unavailable Redis must log warning and allow request."""
    limiter = RedisRateLimiter(redis_url="redis://127.0.0.1:6399/0", fail_open=True)
    decision = asyncio.run(limiter.check("127.0.0.1"))
    assert decision.allowed is True
    assert decision.reason == "redis_fail_open"


def test_docs_and_openapi_render_cleanly() -> None:
    """Swagger UI (`/docs`) and OpenAPI schema (`/openapi.json`) must load cleanly."""
    client = TestClient(create_app())
    assert client.get("/docs").status_code == 200
    openapi = client.get("/openapi.json")
    assert openapi.status_code == 200
    assert "/health" in openapi.json()["paths"]


@pytest.mark.parametrize(
    "module_name",
    [
        "core.context",
        "core.logging",
        "api.errors",
        "api.middleware",
        "api.middleware.rate_limit",
        "api.middleware.correlation",
    ],
)
def test_t03_modules_import_cleanly(module_name: str) -> None:
    """All new T0.3 modules must import cleanly with zero circular imports."""
    assert importlib.import_module(module_name) is not None
