"""Unit tests for `GET /health` and database connectivity probe (`T0.2`).

Purpose:
    Verify that `GET /health` reports `200 OK` when PostgreSQL responds,
    reports `503 Service Unavailable` without leaking credentials when the
    database is unreachable, and that `check_database_health()` handles
    connection failures cleanly.
"""

from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from api.main import create_app
from api.routers import health as health_router
from infrastructure.db import session as db_session


def test_health_endpoint_returns_ok_when_db_reachable(monkeypatch) -> None:
    """`GET /health` must return HTTP 200 and `status=ok` when DB probe succeeds."""
    monkeypatch.setattr(health_router, "check_database_health", lambda: True)
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database"] == "ok"
    assert payload["app_name"] == "ai-customer-support-platform"
    assert payload["app_env"] == "local"


def test_health_endpoint_returns_503_when_db_unreachable(monkeypatch) -> None:
    """`GET /health` must return HTTP 503 and leak no secrets when DB is down."""
    monkeypatch.setattr(health_router, "check_database_health", lambda: False)
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 503
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["database"] == "unavailable"
    assert "postgres://" not in response.text
    assert "postgresql+" not in response.text
    assert "password" not in response.text.lower()


def test_check_database_health_returns_false_on_sqlalchemy_error(monkeypatch) -> None:
    """`check_database_health()` must swallow `SQLAlchemyError` and return False."""

    class _FailingEngine:
        def connect(self):
            raise OperationalError("SELECT 1", {}, Exception("secret-password@db:5432"))

    monkeypatch.setattr(db_session, "get_engine", lambda: _FailingEngine())

    assert db_session.check_database_health() is False


def test_openapi_exposes_health_route() -> None:
    """OpenAPI schema should expose `/health` cleanly for Swagger UI (`/docs`)."""
    client = TestClient(create_app())

    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert "/health" in response.json()["paths"]
