"""Integration tests for `T4.1` KB Ingestion & Admin Re-index against live PostgreSQL.

Purpose:
    Exercise the real `POST /admin/kb/reindex` endpoint and `KBIngestionService`
    against the migrated PostgreSQL + `pgvector` schema (always rolling back
    on teardown):
    - Re-ingesting policy `v3` atomically deactivates `v2` (`is_active=false`)
      and persists new `kb_documents` / `kb_chunks` rows with `384`-dim vectors.
    - Re-ingesting `v3` identically replays safely without duplicate audits.
    - Re-ingesting `v3` with different content returns HTTP `409 Conflict`.
    - Mid-swap DB failure rolls back savepoint so `v2` stays `is_active=true`.
    - `401` unauthenticated and `403` for `CUSTOMER` / `SUPPORT_AGENT`.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.main import create_app
from application.kb_ingestion import KB_REINDEXED_ACTION, KBIngestionService
from domain.entities import UserRole
from infrastructure.db.models import (
    EMBEDDING_DIMENSIONS,
    AuditLog,
    KBChunk,
    KBDocument,
    User,
)
from infrastructure.db.repositories import PgVectorEmbeddingsRepository
from infrastructure.db.session import check_database_health, get_db_session, get_engine
from infrastructure.llm.adapters import MockEmbeddingAdapter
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
        headers["X-Correlation-ID"] = correlation_id
    return headers


def test_postgres_kb_reindex_version_swap_audit_and_rbac(db_session: Session) -> None:
    """Verify atomic v2->v3 swap, 384-dim pgvector chunks, audit log, and RBAC."""
    suffix = uuid.uuid4().hex[:8]
    doc_id = f"refund-policy-{suffix}"

    admin = User(
        id=uuid.uuid4(),
        email=f"t41-admin-{suffix}@example.com",
        role=UserRole.ADMIN,
        password_hash=hash_password("AdminPass!123"),
    )
    agent = User(
        id=uuid.uuid4(),
        email=f"t41-agent-{suffix}@example.com",
        role=UserRole.SUPPORT_AGENT,
        password_hash=hash_password("AgentPass!123"),
    )
    customer = User(
        id=uuid.uuid4(),
        email=f"t41-cust-{suffix}@example.com",
        role=UserRole.CUSTOMER,
        password_hash=hash_password("CustPass!123"),
    )
    db_session.add_all([admin, agent, customer])
    db_session.flush()

    # Keep outer transaction rollback-only for clean isolation.
    db_session.commit = db_session.flush  # type: ignore[method-assign]

    app = create_app()
    app.dependency_overrides[get_db_session] = lambda: db_session
    client = TestClient(app)

    v2_payload = {
        "doc_id": doc_id,
        "title": "Refund Policy",
        "doc_version": "v2",
        "category": "refunds",
        "source_type": "markdown",
        "content": "# Refunds v2\nEligible orders may be refunded within 14 days.",
    }
    v3_payload = {
        "doc_id": doc_id,
        "title": "Refund Policy",
        "doc_version": "v3",
        "category": "refunds",
        "source_type": "markdown",
        "content": (
            "# Refunds v3\n"
            + ("Eligible orders may be refunded within 30 days of delivery. " * 12)
        ),
        "chunk_size": 250,
        "chunk_overlap": 40,
    }

    # Unauthenticated -> 401; CUSTOMER / SUPPORT_AGENT -> 403.
    assert client.post("/admin/kb/reindex", json=v2_payload).status_code == 401
    cust_resp = client.post(
        "/admin/kb/reindex",
        json=v2_payload,
        headers=_auth_headers(customer),
    )
    assert cust_resp.status_code == 403
    agent_resp = client.post(
        "/admin/kb/reindex",
        json=v2_payload,
        headers=_auth_headers(agent),
    )
    assert agent_resp.status_code == 403

    # Index v2.
    resp_v2 = client.post(
        "/admin/kb/reindex",
        json=v2_payload,
        headers=_auth_headers(admin, correlation_id=f"req-v2-{suffix}"),
    )
    assert resp_v2.status_code == 200
    body_v2 = resp_v2.json()
    assert body_v2["is_active"] is True
    assert body_v2["deactivated_versions_count"] == 0

    # Index v3 -> atomically deactivates v2.
    resp_v3 = client.post(
        "/admin/kb/reindex",
        json=v3_payload,
        headers=_auth_headers(admin, correlation_id=f"req-v3-{suffix}"),
    )
    assert resp_v3.status_code == 200
    body_v3 = resp_v3.json()
    assert body_v3["is_active"] is True
    assert body_v3["deactivated_versions_count"] == 1
    assert body_v3["chunks_indexed"] >= 2
    assert body_v3["embedding_dimensions"] == EMBEDDING_DIMENSIONS

    # Assert persisted PostgreSQL state.
    v2_doc = db_session.execute(
        select(KBDocument).where(KBDocument.doc_id == doc_id, KBDocument.doc_version == "v2")
    ).scalar_one()
    v3_doc = db_session.execute(
        select(KBDocument).where(KBDocument.doc_id == doc_id, KBDocument.doc_version == "v3")
    ).scalar_one()
    assert v2_doc.is_active is False
    assert v3_doc.is_active is True

    v2_chunks = list(
        db_session.execute(select(KBChunk).where(KBChunk.document_id == v2_doc.id)).scalars().all()
    )
    v3_chunks = list(
        db_session.execute(select(KBChunk).where(KBChunk.document_id == v3_doc.id)).scalars().all()
    )
    assert v2_chunks and all(not c.is_active for c in v2_chunks)
    assert v3_chunks and all(c.is_active for c in v3_chunks)
    assert all(len(c.embedding) == EMBEDDING_DIMENSIONS for c in v3_chunks)

    # Audit log entry recorded with request_id.
    v3_audit = db_session.execute(
        select(AuditLog).where(
            AuditLog.action == KB_REINDEXED_ACTION,
            AuditLog.request_id == f"req-v3-{suffix}",
        )
    ).scalar_one()
    assert v3_audit.actor_id == admin.id
    assert v3_audit.details["doc_id"] == doc_id
    assert v3_audit.details["doc_version"] == "v3"
    assert v3_audit.details["deactivated_versions_count"] == 1

    # Idempotent replay.
    replay = client.post(
        "/admin/kb/reindex",
        json=v3_payload,
        headers=_auth_headers(admin, correlation_id=f"req-v3-replay-{suffix}"),
    )
    assert replay.status_code == 200
    assert replay.json()["replayed"] is True

    # Conflicting content under same version -> 409 Conflict.
    conflict = client.post(
        "/admin/kb/reindex",
        json={**v3_payload, "content": "# Refunds v3\nTampered policy text."},
        headers=_auth_headers(admin, correlation_id=f"req-v3-conflict-{suffix}"),
    )
    assert conflict.status_code == 409


def test_postgres_kb_reindex_rolls_back_on_mid_swap_failure(db_session: Session) -> None:
    """Verify savepoint rollback preserves v2 active state on DB swap failure."""
    suffix = uuid.uuid4().hex[:8]
    doc_id = f"shipping-policy-{suffix}"

    admin = User(
        id=uuid.uuid4(),
        email=f"t41-rb-{suffix}@example.com",
        role=UserRole.ADMIN,
        password_hash=hash_password("AdminPass!123"),
    )
    db_session.add(admin)
    db_session.flush()

    service = KBIngestionService(
        session=db_session,
        embedding_adapter=MockEmbeddingAdapter(),
    )
    v2 = service.reindex(
        doc_id=doc_id,
        title="Shipping Policy",
        doc_version="v2",
        category="shipping",
        content="Standard shipping takes 3-5 business days.",
        actor_id=admin.id,
        request_id=f"req-rb-v2-{suffix}",
        commit=False,
    )

    class _ExplodingVecRepo(PgVectorEmbeddingsRepository):
        def swap_document_version(self, **kwargs):  # type: ignore[override]
            raise RuntimeError("Simulated mid-swap DB failure")

    failing_service = KBIngestionService(
        session=db_session,
        embedding_adapter=MockEmbeddingAdapter(),
        vec_repo=_ExplodingVecRepo(db_session),
    )
    with pytest.raises(RuntimeError, match="Simulated mid-swap DB failure"):
        failing_service.reindex(
            doc_id=doc_id,
            title="Shipping Policy",
            doc_version="v3",
            category="shipping",
            content="Updated shipping policy text.",
            actor_id=admin.id,
            request_id=f"req-rb-v3-{suffix}",
            commit=False,
        )

    db_session.expire_all()
    persisted_v2 = db_session.execute(
        select(KBDocument).where(KBDocument.id == v2.document_id)
    ).scalar_one()
    assert persisted_v2.is_active is True
    v2_chunks = list(
        db_session.execute(select(KBChunk).where(KBChunk.document_id == v2.document_id))
        .scalars()
        .all()
    )
    assert v2_chunks and all(c.is_active for c in v2_chunks)
