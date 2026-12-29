"""Unit tests for `T4.1` KB Ingestion, Chunking & Admin Re-index Endpoint.

Purpose:
    Verify deterministic Markdown chunking, provenance metadata, `384`-dim
    embedding validation, PII scrubbing, idempotent replay vs. `409` conflict,
    atomic version swap with rollback on failure, immutable audit logging, and
    `ADMIN`-only RBAC enforcement (`401` / `403` / `200`) on
    `POST /admin/kb/reindex` without requiring a live PostgreSQL server.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from application.kb_ingestion import (
    KB_REINDEXED_ACTION,
    KBDocumentVersionConflictError,
    KBIngestionService,
    chunk_markdown,
)
from domain.entities import UserRole
from infrastructure.db.models import EMBEDDING_DIMENSIONS, AuditLog, KBChunk, KBDocument
from infrastructure.db.repositories import KBChunkInput
from infrastructure.db.session import get_db_session
from infrastructure.llm.adapters import MockEmbeddingAdapter
from infrastructure.llm.ports import (
    EmbeddingDimensionError,
    EmbeddingRequest,
    EmbeddingResponse,
    LLMTransientError,
)
from infrastructure.security.auth import create_access_token


class _FakeSession:
    """Minimal transactional double simulating `begin_nested()` savepoint rollback."""

    def __init__(self, *, vec_repo: _FakeVecRepo, audit_repo: _FakeAuditRepo) -> None:
        self._vec_repo = vec_repo
        self._audit_repo = audit_repo
        self.committed = 0
        self.rolled_back = 0
        self.added: list[Any] = []

    @contextmanager
    def begin_nested(self) -> Iterator[None]:
        docs_snapshot = {
            k: (v.is_active, dict(v.metadata_)) for k, v in self._vec_repo.docs.items()
        }
        chunks_snapshot = {k: v.is_active for k, v in self._vec_repo.chunks.items()}
        audit_len = len(self._audit_repo.entries)
        try:
            yield
        except Exception:
            for k in list(self._vec_repo.docs):
                if k not in docs_snapshot:
                    del self._vec_repo.docs[k]
                else:
                    is_active, meta = docs_snapshot[k]
                    self._vec_repo.docs[k].is_active = is_active
                    self._vec_repo.docs[k].metadata_ = meta
            for k in list(self._vec_repo.chunks):
                if k not in chunks_snapshot:
                    del self._vec_repo.chunks[k]
                else:
                    self._vec_repo.chunks[k].is_active = chunks_snapshot[k]
            del self._audit_repo.entries[audit_len:]
            raise

    def add(self, obj: Any) -> None:
        if getattr(obj, "id", None) is None:
            obj.id = uuid.uuid4()
        self.added.append(obj)

    def flush(self) -> None:
        pass

    def commit(self) -> None:
        self.committed += 1

    def rollback(self) -> None:
        self.rolled_back += 1


class _FakeVecRepo:
    """In-memory fake of `PgVectorEmbeddingsRepository`."""

    def __init__(self, *, fail_on_swap: bool = False) -> None:
        self.docs: dict[uuid.UUID, KBDocument] = {}
        self.chunks: dict[uuid.UUID, KBChunk] = {}
        self.fail_on_swap = fail_on_swap

    def get_document_by_id_and_version(
        self, *, doc_id: str, doc_version: str
    ) -> KBDocument | None:
        for doc in self.docs.values():
            if doc.doc_id == doc_id and doc.doc_version == doc_version:
                return doc
        return None

    def count_chunks_for_document(self, document_id: uuid.UUID) -> int:
        return sum(1 for c in self.chunks.values() if c.document_id == document_id)

    def deactivate_document_versions(
        self,
        *,
        doc_id: str,
        exclude_version: str | None = None,
        commit: bool = False,
    ) -> int:
        deactivated = 0
        for doc in self.docs.values():
            if (
                doc.doc_id == doc_id
                and doc.is_active
                and (exclude_version is None or doc.doc_version != exclude_version)
            ):
                doc.is_active = False
                deactivated += 1
                for chunk in self.chunks.values():
                    if chunk.document_id == doc.id:
                        chunk.is_active = False
        return deactivated

    def swap_document_version(
        self,
        *,
        doc_id: str,
        title: str,
        doc_version: str,
        chunks: Sequence[KBChunkInput],
        metadata: dict[str, Any] | None = None,
        commit: bool = False,
    ) -> KBDocument:
        if self.fail_on_swap:
            raise RuntimeError("Simulated DB failure mid-swap")

        self.deactivate_document_versions(doc_id=doc_id, exclude_version=doc_version)
        doc = KBDocument(
            id=uuid.uuid4(),
            doc_id=doc_id,
            title=title,
            doc_version=doc_version,
            is_active=True,
            metadata_=dict(metadata or {}),
        )
        self.docs[doc.id] = doc
        for item in chunks:
            chunk = KBChunk(
                id=uuid.uuid4(),
                document_id=doc.id,
                content=item.content,
                embedding=list(item.embedding),
                metadata_=dict(item.metadata),
                is_active=True,
                doc_version=doc_version,
            )
            self.chunks[chunk.id] = chunk
        return doc


class _FakeAuditRepo:
    """In-memory append-only fake of `ImmutableAuditLogRepository`."""

    def __init__(self) -> None:
        self.entries: list[AuditLog] = []

    def append(self, entry: AuditLog, *, commit: bool = False) -> AuditLog:
        if entry.id is None:
            entry.id = uuid.uuid4()
        self.entries.append(entry)
        return entry


class _FakeTicketRepo:
    """In-memory ticket lookup fake returning a pre-existing anchor ticket."""

    def __init__(self, anchor_id: uuid.UUID) -> None:
        self.anchor_id = anchor_id

    def get_by_idempotency_key(self, idempotency_key: str) -> Any:
        return type("_Anchor", (), {"id": self.anchor_id})()


class _CountingMockEmbeddingAdapter(MockEmbeddingAdapter):
    """`MockEmbeddingAdapter` wrapper that counts embed calls."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def embed_response(self, request: EmbeddingRequest) -> EmbeddingResponse:
        self.calls += 1
        return super().embed_response(request)


class _WrongDimEmbeddingAdapter:
    """Stub adapter returning wrong vector lengths to test dimension guard."""

    def embed_response(self, request: EmbeddingRequest) -> EmbeddingResponse:
        return EmbeddingResponse(
            embeddings=[[0.1] * 128 for _ in request.texts],
            provider="broken",
            model="broken-emb",
            dimensions=128,
            latency_ms=1.0,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 128 for _ in texts]


class _FailingEmbeddingAdapter:
    """Stub adapter raising a transient provider error."""

    def embed_response(self, request: EmbeddingRequest) -> EmbeddingResponse:
        raise LLMTransientError("Upstream 503", provider="gemini", model="gemini-embedding-2")

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise LLMTransientError("Upstream 503", provider="gemini", model="gemini-embedding-2")


def _auth_header(role: UserRole, user_id: uuid.UUID | None = None) -> dict[str, str]:
    token, _ = create_access_token(user_id=user_id or uuid.uuid4(), role=role)
    return {"Authorization": f"Bearer {token}"}


def _build_fakes(*, fail_on_swap: bool = False):
    vec_repo = _FakeVecRepo(fail_on_swap=fail_on_swap)
    audit_repo = _FakeAuditRepo()
    anchor_id = uuid.uuid4()
    ticket_repo = _FakeTicketRepo(anchor_id)
    session = _FakeSession(vec_repo=vec_repo, audit_repo=audit_repo)
    return session, vec_repo, audit_repo, ticket_repo, anchor_id


def test_chunk_markdown_deterministic_overlap_and_metadata() -> None:
    """Chunking attaches version/category/section metadata and respects bounds."""
    doc = (
        "# Refund Policy\n\n"
        + ("Customers may request a full refund within 30 days of delivery. " * 12)
        + "\n\n## Exceptions\n\n"
        + ("Digital downloads and gift cards are non-refundable once redeemed. " * 6)
    )
    chunks_a = chunk_markdown(
        doc,
        doc_id="refund-policy",
        doc_version="v3",
        category="refunds",
        title="Refund Policy",
        chunk_size=220,
        chunk_overlap=40,
    )
    chunks_b = chunk_markdown(
        doc,
        doc_id="refund-policy",
        doc_version="v3",
        category="refunds",
        title="Refund Policy",
        chunk_size=220,
        chunk_overlap=40,
    )

    assert len(chunks_a) > 2
    assert [c.content for c in chunks_a] == [c.content for c in chunks_b]
    for idx, chunk in enumerate(chunks_a):
        assert len(chunk.content) <= 220
        assert chunk.chunk_index == idx
        assert chunk.total_chunks == len(chunks_a)
        assert chunk.metadata["doc_id"] == "refund-policy"
        assert chunk.metadata["doc_version"] == "v3"
        assert chunk.metadata["category"] == "refunds"
        assert chunk.metadata["is_active"] is True
        assert chunk.metadata["source_type"] == "markdown"
        assert chunk.metadata["section_heading"] in {"Refund Policy", "Exceptions"}


@pytest.mark.parametrize(
    ("content", "chunk_size", "chunk_overlap"),
    [
        ("   ", 100, 10),
        ("Valid content", 0, 0),
        ("Valid content", 100, -1),
        ("Valid content", 100, 100),
    ],
)
def test_chunk_markdown_validation_errors(
    content: str, chunk_size: int, chunk_overlap: int
) -> None:
    """Reject empty content or invalid chunking window configurations."""
    with pytest.raises(ValueError):
        chunk_markdown(
            content,
            doc_id="doc-1",
            doc_version="v1",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


def test_reindex_v3_deactivates_v2_embeds_384_and_writes_audit_log() -> None:
    """Re-ingesting v3 deactivates v2, writes 384-dim chunks, and audits."""
    session, vec_repo, audit_repo, ticket_repo, anchor_id = _build_fakes()
    adapter = _CountingMockEmbeddingAdapter()
    admin_id = uuid.uuid4()
    service = KBIngestionService(
        session=session,  # type: ignore[arg-type]
        embedding_adapter=adapter,
        vec_repo=vec_repo,  # type: ignore[arg-type]
        audit_repo=audit_repo,  # type: ignore[arg-type]
        ticket_repo=ticket_repo,  # type: ignore[arg-type]
        chunk_size=180,
        chunk_overlap=30,
    )

    v2 = service.reindex(
        doc_id="refund-policy",
        title="Refund Policy",
        doc_version="v2",
        category="refunds",
        content="# Refunds v2\nRefunds are accepted within 14 days of purchase.",
        actor_id=admin_id,
        request_id="req-v2",
    )
    assert v2.is_active is True
    assert v2.deactivated_versions_count == 0
    assert v2.embedding_dimensions == EMBEDDING_DIMENSIONS

    v3 = service.reindex(
        doc_id="refund-policy",
        title="Refund Policy",
        doc_version="v3",
        category="refunds",
        content=(
            "# Refunds v3\nContact support@example.com or +91 98765 43210. "
            "Refunds are accepted within 30 days of delivery."
        ),
        actor_id=admin_id,
        request_id="req-v3",
    )
    assert v3.is_active is True
    assert v3.deactivated_versions_count == 1
    assert v3.replayed is False
    assert v3.audit_log_id is not None

    # Verify v2 doc and chunks are deactivated while v3 rows are active with 384 dims.
    v2_doc = vec_repo.docs[v2.document_id]
    v3_doc = vec_repo.docs[v3.document_id]
    assert v2_doc.is_active is False
    assert v3_doc.is_active is True

    v2_chunks = [c for c in vec_repo.chunks.values() if c.document_id == v2.document_id]
    v3_chunks = [c for c in vec_repo.chunks.values() if c.document_id == v3.document_id]
    assert all(not c.is_active for c in v2_chunks)
    assert all(c.is_active for c in v3_chunks)
    assert all(len(c.embedding) == 384 for c in v3_chunks)
    # PII scrubbed before storage.
    assert all("support@example.com" not in c.content for c in v3_chunks)
    assert all("98765 43210" not in c.content for c in v3_chunks)

    # Audit log entries recorded with request_id correlation.
    assert len(audit_repo.entries) == 2
    assert audit_repo.entries[1].action == KB_REINDEXED_ACTION
    assert audit_repo.entries[1].request_id == "req-v3"
    assert audit_repo.entries[1].actor_id == admin_id
    assert audit_repo.entries[1].ticket_id == anchor_id
    assert audit_repo.entries[1].details["deactivated_versions_count"] == 1

    # Identical replay does not re-embed or duplicate audit logs.
    calls_before = adapter.calls
    replay = service.reindex(
        doc_id="refund-policy",
        title="Refund Policy",
        doc_version="v3",
        category="refunds",
        content=(
            "# Refunds v3\nContact support@example.com or +91 98765 43210. "
            "Refunds are accepted within 30 days of delivery."
        ),
        actor_id=admin_id,
        request_id="req-v3-replay",
    )
    assert replay.replayed is True
    assert replay.document_id == v3.document_id
    assert adapter.calls == calls_before
    assert len(audit_repo.entries) == 2

    # Conflicting content under same (doc_id, doc_version) raises conflict error.
    with pytest.raises(KBDocumentVersionConflictError):
        service.reindex(
            doc_id="refund-policy",
            title="Refund Policy",
            doc_version="v3",
            category="refunds",
            content="# Refunds v3\nCompletely different policy text.",
            actor_id=admin_id,
            request_id="req-v3-conflict",
        )


def test_reindex_rolls_back_on_embedding_dimension_provider_or_db_failure() -> None:
    """Failures during embedding or DB swap leave prior active version intact."""
    session, vec_repo, audit_repo, ticket_repo, _ = _build_fakes()
    admin_id = uuid.uuid4()

    ok_service = KBIngestionService(
        session=session,  # type: ignore[arg-type]
        embedding_adapter=MockEmbeddingAdapter(),
        vec_repo=vec_repo,  # type: ignore[arg-type]
        audit_repo=audit_repo,  # type: ignore[arg-type]
        ticket_repo=ticket_repo,  # type: ignore[arg-type]
    )
    v2 = ok_service.reindex(
        doc_id="shipping-policy",
        title="Shipping Policy",
        doc_version="v2",
        category="shipping",
        content="Standard shipping takes 3-5 business days.",
        actor_id=admin_id,
        request_id="req-ship-v2",
    )

    # 1. Wrong embedding dimensions -> EmbeddingDimensionError, v2 untouched.
    bad_dim_service = KBIngestionService(
        session=session,  # type: ignore[arg-type]
        embedding_adapter=_WrongDimEmbeddingAdapter(),  # type: ignore[arg-type]
        vec_repo=vec_repo,  # type: ignore[arg-type]
        audit_repo=audit_repo,  # type: ignore[arg-type]
        ticket_repo=ticket_repo,  # type: ignore[arg-type]
    )
    with pytest.raises(EmbeddingDimensionError):
        bad_dim_service.reindex(
            doc_id="shipping-policy",
            title="Shipping Policy",
            doc_version="v3",
            content="Updated shipping policy.",
            actor_id=admin_id,
            request_id="req-ship-bad-dim",
        )
    assert vec_repo.docs[v2.document_id].is_active is True
    assert len(audit_repo.entries) == 1

    # 2. Provider transient error -> LLMTransientError, v2 untouched.
    failing_emb_service = KBIngestionService(
        session=session,  # type: ignore[arg-type]
        embedding_adapter=_FailingEmbeddingAdapter(),  # type: ignore[arg-type]
        vec_repo=vec_repo,  # type: ignore[arg-type]
        audit_repo=audit_repo,  # type: ignore[arg-type]
        ticket_repo=ticket_repo,  # type: ignore[arg-type]
    )
    with pytest.raises(LLMTransientError):
        failing_emb_service.reindex(
            doc_id="shipping-policy",
            title="Shipping Policy",
            doc_version="v3",
            content="Updated shipping policy.",
            actor_id=admin_id,
            request_id="req-ship-503",
        )
    assert vec_repo.docs[v2.document_id].is_active is True
    assert len(audit_repo.entries) == 1

    # 3. DB error mid-swap -> savepoint rollback leaves v2 active and zero extra audits.
    vec_repo.fail_on_swap = True
    with pytest.raises(RuntimeError, match="Simulated DB failure"):
        ok_service.reindex(
            doc_id="shipping-policy",
            title="Shipping Policy",
            doc_version="v3",
            content="Updated shipping policy.",
            actor_id=admin_id,
            request_id="req-ship-db-fail",
        )
    assert vec_repo.docs[v2.document_id].is_active is True
    assert all(
        c.is_active for c in vec_repo.chunks.values() if c.document_id == v2.document_id
    )
    assert len(audit_repo.entries) == 1
    assert session.rolled_back == 1


def test_admin_kb_reindex_rbac_and_error_envelopes(monkeypatch: pytest.MonkeyPatch) -> None:
    """`POST /admin/kb/reindex` enforces 401 unauthenticated, 403 non-admin, 200 admin."""
    session, vec_repo, audit_repo, ticket_repo, _ = _build_fakes()

    def _fake_service(_session: Any) -> KBIngestionService:
        return KBIngestionService(
            session=session,  # type: ignore[arg-type]
            embedding_adapter=MockEmbeddingAdapter(),
            vec_repo=vec_repo,  # type: ignore[arg-type]
            audit_repo=audit_repo,  # type: ignore[arg-type]
            ticket_repo=ticket_repo,  # type: ignore[arg-type]
        )

    monkeypatch.setattr("api.routers.admin._build_kb_ingestion_service", _fake_service)
    app = create_app()
    app.dependency_overrides[get_db_session] = lambda: session
    client = TestClient(app)

    payload = {
        "doc_id": "returns-policy",
        "title": "Returns Policy",
        "doc_version": "v1",
        "category": "returns",
        "source_type": "markdown",
        "content": "# Returns\nItems may be returned unused within 15 days.",
    }

    # 1. Missing token -> 401 Unauthorized.
    unauth = client.post("/admin/kb/reindex", json=payload)
    assert unauth.status_code == 401
    assert unauth.json()["error"]["code"] == "UNAUTHORIZED"

    # 2. Invalid token -> 401 Unauthorized.
    bad_token = client.post(
        "/admin/kb/reindex",
        json=payload,
        headers={"Authorization": "Bearer not-a-real-jwt"},
    )
    assert bad_token.status_code == 401

    # 3. CUSTOMER -> 403 Forbidden.
    cust_resp = client.post(
        "/admin/kb/reindex",
        json=payload,
        headers=_auth_header(UserRole.CUSTOMER),
    )
    assert cust_resp.status_code == 403
    assert cust_resp.json()["error"]["code"] == "FORBIDDEN"

    # 4. SUPPORT_AGENT -> 403 Forbidden.
    agent_resp = client.post(
        "/admin/kb/reindex",
        json=payload,
        headers=_auth_header(UserRole.SUPPORT_AGENT),
    )
    assert agent_resp.status_code == 403
    assert agent_resp.json()["error"]["code"] == "FORBIDDEN"

    # 5. ADMIN -> 200 OK.
    admin_resp = client.post(
        "/admin/kb/reindex",
        json=payload,
        headers={**_auth_header(UserRole.ADMIN), "X-Correlation-ID": "req-admin-kb-1"},
    )
    assert admin_resp.status_code == 200
    body = admin_resp.json()
    assert body["doc_id"] == "returns-policy"
    assert body["doc_version"] == "v1"
    assert body["is_active"] is True
    assert body["embedding_dimensions"] == 384
    assert body["chunks_indexed"] >= 1
    assert body["replayed"] is False
    assert body["audit_log_id"] is not None
    assert body["request_id"] == "req-admin-kb-1"

    # 6. Conflicting content under same (doc_id, doc_version) -> 409 Conflict.
    conflict_resp = client.post(
        "/admin/kb/reindex",
        json={**payload, "content": "# Returns\nDifferent terms."},
        headers=_auth_header(UserRole.ADMIN),
    )
    assert conflict_resp.status_code == 409
    assert conflict_resp.json()["error"]["code"] == "CONFLICT"

    # 7. Invalid chunk bounds -> 422 Validation Error.
    invalid_resp = client.post(
        "/admin/kb/reindex",
        json={**payload, "chunk_size": 100, "chunk_overlap": 100},
        headers=_auth_header(UserRole.ADMIN),
    )
    assert invalid_resp.status_code == 422
    assert invalid_resp.json()["error"]["code"] == "VALIDATION_ERROR"
