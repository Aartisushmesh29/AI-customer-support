"""Integration tests for `T4.2` `RAGRetrieverService` against live PostgreSQL + `pgvector`.

Purpose:
    Verify real cosine similarity retrieval over `kb_chunks` (`Vector(384)`):
    - Deactivated/stale KB versions (`is_active = false`) are never returned.
    - Requesting an older/inactive `doc_version` returns `INSUFFICIENT_CONTEXT`.
    - Active `doc_version` matches above threshold return ordered `top_k` (`<= 4`)
      chunks with `ContextFlag.OK` and `cited_chunk_ids`.
    - Orthogonal/unrelated query vectors below `0.72` abstain with
      `INSUFFICIENT_CONTEXT`.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy.orm import Session

from application.kb_ingestion import KBIngestionService
from application.rag_retriever import RAGRetrieverService
from domain.entities import ContextFlag, UserRole
from infrastructure.db.models import EMBEDDING_DIMENSIONS, User
from infrastructure.db.repositories import PgVectorEmbeddingsRepository
from infrastructure.db.session import check_database_health, get_engine
from infrastructure.llm.ports import EmbeddingRequest, EmbeddingResponse
from infrastructure.security.auth import hash_password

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


def _unit_vec(index: int) -> list[float]:
    vec = [0.0] * EMBEDDING_DIMENSIONS
    vec[index] = 1.0
    return vec


class _FixedVectorAdapter:
    """Deterministic test embedding adapter returning a configured unit vector."""

    def __init__(self, vector: list[float]) -> None:
        self._vector = vector

    def embed_response(self, request: EmbeddingRequest) -> EmbeddingResponse:
        return EmbeddingResponse(
            embeddings=[list(self._vector) for _ in request.texts],
            provider="test-fixed",
            model="test-fixed-384",
            dimensions=EMBEDDING_DIMENSIONS,
            latency_ms=0.5,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [list(self._vector) for _ in texts]


def test_postgres_rag_retriever_filters_active_version_and_abstains(
    db_session: Session,
) -> None:
    """End-to-end pgvector test for active-only filtering, version filter, and abstention."""
    suffix = uuid.uuid4().hex[:8]
    doc_id = f"refund-policy-{suffix}"

    admin = User(
        id=uuid.uuid4(),
        email=f"t42-admin-{suffix}@example.com",
        role=UserRole.ADMIN,
        password_hash=hash_password("AdminPass!123"),
    )
    db_session.add(admin)
    db_session.flush()

    v2_vec = _unit_vec(10)
    v3_vec = _unit_vec(11)
    unrelated_vec = _unit_vec(12)

    # Ingest v2 then v3 (v2 becomes is_active=false, v3 stays is_active=true).
    KBIngestionService(
        session=db_session,
        embedding_adapter=_FixedVectorAdapter(v2_vec),  # type: ignore[arg-type]
    ).reindex(
        doc_id=doc_id,
        title="Refund Policy",
        doc_version="v2",
        category="refunds",
        content="Stale v2 refund rule: 14 days.",
        actor_id=admin.id,
        request_id=f"req-t42-v2-{suffix}",
        commit=False,
    )
    v3_indexed = KBIngestionService(
        session=db_session,
        embedding_adapter=_FixedVectorAdapter(v3_vec),  # type: ignore[arg-type]
    ).reindex(
        doc_id=doc_id,
        title="Refund Policy",
        doc_version="v3",
        category="refunds",
        content="Active v3 refund rule: 30 days from delivery.",
        actor_id=admin.id,
        request_id=f"req-t42-v3-{suffix}",
        commit=False,
    )
    assert v3_indexed.deactivated_versions_count == 1

    vec_repo = PgVectorEmbeddingsRepository(db_session)

    # 1. Exact query matching deactivated v2 vector must NOT return stale v2 chunks.
    stale_check = RAGRetrieverService(
        vec_repo=vec_repo,
        embedding_adapter=_FixedVectorAdapter(v2_vec),  # type: ignore[arg-type]
    ).retrieve("refund rule", doc_version="v2", request_id=f"req-t42-stale-{suffix}")
    assert stale_check.context_flag == ContextFlag.INSUFFICIENT_CONTEXT
    assert stale_check.chunks == ()

    # 2. Matching active v3 vector with doc_version="v3" returns OK + chunk citations.
    hit = RAGRetrieverService(
        vec_repo=vec_repo,
        embedding_adapter=_FixedVectorAdapter(v3_vec),  # type: ignore[arg-type]
    ).retrieve("refund rule", doc_version="v3", request_id=f"req-t42-hit-{suffix}")
    assert hit.context_flag == ContextFlag.OK
    assert hit.has_sufficient_context is True
    assert len(hit.chunks) >= 1
    assert all(c.doc_version == "v3" for c in hit.chunks)
    assert all(c.doc_id == doc_id for c in hit.chunks)
    assert hit.top_similarity == pytest.approx(1.0)
    assert len(hit.cited_chunk_ids) == len(hit.chunks)

    # 3. Orthogonal vector (similarity ~0.0 < 0.72) abstains cleanly.
    miss = RAGRetrieverService(
        vec_repo=vec_repo,
        embedding_adapter=_FixedVectorAdapter(unrelated_vec),  # type: ignore[arg-type]
    ).retrieve("completely unrelated topic", doc_version="v3", request_id=f"req-t42-miss-{suffix}")
    assert miss.context_flag == ContextFlag.INSUFFICIENT_CONTEXT
    assert miss.chunks == ()
    assert miss.cited_chunk_ids == ()
    assert miss.top_similarity is not None and miss.top_similarity < 0.72
