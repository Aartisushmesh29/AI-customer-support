"""Unit tests for `T4.2` `RAGRetrieverService`, version filtering & abstention.

Purpose:
    Verify:
    - Ordered `top_k` (`4` default per `OD-007`) retrieval with `ContextFlag.OK`
      and valid `cited_chunk_ids`, excluding sub-threshold noise chunks.
    - Below-threshold similarity (`< 0.72`) and empty result sets returning
      explicit `ContextFlag.INSUFFICIENT_CONTEXT` with zero guessed fallback.
    - Strict `doc_version` forwarding to `VecRepoProtocol.search_similar`.
    - Query PII redaction before calling `EmbeddingAdapter` and zero raw PII in
      structured JSON retrieval telemetry logs.
    - Input/bounds validation and `EmbeddingDimensionError` propagation.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Sequence
from typing import Any

import pytest

from application.rag_retriever import RAGRetrieverService
from core.logging import StructuredJsonFormatter
from domain.entities import ContextFlag
from infrastructure.db.models import KBChunk
from infrastructure.db.repositories import KBChunkSearchResult
from infrastructure.llm.adapters import MockEmbeddingAdapter
from infrastructure.llm.ports import (
    EmbeddingDimensionError,
    EmbeddingRequest,
    EmbeddingResponse,
)


def _make_result(
    *,
    doc_id: str = "refund-policy",
    doc_version: str = "v3",
    title: str = "Refund Policy",
    content: str = "Refunds are accepted within 30 days.",
    similarity: float = 0.9,
    metadata: dict[str, Any] | None = None,
) -> KBChunkSearchResult:
    chunk = KBChunk(
        id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        content=content,
        embedding=[0.0] * 384,
        metadata_=metadata or {"doc_id": doc_id, "doc_version": doc_version},
        is_active=True,
        doc_version=doc_version,
    )
    return KBChunkSearchResult(
        chunk=chunk,
        distance=max(0.0, 1.0 - similarity),
        similarity=similarity,
        doc_id=doc_id,
        document_title=title,
    )


class _FakeVecRepo:
    """In-memory `VecRepoProtocol` double capturing filter arguments."""

    def __init__(self, results: list[KBChunkSearchResult]) -> None:
        self._results = results
        self.calls: list[dict[str, Any]] = []

    def get_document_by_id_and_version(self, *, doc_id: str, doc_version: str) -> Any:
        return None

    def count_chunks_for_document(self, document_id: uuid.UUID) -> int:
        return 0

    def search_similar(
        self,
        *,
        query_embedding: Sequence[float],
        doc_version: str | None = None,
        top_k: int = 4,
    ) -> list[KBChunkSearchResult]:
        self.calls.append(
            {
                "dim": len(query_embedding),
                "doc_version": doc_version,
                "top_k": top_k,
            }
        )
        filtered = [
            r for r in self._results if doc_version is None or r.chunk.doc_version == doc_version
        ]
        return filtered[:top_k]

    def deactivate_document_versions(
        self,
        *,
        doc_id: str,
        exclude_version: str | None = None,
        commit: bool = False,
    ) -> int:
        return 0

    def swap_document_version(self, **kwargs: Any) -> Any:
        return None


class _RecordingEmbeddingAdapter(MockEmbeddingAdapter):
    """`MockEmbeddingAdapter` recording scrubbed texts passed to `embed_response`."""

    def __init__(self) -> None:
        super().__init__()
        self.seen_texts: list[str] = []

    def embed_response(self, request: EmbeddingRequest) -> EmbeddingResponse:
        self.seen_texts.extend(request.texts)
        return super().embed_response(request)


class _BadDimEmbeddingAdapter:
    """Stub adapter returning 128-dim vectors instead of pinned 384."""

    def embed_response(self, request: EmbeddingRequest) -> EmbeddingResponse:
        return EmbeddingResponse(
            embeddings=[[0.1] * 128 for _ in request.texts],
            provider="bad",
            model="bad-emb",
            dimensions=128,
            latency_ms=1.0,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 128 for _ in texts]


def _capture_rag_logs() -> tuple[logging.Logger, list[dict[str, Any]]]:
    """Attach an in-memory JSON handler to the RAG retriever logger."""
    logger = logging.getLogger("support_platform.application.rag_retriever")
    payloads: list[dict[str, Any]] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            payloads.append(json.loads(self.format(record)))

    handler = _ListHandler()
    handler.setFormatter(StructuredJsonFormatter())
    logger.handlers = [handler]
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    return logger, payloads


def test_retrieve_above_threshold_returns_ordered_top_k_and_telemetry() -> None:
    """Above-threshold results return `OK`, citations, and omit noise below 0.72."""
    r_high = _make_result(similarity=0.92, content="Full refund within 30 days.")
    r_mid = _make_result(similarity=0.78, content="Digital downloads excluded.")
    r_low = _make_result(similarity=0.45, content="Unrelated shipping note.")
    repo = _FakeVecRepo([r_mid, r_low, r_high])
    adapter = _RecordingEmbeddingAdapter()
    ticket_id = uuid.uuid4()
    logger, payloads = _capture_rag_logs()

    service = RAGRetrieverService(vec_repo=repo, embedding_adapter=adapter)
    try:
        result = service.retrieve(
            "Refund for alice@example.com or +91 98765 43210 card 4111-2222-3333-4444",
            doc_version="v3",
            request_id="req-rag-ok",
            ticket_id=ticket_id,
        )
    finally:
        logger.handlers.clear()
        logger.propagate = True

    # Query PII scrubbed before embedding.
    assert adapter.seen_texts
    assert "alice@example.com" not in adapter.seen_texts[0]
    assert "98765 43210" not in adapter.seen_texts[0]
    assert "4111-2222-3333-4444" not in adapter.seen_texts[0]

    # Repository strictly received 384-dim vector, top_k=4, doc_version="v3".
    assert repo.calls == [{"dim": 384, "doc_version": "v3", "top_k": 4}]

    assert result.context_flag == ContextFlag.OK
    assert result.has_sufficient_context is True
    assert result.top_k == 4
    assert result.similarity_threshold == 0.72
    assert result.doc_version == "v3"
    assert result.top_similarity == pytest.approx(0.92)
    # Noise chunk (0.45) filtered out; remaining chunks ordered descending.
    assert [c.chunk_id for c in result.chunks] == [r_high.chunk.id, r_mid.chunk.id]
    assert result.cited_chunk_ids == (str(r_high.chunk.id), str(r_mid.chunk.id))

    # Structured JSON telemetry contains metadata & chunk IDs, zero raw PII.
    ok_logs = [p for p in payloads if p["message"] == "rag_retrieval_ok"]
    assert len(ok_logs) == 1
    entry = ok_logs[0]
    assert entry["context_flag"] == "OK"
    assert entry["doc_version"] == "v3"
    assert entry["chunk_ids"] == [str(r_high.chunk.id), str(r_mid.chunk.id)]
    assert entry["request_id"] == "req-rag-ok"
    assert entry["ticket_id"] == str(ticket_id)
    assert "alice@example.com" not in json.dumps(entry)
    assert "98765 43210" not in json.dumps(entry)
    assert "4111-2222-3333-4444" not in json.dumps(entry)


def test_retrieve_below_threshold_returns_insufficient_context_and_logs() -> None:
    """Similarity below 0.72 abstains explicitly with `INSUFFICIENT_CONTEXT`."""
    weak = _make_result(similarity=0.51, content="Weak match.")
    repo = _FakeVecRepo([weak])
    service = RAGRetrieverService(vec_repo=repo, embedding_adapter=MockEmbeddingAdapter())
    logger, payloads = _capture_rag_logs()

    try:
        result = service.retrieve(
            "Where is my invoice?",
            doc_version="v3",
            request_id="req-rag-low",
        )
    finally:
        logger.handlers.clear()
        logger.propagate = True

    assert result.context_flag == ContextFlag.INSUFFICIENT_CONTEXT
    assert result.has_sufficient_context is False
    assert result.chunks == ()
    assert result.cited_chunk_ids == ()
    assert result.top_similarity == pytest.approx(0.51)

    warn_logs = [p for p in payloads if p["message"] == "rag_insufficient_context"]
    assert len(warn_logs) == 1
    entry = warn_logs[0]
    assert entry["context_flag"] == "INSUFFICIENT_CONTEXT"
    assert entry["reason"] == "below_similarity_threshold"
    assert entry["doc_version"] == "v3"
    assert entry["candidate_chunk_ids"] == [str(weak.chunk.id)]


def test_retrieve_empty_results_returns_insufficient_context() -> None:
    """No active matching chunks returns `INSUFFICIENT_CONTEXT` with `top_similarity=None`."""
    repo = _FakeVecRepo([])
    service = RAGRetrieverService(vec_repo=repo, embedding_adapter=MockEmbeddingAdapter())
    logger, payloads = _capture_rag_logs()

    try:
        result = service.retrieve("Unknown policy", doc_version="v99", request_id="req-empty")
    finally:
        logger.handlers.clear()
        logger.propagate = True

    assert result.context_flag == ContextFlag.INSUFFICIENT_CONTEXT
    assert result.chunks == ()
    assert result.cited_chunk_ids == ()
    assert result.top_similarity is None
    warn_logs = [p for p in payloads if p["message"] == "rag_insufficient_context"]
    assert len(warn_logs) == 1
    assert warn_logs[0]["reason"] == "no_active_chunks"


@pytest.mark.parametrize(
    ("query", "top_k", "threshold"),
    [
        ("   ", 4, 0.72),
        ("Valid query", 0, 0.72),
        ("Valid query", 4, -0.01),
        ("Valid query", 4, 1.01),
    ],
)
def test_retrieve_validation_errors(query: str, top_k: int, threshold: float) -> None:
    """Reject blank queries and out-of-range retrieval parameters."""
    repo = _FakeVecRepo([])
    service = RAGRetrieverService(vec_repo=repo, embedding_adapter=MockEmbeddingAdapter())
    with pytest.raises(ValueError):
        service.retrieve(query, top_k=top_k, similarity_threshold=threshold)


def test_retrieve_rejects_wrong_embedding_dimensions() -> None:
    """Propagate `EmbeddingDimensionError` when adapter violates 384-dim contract."""
    repo = _FakeVecRepo([])
    service = RAGRetrieverService(
        vec_repo=repo,
        embedding_adapter=_BadDimEmbeddingAdapter(),  # type: ignore[arg-type]
    )
    with pytest.raises(EmbeddingDimensionError):
        service.retrieve("Refund window?")
