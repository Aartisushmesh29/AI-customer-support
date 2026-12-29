"""`pgvector` RAG Retriever Service with version filter & abstention (`T4.2`).

Purpose:
    Perform cosine similarity retrieval over `kb_chunks` via
    `PgVectorEmbeddingsRepository`, strictly enforcing `is_active = true` and
    matching `doc_version` filters (`Vector(384)` / `OD-003`). Apply the
    configurable `OD-007` similarity threshold (`0.72` default) to return
    either grounded snippets (`ContextFlag.OK`) with source/chunk citations or
    an explicit `ContextFlag.INSUFFICIENT_CONTEXT` abstention without guessing,
    and emit PII-redacted structured JSON retrieval telemetry.

Inputs:
    PII-scrubbable query string, optional `doc_version`, optional `top_k` /
    `similarity_threshold` overrides, correlation `request_id`, and optional
    `ticket_id`.

Outputs:
    `RAGRetrievalResult` containing ordered `RetrievedChunk` entries,
    `context_flag` (`OK` | `INSUFFICIENT_CONTEXT`), `cited_chunk_ids`,
    `top_similarity`, and applied filter metadata.

Side effects:
    Calls the configured `EmbeddingAdapter` (`T3.1`) to embed the scrubbed
    query, executes a read-only parameterized `pgvector` query via
    `PgVectorEmbeddingsRepository`, and emits structured JSON logs via
    `core.logging`. Never logs raw query text, chunk body content, secrets, or
    unredacted PII.

Errors:
    Raises `ValueError` on blank queries, invalid `top_k` / threshold bounds,
    or embedding batch count mismatch; propagates `EmbeddingDimensionError`
    and `LLMProviderError` from the embedding adapter.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from core.config import get_settings
from core.context import get_request_id
from core.logging import get_logger
from domain.entities import ContextFlag
from domain.privacy import PIIRedactor
from infrastructure.db.models import EMBEDDING_DIMENSIONS
from infrastructure.db.repositories import (
    KBChunkSearchResult,
    PgVectorEmbeddingsRepository,
    VecRepoProtocol,
)
from infrastructure.llm.ports import EmbeddingAdapter, EmbeddingRequest
from infrastructure.llm.resilience import validate_embedding_dimensions
from infrastructure.security.pii_redaction import PIIRedactionService

_logger = get_logger("application.rag_retriever")


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Grounded KB chunk match returned above the similarity threshold."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    doc_id: str
    document_title: str
    doc_version: str
    similarity: float
    distance: float
    content: str
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RAGRetrievalResult:
    """Typed result contract for version-filtered RAG retrieval (`T4.2`)."""

    chunks: tuple[RetrievedChunk, ...]
    context_flag: ContextFlag
    top_k: int
    similarity_threshold: float
    doc_version: str | None
    top_similarity: float | None
    cited_chunk_ids: tuple[str, ...]
    request_id: str
    ticket_id: uuid.UUID | None

    @property
    def has_sufficient_context(self) -> bool:
        """Return `True` when grounded chunks met the similarity threshold."""
        return self.context_flag == ContextFlag.OK and bool(self.chunks)


def _to_retrieved_chunk(match: KBChunkSearchResult) -> RetrievedChunk:
    """Map a repository `KBChunkSearchResult` into a `RetrievedChunk` DTO."""
    chunk = match.chunk
    return RetrievedChunk(
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        doc_id=match.doc_id,
        document_title=match.document_title,
        doc_version=chunk.doc_version,
        similarity=match.similarity,
        distance=match.distance,
        content=chunk.content,
        metadata=dict(chunk.metadata_ or {}),
    )


def _validate_bounds(*, top_k: int, similarity_threshold: float) -> None:
    """Validate retrieval `top_k` and cosine similarity threshold bounds."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")
    if not (0.0 <= similarity_threshold <= 1.0):
        raise ValueError("similarity_threshold must be between 0.0 and 1.0.")


def _round_score(score: float | None) -> float | None:
    """Round similarity score for clean telemetry output, preserving `None`."""
    return round(score, 4) if score is not None else None


def _emit_retrieval_log(
    *,
    result: RAGRetrievalResult,
    candidate_chunk_ids: list[str],
    candidate_scores: list[float],
    reason: str | None = None,
) -> None:
    """Emit a PII-safe structured JSON telemetry event for a retrieval call."""
    extra_fields: dict[str, Any] = {
        "context_flag": result.context_flag.value,
        "doc_version": result.doc_version,
        "top_k": result.top_k,
        "similarity_threshold": result.similarity_threshold,
        "top_similarity": _round_score(result.top_similarity),
        "retrieved_count": len(result.chunks),
        "chunk_ids": list(result.cited_chunk_ids),
        "candidate_chunk_ids": candidate_chunk_ids,
        "candidate_scores": [round(s, 4) for s in candidate_scores],
    }
    if reason is not None:
        extra_fields["reason"] = reason

    log_extra: dict[str, Any] = {
        "request_id": result.request_id,
        "extra_fields": extra_fields,
    }
    if result.ticket_id is not None:
        log_extra["ticket_id"] = str(result.ticket_id)

    if result.context_flag == ContextFlag.OK:
        _logger.info("rag_retrieval_ok", extra=log_extra)
    else:
        _logger.warning("rag_insufficient_context", extra=log_extra)


class RAGRetrieverService:
    """Retrieves active, version-filtered KB chunks with abstention (`T4.2`)."""

    def __init__(
        self,
        *,
        vec_repo: VecRepoProtocol,
        embedding_adapter: EmbeddingAdapter,
        pii_redactor: PIIRedactor | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        embedding_dimensions: int | None = None,
    ) -> None:
        """Initialize the RAG retriever with explicit repository and adapter ports.

        Inputs:
            vec_repo: `PgVectorEmbeddingsRepository` (or compatible protocol
                implementation) enforcing `is_active = true` and `doc_version`.
            embedding_adapter: `T3.1` `EmbeddingAdapter` port for query vectors.
            pii_redactor: Optional `PIIRedactor` (`T2.1`) used to scrub queries
                before embedding; defaults to `PIIRedactionService`.
            top_k: Maximum chunks to retrieve (defaults to `Settings.rag_top_k`, `4`).
            similarity_threshold: Minimum cosine similarity before abstaining
                (defaults to `Settings.rag_similarity_threshold`, `0.72`).
            embedding_dimensions: Required vector length (defaults to
                `EMBEDDING_DIMENSIONS`, `384`).

        Outputs:
            Configured `RAGRetrieverService` instance.

        Side effects:
            None.

        Errors:
            Raises `ValueError` if `top_k < 1` or threshold is outside `[0, 1]`.
        """
        settings = get_settings()
        self._vec_repo = vec_repo
        self._embedding_adapter = embedding_adapter
        self._pii_redactor = pii_redactor or PIIRedactionService(
            enabled=settings.pii_redaction_enabled
        )
        self._top_k = top_k if top_k is not None else settings.rag_top_k
        self._similarity_threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else settings.rag_similarity_threshold
        )
        self._embedding_dimensions = (
            embedding_dimensions
            if embedding_dimensions is not None
            else EMBEDDING_DIMENSIONS
        )
        _validate_bounds(
            top_k=self._top_k,
            similarity_threshold=self._similarity_threshold,
        )

    @classmethod
    def from_session(
        cls,
        session: Any,
        *,
        embedding_adapter: EmbeddingAdapter,
        pii_redactor: PIIRedactor | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> RAGRetrieverService:
        """Convenience factory wiring `PgVectorEmbeddingsRepository(session)`."""
        return cls(
            vec_repo=PgVectorEmbeddingsRepository(session),
            embedding_adapter=embedding_adapter,
            pii_redactor=pii_redactor,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )

    def retrieve(
        self,
        query: str,
        *,
        doc_version: str | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        request_id: str | None = None,
        ticket_id: uuid.UUID | None = None,
    ) -> RAGRetrievalResult:
        """Retrieve active, version-filtered KB chunks or abstain explicitly.

        Inputs:
            query: Raw or PII-redacted search query text (scrubbed internally
                before embedding).
            doc_version: Optional version label to filter strictly on both
                `kb_documents` and `kb_chunks` (e.g., `"v3"`).
            top_k: Optional per-call override for max returned chunks (`>= 1`).
            similarity_threshold: Optional per-call cosine similarity cutoff
                in `[0.0, 1.0]`.
            request_id: Optional correlation ID for telemetry logs (defaults to
                active request context or `"system"`).
            ticket_id: Optional ticket UUID for telemetry log correlation.

        Outputs:
            `RAGRetrievalResult`:
            - `ContextFlag.OK` with ordered chunks meeting the threshold
              (up to `top_k`) and their string `cited_chunk_ids`.
            - `ContextFlag.INSUFFICIENT_CONTEXT` with empty `chunks` and
              `cited_chunk_ids` when no active chunks match or top similarity
              falls below `similarity_threshold`.

        Side effects:
            Calls `embedding_adapter.embed_response(...)`, executes a
            parameterized `pgvector` similarity search, and emits a PII-safe
            structured JSON log event.

        Errors:
            Raises `ValueError` on blank query, invalid bounds, or wrong
            embedding batch size; propagates `EmbeddingDimensionError` and
            `LLMProviderError`.
        """
        if not query or not query.strip():
            raise ValueError("query must not be empty.")

        effective_top_k = top_k if top_k is not None else self._top_k
        effective_threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self._similarity_threshold
        )
        _validate_bounds(
            top_k=effective_top_k,
            similarity_threshold=effective_threshold,
        )

        clean_version = doc_version.strip() if doc_version and doc_version.strip() else None
        effective_request_id = request_id or get_request_id() or "system"
        scrubbed_query = self._pii_redactor.redact(query.strip())

        embedding_response = self._embedding_adapter.embed_response(
            EmbeddingRequest(
                texts=[scrubbed_query],
                dimensions=self._embedding_dimensions,
            )
        )
        if len(embedding_response.embeddings) != 1:
            raise ValueError(
                f"Expected 1 query embedding, got {len(embedding_response.embeddings)}."
            )
        validate_embedding_dimensions(
            embedding_response.embeddings,
            self._embedding_dimensions,
            provider=embedding_response.provider,
            model=embedding_response.model,
        )
        query_vector = embedding_response.embeddings[0]

        matches = self._vec_repo.search_similar(
            query_embedding=query_vector,
            doc_version=clean_version,
            top_k=effective_top_k,
        )
        # Defensive ordering: highest cosine similarity first.
        ordered_matches = sorted(matches, key=lambda m: m.similarity, reverse=True)
        candidate_chunk_ids = [str(m.chunk.id) for m in ordered_matches]
        candidate_scores = [m.similarity for m in ordered_matches]
        top_similarity = candidate_scores[0] if candidate_scores else None

        if not ordered_matches:
            result = RAGRetrievalResult(
                chunks=(),
                context_flag=ContextFlag.INSUFFICIENT_CONTEXT,
                top_k=effective_top_k,
                similarity_threshold=effective_threshold,
                doc_version=clean_version,
                top_similarity=None,
                cited_chunk_ids=(),
                request_id=effective_request_id,
                ticket_id=ticket_id,
            )
            _emit_retrieval_log(
                result=result,
                candidate_chunk_ids=candidate_chunk_ids,
                candidate_scores=candidate_scores,
                reason="no_active_chunks",
            )
            return result

        grounded = tuple(
            _to_retrieved_chunk(match)
            for match in ordered_matches
            if match.similarity >= effective_threshold
        )
        if not grounded:
            result = RAGRetrievalResult(
                chunks=(),
                context_flag=ContextFlag.INSUFFICIENT_CONTEXT,
                top_k=effective_top_k,
                similarity_threshold=effective_threshold,
                doc_version=clean_version,
                top_similarity=top_similarity,
                cited_chunk_ids=(),
                request_id=effective_request_id,
                ticket_id=ticket_id,
            )
            _emit_retrieval_log(
                result=result,
                candidate_chunk_ids=candidate_chunk_ids,
                candidate_scores=candidate_scores,
                reason="below_similarity_threshold",
            )
            return result

        result = RAGRetrievalResult(
            chunks=grounded,
            context_flag=ContextFlag.OK,
            top_k=effective_top_k,
            similarity_threshold=effective_threshold,
            doc_version=clean_version,
            top_similarity=top_similarity,
            cited_chunk_ids=tuple(str(c.chunk_id) for c in grounded),
            request_id=effective_request_id,
            ticket_id=ticket_id,
        )
        _emit_retrieval_log(
            result=result,
            candidate_chunk_ids=candidate_chunk_ids,
            candidate_scores=candidate_scores,
        )
        return result


__all__ = [
    "RAGRetrievalResult",
    "RAGRetrieverService",
    "RetrievedChunk",
]
