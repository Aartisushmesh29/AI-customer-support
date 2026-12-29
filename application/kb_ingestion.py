"""KB Ingestion, Chunking & Atomic Re-index Service (`T4.1`, Diagrams 03, 09, 12, 15).

Purpose:
    Provide deterministic chunking for versioned Markdown KB documents and
    anonymized resolved-ticket payloads, embed chunks via the `T3.1`
    `EmbeddingAdapter` port at the pinned `384` dimensions (`OD-003`),
    atomically deactivate prior active versions (`is_active=false`) while
    inserting new `kb_documents` / `kb_chunks` rows inside a single DB
    transaction, and append an immutable `audit_logs` entry correlated by
    `request_id`.

Inputs:
    Document metadata (`doc_id`, `title`, `doc_version`, `category`,
    `source_type`, optional extra `metadata`), Markdown/text `content`,
    `actor_id`, `request_id`, active SQLAlchemy `Session`, `EmbeddingAdapter`,
    and `PIIRedactor`.

Outputs:
    `DocumentChunk` value objects from `chunk_markdown()` and a
    `KBReindexResult` summary dataclass from `KBIngestionService.reindex()`.

Side effects:
    On fresh (non-replayed) ingestion, updates prior active rows for `doc_id`
    to `is_active=false`, inserts one `kb_documents` row and its `kb_chunks`
    rows, appends one immutable `audit_logs` row inside the same atomic
    transaction/savepoint, and emits a privacy-gated structured JSON log event.

    Note on `audit_logs.ticket_id`:
    In the frozen `0001_initial_schema`, `audit_logs.ticket_id` is `NOT NULL`
    with a foreign key to `tickets.id`. When callers do not pass an explicit
    `audit_ticket_id`, this service resolves or lazily creates a single
    deterministic anchor ticket (`idempotency_key="system:kb-reindex-audit-anchor"`)
    inside the same transaction so every KB re-index genuinely writes an
    immutable `audit_logs` record without altering `0001_initial_schema`.

Errors:
    Raises `ValueError` on empty content or invalid chunking/embedding inputs,
    `KBDocumentVersionConflictError` when `(doc_id, doc_version)` already
    exists with conflicting content, and propagates `EmbeddingDimensionError`
    or `LLMProviderError` (without mutating the database).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from sqlalchemy.orm import Session

from core.config import get_settings
from core.logging import get_logger
from domain.entities import TicketStatus
from domain.privacy import PIIRedactor
from infrastructure.db.models import (
    EMBEDDING_DIMENSIONS,
    AuditLog,
    KBDocument,
    Ticket,
)
from infrastructure.db.repositories import (
    ImmutableAuditLogRepository,
    KBChunkInput,
    PgVectorEmbeddingsRepository,
    TicketRepository,
)
from infrastructure.llm.ports import (
    EmbeddingAdapter,
    EmbeddingDimensionError,
    EmbeddingRequest,
)
from infrastructure.security.pii_redaction import PIIRedactionService

KBSourceType = Literal["markdown", "resolved_ticket"]

KB_REINDEXED_ACTION = "KB_REINDEXED"
KB_AUDIT_ANCHOR_KEY = "system:kb-reindex-audit-anchor"
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_logger = get_logger("application.kb_ingestion")


class KBDocumentVersionConflictError(Exception):
    """Raised when re-indexing an existing `(doc_id, doc_version)` with different content."""

    def __init__(self, *, doc_id: str, doc_version: str) -> None:
        """Initialize conflict metadata without exposing raw document content."""
        self.doc_id = doc_id
        self.doc_version = doc_version
        super().__init__(
            f"KB document '{doc_id}' version '{doc_version}' already exists "
            "with different content."
        )

    def to_details(self) -> dict[str, str]:
        """Return safe structured error details for the `T0.3` error envelope."""
        return {"doc_id": self.doc_id, "doc_version": self.doc_version}


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """Deterministic text chunk with version and provenance metadata."""

    content: str
    chunk_index: int
    total_chunks: int
    char_start: int
    char_end: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class KBReindexResult:
    """Summary returned after a KB document ingestion or idempotent replay."""

    document_id: uuid.UUID
    doc_id: str
    title: str
    doc_version: str
    category: str
    source_type: KBSourceType
    is_active: bool
    chunks_indexed: int
    deactivated_versions_count: int
    embedding_dimensions: int
    content_hash: str
    request_id: str
    audit_log_id: uuid.UUID | None
    replayed: bool


def _normalize_text(text: str) -> str:
    """Normalize line endings and strip surrounding whitespace deterministically."""
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def _latest_heading_at(headings: list[tuple[int, str]], position: int) -> str | None:
    """Return the most recent Markdown heading declared at or before `position`."""
    current: str | None = None
    for offset, title in headings:
        if offset <= position:
            current = title
        else:
            break
    return current


def _extract_markdown_headings(text: str) -> list[tuple[int, str]]:
    """Index `(char_offset, heading_text)` pairs across normalized Markdown text."""
    headings: list[tuple[int, str]] = []
    offset = 0
    for line in text.split("\n"):
        match = _HEADING_RE.match(line.strip())
        if match:
            headings.append((offset, match.group(2).strip()))
        offset += len(line) + 1
    return headings


def _find_split_end(text: str, start: int, max_end: int) -> int:
    """Pick a clean break boundary near `max_end` without shrinking past halfway."""
    if max_end >= len(text):
        return len(text)

    window_floor = start + max(1, (max_end - start) // 2)
    for separator in ("\n\n", "\n", ". ", " "):
        idx = text.rfind(separator, window_floor, max_end)
        if idx != -1:
            candidate = idx + len(separator)
            if candidate > start:
                return candidate
    return max_end


def chunk_markdown(
    content: str,
    *,
    doc_id: str,
    doc_version: str,
    category: str = "general",
    source_type: KBSourceType = "markdown",
    title: str = "",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    extra_metadata: dict[str, Any] | None = None,
) -> list[DocumentChunk]:
    """Deterministically split Markdown/text content into overlapping chunks.

    Inputs:
        content: Raw (or PII-redacted) Markdown or anonymized ticket text.
        doc_id: Logical KB document identifier attached to every chunk.
        doc_version: Version label attached to every chunk (e.g., `"v3"`).
        category: Domain category label (e.g., `"refunds"`, `"shipping"`).
        source_type: Origin type (`"markdown"` or `"resolved_ticket"`).
        title: Human-readable document title for provenance metadata.
        chunk_size: Target maximum chunk length in characters (`>= 1`).
        chunk_overlap: Character overlap between adjacent chunks
            (`0 <= chunk_overlap < chunk_size`).
        extra_metadata: Optional non-sensitive metadata merged into every chunk.

    Outputs:
        Ordered list of `DocumentChunk` instances with complete provenance
        metadata (`doc_id`, `doc_version`, `category`, `is_active`,
        `source_type`, `chunk_index`, `total_chunks`, `char_start`, `char_end`,
        and `section_heading` when present).

    Side effects:
        None (pure deterministic function).

    Errors:
        Raises `ValueError` if `chunk_size < 1`, `chunk_overlap < 0`,
        `chunk_overlap >= chunk_size`, or `content` is empty/whitespace-only.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    normalized = _normalize_text(content)
    if not normalized:
        raise ValueError("Document content must not be empty.")

    headings = _extract_markdown_headings(normalized) if source_type == "markdown" else []
    raw_spans: list[tuple[int, int, str]] = []
    start = 0
    total_len = len(normalized)

    while start < total_len:
        tentative_end = min(total_len, start + chunk_size)
        end = _find_split_end(normalized, start, tentative_end)
        chunk_text = normalized[start:end].strip()
        if chunk_text:
            raw_spans.append((start, end, chunk_text))

        if end >= total_len:
            break
        next_start = max(start + 1, end - chunk_overlap)
        start = next_start

    total_chunks = len(raw_spans)
    if total_chunks == 0:
        raise ValueError("Document content produced zero non-empty chunks.")

    base_extra = dict(extra_metadata) if extra_metadata else {}
    chunks: list[DocumentChunk] = []
    for index, (char_start, char_end, chunk_text) in enumerate(raw_spans):
        metadata: dict[str, Any] = {
            **base_extra,
            "doc_id": doc_id,
            "doc_version": doc_version,
            "category": category,
            "is_active": True,
            "source_type": source_type,
            "chunk_index": index,
            "total_chunks": total_chunks,
            "char_start": char_start,
            "char_end": char_end,
        }
        if title:
            metadata["title"] = title
        heading = _latest_heading_at(headings, char_start)
        if heading is not None:
            metadata["section_heading"] = heading

        chunks.append(
            DocumentChunk(
                content=chunk_text,
                chunk_index=index,
                total_chunks=total_chunks,
                char_start=char_start,
                char_end=char_end,
                metadata=metadata,
            )
        )
    return chunks


def compute_kb_content_hash(
    *,
    doc_id: str,
    title: str,
    doc_version: str,
    category: str,
    source_type: KBSourceType,
    content: str,
) -> str:
    """Compute a canonical SHA-256 hash for idempotent KB version comparison.

    Inputs:
        doc_id, title, doc_version, category, source_type, content: Canonical
            document fields (after whitespace normalization and PII redaction).

    Outputs:
        Hex-encoded SHA-256 digest string.

    Side effects:
        None.

    Errors:
        None.
    """
    payload = {
        "doc_id": doc_id,
        "title": title,
        "doc_version": doc_version,
        "category": category,
        "source_type": source_type,
        "content": _normalize_text(content),
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _validate_vectors(
    vectors: list[list[float]],
    *,
    expected_count: int,
    expected_dimensions: int,
) -> None:
    """Ensure embedding batch count and every vector length match expectations."""
    if len(vectors) != expected_count:
        raise ValueError(
            f"Expected {expected_count} embeddings for {expected_count} chunks, "
            f"got {len(vectors)}."
        )
    for idx, vec in enumerate(vectors):
        if len(vec) != expected_dimensions:
            raise EmbeddingDimensionError(
                f"Embedding vector {idx} has length {len(vec)}, "
                f"expected {expected_dimensions}.",
                expected_dimensions=expected_dimensions,
                actual_dimensions=len(vec),
            )


class KBIngestionService:
    """Coordinates chunking, embedding, atomic version swap, and audit logging."""

    def __init__(
        self,
        *,
        session: Session,
        embedding_adapter: EmbeddingAdapter,
        pii_redactor: PIIRedactor | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        embedding_dimensions: int | None = None,
        vec_repo: PgVectorEmbeddingsRepository | None = None,
        audit_repo: ImmutableAuditLogRepository | None = None,
        ticket_repo: TicketRepository | None = None,
    ) -> None:
        """Initialize the KB ingestion service with explicit dependencies.

        Inputs:
            session: Active SQLAlchemy 2.x `Session`.
            embedding_adapter: `T3.1` `EmbeddingAdapter` port for vector generation.
            pii_redactor: Optional `PIIRedactor` (`T2.1`) to scrub text before
                embedding and storage; defaults to `PIIRedactionService`.
            chunk_size: Default chunk size in chars (falls back to `Settings`).
            chunk_overlap: Default chunk overlap in chars (falls back to `Settings`).
            embedding_dimensions: Expected vector dimension (defaults to
                `EMBEDDING_DIMENSIONS` = `384`).
            vec_repo: Optional repository override for tests.
            audit_repo: Optional immutable audit repository override for tests.
            ticket_repo: Optional ticket repository override for anchor resolution.

        Outputs:
            Configured `KBIngestionService` instance.

        Side effects:
            None.

        Errors:
            Raises `ValueError` if resolved chunking bounds are invalid.
        """
        settings = get_settings()
        self._session = session
        self._embedding_adapter = embedding_adapter
        self._pii_redactor = pii_redactor or PIIRedactionService(
            enabled=settings.pii_redaction_enabled
        )
        self._chunk_size = chunk_size if chunk_size is not None else settings.rag_chunk_size
        self._chunk_overlap = (
            chunk_overlap if chunk_overlap is not None else settings.rag_chunk_overlap
        )
        self._embedding_dimensions = (
            embedding_dimensions
            if embedding_dimensions is not None
            else EMBEDDING_DIMENSIONS
        )
        if self._chunk_size < 1:
            raise ValueError("chunk_size must be >= 1.")
        if self._chunk_overlap < 0 or self._chunk_overlap >= self._chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= overlap < chunk_size.")

        self._vec_repo = vec_repo or PgVectorEmbeddingsRepository(session)
        self._audit_repo = audit_repo or ImmutableAuditLogRepository(session)
        self._ticket_repo = ticket_repo or TicketRepository(session)

    def _resolve_audit_ticket_id(
        self,
        *,
        audit_ticket_id: uuid.UUID | None,
        actor_id: uuid.UUID | None,
        request_id: str,
    ) -> uuid.UUID:
        """Resolve an existing ticket ID for `audit_logs.ticket_id` FK satisfaction.

        If `audit_ticket_id` is omitted, lazily creates (or reuses) a single
        deterministic anchor ticket (`system:kb-reindex-audit-anchor`) inside
        the caller's transaction so `audit_logs` remains strictly immutable
        without modifying `0001_initial_schema`.
        """
        if audit_ticket_id is not None:
            return audit_ticket_id

        existing = self._ticket_repo.get_by_idempotency_key(KB_AUDIT_ANCHOR_KEY)
        if existing is not None:
            return existing.id

        if actor_id is None:
            raise ValueError(
                "actor_id or audit_ticket_id is required to record an audit log entry."
            )

        anchor_ticket = Ticket(
            customer_id=actor_id,
            request_id=request_id,
            subject="[SYSTEM] KB Re-index Audit Anchor",
            body_redacted=(
                "System anchor ticket for immutable KB re-index audit log records."
            ),
            status=TicketStatus.RESOLVED,
            version=1,
            idempotency_key=KB_AUDIT_ANCHOR_KEY,
        )
        self._session.add(anchor_ticket)
        self._session.flush()
        return anchor_ticket.id

    def reindex(
        self,
        *,
        doc_id: str,
        title: str,
        doc_version: str,
        content: str,
        category: str = "general",
        source_type: KBSourceType = "markdown",
        metadata: dict[str, Any] | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        actor_id: uuid.UUID | None = None,
        request_id: str = "system",
        audit_ticket_id: uuid.UUID | None = None,
        commit: bool = True,
    ) -> KBReindexResult:
        """Chunk, embed, atomically swap active version, and audit a KB document.

        Inputs:
            doc_id: Logical document identifier (e.g., `"refund-policy"`).
            title: Human-readable document title.
            doc_version: Version label to index and activate (e.g., `"v3"`).
            content: Markdown KB document or anonymized resolved ticket text.
            category: Category metadata attached to every chunk.
            source_type: `"markdown"` or `"resolved_ticket"`.
            metadata: Optional extra non-sensitive metadata stored on the doc.
            chunk_size: Optional per-call chunk size override.
            chunk_overlap: Optional per-call chunk overlap override.
            actor_id: UUID of the `ADMIN` initiating the re-index.
            request_id: Request correlation ID recorded in `audit_logs` and logs.
            audit_ticket_id: Optional ticket UUID to link the `audit_logs` row.
            commit: When `True`, commits on success and rolls back on failure.

        Outputs:
            `KBReindexResult` summarizing the persisted (or replayed) version.

        Side effects:
            Validates idempotency, embeds chunks via `EmbeddingAdapter`, then
            inside one atomic savepoint/transaction deactivates prior active
            versions for `doc_id`, inserts new `kb_documents` / `kb_chunks`
            rows, and appends an immutable `audit_logs` row.

        Errors:
            Raises `ValueError` on invalid/empty inputs or embedding count
            mismatch, `KBDocumentVersionConflictError` on conflicting reuse of
            an existing `(doc_id, doc_version)`, and propagates
            `EmbeddingDimensionError` / provider / DB errors after rollback.
        """
        clean_doc_id = doc_id.strip()
        clean_title = self._pii_redactor.redact(title.strip())
        clean_version = doc_version.strip()
        clean_category = category.strip() or "general"
        if not clean_doc_id:
            raise ValueError("doc_id must not be empty.")
        if not clean_title:
            raise ValueError("title must not be empty.")
        if not clean_version:
            raise ValueError("doc_version must not be empty.")

        scrubbed_content = self._pii_redactor.redact(content)
        content_hash = compute_kb_content_hash(
            doc_id=clean_doc_id,
            title=clean_title,
            doc_version=clean_version,
            category=clean_category,
            source_type=source_type,
            content=scrubbed_content,
        )

        # Idempotency / conflict check before calling external embedding APIs.
        existing = self._vec_repo.get_document_by_id_and_version(
            doc_id=clean_doc_id,
            doc_version=clean_version,
        )
        if existing is not None:
            existing_hash = str((existing.metadata_ or {}).get("content_hash", ""))
            if existing_hash and hmac.compare_digest(existing_hash, content_hash):
                chunk_count = self._vec_repo.count_chunks_for_document(existing.id)
                _logger.info(
                    "kb_reindex_replayed",
                    extra={
                        "request_id": request_id,
                        "extra_fields": {
                            "doc_id": clean_doc_id,
                            "doc_version": clean_version,
                            "chunks_indexed": chunk_count,
                        },
                    },
                )
                return KBReindexResult(
                    document_id=existing.id,
                    doc_id=existing.doc_id,
                    title=existing.title,
                    doc_version=existing.doc_version,
                    category=str((existing.metadata_ or {}).get("category", clean_category)),
                    source_type=source_type,
                    is_active=existing.is_active,
                    chunks_indexed=chunk_count,
                    deactivated_versions_count=0,
                    embedding_dimensions=self._embedding_dimensions,
                    content_hash=content_hash,
                    request_id=request_id,
                    audit_log_id=None,
                    replayed=True,
                )
            raise KBDocumentVersionConflictError(
                doc_id=clean_doc_id,
                doc_version=clean_version,
            )

        effective_chunk_size = chunk_size if chunk_size is not None else self._chunk_size
        effective_overlap = (
            chunk_overlap if chunk_overlap is not None else self._chunk_overlap
        )

        # Phase 1: Deterministic chunking (zero DB mutation on failure).
        chunks = chunk_markdown(
            scrubbed_content,
            doc_id=clean_doc_id,
            doc_version=clean_version,
            category=clean_category,
            source_type=source_type,
            title=clean_title,
            chunk_size=effective_chunk_size,
            chunk_overlap=effective_overlap,
            extra_metadata=metadata,
        )

        # Phase 2: Generate & validate embeddings BEFORE touching the database.
        embedding_response = self._embedding_adapter.embed_response(
            EmbeddingRequest(
                texts=[chunk.content for chunk in chunks],
                dimensions=self._embedding_dimensions,
            )
        )
        _validate_vectors(
            embedding_response.embeddings,
            expected_count=len(chunks),
            expected_dimensions=self._embedding_dimensions,
        )

        chunk_inputs = [
            KBChunkInput(
                content=chunk.content,
                embedding=vector,
                metadata=chunk.metadata,
            )
            for chunk, vector in zip(chunks, embedding_response.embeddings, strict=True)
        ]

        doc_metadata: dict[str, Any] = {
            **(metadata or {}),
            "category": clean_category,
            "source_type": source_type,
            "content_hash": content_hash,
            "chunk_size": effective_chunk_size,
            "chunk_overlap": effective_overlap,
            "embedding_model": embedding_response.model,
            "embedding_provider": embedding_response.provider,
            "embedding_dimensions": self._embedding_dimensions,
        }

        # Phase 3: Atomic version swap + immutable audit log inside one savepoint.
        document: KBDocument
        audit_entry: AuditLog
        deactivated_count = 0
        try:
            with self._session.begin_nested():
                deactivated_count = self._vec_repo.deactivate_document_versions(
                    doc_id=clean_doc_id,
                    exclude_version=clean_version,
                    commit=False,
                )
                document = self._vec_repo.swap_document_version(
                    doc_id=clean_doc_id,
                    title=clean_title,
                    doc_version=clean_version,
                    chunks=chunk_inputs,
                    metadata=doc_metadata,
                    commit=False,
                )
                target_ticket_id = self._resolve_audit_ticket_id(
                    audit_ticket_id=audit_ticket_id,
                    actor_id=actor_id,
                    request_id=request_id,
                )
                audit_entry = self._audit_repo.append(
                    AuditLog(
                        ticket_id=target_ticket_id,
                        actor_id=actor_id,
                        action=KB_REINDEXED_ACTION,
                        from_status=None,
                        to_status=None,
                        prompt_version=None,
                        request_id=request_id,
                        details={
                            "doc_id": clean_doc_id,
                            "doc_version": clean_version,
                            "category": clean_category,
                            "source_type": source_type,
                            "document_id": str(document.id),
                            "chunks_indexed": len(chunk_inputs),
                            "deactivated_versions_count": deactivated_count,
                            "embedding_dimensions": self._embedding_dimensions,
                            "content_hash": content_hash,
                        },
                    ),
                    commit=False,
                )
            if commit:
                self._session.commit()
        except Exception:
            if commit:
                self._session.rollback()
            raise

        _logger.info(
            "kb_reindexed",
            extra={
                "request_id": request_id,
                "extra_fields": {
                    "doc_id": clean_doc_id,
                    "doc_version": clean_version,
                    "category": clean_category,
                    "source_type": source_type,
                    "chunks_indexed": len(chunk_inputs),
                    "deactivated_versions_count": deactivated_count,
                    "embedding_dimensions": self._embedding_dimensions,
                    "embedding_provider": embedding_response.provider,
                    "replayed": False,
                },
            },
        )
        return KBReindexResult(
            document_id=document.id,
            doc_id=document.doc_id,
            title=document.title,
            doc_version=document.doc_version,
            category=clean_category,
            source_type=source_type,
            is_active=document.is_active,
            chunks_indexed=len(chunk_inputs),
            deactivated_versions_count=deactivated_count,
            embedding_dimensions=self._embedding_dimensions,
            content_hash=content_hash,
            request_id=request_id,
            audit_log_id=audit_entry.id,
            replayed=False,
        )


__all__ = [
    "DocumentChunk",
    "KBDocumentVersionConflictError",
    "KBIngestionService",
    "KBReindexResult",
    "KBSourceType",
    "KB_AUDIT_ANCHOR_KEY",
    "KB_REINDEXED_ACTION",
    "chunk_markdown",
    "compute_kb_content_hash",
]
