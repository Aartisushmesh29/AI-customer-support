"""Persistence repositories and SQLAlchemy 2.x query helpers (`T1.4`, Diagram 03, 11, 13).

Purpose:
    Isolate all parameterized SQLAlchemy 2.x relational and `pgvector` database
    access behind explicit `Protocol` interfaces and concrete implementations:
    - `TicketRepository` (`TicketRepo`): CRUD, `idempotency_key` lookup,
      role/customer-scoped listing, and optimistic-lock updates via `tickets.version`.
    - `ApprovalRequestRepository` (`ApprovalRepo`): create/fetch,
      `idempotency_key` lookup, pending queue listing, and decision updates.
    - `ImmutableAuditLogRepository` (`AuditRepo`): strictly append-only inserts
      and read-only lookups (no `update` or `delete` methods).
    - `MockOrdersRepository` (`OrderRepo`): ownership-scoped lookups by
      `order_id` and `customer_id`.
    - `PgVectorEmbeddingsRepository` (`VecRepo`): `Vector(384)` (`OD-003`)
      cosine similarity search strictly filtered by `is_active = true` and
      optional `doc_version`, plus atomic version deactivation/swap.
    - Child persistence helpers: `TicketClassificationRepository`,
      `TicketDraftRepository`, and `ToolCallLogRepository`.
    - Idempotency & version-lock helpers: `find_by_idempotency_key`,
      `ensure_version_match`, and `get_or_create_idempotent`.
    - `AdminMetricsRepository`: parameterized aggregate SQL queries ready for
      Phase 6 (`GET /admin/metrics`).

Inputs:
    An active SQLAlchemy 2.x `Session` passed to each repository constructor.

Outputs:
    ORM entities, typed dataclasses (`KBChunkSearchResult`, `KBChunkInput`),
    and JSON-serializable metric dictionaries.

Side effects:
    Mutating methods call `session.flush()` (and `session.commit()` only when
    explicitly requested with `commit=True`) so callers retain atomic unit-of-work
    control across ticket transitions, approvals, and audit log appends.

Errors:
    Raises `EntityNotFoundError`, `OptimisticLockConflictError` (subclass of
    `domain.guards.OptimisticLockError`), `IdempotencyConflictError`,
    `ValueError` (invalid embedding dimensions or invalid state transition
    guards), and propagates unexpected `SQLAlchemyError` instances.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol, TypeVar

from sqlalchemy import Float, and_, case, cast, func, literal_column, or_, select, union_all, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from domain.entities import ApprovalStatus, TicketStatus, ToolCallStatus
from domain.guards import OptimisticLockError
from infrastructure.db.models import (
    EMBEDDING_DIMENSIONS,
    ApprovalRequest,
    AuditLog,
    KBChunk,
    KBDocument,
    Order,
    Ticket,
    TicketClassification,
    TicketDraft,
    ToolCallLog,
)

ModelT = TypeVar("ModelT")


# ---------------------------------------------------------------------------
# Exceptions & Value Objects
# ---------------------------------------------------------------------------


class RepositoryError(Exception):
    """Base exception for repository-layer persistence errors."""


class EntityNotFoundError(RepositoryError):
    """Raised when a required record does not exist in persistence."""

    def __init__(self, entity_name: str, entity_id: object) -> None:
        self.entity_name = entity_name
        self.entity_id = entity_id
        super().__init__(f"{entity_name} '{entity_id}' was not found.")


class OptimisticLockConflictError(OptimisticLockError, RepositoryError):
    """Raised when an update targets a stale entity `version` (HTTP `409`)."""

    def __init__(
        self,
        *,
        entity_name: str,
        entity_id: object,
        expected_version: int,
        current_version: int | None = None,
    ) -> None:
        self.entity_name = entity_name
        self.entity_id = entity_id
        self.expected_version = expected_version
        self.current_version = current_version
        detail = (
            f"Optimistic lock conflict on {entity_name} '{entity_id}': "
            f"expected version {expected_version}"
        )
        if current_version is not None:
            detail += f", current version is {current_version}"
        super().__init__(
            detail + ".",
            entity_name=entity_name,
            entity_id=entity_id,
            expected_version=expected_version,
            current_version=current_version,
        )


class IdempotencyConflictError(RepositoryError):
    """Raised when inserting a record violates a unique `idempotency_key`."""

    def __init__(self, *, entity_name: str, idempotency_key: str) -> None:
        self.entity_name = entity_name
        self.idempotency_key = idempotency_key
        super().__init__(
            f"{entity_name} with idempotency_key '{idempotency_key}' already exists."
        )


@dataclass(frozen=True, slots=True)
class KBChunkInput:
    """Input payload for persisting a chunk inside an atomic KB version swap."""

    content: str
    embedding: Sequence[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class KBChunkSearchResult:
    """Vector similarity match returned by `PgVectorEmbeddingsRepository`."""

    chunk: KBChunk
    distance: float
    similarity: float
    doc_id: str
    document_title: str


# ---------------------------------------------------------------------------
# Idempotency & Optimistic-Lock Helpers
# ---------------------------------------------------------------------------


def ensure_version_match(
    *,
    current_version: int,
    expected_version: int,
    entity_name: str = "ticket",
    entity_id: object = "unknown",
) -> None:
    """Validate that the persisted entity version matches the caller's version.

    Inputs:
        current_version: Latest integer `version` read from persistence.
        expected_version: Integer `version` supplied by the caller.
        entity_name: Human-readable entity name for error context.
        entity_id: Entity identifier for error context.

    Outputs:
        None when versions match.

    Side effects:
        None.

    Errors:
        Raises `OptimisticLockConflictError` when `current_version != expected_version`.
    """
    if current_version != expected_version:
        raise OptimisticLockConflictError(
            entity_name=entity_name,
            entity_id=entity_id,
            expected_version=expected_version,
            current_version=current_version,
        )


def find_by_idempotency_key(
    session: Session,
    model: type[ModelT],
    idempotency_key: str,
) -> ModelT | None:
    """Look up a row by its unique `idempotency_key` column using bound params.

    Inputs:
        session: Active SQLAlchemy `Session`.
        model: ORM model class exposing an `idempotency_key` column
            (e.g., `Ticket` or `ApprovalRequest`).
        idempotency_key: Caller-supplied idempotency key string.

    Outputs:
        Matching ORM instance, or `None` if no row exists.

    Side effects:
        Executes a parameterized `SELECT`.

    Errors:
        Raises `AttributeError` if `model` has no `idempotency_key` attribute.
    """
    column = model.idempotency_key  # type: ignore[attr-defined]
    stmt = select(model).where(column == idempotency_key)
    return session.execute(stmt).scalar_one_or_none()


def get_or_create_idempotent(
    session: Session,
    model: type[ModelT],
    idempotency_key: str,
    creator: Callable[[], ModelT],
) -> tuple[ModelT, bool]:
    """Return an existing row for `idempotency_key` or create it inside a savepoint.

    Inputs:
        session: Active SQLAlchemy `Session`.
        model: ORM model class exposing a unique `idempotency_key` column.
        idempotency_key: Caller-supplied idempotency key string.
        creator: Zero-arg factory returning the new ORM instance to insert.

    Outputs:
        Tuple `(record, was_existing)` where `was_existing` is `True` when a
        prior row was returned and `False` when a new row was inserted.

    Side effects:
        When creating, inserts within a nested savepoint (`begin_nested()`) so a
        concurrent unique-constraint race rolls back only the inner savepoint
        and safely re-reads the winning row.

    Errors:
        Re-raises `IntegrityError` if no row exists for `idempotency_key` after
        rollback (indicating an unrelated constraint violation).
    """
    existing = find_by_idempotency_key(session, model, idempotency_key)
    if existing is not None:
        return existing, True

    try:
        with session.begin_nested():
            instance = creator()
            session.add(instance)
            session.flush()
        return instance, False
    except IntegrityError:
        winner = find_by_idempotency_key(session, model, idempotency_key)
        if winner is not None:
            return winner, True
        raise


def _validate_embedding(
    embedding: Sequence[float],
    expected_dim: int = EMBEDDING_DIMENSIONS,
) -> list[float]:
    """Validate embedding length against the pinned `pgvector` dimension (`OD-003`).

    Inputs:
        embedding: Sequence of numeric coordinates.
        expected_dim: Required vector dimension (defaults to `EMBEDDING_DIMENSIONS`).

    Outputs:
        Normalized `list[float]` of length `expected_dim`.

    Side effects:
        None.

    Errors:
        Raises `ValueError` if length does not match `expected_dim`.
    """
    values = [float(v) for v in embedding]
    if len(values) != expected_dim:
        raise ValueError(
            f"Expected embedding vector of length {expected_dim} (OD-003), "
            f"got {len(values)}."
        )
    return values


def _maybe_commit(session: Session, commit: bool) -> None:
    """Commit the current transaction only when explicitly requested."""
    if commit:
        session.commit()


# ---------------------------------------------------------------------------
# Protocols (Repository Interfaces)
# ---------------------------------------------------------------------------


class TicketRepoProtocol(Protocol):
    """Interface for `tickets` persistence and optimistic-lock updates."""

    def create(self, ticket: Ticket, *, commit: bool = False) -> Ticket: ...
    def get_by_id(self, ticket_id: uuid.UUID) -> Ticket | None: ...
    def get_by_idempotency_key(self, idempotency_key: str) -> Ticket | None: ...
    def list_tickets(
        self,
        *,
        customer_id: uuid.UUID | None = None,
        status: TicketStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Ticket]: ...
    def update_with_version(
        self,
        *,
        ticket_id: uuid.UUID,
        expected_version: int,
        new_status: TicketStatus | None = None,
        subject: str | None = None,
        body_redacted: str | None = None,
        order_ref: str | None = None,
        commit: bool = False,
    ) -> Ticket: ...


class ApprovalRepoProtocol(Protocol):
    """Interface for HITL `approval_requests` persistence."""

    def create(
        self, approval: ApprovalRequest, *, commit: bool = False
    ) -> ApprovalRequest: ...
    def get_by_id(self, approval_id: uuid.UUID) -> ApprovalRequest | None: ...
    def get_by_idempotency_key(self, idempotency_key: str) -> ApprovalRequest | None: ...
    def list_by_ticket(self, ticket_id: uuid.UUID) -> list[ApprovalRequest]: ...
    def list_pending(self, *, limit: int = 50, offset: int = 0) -> list[ApprovalRequest]: ...
    def record_decision(
        self,
        *,
        approval_id: uuid.UUID,
        status: ApprovalStatus,
        approver_id: uuid.UUID,
        decision_reason: str | None = None,
        decided_at: datetime | None = None,
        commit: bool = False,
    ) -> ApprovalRequest: ...


class AuditRepoProtocol(Protocol):
    """Strictly append-only interface for immutable `audit_logs`."""

    def append(self, entry: AuditLog, *, commit: bool = False) -> AuditLog: ...
    def list_by_ticket(self, ticket_id: uuid.UUID) -> list[AuditLog]: ...
    def list_by_request_id(self, request_id: str) -> list[AuditLog]: ...


class OrderRepoProtocol(Protocol):
    """Ownership-scoped read interface for MVP mock `orders`."""

    def get_for_customer(
        self, *, order_id: str, customer_id: uuid.UUID
    ) -> Order | None: ...
    def list_for_customer(self, customer_id: uuid.UUID) -> list[Order]: ...


class VecRepoProtocol(Protocol):
    """Interface for versioned `kb_documents` and `kb_chunks` vector queries."""

    def get_document_by_id_and_version(
        self, *, doc_id: str, doc_version: str
    ) -> KBDocument | None: ...
    def count_chunks_for_document(self, document_id: uuid.UUID) -> int: ...
    def search_similar(
        self,
        *,
        query_embedding: Sequence[float],
        doc_version: str | None = None,
        top_k: int = 4,
    ) -> list[KBChunkSearchResult]: ...
    def deactivate_document_versions(
        self,
        *,
        doc_id: str,
        exclude_version: str | None = None,
        commit: bool = False,
    ) -> int: ...
    def swap_document_version(
        self,
        *,
        doc_id: str,
        title: str,
        doc_version: str,
        chunks: Sequence[KBChunkInput],
        metadata: dict[str, Any] | None = None,
        commit: bool = False,
    ) -> KBDocument: ...


class AdminMetricsRepoProtocol(Protocol):
    """Interface for parameterized SQL aggregate metrics queries (`T6.1`)."""

    def ticket_counts_by_status(self) -> dict[str, int]: ...
    def resolution_and_escalation_stats(self) -> dict[str, int | float | None]: ...
    def classification_fallback_stats(self) -> dict[str, int | float]: ...
    def tool_call_stats(self) -> dict[str, int]: ...
    def rag_coverage_stats(self) -> dict[str, int | float]: ...
    def approval_stats(self) -> dict[str, int | float]: ...
    def get_metrics_snapshot(self) -> dict[str, Any]: ...
    def get_full_metrics(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        prompt_version: str | None = None,
        doc_version: str | None = None,
    ) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# Concrete Repository Implementations
# ---------------------------------------------------------------------------


class TicketRepository:
    """SQLAlchemy 2.x repository for `tickets` and optimistic-lock updates."""

    def __init__(self, session: Session) -> None:
        """Bind repository to an active SQLAlchemy `Session`."""
        self._session = session

    def create(self, ticket: Ticket, *, commit: bool = False) -> Ticket:
        """Persist a new `Ticket` row with idempotency conflict translation.

        Inputs:
            ticket: Unpersisted `Ticket` ORM instance.
            commit: When `True`, commits immediately; otherwise flushes only.

        Outputs:
            The persisted `Ticket` instance.

        Side effects:
            Adds and flushes the ticket inside a nested savepoint.

        Errors:
            Raises `IdempotencyConflictError` if `ticket.idempotency_key`
            already exists in `tickets`.
        """
        try:
            with self._session.begin_nested():
                self._session.add(ticket)
                self._session.flush()
        except IntegrityError as exc:
            existing = self.get_by_idempotency_key(ticket.idempotency_key)
            if existing is not None:
                raise IdempotencyConflictError(
                    entity_name="ticket",
                    idempotency_key=ticket.idempotency_key,
                ) from exc
            raise
        _maybe_commit(self._session, commit)
        return ticket

    def get_by_id(self, ticket_id: uuid.UUID) -> Ticket | None:
        """Fetch a single ticket by primary key `id`, or `None` if absent."""
        stmt = select(Ticket).where(Ticket.id == ticket_id)
        return self._session.execute(stmt).scalar_one_or_none()

    def get_by_idempotency_key(self, idempotency_key: str) -> Ticket | None:
        """Fetch a ticket by its unique `idempotency_key`, or `None` if absent."""
        return find_by_idempotency_key(self._session, Ticket, idempotency_key)

    def get_or_create(
        self,
        *,
        idempotency_key: str,
        creator: Callable[[], Ticket],
        commit: bool = False,
    ) -> tuple[Ticket, bool]:
        """Return an existing ticket for `idempotency_key` or create a new one."""
        ticket, existed = get_or_create_idempotent(
            self._session,
            Ticket,
            idempotency_key,
            creator,
        )
        if not existed:
            _maybe_commit(self._session, commit)
        return ticket, existed

    def list_tickets(
        self,
        *,
        customer_id: uuid.UUID | None = None,
        status: TicketStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Ticket]:
        """List tickets with optional customer ownership and status filtering.

        Inputs:
            customer_id: Restrict rows to this customer when provided (required
                for `CUSTOMER` role queries).
            status: Optional `TicketStatus` filter (e.g., `PENDING_APPROVAL`).
            limit: Maximum number of rows to return (`>= 1`).
            offset: Pagination offset (`>= 0`).

        Outputs:
            List of `Ticket` rows ordered newest-first (`created_at DESC`).

        Side effects:
            Executes a parameterized `SELECT`.

        Errors:
            Raises `ValueError` if `limit < 1` or `offset < 0`.
        """
        if limit < 1:
            raise ValueError("limit must be >= 1.")
        if offset < 0:
            raise ValueError("offset must be >= 0.")

        stmt = select(Ticket)
        if customer_id is not None:
            stmt = stmt.where(Ticket.customer_id == customer_id)
        if status is not None:
            stmt = stmt.where(Ticket.status == status)
        stmt = stmt.order_by(Ticket.created_at.desc()).limit(limit).offset(offset)
        return list(self._session.execute(stmt).scalars().all())

    def update_with_version(
        self,
        *,
        ticket_id: uuid.UUID,
        expected_version: int,
        new_status: TicketStatus | None = None,
        subject: str | None = None,
        body_redacted: str | None = None,
        order_ref: str | None = None,
        commit: bool = False,
    ) -> Ticket:
        """Atomically update ticket fields guarded by `tickets.version`.

        Inputs:
            ticket_id: Target ticket UUID.
            expected_version: Version value the caller last observed.
            new_status: Optional new `TicketStatus`.
            subject: Optional updated subject.
            body_redacted: Optional updated PII-redacted body.
            order_ref: Optional updated order reference.
            commit: When `True`, commits the transaction.

        Outputs:
            The refreshed `Ticket` with incremented `version`.

        Side effects:
            Executes a parameterized conditional `UPDATE ... WHERE id = :id
            AND version = :expected_version` incrementing `version` by 1.

        Errors:
            Raises `EntityNotFoundError` if the ticket does not exist.
            Raises `OptimisticLockConflictError` if the persisted version does
            not match `expected_version`.
        """
        values: dict[str, Any] = {
            "version": Ticket.version + 1,
            "updated_at": func.now(),
        }
        if new_status is not None:
            values["status"] = new_status
        if subject is not None:
            values["subject"] = subject
        if body_redacted is not None:
            values["body_redacted"] = body_redacted
        if order_ref is not None:
            values["order_ref"] = order_ref

        stmt = (
            update(Ticket)
            .where(and_(Ticket.id == ticket_id, Ticket.version == expected_version))
            .values(**values)
        )
        result = self._session.execute(stmt)
        if result.rowcount == 0:
            current_version = self._session.execute(
                select(Ticket.version).where(Ticket.id == ticket_id)
            ).scalar_one_or_none()
            if current_version is None:
                raise EntityNotFoundError("ticket", ticket_id)
            raise OptimisticLockConflictError(
                entity_name="ticket",
                entity_id=ticket_id,
                expected_version=expected_version,
                current_version=current_version,
            )

        self._session.flush()
        _maybe_commit(self._session, commit)
        refreshed = self._session.execute(
            select(Ticket).where(Ticket.id == ticket_id).execution_options(populate_existing=True)
        ).scalar_one()
        return refreshed


class ApprovalRequestRepository:
    """SQLAlchemy 2.x repository for HITL `approval_requests` persistence."""

    def __init__(self, session: Session) -> None:
        """Bind repository to an active SQLAlchemy `Session`."""
        self._session = session

    def create(
        self, approval: ApprovalRequest, *, commit: bool = False
    ) -> ApprovalRequest:
        """Persist a new `ApprovalRequest`, guarding unique `idempotency_key`.

        Inputs:
            approval: Unpersisted `ApprovalRequest` ORM instance.
            commit: When `True`, commits immediately; otherwise flushes only.

        Outputs:
            The persisted `ApprovalRequest` instance.

        Side effects:
            Inserts inside a nested savepoint and flushes.

        Errors:
            Raises `IdempotencyConflictError` if `idempotency_key` already exists.
        """
        try:
            with self._session.begin_nested():
                self._session.add(approval)
                self._session.flush()
        except IntegrityError as exc:
            existing = self.get_by_idempotency_key(approval.idempotency_key)
            if existing is not None:
                raise IdempotencyConflictError(
                    entity_name="approval_request",
                    idempotency_key=approval.idempotency_key,
                ) from exc
            raise
        _maybe_commit(self._session, commit)
        return approval

    def get_by_id(self, approval_id: uuid.UUID) -> ApprovalRequest | None:
        """Fetch an approval request by primary key `id`, or `None` if absent."""
        stmt = select(ApprovalRequest).where(ApprovalRequest.id == approval_id)
        return self._session.execute(stmt).scalar_one_or_none()

    def get_by_idempotency_key(self, idempotency_key: str) -> ApprovalRequest | None:
        """Fetch an approval request by its unique `idempotency_key`."""
        return find_by_idempotency_key(self._session, ApprovalRequest, idempotency_key)

    def get_or_create(
        self,
        *,
        idempotency_key: str,
        creator: Callable[[], ApprovalRequest],
        commit: bool = False,
    ) -> tuple[ApprovalRequest, bool]:
        """Return an existing approval request for `idempotency_key` or create it."""
        approval, existed = get_or_create_idempotent(
            self._session,
            ApprovalRequest,
            idempotency_key,
            creator,
        )
        if not existed:
            _maybe_commit(self._session, commit)
        return approval, existed

    def list_by_ticket(self, ticket_id: uuid.UUID) -> list[ApprovalRequest]:
        """Return all approval requests associated with a given ticket."""
        stmt = select(ApprovalRequest).where(ApprovalRequest.ticket_id == ticket_id)
        return list(self._session.execute(stmt).scalars().all())

    def list_pending(
        self, *, limit: int = 50, offset: int = 0
    ) -> list[ApprovalRequest]:
        """List `PENDING` HITL approval requests with pagination."""
        if limit < 1:
            raise ValueError("limit must be >= 1.")
        if offset < 0:
            raise ValueError("offset must be >= 0.")
        stmt = (
            select(ApprovalRequest)
            .where(ApprovalRequest.status == ApprovalStatus.PENDING)
            .limit(limit)
            .offset(offset)
        )
        return list(self._session.execute(stmt).scalars().all())

    def record_decision(
        self,
        *,
        approval_id: uuid.UUID,
        status: ApprovalStatus,
        approver_id: uuid.UUID,
        decision_reason: str | None = None,
        decided_at: datetime | None = None,
        commit: bool = False,
    ) -> ApprovalRequest:
        """Transition a `PENDING` approval request to `APPROVED` or `REJECTED`.

        Inputs:
            approval_id: Target approval request UUID.
            status: Decision status (`APPROVED` or `REJECTED`).
            approver_id: UUID of the `SUPPORT_AGENT` or `ADMIN` reviewer.
            decision_reason: Optional human rationale for the decision.
            decided_at: Optional decision timestamp (defaults to UTC now).
            commit: When `True`, commits the transaction.

        Outputs:
            The updated `ApprovalRequest` instance.

        Side effects:
            Executes a conditional parameterized `UPDATE ... WHERE id = :id
            AND status = 'PENDING'` so concurrent duplicate decisions cannot
            overwrite a completed decision.

        Errors:
            Raises `ValueError` if `status == ApprovalStatus.PENDING`.
            Raises `EntityNotFoundError` if the approval request does not exist.
            Raises `OptimisticLockConflictError` if the approval was already decided.
        """
        if status == ApprovalStatus.PENDING:
            raise ValueError("Decision status must be APPROVED or REJECTED.")

        timestamp = decided_at or datetime.now(UTC)
        stmt = (
            update(ApprovalRequest)
            .where(
                and_(
                    ApprovalRequest.id == approval_id,
                    ApprovalRequest.status == ApprovalStatus.PENDING,
                )
            )
            .values(
                status=status,
                approver_id=approver_id,
                decision_reason=decision_reason,
                decided_at=timestamp,
            )
        )
        result = self._session.execute(stmt)
        if result.rowcount == 0:
            existing = self.get_by_id(approval_id)
            if existing is None:
                raise EntityNotFoundError("approval_request", approval_id)
            raise OptimisticLockConflictError(
                entity_name="approval_request",
                entity_id=approval_id,
                expected_version=0,
                current_version=1,
            )

        self._session.flush()
        _maybe_commit(self._session, commit)
        return self._session.execute(
            select(ApprovalRequest)
            .where(ApprovalRequest.id == approval_id)
            .execution_options(populate_existing=True)
        ).scalar_one()


class ImmutableAuditLogRepository:
    """Strictly append-only SQLAlchemy 2.x repository for `audit_logs`.

    By design, this repository exposes NO `update` or `delete` methods; ORM
    and PostgreSQL triggers further enforce immutability at write time.
    """

    def __init__(self, session: Session) -> None:
        """Bind repository to an active SQLAlchemy `Session`."""
        self._session = session

    def append(self, entry: AuditLog, *, commit: bool = False) -> AuditLog:
        """Insert a single immutable `AuditLog` record.

        Inputs:
            entry: Unpersisted `AuditLog` ORM instance.
            commit: When `True`, commits immediately; otherwise flushes only.

        Outputs:
            The persisted `AuditLog` instance.

        Side effects:
            Appends one row to `audit_logs`.

        Errors:
            Propagates SQLAlchemy integrity or database errors.
        """
        self._session.add(entry)
        self._session.flush()
        _maybe_commit(self._session, commit)
        return entry

    def list_by_ticket(self, ticket_id: uuid.UUID) -> list[AuditLog]:
        """Return audit log entries for a ticket ordered chronologically."""
        stmt = (
            select(AuditLog)
            .where(AuditLog.ticket_id == ticket_id)
            .order_by(AuditLog.created_at.asc())
        )
        return list(self._session.execute(stmt).scalars().all())

    def list_by_request_id(self, request_id: str) -> list[AuditLog]:
        """Return audit log entries correlated with `request_id`."""
        stmt = (
            select(AuditLog)
            .where(AuditLog.request_id == request_id)
            .order_by(AuditLog.created_at.asc())
        )
        return list(self._session.execute(stmt).scalars().all())


class MockOrdersRepository:
    """Ownership-scoped SQLAlchemy 2.x repository for MVP mock `orders`."""

    def __init__(self, session: Session) -> None:
        """Bind repository to an active SQLAlchemy `Session`."""
        self._session = session

    def get_for_customer(
        self, *, order_id: str, customer_id: uuid.UUID
    ) -> Order | None:
        """Fetch an order ONLY if it belongs to `customer_id`.

        Inputs:
            order_id: Order primary key string (e.g., `"ORD-1001"`).
            customer_id: UUID of the ticket's owning customer.

        Outputs:
            Matching `Order` when owned by `customer_id`; `None` otherwise
            (preventing cross-customer data leakage).

        Side effects:
            Executes a parameterized `SELECT`.

        Errors:
            None.
        """
        stmt = select(Order).where(
            and_(Order.order_id == order_id, Order.customer_id == customer_id)
        )
        return self._session.execute(stmt).scalar_one_or_none()

    def exists_by_order_id(self, order_id: str) -> bool:
        """Check whether an order ID exists without returning any order fields.

        Useful for distinguishing missing orders from cross-customer ownership
        denials when recording `DENIED` tool-call audit events.
        """
        stmt = select(Order.order_id).where(Order.order_id == order_id)
        return self._session.execute(stmt).scalar_one_or_none() is not None

    def list_for_customer(self, customer_id: uuid.UUID) -> list[Order]:
        """List all mock orders belonging strictly to `customer_id`."""
        stmt = (
            select(Order)
            .where(Order.customer_id == customer_id)
            .order_by(Order.order_id.asc())
        )
        return list(self._session.execute(stmt).scalars().all())


class PgVectorEmbeddingsRepository:
    """SQLAlchemy 2.x + `pgvector` repository for versioned KB documents/chunks."""

    def __init__(self, session: Session) -> None:
        """Bind repository to an active SQLAlchemy `Session`."""
        self._session = session

    def build_similarity_search_query(
        self,
        *,
        query_embedding: Sequence[float],
        doc_version: str | None = None,
        top_k: int = 4,
    ):
        """Construct the parameterized `pgvector` cosine similarity query.

        Strictly filters `kb_chunks.is_active = true` and
        `kb_documents.is_active = true`, plus optional `doc_version` matching on
        both tables, ordering ascending by cosine distance (`<=>`).

        Inputs:
            query_embedding: Embedding vector of length `EMBEDDING_DIMENSIONS`.
            doc_version: Optional version label to filter strictly.
            top_k: Maximum number of results to return (`>= 1`).

        Outputs:
            SQLAlchemy 2.x `Select` statement selecting
            `(KBChunk, distance, KBDocument.doc_id, KBDocument.title)`.

        Side effects:
            None (pure query builder).

        Errors:
            Raises `ValueError` if `top_k < 1` or embedding length != 384.
        """
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        vector = _validate_embedding(query_embedding)
        distance = KBChunk.embedding.cosine_distance(vector).label("cosine_distance")

        filters = [
            KBChunk.is_active.is_(True),
            KBDocument.is_active.is_(True),
        ]
        if doc_version is not None:
            filters.append(KBChunk.doc_version == doc_version)
            filters.append(KBDocument.doc_version == doc_version)

        return (
            select(KBChunk, distance, KBDocument.doc_id, KBDocument.title)
            .join(KBDocument, KBChunk.document_id == KBDocument.id)
            .where(and_(*filters))
            .order_by(distance.asc())
            .limit(top_k)
        )

    def search_similar(
        self,
        *,
        query_embedding: Sequence[float],
        doc_version: str | None = None,
        top_k: int = 4,
    ) -> list[KBChunkSearchResult]:
        """Run `pgvector` cosine similarity search over active KB chunks.

        Inputs:
            query_embedding: Query vector matching `Vector(384)` (`OD-003`).
            doc_version: Optional version string filter.
            top_k: Maximum active chunks to return (`>= 1`).

        Outputs:
            Ordered list of `KBChunkSearchResult` (closest match first) with
            `similarity = max(0.0, 1.0 - distance)`.

        Side effects:
            Executes a parameterized PostgreSQL + `pgvector` query.

        Errors:
            Raises `ValueError` on invalid `top_k` or vector dimension.
        """
        stmt = self.build_similarity_search_query(
            query_embedding=query_embedding,
            doc_version=doc_version,
            top_k=top_k,
        )
        rows = self._session.execute(stmt).all()
        results: list[KBChunkSearchResult] = []
        for chunk, raw_distance, doc_id, doc_title in rows:
            dist = float(raw_distance)
            results.append(
                KBChunkSearchResult(
                    chunk=chunk,
                    distance=dist,
                    similarity=max(0.0, 1.0 - dist),
                    doc_id=doc_id,
                    document_title=doc_title,
                )
            )
        return results

    def get_document_by_id_and_version(
        self, *, doc_id: str, doc_version: str
    ) -> KBDocument | None:
        """Fetch a `KBDocument` row matching `(doc_id, doc_version)`, or `None`.

        Inputs:
            doc_id: Logical KB document identifier (e.g., `"refund-policy"`).
            doc_version: Version label (e.g., `"v3"`).

        Outputs:
            Matching `KBDocument` instance, or `None` when not yet indexed.

        Side effects:
            Executes a parameterized `SELECT`.

        Errors:
            None.
        """
        stmt = select(KBDocument).where(
            and_(KBDocument.doc_id == doc_id, KBDocument.doc_version == doc_version)
        )
        return self._session.execute(stmt).scalar_one_or_none()

    def count_chunks_for_document(self, document_id: uuid.UUID) -> int:
        """Return the number of `kb_chunks` rows belonging to `document_id`.

        Inputs:
            document_id: Primary key UUID of a `kb_documents` row.

        Outputs:
            Non-negative integer chunk count.

        Side effects:
            Executes a parameterized `SELECT COUNT(*)`.

        Errors:
            None.
        """
        stmt = select(func.count(KBChunk.id)).where(KBChunk.document_id == document_id)
        return int(self._session.execute(stmt).scalar_one() or 0)

    def deactivate_document_versions(
        self,
        *,
        doc_id: str,
        exclude_version: str | None = None,
        commit: bool = False,
    ) -> int:
        """Deactivate prior versions of `doc_id` across documents and chunks.

        Inputs:
            doc_id: Logical KB document identifier.
            exclude_version: Optional version string to leave untouched.
            commit: When `True`, commits immediately.

        Outputs:
            Number of `kb_documents` rows deactivated.

        Side effects:
            Updates `is_active = false` on matching `kb_documents` and their
            associated `kb_chunks` rows inside the active transaction.

        Errors:
            Propagates SQLAlchemy errors on DB failure.
        """
        doc_filters = [KBDocument.doc_id == doc_id, KBDocument.is_active.is_(True)]
        if exclude_version is not None:
            doc_filters.append(KBDocument.doc_version != exclude_version)

        doc_ids_subq = select(KBDocument.id).where(and_(*doc_filters))
        self._session.execute(
            update(KBChunk)
            .where(and_(KBChunk.document_id.in_(doc_ids_subq), KBChunk.is_active.is_(True)))
            .values(is_active=False)
        )
        result = self._session.execute(
            update(KBDocument).where(and_(*doc_filters)).values(is_active=False)
        )
        self._session.flush()
        _maybe_commit(self._session, commit)
        return int(result.rowcount or 0)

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
        """Atomically deactivate previous versions and insert a new active version.

        Inputs:
            doc_id: Logical KB document identifier.
            title: Human-readable document title.
            doc_version: New version tag (e.g., `"v3"`).
            chunks: Sequence of `KBChunkInput` items to embed and activate.
            metadata: Optional JSON metadata stored on `kb_documents`.
            commit: When `True`, commits the swap transaction atomically.

        Outputs:
            The newly created active `KBDocument` row.

        Side effects:
            Deactivates all existing active rows for `doc_id` (both
            `kb_documents` and `kb_chunks`) and inserts the new active document
            and validated `Vector(384)` chunks in the same transaction.

        Errors:
            Raises `ValueError` if any chunk embedding has length != 384.
        """
        # Validate every vector before mutating the database state.
        validated_embeddings = [_validate_embedding(c.embedding) for c in chunks]

        self.deactivate_document_versions(
            doc_id=doc_id,
            exclude_version=doc_version,
            commit=False,
        )

        document = KBDocument(
            doc_id=doc_id,
            title=title,
            doc_version=doc_version,
            is_active=True,
            metadata_=metadata or {},
        )
        self._session.add(document)
        self._session.flush()

        for chunk_input, embedding in zip(chunks, validated_embeddings, strict=True):
            self._session.add(
                KBChunk(
                    document_id=document.id,
                    content=chunk_input.content,
                    embedding=embedding,
                    metadata_=chunk_input.metadata,
                    is_active=True,
                    doc_version=doc_version,
                )
            )
        self._session.flush()
        _maybe_commit(self._session, commit)
        return document


# ---------------------------------------------------------------------------
# Child-Table Persistence Helpers
# ---------------------------------------------------------------------------


class TicketClassificationRepository:
    """Persistence helper for `ticket_classifications` rows."""

    def __init__(self, session: Session) -> None:
        """Bind repository to an active SQLAlchemy `Session`."""
        self._session = session

    def create(
        self, classification: TicketClassification, *, commit: bool = False
    ) -> TicketClassification:
        """Insert a validated or fallback classification record for a ticket."""
        self._session.add(classification)
        self._session.flush()
        _maybe_commit(self._session, commit)
        return classification

    def get_latest_for_ticket(self, ticket_id: uuid.UUID) -> TicketClassification | None:
        """Return the most recent classification record for `ticket_id`."""
        stmt = (
            select(TicketClassification)
            .where(TicketClassification.ticket_id == ticket_id)
            .order_by(TicketClassification.created_at.desc())
            .limit(1)
        )
        return self._session.execute(stmt).scalar_one_or_none()

    def list_for_ticket(self, ticket_id: uuid.UUID) -> list[TicketClassification]:
        """Return all classification records for `ticket_id`, newest first."""
        stmt = (
            select(TicketClassification)
            .where(TicketClassification.ticket_id == ticket_id)
            .order_by(TicketClassification.created_at.desc())
        )
        return list(self._session.execute(stmt).scalars().all())


class TicketDraftRepository:
    """Persistence helper for `ticket_drafts` rows."""

    def __init__(self, session: Session) -> None:
        """Bind repository to an active SQLAlchemy `Session`."""
        self._session = session

    def create(self, draft: TicketDraft, *, commit: bool = False) -> TicketDraft:
        """Insert a grounded or `INSUFFICIENT_CONTEXT` draft reply."""
        self._session.add(draft)
        self._session.flush()
        _maybe_commit(self._session, commit)
        return draft

    def get_latest_for_ticket(self, ticket_id: uuid.UUID) -> TicketDraft | None:
        """Return the latest draft reply for `ticket_id`."""
        stmt = (
            select(TicketDraft)
            .where(TicketDraft.ticket_id == ticket_id)
            .order_by(TicketDraft.created_at.desc())
            .limit(1)
        )
        return self._session.execute(stmt).scalar_one_or_none()

    def list_for_ticket(self, ticket_id: uuid.UUID) -> list[TicketDraft]:
        """Return all draft replies for `ticket_id`, newest first."""
        stmt = (
            select(TicketDraft)
            .where(TicketDraft.ticket_id == ticket_id)
            .order_by(TicketDraft.created_at.desc())
        )
        return list(self._session.execute(stmt).scalars().all())


class ToolCallLogRepository:
    """Persistence helper for `tool_call_logs` rows."""

    def __init__(self, session: Session) -> None:
        """Bind repository to an active SQLAlchemy `Session`."""
        self._session = session

    def create(self, log: ToolCallLog, *, commit: bool = False) -> ToolCallLog:
        """Insert a tool invocation audit record (`EXECUTED|GATED|DENIED|FAILED`)."""
        self._session.add(log)
        self._session.flush()
        _maybe_commit(self._session, commit)
        return log

    def list_for_ticket(self, ticket_id: uuid.UUID) -> list[ToolCallLog]:
        """Return all tool-call log rows for `ticket_id` chronologically."""
        stmt = (
            select(ToolCallLog)
            .where(ToolCallLog.ticket_id == ticket_id)
            .order_by(ToolCallLog.created_at.asc())
        )
        return list(self._session.execute(stmt).scalars().all())


# ---------------------------------------------------------------------------
# Admin Metrics SQL Aggregate Queries (Phase 6 — GET /admin/metrics)
# ---------------------------------------------------------------------------


class AdminMetricsRepository:
    """Parameterized SQLAlchemy 2.x aggregate queries for `GET /admin/metrics`."""

    _NUMERIC_REGEX = r"^[0-9]+(\.[0-9]+)?$"

    def __init__(self, session: Session) -> None:
        """Bind repository to an active SQLAlchemy `Session`."""
        self._session = session

    @staticmethod
    def _time_filters(
        column: Any,
        since: datetime | None,
        until: datetime | None,
    ) -> list[Any]:
        """Build inclusive UTC timestamp range predicates for `column`."""
        filters: list[Any] = []
        if since is not None:
            filters.append(column >= since)
        if until is not None:
            filters.append(column <= until)
        return filters

    def ticket_counts_by_status(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> dict[str, int]:
        """Return ticket volume grouped by lifecycle status."""
        stmt = select(Ticket.status, func.count(Ticket.id))
        filters = self._time_filters(Ticket.created_at, since, until)
        if filters:
            stmt = stmt.where(and_(*filters))
        stmt = stmt.group_by(Ticket.status)
        rows = self._session.execute(stmt).all()
        counts = {status.value: 0 for status in TicketStatus}
        for status, total in rows:
            key = status.value if isinstance(status, TicketStatus) else str(status)
            counts[key] = int(total)
        return counts

    def resolution_and_escalation_stats(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> dict[str, int | float | None]:
        """Return resolution, escalation, manual-triage counts, and avg resolution time."""
        stmt = select(
            func.count(Ticket.id).label("total_tickets"),
            func.sum(case((Ticket.status == TicketStatus.RESOLVED, 1), else_=0)).label(
                "resolved_count"
            ),
            func.sum(case((Ticket.status == TicketStatus.ESCALATED, 1), else_=0)).label(
                "escalated_count"
            ),
            func.sum(
                case((Ticket.status == TicketStatus.MANUAL_TRIAGE, 1), else_=0)
            ).label("manual_triage_count"),
            func.avg(
                case(
                    (
                        Ticket.status == TicketStatus.RESOLVED,
                        func.extract("epoch", Ticket.updated_at - Ticket.created_at),
                    ),
                    else_=None,
                )
            ).label("avg_resolution_seconds"),
        )
        filters = self._time_filters(Ticket.created_at, since, until)
        if filters:
            stmt = stmt.where(and_(*filters))
        row = self._session.execute(stmt).one()
        avg_seconds = (
            float(row.avg_resolution_seconds)
            if row.avg_resolution_seconds is not None
            else None
        )
        return {
            "total_tickets": int(row.total_tickets or 0),
            "resolved_count": int(row.resolved_count or 0),
            "escalated_count": int(row.escalated_count or 0),
            "manual_triage_count": int(row.manual_triage_count or 0),
            "avg_resolution_seconds": avg_seconds,
        }

    def resolution_percentiles(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> dict[str, float | None]:
        """Return p50 and p95 resolution times (seconds) for resolved tickets."""
        duration_expr = func.extract("epoch", Ticket.updated_at - Ticket.created_at)
        filters = [Ticket.status == TicketStatus.RESOLVED]
        filters.extend(self._time_filters(Ticket.created_at, since, until))
        stmt = select(
            func.percentile_cont(0.5).within_group(duration_expr).label("p50_seconds"),
            func.percentile_cont(0.95).within_group(duration_expr).label("p95_seconds"),
        ).where(and_(*filters))
        row = self._session.execute(stmt).one()
        return {
            "p50_resolution_seconds": (
                float(row.p50_seconds) if row.p50_seconds is not None else None
            ),
            "p95_resolution_seconds": (
                float(row.p95_seconds) if row.p95_seconds is not None else None
            ),
        }

    def classification_fallback_stats(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        prompt_version: str | None = None,
    ) -> dict[str, int | float]:
        """Return total classifications, fallback count, and fallback rate."""
        stmt = select(
            func.count(TicketClassification.id).label("total"),
            func.sum(
                case((TicketClassification.is_fallback.is_(True), 1), else_=0)
            ).label("fallback_count"),
        )
        filters = self._time_filters(TicketClassification.created_at, since, until)
        if prompt_version is not None:
            filters.append(TicketClassification.prompt_version == prompt_version)
        if filters:
            stmt = stmt.where(and_(*filters))
        row = self._session.execute(stmt).one()
        total = int(row.total or 0)
        fallback_count = int(row.fallback_count or 0)
        return {
            "total_classifications": total,
            "fallback_count": fallback_count,
            "fallback_rate": (fallback_count / total) if total > 0 else 0.0,
        }

    def tool_call_stats(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> dict[str, int]:
        """Return tool-call log counts grouped by execution status."""
        stmt = select(ToolCallLog.status, func.count(ToolCallLog.id))
        filters = self._time_filters(ToolCallLog.created_at, since, until)
        if filters:
            stmt = stmt.where(and_(*filters))
        stmt = stmt.group_by(ToolCallLog.status)
        rows = self._session.execute(stmt).all()
        counts = {status.value: 0 for status in ToolCallStatus}
        for status, total in rows:
            key = status.value if isinstance(status, ToolCallStatus) else str(status)
            counts[key] = int(total)
        return counts

    def rag_coverage_stats(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        prompt_version: str | None = None,
        doc_version: str | None = None,
    ) -> dict[str, int | float]:
        """Return draft grounding coverage and `INSUFFICIENT_CONTEXT` rate."""
        stmt = select(
            func.count(TicketDraft.id).label("total_drafts"),
            func.sum(case((TicketDraft.context_flag == "OK", 1), else_=0)).label(
                "ok_count"
            ),
            func.sum(
                case(
                    (TicketDraft.context_flag == "INSUFFICIENT_CONTEXT", 1),
                    else_=0,
                )
            ).label("insufficient_context_count"),
            func.avg(func.jsonb_array_length(TicketDraft.cited_chunk_ids)).label(
                "avg_cited_chunks"
            ),
        )
        filters = self._time_filters(TicketDraft.created_at, since, until)
        if prompt_version is not None:
            filters.append(TicketDraft.prompt_version == prompt_version)
        if doc_version is not None:
            doc_ticket_ids = select(AuditLog.ticket_id).where(
                AuditLog.details["doc_version"].astext == doc_version
            )
            filters.append(TicketDraft.ticket_id.in_(doc_ticket_ids))
        if filters:
            stmt = stmt.where(and_(*filters))
        row = self._session.execute(stmt).one()
        total = int(row.total_drafts or 0)
        insufficient = int(row.insufficient_context_count or 0)
        return {
            "total_drafts": total,
            "ok_count": int(row.ok_count or 0),
            "insufficient_context_count": insufficient,
            "insufficient_context_rate": (insufficient / total) if total > 0 else 0.0,
            "avg_cited_chunks": (
                float(row.avg_cited_chunks) if row.avg_cited_chunks is not None else 0.0
            ),
        }

    def rag_cited_draft_count(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        prompt_version: str | None = None,
        doc_version: str | None = None,
    ) -> int:
        """Return count of drafts containing at least one cited KB chunk ID."""
        filters = [func.jsonb_array_length(TicketDraft.cited_chunk_ids) > 0]
        filters.extend(self._time_filters(TicketDraft.created_at, since, until))
        if prompt_version is not None:
            filters.append(TicketDraft.prompt_version == prompt_version)
        if doc_version is not None:
            doc_ticket_ids = select(AuditLog.ticket_id).where(
                AuditLog.details["doc_version"].astext == doc_version
            )
            filters.append(TicketDraft.ticket_id.in_(doc_ticket_ids))
        stmt = select(func.count(TicketDraft.id)).where(and_(*filters))
        return int(self._session.execute(stmt).scalar_one() or 0)

    def approval_stats(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> dict[str, int | float]:
        """Return approval request counts grouped by status and rejection rate."""
        stmt = select(ApprovalRequest.status, func.count(ApprovalRequest.id))
        if since is not None:
            stmt = stmt.where(
                or_(
                    ApprovalRequest.decided_at.is_(None),
                    ApprovalRequest.decided_at >= since,
                )
            )
        if until is not None:
            stmt = stmt.where(
                or_(
                    ApprovalRequest.decided_at.is_(None),
                    ApprovalRequest.decided_at <= until,
                )
            )
        stmt = stmt.group_by(ApprovalRequest.status)
        rows = self._session.execute(stmt).all()
        counts = {status.value: 0 for status in ApprovalStatus}
        for status, total in rows:
            key = status.value if isinstance(status, ApprovalStatus) else str(status)
            counts[key] = int(total)
        decided = counts[ApprovalStatus.APPROVED.value] + counts[ApprovalStatus.REJECTED.value]
        return {
            **counts,
            "rejection_rate": (
                counts[ApprovalStatus.REJECTED.value] / decided if decided > 0 else 0.0
            ),
        }

    def approval_audit_edit_stats(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        prompt_version: str | None = None,
    ) -> dict[str, int | float]:
        """Aggregate approved-as-is, edited, redraft, and rejected counts from `audit_logs`."""
        edited_flag = AuditLog.details["edited_reply_provided"].astext
        stmt = select(
            func.sum(
                case(
                    (
                        and_(
                            AuditLog.action == "APPROVAL_APPROVED",
                            or_(edited_flag.is_(None), edited_flag != "true"),
                        ),
                        1,
                    ),
                    else_=0,
                )
            ).label("approved_as_is_count"),
            func.sum(
                case(
                    (
                        and_(
                            AuditLog.action == "APPROVAL_APPROVED",
                            edited_flag == "true",
                        ),
                        1,
                    ),
                    else_=0,
                )
            ).label("approved_with_edit_count"),
            func.sum(
                case((AuditLog.action == "APPROVAL_REDRAFT_REQUESTED", 1), else_=0)
            ).label("redraft_requested_count"),
            func.sum(
                case((AuditLog.action == "APPROVAL_REJECTED", 1), else_=0)
            ).label("rejected_count"),
        )
        filters = self._time_filters(AuditLog.created_at, since, until)
        if prompt_version is not None:
            filters.append(AuditLog.prompt_version == prompt_version)
        if filters:
            stmt = stmt.where(and_(*filters))
        row = self._session.execute(stmt).one()
        approved_as_is = int(row.approved_as_is_count or 0)
        approved_with_edit = int(row.approved_with_edit_count or 0)
        redraft_requested = int(row.redraft_requested_count or 0)
        rejected = int(row.rejected_count or 0)
        total_reviewed = approved_as_is + approved_with_edit + redraft_requested + rejected
        edit_total = approved_with_edit + redraft_requested
        return {
            "approved_as_is_count": approved_as_is,
            "approved_with_edit_count": approved_with_edit,
            "redraft_requested_count": redraft_requested,
            "rejected_count": rejected,
            "edit_rate": (edit_total / total_reviewed) if total_reviewed > 0 else 0.0,
        }

    def llm_error_and_latency_stats(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        prompt_version: str | None = None,
    ) -> dict[str, Any]:
        """Return latency percentiles and timeout / 429 / circuit-open counts from logs."""
        audit_reason = AuditLog.details["reason"].astext
        audit_error_type = AuditLog.details["error_type"].astext
        audit_status_code = AuditLog.details["status_code"].astext

        audit_filters = self._time_filters(AuditLog.created_at, since, until)
        if prompt_version is not None:
            audit_filters.append(AuditLog.prompt_version == prompt_version)

        audit_err_stmt = select(
            func.sum(
                case(
                    (
                        or_(
                            audit_reason.in_(("fallback_timeout", "deferred_timeout")),
                            audit_error_type == "timeout",
                            AuditLog.action.ilike("%TIMEOUT%"),
                        ),
                        1,
                    ),
                    else_=0,
                )
            ).label("timeout_count"),
            func.sum(
                case(
                    (
                        or_(
                            audit_reason == "deferred_rate_limit",
                            audit_status_code == "429",
                            audit_error_type == "rate_limit",
                            AuditLog.action == "RATE_LIMIT_429",
                        ),
                        1,
                    ),
                    else_=0,
                )
            ).label("rate_limit_429_count"),
            func.sum(
                case(
                    (
                        or_(
                            audit_reason == "deferred_circuit_open",
                            audit_error_type == "circuit_open",
                        ),
                        1,
                    ),
                    else_=0,
                )
            ).label("circuit_open_count"),
        )
        if audit_filters:
            audit_err_stmt = audit_err_stmt.where(and_(*audit_filters))
        audit_err_row = self._session.execute(audit_err_stmt).one()

        tool_error_type = ToolCallLog.output_payload["error_type"].astext
        tool_status_code = ToolCallLog.output_payload["status_code"].astext
        tool_filters = self._time_filters(ToolCallLog.created_at, since, until)
        tool_err_stmt = select(
            func.sum(case((tool_error_type == "timeout", 1), else_=0)).label(
                "timeout_count"
            ),
            func.sum(
                case(
                    (
                        or_(
                            tool_status_code == "429",
                            tool_error_type == "rate_limit",
                        ),
                        1,
                    ),
                    else_=0,
                )
            ).label("rate_limit_429_count"),
            func.sum(case((tool_error_type == "circuit_open", 1), else_=0)).label(
                "circuit_open_count"
            ),
        )
        if tool_filters:
            tool_err_stmt = tool_err_stmt.where(and_(*tool_filters))
        tool_err_row = self._session.execute(tool_err_stmt).one()

        # Safely cast numeric `latency_ms` strings from both JSONB telemetry tables.
        tool_lat_text = ToolCallLog.output_payload["latency_ms"].astext
        tool_lat_q = select(
            cast(tool_lat_text, Float).label("latency_ms")
        ).where(
            and_(
                tool_lat_text.is_not(None),
                tool_lat_text.op("~")(literal_column(f"'{self._NUMERIC_REGEX}'")),
                *tool_filters,
            )
        )
        audit_lat_text = AuditLog.details["latency_ms"].astext
        audit_lat_q = select(
            cast(audit_lat_text, Float).label("latency_ms")
        ).where(
            and_(
                audit_lat_text.is_not(None),
                audit_lat_text.op("~")(literal_column(f"'{self._NUMERIC_REGEX}'")),
                *audit_filters,
            )
        )
        combined = union_all(tool_lat_q, audit_lat_q).subquery("latency_samples")
        lat_stmt = select(
            func.count(combined.c.latency_ms).label("sample_count"),
            func.avg(combined.c.latency_ms).label("avg_ms"),
            func.min(combined.c.latency_ms).label("min_ms"),
            func.max(combined.c.latency_ms).label("max_ms"),
            func.percentile_cont(0.5)
            .within_group(combined.c.latency_ms)
            .label("p50_ms"),
            func.percentile_cont(0.95)
            .within_group(combined.c.latency_ms)
            .label("p95_ms"),
        )
        lat_row = self._session.execute(lat_stmt).one()
        sample_count = int(lat_row.sample_count or 0)

        return {
            "latency_ms": {
                "sample_count": sample_count,
                "avg_ms": float(lat_row.avg_ms) if lat_row.avg_ms is not None else None,
                "min_ms": float(lat_row.min_ms) if lat_row.min_ms is not None else None,
                "max_ms": float(lat_row.max_ms) if lat_row.max_ms is not None else None,
                "p50_ms": float(lat_row.p50_ms) if lat_row.p50_ms is not None else None,
                "p95_ms": float(lat_row.p95_ms) if lat_row.p95_ms is not None else None,
            },
            "timeout_count": int(audit_err_row.timeout_count or 0)
            + int(tool_err_row.timeout_count or 0),
            "rate_limit_429_count": int(audit_err_row.rate_limit_429_count or 0)
            + int(tool_err_row.rate_limit_429_count or 0),
            "circuit_open_count": int(audit_err_row.circuit_open_count or 0)
            + int(tool_err_row.circuit_open_count or 0),
        }

    def get_metrics_snapshot(self) -> dict[str, Any]:
        """Collect all aggregate admin metrics in one structured dictionary."""
        return {
            "tickets_by_status": self.ticket_counts_by_status(),
            "resolution": self.resolution_and_escalation_stats(),
            "classifications": self.classification_fallback_stats(),
            "tool_calls": self.tool_call_stats(),
            "rag_coverage": self.rag_coverage_stats(),
            "approvals": self.approval_stats(),
        }

    def get_full_metrics(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        prompt_version: str | None = None,
        doc_version: str | None = None,
    ) -> dict[str, Any]:
        """Collect complete T6.1 operational and AI-quality SQL metrics."""
        resolution = {
            **self.resolution_and_escalation_stats(since=since, until=until),
            **self.resolution_percentiles(since=since, until=until),
        }
        approvals_base = self.approval_stats(since=since, until=until)
        approvals_audit = self.approval_audit_edit_stats(
            since=since,
            until=until,
            prompt_version=prompt_version,
        )
        classifications = self.classification_fallback_stats(
            since=since,
            until=until,
            prompt_version=prompt_version,
        )
        llm_stats = self.llm_error_and_latency_stats(
            since=since,
            until=until,
            prompt_version=prompt_version,
        )
        rag_base = self.rag_coverage_stats(
            since=since,
            until=until,
            prompt_version=prompt_version,
            doc_version=doc_version,
        )
        cited_draft_count = self.rag_cited_draft_count(
            since=since,
            until=until,
            prompt_version=prompt_version,
            doc_version=doc_version,
        )
        total_drafts = int(rag_base["total_drafts"])
        citation_coverage_rate = (
            (cited_draft_count / total_drafts) if total_drafts > 0 else 0.0
        )

        return {
            "tickets_by_status": self.ticket_counts_by_status(since=since, until=until),
            "resolution": resolution,
            "approvals": {**approvals_base, **approvals_audit},
            "classifications": classifications,
            "llm_telemetry": {
                **llm_stats,
                "fallback_count": int(classifications["fallback_count"]),
            },
            "tool_calls": self.tool_call_stats(since=since, until=until),
            "rag_coverage": {
                **rag_base,
                "cited_draft_count": cited_draft_count,
                "citation_coverage_rate": citation_coverage_rate,
            },
        }


# Short ergonomic aliases aligned with T1.4 task terminology.
TicketRepo = TicketRepository
ApprovalRepo = ApprovalRequestRepository
AuditRepo = ImmutableAuditLogRepository
OrderRepo = MockOrdersRepository
VecRepo = PgVectorEmbeddingsRepository

__all__ = [
    "AdminMetricsRepoProtocol",
    "AdminMetricsRepository",
    "ApprovalRepo",
    "ApprovalRepoProtocol",
    "ApprovalRequestRepository",
    "AuditRepo",
    "AuditRepoProtocol",
    "EntityNotFoundError",
    "IdempotencyConflictError",
    "ImmutableAuditLogRepository",
    "KBChunkInput",
    "KBChunkSearchResult",
    "MockOrdersRepository",
    "OptimisticLockConflictError",
    "OrderRepo",
    "OrderRepoProtocol",
    "PgVectorEmbeddingsRepository",
    "RepositoryError",
    "TicketClassificationRepository",
    "TicketDraftRepository",
    "TicketRepo",
    "TicketRepoProtocol",
    "TicketRepository",
    "ToolCallLogRepository",
    "VecRepo",
    "VecRepoProtocol",
    "ensure_version_match",
    "find_by_idempotency_key",
    "get_or_create_idempotent",
]
