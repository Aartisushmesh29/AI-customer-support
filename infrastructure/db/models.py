"""SQLAlchemy 2.x ORM models for the 10-table ERD schema (`T1.1`, Diagram 11, `OD-005`).

Purpose:
    Define the unified PostgreSQL + `pgvector` relational and vector schema
    with explicit primary keys, foreign keys, check constraints, unique
    `idempotency_key` constraints, optimistic locking (`tickets.version`),
    fixed-dimension embeddings (`kb_chunks.embedding` as `Vector(384)` per
    `OD-003`), and append-only `audit_logs` ORM safeguards.

Inputs:
    Domain enums from `domain.entities` and the pinned `EMBEDDING_DIMENSIONS`
    constant (`384`) aligned with `core.config.Settings.embedding_dimensions`.
    Note: `gemini-embedding-2` supports flexible output dimensions in
    `128-3072` (`768`/`1536`/`3072` recommended), so `384` is an explicit
    project choice requiring consistent embedding truncation/config.

Outputs:
    Declarative `Base`, `EMBEDDING_DIMENSIONS`, `GATED_WRITE_TOOLS`,
    `AuditLogImmutableError`, and the 10 ORM model classes:
    `User`, `Order`, `Ticket`, `TicketClassification`, `TicketDraft`,
    `ApprovalRequest`, `ToolCallLog`, `KBDocument`, `KBChunk`, `AuditLog`.

Side effects:
    Registers SQLAlchemy `before_update` and `before_delete` event listeners
    on `AuditLog` to block mutation of immutable audit rows at the ORM layer.
    Importing this module opens no database connections.

Errors:
    Raises `AuditLogImmutableError` (subclass of `ValueError`) if code attempts
    to `UPDATE` or `DELETE` an `AuditLog` row via SQLAlchemy ORM operations.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    event,
    func,
    text,
)
from sqlalchemy import Enum as SAEnum
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from domain.entities import (
    ApprovalStatus,
    ContextFlag,
    Sentiment,
    TicketStatus,
    ToolCallStatus,
    Urgency,
    UserRole,
)

# Pinned vector dimension (OD-003). `gemini-embedding-2` supports flexible
# dimensions in 128-3072 (768/1536/3072 recommended); 384 is an explicit
# project choice requiring consistent truncation/config across all backends.
EMBEDDING_DIMENSIONS: int = 384

# Allowed HITL-gated write tools stored in `approval_requests.tool_name` (Diagram 10, 11).
GATED_WRITE_TOOLS: tuple[str, ...] = ("draft_refund", "escalate_ticket")

# Explicit naming convention keeps Alembic autogenerate & constraint diffs deterministic.
NAMING_CONVENTION: dict[str, str] = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Shared SQLAlchemy 2.x declarative base for all platform ORM models."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class AuditLogImmutableError(ValueError):
    """Raised when attempting to update or delete an append-only `audit_logs` row."""


class User(Base):
    """Platform identity table supporting `CUSTOMER`, `SUPPORT_AGENT`, and `ADMIN`."""

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    email: Mapped[str] = mapped_column(
        String(320),
        nullable=False,
        unique=True,
        index=True,
    )
    role: Mapped[UserRole] = mapped_column(
        SAEnum(
            UserRole,
            name="user_role",
            native_enum=False,
            create_constraint=True,
            validate_strings=True,
        ),
        nullable=False,
    )
    password_hash: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    orders: Mapped[list[Order]] = relationship(back_populates="customer")
    tickets: Mapped[list[Ticket]] = relationship(back_populates="customer")
    reviewed_approvals: Mapped[list[ApprovalRequest]] = relationship(back_populates="approver")
    audit_events: Mapped[list[AuditLog]] = relationship(back_populates="actor")


class Order(Base):
    """Mock order records scoped to customer ownership for tool-runner checks."""

    __tablename__ = "orders"

    __table_args__ = (
        CheckConstraint("amount >= 0", name="amount_non_negative"),
    )

    order_id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
    )
    customer_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )
    amount: Mapped[Decimal] = mapped_column(
        Numeric(12, 2),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    customer: Mapped[User] = relationship(back_populates="orders")
    tickets: Mapped[list[Ticket]] = relationship(back_populates="order")


class Ticket(Base):
    """Support ticket storing PII-redacted body (`OD-002`), state, and optimistic lock."""

    __tablename__ = "tickets"

    __table_args__ = (
        CheckConstraint("version >= 1", name="version_positive"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    customer_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    order_ref: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("orders.order_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    request_id: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
    )
    subject: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )
    body_redacted: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )
    status: Mapped[TicketStatus] = mapped_column(
        SAEnum(
            TicketStatus,
            name="ticket_status",
            native_enum=False,
            create_constraint=True,
            validate_strings=True,
        ),
        nullable=False,
        default=TicketStatus.OPEN,
        server_default=text(f"'{TicketStatus.OPEN.value}'"),
        index=True,
    )
    version: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=1,
        server_default=text("1"),
    )
    idempotency_key: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
        unique=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    __mapper_args__ = {"version_id_col": version}

    customer: Mapped[User] = relationship(back_populates="tickets")
    order: Mapped[Order | None] = relationship(back_populates="tickets")
    classifications: Mapped[list[TicketClassification]] = relationship(
        back_populates="ticket",
        cascade="all, delete-orphan",
    )
    drafts: Mapped[list[TicketDraft]] = relationship(
        back_populates="ticket",
        cascade="all, delete-orphan",
    )
    approval_requests: Mapped[list[ApprovalRequest]] = relationship(
        back_populates="ticket",
        cascade="all, delete-orphan",
    )
    tool_call_logs: Mapped[list[ToolCallLog]] = relationship(
        back_populates="ticket",
        cascade="all, delete-orphan",
    )
    audit_logs: Mapped[list[AuditLog]] = relationship(back_populates="ticket")


class TicketClassification(Base):
    """Pydantic-validated LLM triage output (or fallback record) per ticket."""

    __tablename__ = "ticket_classifications"

    __table_args__ = (
        CheckConstraint(
            "confidence_score >= 0.0 AND confidence_score <= 1.0",
            name="confidence_score_range",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    ticket_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tickets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    category: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )
    urgency: Mapped[Urgency] = mapped_column(
        SAEnum(
            Urgency,
            name="ticket_urgency",
            native_enum=False,
            create_constraint=True,
            validate_strings=True,
        ),
        nullable=False,
    )
    sentiment: Mapped[Sentiment] = mapped_column(
        SAEnum(
            Sentiment,
            name="ticket_sentiment",
            native_enum=False,
            create_constraint=True,
            validate_strings=True,
        ),
        nullable=False,
    )
    confidence_score: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )
    prompt_version: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )
    is_fallback: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    ticket: Mapped[Ticket] = relationship(back_populates="classifications")


class TicketDraft(Base):
    """Citation-grounded draft replies with `OK | INSUFFICIENT_CONTEXT` flag."""

    __tablename__ = "ticket_drafts"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    ticket_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tickets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    body: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )
    context_flag: Mapped[ContextFlag] = mapped_column(
        SAEnum(
            ContextFlag,
            name="draft_context_flag",
            native_enum=False,
            create_constraint=True,
            validate_strings=True,
        ),
        nullable=False,
    )
    cited_chunk_ids: Mapped[list[str]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    prompt_version: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    ticket: Mapped[Ticket] = relationship(back_populates="drafts")


class ApprovalRequest(Base):
    """HITL approval queue for gated write tools (`draft_refund`, `escalate_ticket`)."""

    __tablename__ = "approval_requests"

    __table_args__ = (
        CheckConstraint(
            "tool_name IN ('draft_refund', 'escalate_ticket')",
            name="tool_name_allowed",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    ticket_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tickets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    tool_name: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )
    tool_args: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )
    status: Mapped[ApprovalStatus] = mapped_column(
        SAEnum(
            ApprovalStatus,
            name="approval_status",
            native_enum=False,
            create_constraint=True,
            validate_strings=True,
        ),
        nullable=False,
        default=ApprovalStatus.PENDING,
        server_default=text(f"'{ApprovalStatus.PENDING.value}'"),
        index=True,
    )
    approver_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    idempotency_key: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
        unique=True,
    )
    decision_reason: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )
    decided_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    ticket: Mapped[Ticket] = relationship(back_populates="approval_requests")
    approver: Mapped[User | None] = relationship(back_populates="reviewed_approvals")


class ToolCallLog(Base):
    """Execution log for read and gated-write tool invocations (Diagram 10, 11)."""

    __tablename__ = "tool_call_logs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    ticket_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tickets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    tool_name: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )
    input_payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )
    output_payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )
    status: Mapped[ToolCallStatus] = mapped_column(
        SAEnum(
            ToolCallStatus,
            name="tool_call_status",
            native_enum=False,
            create_constraint=True,
            validate_strings=True,
        ),
        nullable=False,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    ticket: Mapped[Ticket] = relationship(back_populates="tool_call_logs")


class KBDocument(Base):
    """Versioned Markdown knowledge-base document metadata (Diagram 09, 11)."""

    __tablename__ = "kb_documents"

    __table_args__ = (
        UniqueConstraint("doc_id", "doc_version", name="uq_kb_documents_doc_id_version"),
        Index("ix_kb_documents_active_version", "is_active", "doc_version"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    doc_id: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
        index=True,
    )
    title: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )
    doc_version: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=text("true"),
        index=True,
    )
    # Column name in PostgreSQL is `metadata`; attribute uses `metadata_` to avoid
    # clashing with SQLAlchemy's declarative `Base.metadata`.
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )
    indexed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    chunks: Mapped[list[KBChunk]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
    )


class KBChunk(Base):
    """Vector-indexed KB chunk storing `pgvector` `Vector(384)` embeddings."""

    __tablename__ = "kb_chunks"

    __table_args__ = (
        Index("ix_kb_chunks_active_version", "is_active", "doc_version"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("kb_documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )
    embedding: Mapped[list[float]] = mapped_column(
        Vector(EMBEDDING_DIMENSIONS),
        nullable=False,
    )
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=text("true"),
        index=True,
    )
    doc_version: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
    )

    document: Mapped[KBDocument] = relationship(back_populates="chunks")


class AuditLog(Base):
    """Append-only immutable audit trail for ticket transitions and security events."""

    __tablename__ = "audit_logs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    ticket_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tickets.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    actor_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    action: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
    )
    from_status: Mapped[str | None] = mapped_column(
        String(32),
        nullable=True,
    )
    to_status: Mapped[str | None] = mapped_column(
        String(32),
        nullable=True,
    )
    prompt_version: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )
    request_id: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
    )
    details: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        index=True,
    )

    ticket: Mapped[Ticket] = relationship(back_populates="audit_logs")
    actor: Mapped[User | None] = relationship(back_populates="audit_events")


@event.listens_for(AuditLog, "before_update")
def _prevent_audit_log_update(mapper: Any, connection: Any, target: AuditLog) -> None:
    """Block ORM `UPDATE` operations on append-only `audit_logs` rows."""
    raise AuditLogImmutableError(
        "audit_logs is append-only; UPDATE operations are forbidden."
    )


@event.listens_for(AuditLog, "before_delete")
def _prevent_audit_log_delete(mapper: Any, connection: Any, target: AuditLog) -> None:
    """Block ORM `DELETE` operations on append-only `audit_logs` rows."""
    raise AuditLogImmutableError(
        "audit_logs is append-only; DELETE operations are forbidden."
    )


__all__ = [
    "ApprovalRequest",
    "AuditLog",
    "AuditLogImmutableError",
    "Base",
    "EMBEDDING_DIMENSIONS",
    "GATED_WRITE_TOOLS",
    "KBChunk",
    "KBDocument",
    "Order",
    "Ticket",
    "TicketClassification",
    "TicketDraft",
    "ToolCallLog",
    "User",
]
