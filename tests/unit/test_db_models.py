"""Unit tests for `T1.1` SQLAlchemy 2.x models, `OD-003` config, and Alembic metadata.

Purpose:
    Verify all 10 relational/vector ORM tables locked in `OD-005`, pinned
    `OD-003` model and `Vector(384)` configuration, unique `idempotency_key`
    constraints, optimistic locking, append-only `audit_logs` ORM event
    safeguards, and Alembic script metadata without requiring a live DB.
"""

from pathlib import Path

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from pgvector.sqlalchemy import Vector
from sqlalchemy import UniqueConstraint, event, inspect

from core.config import Settings
from infrastructure.db.models import (
    EMBEDDING_DIMENSIONS,
    ApprovalRequest,
    AuditLog,
    AuditLogImmutableError,
    Base,
    KBChunk,
    KBDocument,
    Ticket,
    _prevent_audit_log_delete,
    _prevent_audit_log_update,
)

EXPECTED_TABLES = {
    "users",
    "orders",
    "tickets",
    "ticket_classifications",
    "ticket_drafts",
    "approval_requests",
    "tool_call_logs",
    "kb_documents",
    "kb_chunks",
    "audit_logs",
}


def test_od003_pinned_model_and_vector_defaults() -> None:
    """Settings and ORM constants must match the pinned OD-003 configuration."""
    settings = Settings(_env_file=None)
    assert settings.llm_model == "gemini-3.5-flash-lite"
    assert settings.llm_local_model == "gemini-3.5-flash-lite"
    assert settings.llm_mock_model == "gemini-3.5-flash-lite"
    assert settings.embedding_model == "gemini-embedding-2"
    assert settings.embedding_local_model == "gemini-embedding-2"
    assert settings.embedding_mock_model == "gemini-embedding-2"
    assert settings.embedding_dimensions == 384
    assert EMBEDDING_DIMENSIONS == settings.embedding_dimensions


def test_metadata_contains_exact_ten_erd_tables() -> None:
    """Base.metadata must declare exactly the 10 tables from Diagram 11 (OD-005)."""
    assert set(Base.metadata.tables.keys()) == EXPECTED_TABLES


def test_kb_chunks_embedding_vector_dimension_is_384() -> None:
    """`kb_chunks.embedding` must use `pgvector` `Vector(384)`."""
    embedding_col = KBChunk.__table__.c.embedding
    assert isinstance(embedding_col.type, Vector)
    assert embedding_col.type.dim == 384
    assert embedding_col.nullable is False


def test_tickets_redacted_body_optimistic_lock_and_idempotency_key() -> None:
    """`tickets` must persist `body_redacted`, enforce version locking, and UK idempotency."""
    table = Ticket.__table__
    assert "body_redacted" in table.c
    assert "body" not in table.c
    assert "version" in table.c
    assert Ticket.__mapper__.version_id_col is table.c.version

    unique_cols = {
        tuple(c.name for c in constraint.columns)
        for constraint in table.constraints
        if isinstance(constraint, UniqueConstraint)
    }
    assert ("idempotency_key",) in unique_cols


def test_approval_requests_unique_idempotency_key() -> None:
    """`approval_requests` must enforce uniqueness on `idempotency_key`."""
    unique_cols = {
        tuple(c.name for c in constraint.columns)
        for constraint in ApprovalRequest.__table__.constraints
        if isinstance(constraint, UniqueConstraint)
    }
    assert ("idempotency_key",) in unique_cols


def test_kb_documents_versioning_and_metadata_columns() -> None:
    """`kb_documents` must define `doc_id`, `doc_version`, `is_active`, and `metadata`."""
    cols = KBDocument.__table__.c
    for col_name in ("doc_id", "title", "doc_version", "is_active", "metadata", "indexed_at"):
        assert col_name in cols

    unique_cols = {
        tuple(c.name for c in constraint.columns)
        for constraint in KBDocument.__table__.constraints
        if isinstance(constraint, UniqueConstraint)
    }
    assert ("doc_id", "doc_version") in unique_cols


def test_audit_log_orm_event_listeners_block_mutation() -> None:
    """`audit_logs` must register append-only guards preventing UPDATE and DELETE."""
    assert event.contains(AuditLog, "before_update", _prevent_audit_log_update)
    assert event.contains(AuditLog, "before_delete", _prevent_audit_log_delete)

    mapper = inspect(AuditLog)
    dummy = AuditLog(action="test", request_id="req-1")

    with pytest.raises(AuditLogImmutableError, match="UPDATE"):
        _prevent_audit_log_update(mapper, None, dummy)

    with pytest.raises(AuditLogImmutableError, match="DELETE"):
        _prevent_audit_log_delete(mapper, None, dummy)


def test_alembic_configuration_and_initial_head() -> None:
    """Alembic config must resolve cleanly with `0001_initial_schema` as head revision."""
    ini_path = Path(__file__).resolve().parents[2] / "alembic.ini"
    alembic_cfg = Config(str(ini_path))
    script_dir = ScriptDirectory.from_config(alembic_cfg)
    assert script_dir.get_heads() == ["0001_initial_schema"]
