"""Unit tests for `T1.4` persistence repositories (`infrastructure/db/repositories.py`).

Purpose:
    Verify repository contracts, strict parameterized SQLAlchemy 2.x query
    construction (no raw SQL string interpolation), optimistic locking conflict
    handling, `idempotency_key` deduplication/conflict translation, append-only
    `ImmutableAuditLogRepository`, ownership-scoped `MockOrdersRepository`,
    `PgVectorEmbeddingsRepository` active/version filtering & dimension checks,
    child-table helpers, and `AdminMetricsRepository` aggregate shapes without
    requiring a live PostgreSQL server.
"""

from __future__ import annotations

import ast
import inspect
import uuid
from contextlib import nullcontext
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError

from domain.entities import (
    ApprovalStatus,
    ContextFlag,
    Sentiment,
    TicketStatus,
    ToolCallStatus,
    Urgency,
)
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
from infrastructure.db.repositories import (
    AdminMetricsRepository,
    ApprovalRequestRepository,
    EntityNotFoundError,
    IdempotencyConflictError,
    ImmutableAuditLogRepository,
    KBChunkInput,
    MockOrdersRepository,
    OptimisticLockConflictError,
    PgVectorEmbeddingsRepository,
    TicketClassificationRepository,
    TicketDraftRepository,
    TicketRepository,
    ToolCallLogRepository,
    ensure_version_match,
    get_or_create_idempotent,
)

REPO_PATH = (
    Path(__file__).resolve().parents[2] / "infrastructure" / "db" / "repositories.py"
)


def _compile_pg(stmt) -> tuple[str, dict]:
    """Compile a SQLAlchemy statement using the PostgreSQL dialect."""
    compiled = stmt.compile(dialect=postgresql.dialect())
    return str(compiled), dict(compiled.params)


def _make_ticket(
    *,
    customer_id: uuid.UUID | None = None,
    idempotency_key: str = "idem-ticket-1",
    status: TicketStatus = TicketStatus.OPEN,
    version: int = 1,
) -> Ticket:
    return Ticket(
        id=uuid.uuid4(),
        customer_id=customer_id or uuid.uuid4(),
        request_id="req-001",
        subject="Late refund",
        body_redacted="My order is delayed [REDACTED_EMAIL]",
        status=status,
        version=version,
        idempotency_key=idempotency_key,
    )


def _make_approval(
    *,
    ticket_id: uuid.UUID | None = None,
    idempotency_key: str = "idem-approval-1",
    status: ApprovalStatus = ApprovalStatus.PENDING,
) -> ApprovalRequest:
    return ApprovalRequest(
        id=uuid.uuid4(),
        ticket_id=ticket_id or uuid.uuid4(),
        tool_name="draft_refund",
        tool_args={"order_id": "ORD-1001", "amount": "49.99"},
        status=status,
        idempotency_key=idempotency_key,
    )


def _make_unit_vector(dim: int = EMBEDDING_DIMENSIONS, hot_index: int = 0) -> list[float]:
    vec = [0.0] * dim
    vec[hot_index] = 1.0
    return vec


# ---------------------------------------------------------------------------
# 1. Parameterization / No Raw SQL String Interpolation
# ---------------------------------------------------------------------------


def test_repositories_contain_no_raw_sql_text_calls() -> None:
    """Repositories must use SQLAlchemy 2.x expressions with zero raw `text()`."""
    source = REPO_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "text":
                pytest.fail("Raw sqlalchemy.text() call found in repositories.py")
            if isinstance(node.func, ast.Attribute) and node.func.attr == "execute":
                if node.args and isinstance(node.args[0], (ast.Constant, ast.JoinedStr)):
                    pytest.fail("Raw SQL string passed to execute() in repositories.py")


# ---------------------------------------------------------------------------
# 2. Optimistic Locking Helpers & TicketRepository
# ---------------------------------------------------------------------------


def test_ensure_version_match_raises_optimistic_lock_conflict() -> None:
    """Matching versions pass; stale versions raise OptimisticLockConflictError."""
    ensure_version_match(current_version=2, expected_version=2, entity_id="t-1")

    with pytest.raises(OptimisticLockConflictError) as exc_info:
        ensure_version_match(current_version=3, expected_version=2, entity_id="t-1")
    assert isinstance(exc_info.value, OptimisticLockError)
    assert exc_info.value.expected_version == 2
    assert exc_info.value.current_version == 3


def test_ticket_update_with_version_conflict_vs_not_found() -> None:
    """Stale version raises OptimisticLockConflictError; missing raises EntityNotFoundError."""
    ticket_id = uuid.uuid4()

    # Case A: Ticket exists at version 2, caller supplies expected_version=1
    session_conflict = MagicMock()
    update_result = MagicMock(rowcount=0)
    version_result = MagicMock()
    version_result.scalar_one_or_none.return_value = 2
    session_conflict.execute.side_effect = [update_result, version_result]

    repo = TicketRepository(session_conflict)
    with pytest.raises(OptimisticLockConflictError) as exc_info:
        repo.update_with_version(
            ticket_id=ticket_id,
            expected_version=1,
            new_status=TicketStatus.TRIAGED,
        )
    assert exc_info.value.current_version == 2
    assert exc_info.value.expected_version == 1

    # Verify update SQL is parameterized with id AND version predicates
    update_stmt = session_conflict.execute.call_args_list[0].args[0]
    sql, params = _compile_pg(update_stmt)
    assert "UPDATE tickets SET" in sql
    assert "tickets.id =" in sql
    assert "tickets.version =" in sql
    assert ticket_id in params.values()
    assert 1 in params.values()

    # Case B: Ticket does not exist at all
    session_missing = MagicMock()
    missing_version_result = MagicMock()
    missing_version_result.scalar_one_or_none.return_value = None
    session_missing.execute.side_effect = [MagicMock(rowcount=0), missing_version_result]

    with pytest.raises(EntityNotFoundError):
        TicketRepository(session_missing).update_with_version(
            ticket_id=ticket_id,
            expected_version=1,
            new_status=TicketStatus.TRIAGED,
        )


def test_ticket_list_applies_customer_and_status_filters() -> None:
    """Role/customer-scoped listing must bind customer_id, status, limit, and offset."""
    session = MagicMock()
    result = MagicMock()
    result.scalars.return_value.all.return_value = []
    session.execute.return_value = result

    customer_id = uuid.uuid4()
    TicketRepository(session).list_tickets(
        customer_id=customer_id,
        status=TicketStatus.PENDING_APPROVAL,
        limit=20,
        offset=5,
    )
    stmt = session.execute.call_args.args[0]
    sql, params = _compile_pg(stmt)
    assert "tickets.customer_id =" in sql
    assert "tickets.status =" in sql
    assert "LIMIT" in sql
    assert "OFFSET" in sql
    assert customer_id in params.values()
    assert TicketStatus.PENDING_APPROVAL in params.values()


def test_ticket_list_rejects_invalid_pagination() -> None:
    """Negative offsets or non-positive limits must fail fast with ValueError."""
    repo = TicketRepository(MagicMock())
    with pytest.raises(ValueError, match="limit"):
        repo.list_tickets(limit=0)
    with pytest.raises(ValueError, match="offset"):
        repo.list_tickets(offset=-1)


# ---------------------------------------------------------------------------
# 3. Idempotency Lookup, Replay & Conflict Translation
# ---------------------------------------------------------------------------


def test_ticket_create_translates_duplicate_idempotency_key() -> None:
    """Duplicate ticket idempotency_key must raise IdempotencyConflictError."""
    ticket = _make_ticket(idempotency_key="dup-key-1")
    session = MagicMock()
    session.begin_nested.return_value = nullcontext()
    session.flush.side_effect = IntegrityError("INSERT", {}, Exception("unique"))
    lookup_result = MagicMock()
    lookup_result.scalar_one_or_none.return_value = ticket
    session.execute.return_value = lookup_result

    with pytest.raises(IdempotencyConflictError) as exc_info:
        TicketRepository(session).create(ticket)
    assert exc_info.value.idempotency_key == "dup-key-1"


def test_approval_create_translates_duplicate_idempotency_key() -> None:
    """Duplicate approval idempotency_key must raise IdempotencyConflictError."""
    approval = _make_approval(idempotency_key="dup-approval-1")
    session = MagicMock()
    session.begin_nested.return_value = nullcontext()
    session.flush.side_effect = IntegrityError("INSERT", {}, Exception("unique"))
    lookup_result = MagicMock()
    lookup_result.scalar_one_or_none.return_value = approval
    session.execute.return_value = lookup_result

    with pytest.raises(IdempotencyConflictError) as exc_info:
        ApprovalRequestRepository(session).create(approval)
    assert exc_info.value.idempotency_key == "dup-approval-1"


def test_get_or_create_idempotent_replays_existing_row() -> None:
    """If an idempotency_key already exists, return it without invoking creator."""
    existing = _make_ticket(idempotency_key="replay-key")
    session = MagicMock()
    lookup_result = MagicMock()
    lookup_result.scalar_one_or_none.return_value = existing
    session.execute.return_value = lookup_result

    creator = MagicMock()
    record, existed = get_or_create_idempotent(session, Ticket, "replay-key", creator)
    assert record is existing
    assert existed is True
    creator.assert_not_called()


def test_approval_record_decision_guards() -> None:
    """PENDING decisions are rejected; already-decided rows raise conflict."""
    repo = ApprovalRequestRepository(MagicMock())
    with pytest.raises(ValueError, match="APPROVED or REJECTED"):
        repo.record_decision(
            approval_id=uuid.uuid4(),
            status=ApprovalStatus.PENDING,
            approver_id=uuid.uuid4(),
        )

    approval_id = uuid.uuid4()
    already_decided = _make_approval(status=ApprovalStatus.APPROVED)
    session = MagicMock()
    update_result = MagicMock(rowcount=0)
    fetch_result = MagicMock()
    fetch_result.scalar_one_or_none.return_value = already_decided
    session.execute.side_effect = [update_result, fetch_result]

    with pytest.raises(OptimisticLockConflictError):
        ApprovalRequestRepository(session).record_decision(
            approval_id=approval_id,
            status=ApprovalStatus.REJECTED,
            approver_id=uuid.uuid4(),
            decision_reason="Already handled",
            decided_at=datetime.now(UTC),
        )


# ---------------------------------------------------------------------------
# 4. Append-Only ImmutableAuditLogRepository
# ---------------------------------------------------------------------------


def test_audit_repo_exposes_no_update_or_delete_methods() -> None:
    """ImmutableAuditLogRepository must strictly forbid mutation methods."""
    public_methods = {
        name
        for name, member in inspect.getmembers(
            ImmutableAuditLogRepository, predicate=inspect.isfunction
        )
        if not name.startswith("_")
    }
    assert public_methods == {"append", "list_by_ticket", "list_by_request_id"}
    for forbidden in ("update", "delete", "remove", "purge", "upsert"):
        assert not hasattr(ImmutableAuditLogRepository, forbidden)


def test_audit_repo_append_flushes_without_committing_by_default() -> None:
    """append() inserts the row and leaves transaction commit to the caller."""
    session = MagicMock()
    entry = AuditLog(
        id=uuid.uuid4(),
        ticket_id=uuid.uuid4(),
        action="STATUS_CHANGED",
        from_status="OPEN",
        to_status="TRIAGED",
        request_id="req-audit-1",
        details={},
    )
    saved = ImmutableAuditLogRepository(session).append(entry)
    assert saved is entry
    session.add.assert_called_once_with(entry)
    session.flush.assert_called_once()
    session.commit.assert_not_called()


# ---------------------------------------------------------------------------
# 5. Ownership-Scoped MockOrdersRepository
# ---------------------------------------------------------------------------


def test_order_repo_scopes_lookup_by_order_and_customer() -> None:
    """get_for_customer() must always bind both order_id and customer_id."""
    session = MagicMock()
    owner_id = uuid.uuid4()
    other_id = uuid.uuid4()
    matching_order = Order(
        order_id="ORD-1001",
        customer_id=owner_id,
        status="DELIVERED",
        amount=Decimal("49.99"),
    )

    hit_result = MagicMock()
    hit_result.scalar_one_or_none.return_value = matching_order
    miss_result = MagicMock()
    miss_result.scalar_one_or_none.return_value = None
    session.execute.side_effect = [hit_result, miss_result]

    repo = MockOrdersRepository(session)
    assert repo.get_for_customer(order_id="ORD-1001", customer_id=owner_id) is matching_order
    assert repo.get_for_customer(order_id="ORD-1001", customer_id=other_id) is None

    for call in session.execute.call_args_list:
        sql, params = _compile_pg(call.args[0])
        assert "orders.order_id =" in sql
        assert "orders.customer_id =" in sql
        assert "ORD-1001" in params.values()


# ---------------------------------------------------------------------------
# 6. PgVectorEmbeddingsRepository (Vector(384), Active/Version Filters)
# ---------------------------------------------------------------------------


def test_vec_repo_similarity_query_enforces_active_and_version_filters() -> None:
    """Query must filter is_active=true on both tables, optional doc_version, and cosine <=>."""
    repo = PgVectorEmbeddingsRepository(MagicMock())
    query_vec = _make_unit_vector(EMBEDDING_DIMENSIONS, 0)

    stmt = repo.build_similarity_search_query(
        query_embedding=query_vec,
        doc_version="v3",
        top_k=5,
    )
    sql, params = _compile_pg(stmt)
    assert "kb_chunks.is_active IS true" in sql
    assert "kb_documents.is_active IS true" in sql
    assert "kb_chunks.doc_version =" in sql
    assert "kb_documents.doc_version =" in sql
    assert "<=>" in sql
    assert "ORDER BY cosine_distance ASC" in sql
    assert "LIMIT" in sql
    assert "v3" in params.values()
    assert 5 in params.values()


def test_vec_repo_rejects_wrong_embedding_dimensions_and_bad_top_k() -> None:
    """Embedding dimension mismatch (OD-003: 384) and top_k < 1 must raise ValueError."""
    repo = PgVectorEmbeddingsRepository(MagicMock())
    with pytest.raises(ValueError, match="384"):
        repo.build_similarity_search_query(query_embedding=[0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="top_k"):
        repo.build_similarity_search_query(query_embedding=_make_unit_vector(), top_k=0)


def test_vec_repo_search_similar_computes_similarity_score() -> None:
    """search_similar() converts cosine distance into bounded similarity score."""
    chunk = KBChunk(
        id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        content="Refunds are allowed within 30 days.",
        embedding=_make_unit_vector(),
        metadata_={"section": "refunds"},
        is_active=True,
        doc_version="v2",
    )
    session = MagicMock()
    exec_result = MagicMock()
    exec_result.all.return_value = [(chunk, 0.15, "refund-policy", "Refund Policy")]
    session.execute.return_value = exec_result

    results = PgVectorEmbeddingsRepository(session).search_similar(
        query_embedding=_make_unit_vector(),
        doc_version="v2",
        top_k=3,
    )
    assert len(results) == 1
    assert results[0].distance == pytest.approx(0.15)
    assert results[0].similarity == pytest.approx(0.85)
    assert results[0].doc_id == "refund-policy"


def test_vec_repo_swap_document_version_deactivates_before_inserting() -> None:
    """swap_document_version() deactivates prior versions and inserts new active doc/chunks."""
    session = MagicMock()
    session.execute.side_effect = [MagicMock(rowcount=2), MagicMock(rowcount=1)]
    repo = PgVectorEmbeddingsRepository(session)

    doc = repo.swap_document_version(
        doc_id="refund-policy",
        title="Refund Policy",
        doc_version="v3",
        chunks=[
            KBChunkInput(
                content="Updated 30-day policy.",
                embedding=_make_unit_vector(),
                metadata={"page": 1},
            )
        ],
    )
    assert isinstance(doc, KBDocument)
    assert doc.doc_version == "v3"
    assert doc.is_active is True
    # Two UPDATE statements for deactivating chunks & documents
    assert session.execute.call_count == 2
    chunk_update_sql, _ = _compile_pg(session.execute.call_args_list[0].args[0])
    doc_update_sql, _ = _compile_pg(session.execute.call_args_list[1].args[0])
    assert "UPDATE kb_chunks SET is_active=" in chunk_update_sql
    assert "UPDATE kb_documents SET is_active=" in doc_update_sql
    # Document + chunk inserted
    assert session.add.call_count == 2
    session.commit.assert_not_called()


# ---------------------------------------------------------------------------
# 7. Child Persistence Helpers & Admin Metrics Queries
# ---------------------------------------------------------------------------


def test_child_repositories_persist_and_query() -> None:
    """Classification, draft, and tool-call helpers persist via session.flush()."""
    session = MagicMock()
    ticket_id = uuid.uuid4()

    cls_row = TicketClassification(
        id=uuid.uuid4(),
        ticket_id=ticket_id,
        category="billing",
        urgency=Urgency.HIGH,
        sentiment=Sentiment.NEGATIVE,
        confidence_score=0.92,
        prompt_version="v1",
        is_fallback=False,
    )
    assert TicketClassificationRepository(session).create(cls_row) is cls_row

    draft_row = TicketDraft(
        id=uuid.uuid4(),
        ticket_id=ticket_id,
        body="We reviewed your order.",
        context_flag=ContextFlag.OK,
        cited_chunk_ids=["chunk-1"],
        prompt_version="v1",
    )
    assert TicketDraftRepository(session).create(draft_row) is draft_row

    tool_row = ToolCallLog(
        id=uuid.uuid4(),
        ticket_id=ticket_id,
        tool_name="get_order_status",
        input_payload={"order_id": "ORD-1001"},
        output_payload={"status": "DELIVERED"},
        status=ToolCallStatus.EXECUTED,
    )
    assert ToolCallLogRepository(session).create(tool_row) is tool_row
    assert session.flush.call_count == 3


def test_admin_metrics_snapshot_compiles_and_aggregates() -> None:
    """AdminMetricsRepository aggregates parameterized SQL metrics cleanly."""
    session = MagicMock()

    r_status = MagicMock()
    r_status.all.return_value = [(TicketStatus.OPEN, 2), (TicketStatus.RESOLVED, 3)]

    r_res = MagicMock()
    r_res.one.return_value = SimpleNamespace(
        total_tickets=5,
        resolved_count=3,
        escalated_count=1,
        manual_triage_count=0,
        avg_resolution_seconds=120.5,
    )

    r_cls = MagicMock()
    r_cls.one.return_value = SimpleNamespace(total=4, fallback_count=1)

    r_tools = MagicMock()
    r_tools.all.return_value = [
        (ToolCallStatus.EXECUTED, 6),
        (ToolCallStatus.GATED, 2),
        (ToolCallStatus.DENIED, 1),
    ]

    r_rag = MagicMock()
    r_rag.one.return_value = SimpleNamespace(
        total_drafts=4,
        ok_count=3,
        insufficient_context_count=1,
        avg_cited_chunks=2.25,
    )

    r_approvals = MagicMock()
    r_approvals.all.return_value = [
        (ApprovalStatus.PENDING, 1),
        (ApprovalStatus.APPROVED, 3),
        (ApprovalStatus.REJECTED, 1),
    ]

    session.execute.side_effect = [r_status, r_res, r_cls, r_tools, r_rag, r_approvals]
    snapshot = AdminMetricsRepository(session).get_metrics_snapshot()

    assert snapshot["tickets_by_status"]["OPEN"] == 2
    assert snapshot["tickets_by_status"]["RESOLVED"] == 3
    assert snapshot["tickets_by_status"]["ESCALATED"] == 0
    assert snapshot["resolution"]["avg_resolution_seconds"] == pytest.approx(120.5)
    assert snapshot["classifications"]["fallback_rate"] == pytest.approx(0.25)
    assert snapshot["tool_calls"]["DENIED"] == 1
    assert snapshot["rag_coverage"]["insufficient_context_rate"] == pytest.approx(0.25)
    assert snapshot["rag_coverage"]["avg_cited_chunks"] == pytest.approx(2.25)
    assert snapshot["approvals"]["rejection_rate"] == pytest.approx(0.25)

    # Every emitted statement must compile cleanly under PostgreSQL dialect
    for call in session.execute.call_args_list:
        sql, _ = _compile_pg(call.args[0])
        assert "SELECT" in sql
