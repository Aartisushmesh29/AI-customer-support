"""Unit tests for `T5.1` tool policy contracts and Safe Tool Runner."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest

from application.rag_retriever import RAGRetrievalResult, RetrievedChunk
from core.config import get_settings
from domain.entities import (
    ApprovalStatus,
    ContextFlag,
    ToolCallStatus,
    Urgency,
    UserRole,
)
from domain.tool_policy import (
    ToolCallValidationError,
    ToolName,
    ToolRiskLevel,
    is_role_allowed_for_tool,
    parse_and_validate_tool_call,
    requires_hitl_approval,
)
from infrastructure.db.models import ApprovalRequest, AuditLog, Order, ToolCallLog
from infrastructure.security.pii_redaction import PIIRedactionService
from infrastructure.tools import (
    MAX_TOOL_JSON_RETRIES,
    ToolExecutionContext,
    ToolRunner,
)


class _FakeOrderRepo:
    """In-memory ownership-checked order store for unit testing."""

    def __init__(self, orders: list[Order]) -> None:
        self._orders = {o.order_id: o for o in orders}

    def get_for_customer(self, *, order_id: str, customer_id: uuid.UUID) -> Order | None:
        order = self._orders.get(order_id)
        if order is None or order.customer_id != customer_id:
            return None
        return order

    def exists_by_order_id(self, order_id: str) -> bool:
        return order_id in self._orders


class _FakeRAGRetriever:
    """In-memory RAG retriever returning a configured result or raising."""

    def __init__(
        self,
        result: RAGRetrievalResult | None = None,
        error: Exception | None = None,
    ) -> None:
        self._result = result
        self._error = error
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append(
            {
                "query": query,
                "doc_version": doc_version,
                "top_k": top_k,
                "request_id": request_id,
                "ticket_id": ticket_id,
            }
        )
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


class _FakeApprovalRepo:
    """In-memory `approval_requests` repository enforcing unique idempotency keys."""

    def __init__(self) -> None:
        self.rows: list[ApprovalRequest] = []

    def create(self, approval: ApprovalRequest, *, commit: bool = False) -> ApprovalRequest:
        if approval.id is None:
            approval.id = uuid.uuid4()
        self.rows.append(approval)
        return approval

    def get_by_idempotency_key(self, idempotency_key: str) -> ApprovalRequest | None:
        for row in self.rows:
            if row.idempotency_key == idempotency_key:
                return row
        return None


class _FakeToolCallLogRepo:
    """In-memory `tool_call_logs` store."""

    def __init__(self) -> None:
        self.rows: list[ToolCallLog] = []

    def create(self, log: ToolCallLog, *, commit: bool = False) -> ToolCallLog:
        if log.id is None:
            log.id = uuid.uuid4()
        self.rows.append(log)
        return log


class _FakeAuditRepo:
    """In-memory append-only `audit_logs` store."""

    def __init__(self) -> None:
        self.rows: list[AuditLog] = []

    def append(self, entry: AuditLog, *, commit: bool = False) -> AuditLog:
        if entry.id is None:
            entry.id = uuid.uuid4()
        self.rows.append(entry)
        return entry


def _make_order(order_id: str, customer_id: uuid.UUID, amount: str = "49.99") -> Order:
    return Order(
        order_id=order_id,
        customer_id=customer_id,
        status="DELAYED",
        amount=Decimal(amount),
        updated_at=datetime(2026, 12, 28, 12, 0, tzinfo=UTC),
    )


def _make_runner(
    *,
    orders: list[Order] | None = None,
    rag_result: RAGRetrievalResult | None = None,
    rag_error: Exception | None = None,
    max_steps: int | None = 5,
    max_json_retries: int | None = 1,
) -> tuple[
    ToolRunner,
    _FakeApprovalRepo,
    _FakeToolCallLogRepo,
    _FakeAuditRepo,
    _FakeRAGRetriever,
]:
    approval_repo = _FakeApprovalRepo()
    log_repo = _FakeToolCallLogRepo()
    audit_repo = _FakeAuditRepo()
    rag = _FakeRAGRetriever(result=rag_result, error=rag_error)
    runner = ToolRunner(
        order_repo=_FakeOrderRepo(orders or []),
        rag_retriever=rag,
        approval_repo=approval_repo,
        tool_call_log_repo=log_repo,
        audit_repo=audit_repo,
        pii_redactor=PIIRedactionService(enabled=True),
        max_steps=max_steps,
        max_json_retries=max_json_retries,
        prompt_version="v1",
    )
    return runner, approval_repo, log_repo, audit_repo, rag


def test_default_max_steps_pinned_to_five() -> None:
    """Confirm `OD-008` `max_steps` defaults to `5`."""
    assert get_settings().max_steps == 5
    assert MAX_TOOL_JSON_RETRIES == 1


def test_tool_policy_classification_and_parsing() -> None:
    """Validate risk classification, RBAC helper, and fenced JSON parsing."""
    assert requires_hitl_approval("get_order_status") is False
    assert requires_hitl_approval("search_kb") is False
    assert requires_hitl_approval("draft_refund") is True
    assert requires_hitl_approval("escalate_ticket") is True
    assert is_role_allowed_for_tool(UserRole.CUSTOMER, ToolName.GET_ORDER_STATUS) is True

    parsed = parse_and_validate_tool_call(
        '```json\n{"tool_name": "draft_refund", '
        '"args": {"order_id": "ORD-1001", "amount": 25.5, "reason": "Delayed"}}\n```'
    )
    assert parsed.tool_name is ToolName.DRAFT_REFUND
    assert parsed.risk_level is ToolRiskLevel.GATED_WRITE
    assert parsed.requires_hitl is True
    assert parsed.args_dict["order_id"] == "ORD-1001"

    with pytest.raises(ToolCallValidationError):
        parse_and_validate_tool_call(
            {"tool_name": "delete_database", "args": {}}
        )
    with pytest.raises(ToolCallValidationError):
        parse_and_validate_tool_call(
            {"tool_name": "get_order_status", "args": {"order_id": "ORD-1", "extra": 1}}
        )
    with pytest.raises(ToolCallValidationError):
        parse_and_validate_tool_call(
            {
                "tool_name": "draft_refund",
                "args": {"order_id": "ORD-1", "amount": True, "reason": "bad bool"},
            }
        )
    with pytest.raises(ToolCallValidationError):
        parse_and_validate_tool_call(
            {
                "tool_name": "draft_refund",
                "args": {"order_id": "ORD-1", "amount": 10.123, "reason": "3 decimals"},
            }
        )


def test_get_order_status_authorized_returns_scoped_data_and_logs_executed() -> None:
    """Authorized owner reads scoped order fields and logs `EXECUTED`."""
    cust_a = uuid.uuid4()
    ticket_id = uuid.uuid4()
    runner, _, log_repo, audit_repo, _ = _make_runner(
        orders=[_make_order("ORD-1001", cust_a, "120.50")]
    )
    ctx = ToolExecutionContext(
        ticket_id=ticket_id,
        ticket_customer_id=cust_a,
        actor_id=cust_a,
        actor_role=UserRole.CUSTOMER,
        request_id="req-own-ok",
    )

    result = runner.execute(
        tool_name="get_order_status",
        args={"order_id": "ORD-1001"},
        context=ctx,
    )

    assert result.status is ToolCallStatus.EXECUTED
    assert result.paused_for_hitl is False
    assert result.steps_taken == 1
    assert result.data == {
        "order_id": "ORD-1001",
        "status": "DELAYED",
        "amount": "120.50",
        "updated_at": "2026-12-28T12:00:00+00:00",
    }
    assert "customer_id" not in result.data
    assert len(log_repo.rows) == 1
    assert log_repo.rows[0].status is ToolCallStatus.EXECUTED
    assert len(audit_repo.rows) == 0


def test_get_order_status_cross_user_blocked_without_data_leakage() -> None:
    """Cross-user order access returns `DENIED`, writes security audit, leaks nothing."""
    cust_a = uuid.uuid4()
    cust_b = uuid.uuid4()
    ticket_id = uuid.uuid4()
    runner, _, log_repo, audit_repo, _ = _make_runner(
        orders=[_make_order("ORD-2001", cust_b, "999.00")]
    )
    ctx = ToolExecutionContext(
        ticket_id=ticket_id,
        ticket_customer_id=cust_a,
        actor_id=cust_a,
        actor_role=UserRole.CUSTOMER,
        request_id="req-cross-user",
    )

    result = runner.execute(
        tool_name="get_order_status",
        args={"order_id": "ORD-2001"},
        context=ctx,
    )

    assert result.status is ToolCallStatus.DENIED
    assert result.error_code == "ACCESS_DENIED"
    assert result.data == {}
    assert "999.00" not in (result.message or "")
    assert "DELAYED" not in (result.message or "")
    assert str(cust_b) not in (result.message or "")

    assert len(log_repo.rows) == 1
    assert log_repo.rows[0].status is ToolCallStatus.DENIED
    assert log_repo.rows[0].output_payload["reason"] == "ownership_mismatch"

    assert len(audit_repo.rows) == 1
    assert audit_repo.rows[0].action == "TOOL_ACCESS_DENIED"
    assert audit_repo.rows[0].request_id == "req-cross-user"
    assert audit_repo.rows[0].details["reason"] == "ownership_mismatch"


def test_get_order_status_nonexistent_order_matches_external_message() -> None:
    """Missing orders produce the same external message to avoid enumeration."""
    cust_a = uuid.uuid4()
    cust_b = uuid.uuid4()
    ticket_id = uuid.uuid4()
    runner, _, log_repo, audit_repo, _ = _make_runner(
        orders=[_make_order("ORD-2001", cust_b)]
    )
    ctx = ToolExecutionContext(
        ticket_id=ticket_id,
        ticket_customer_id=cust_a,
        actor_id=cust_a,
        actor_role=UserRole.CUSTOMER,
        request_id="req-enum",
    )

    denied_existing = runner.execute(
        tool_name="get_order_status",
        args={"order_id": "ORD-2001"},
        context=ctx,
    )
    denied_missing = runner.execute(
        tool_name="get_order_status",
        args={"order_id": "ORD-9999"},
        context=ctx,
    )

    assert denied_existing.status is ToolCallStatus.DENIED
    assert denied_missing.status is ToolCallStatus.DENIED
    assert denied_existing.message == denied_missing.message
    assert denied_existing.data == denied_missing.data == {}
    assert log_repo.rows[0].output_payload["reason"] == "ownership_mismatch"
    assert log_repo.rows[1].output_payload["reason"] == "order_not_found"
    assert len(audit_repo.rows) == 2


def test_search_kb_authorized_and_failure_paths() -> None:
    """`search_kb` returns scoped citations (`EXECUTED`) or safe failure (`FAILED`)."""
    cust_a = uuid.uuid4()
    ticket_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    rag_result = RAGRetrievalResult(
        chunks=(
            RetrievedChunk(
                chunk_id=chunk_id,
                document_id=uuid.uuid4(),
                doc_id="refund-policy",
                document_title="Refund Policy",
                doc_version="v3",
                similarity=0.88,
                distance=0.12,
                content="Contact support@example.com for delayed refunds.",
                metadata={},
            ),
        ),
        context_flag=ContextFlag.OK,
        top_k=4,
        similarity_threshold=0.72,
        doc_version="v3",
        top_similarity=0.88,
        cited_chunk_ids=(str(chunk_id),),
        request_id="req-kb",
        ticket_id=ticket_id,
    )
    runner, _, log_repo, _, rag = _make_runner(rag_result=rag_result)
    ctx = ToolExecutionContext(
        ticket_id=ticket_id,
        ticket_customer_id=cust_a,
        request_id="req-kb",
    )

    result = runner.execute(
        tool_name="search_kb",
        args={"query": "refund email alice@example.com", "doc_version": "v3", "top_k": 2},
        context=ctx,
    )
    assert result.status is ToolCallStatus.EXECUTED
    assert result.data["context_flag"] == "OK"
    assert result.data["cited_chunk_ids"] == [str(chunk_id)]
    assert "alice@example.com" not in rag.calls[0]["query"]
    assert "support@example.com" not in result.data["chunks"][0]["content"]
    assert log_repo.rows[0].status is ToolCallStatus.EXECUTED

    failing_runner, _, fail_logs, _, _ = _make_runner(rag_error=RuntimeError("db down"))
    fail_result = failing_runner.execute(
        tool_name="search_kb",
        args={"query": "refund policy"},
        context=ctx,
    )
    assert fail_result.status is ToolCallStatus.FAILED
    assert fail_result.error_code == "TOOL_EXECUTION_FAILED"
    assert fail_logs.rows[0].status is ToolCallStatus.FAILED


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [
        (
            "draft_refund",
            {
                "order_id": "ORD-1001",
                "amount": 49.99,
                "reason": "Delayed order; email customer alice@example.com",
            },
        ),
        (
            "escalate_ticket",
            {
                "reason": "Fraud concern from card 4111-2222-3333-4444",
                "target_queue": "risk_team",
                "priority": Urgency.CRITICAL.value,
            },
        ),
    ],
)
def test_gated_write_tools_create_pending_approval_and_redact_pii(
    tool_name: str, args: dict[str, Any]
) -> None:
    """Write tools never execute directly; they pause as `PENDING` & log `GATED`."""
    cust_a = uuid.uuid4()
    ticket_id = uuid.uuid4()
    runner, approval_repo, log_repo, audit_repo, _ = _make_runner()
    ctx = ToolExecutionContext(
        ticket_id=ticket_id,
        ticket_customer_id=cust_a,
        actor_id=cust_a,
        actor_role=UserRole.CUSTOMER,
        request_id="req-gate",
    )

    first = runner.execute(tool_name=tool_name, args=args, context=ctx)
    assert first.status is ToolCallStatus.GATED
    assert first.paused_for_hitl is True
    assert first.approval_request_id is not None
    assert first.approval_replayed is False
    assert first.data["status"] == ApprovalStatus.PENDING.value

    assert len(approval_repo.rows) == 1
    approval = approval_repo.rows[0]
    assert approval.status is ApprovalStatus.PENDING
    assert approval.tool_name == tool_name
    assert approval.approver_id is None
    assert "alice@example.com" not in str(approval.tool_args)
    assert "4111-2222-3333-4444" not in str(approval.tool_args)

    assert len(log_repo.rows) == 1
    assert log_repo.rows[0].status is ToolCallStatus.GATED
    assert len(audit_repo.rows) == 1
    assert audit_repo.rows[0].action == "TOOL_EXECUTION_GATED"
    assert "alice@example.com" not in str(audit_repo.rows[0].details)
    assert "4111-2222-3333-4444" not in str(audit_repo.rows[0].details)

    # Duplicate call with identical args replays safely without duplicating logs/approvals.
    replay = runner.execute(tool_name=tool_name, args=args, context=ctx)
    assert replay.status is ToolCallStatus.GATED
    assert replay.approval_replayed is True
    assert replay.approval_request_id == first.approval_request_id
    assert len(approval_repo.rows) == 1
    assert len(log_repo.rows) == 1
    assert len(audit_repo.rows) == 1


def test_malformed_json_triggers_at_most_one_retry() -> None:
    """Malformed tool-call JSON allows at most 1 retry via `execute_with_retry`."""
    cust_a = uuid.uuid4()
    ticket_id = uuid.uuid4()
    runner, _, log_repo, _, _ = _make_runner(
        orders=[_make_order("ORD-1001", cust_a)],
        max_json_retries=5,  # Runner must clamp to <= 1 per spec.
    )
    assert runner.max_json_retries == 1

    ctx = ToolExecutionContext(
        ticket_id=ticket_id,
        ticket_customer_id=cust_a,
        request_id="req-retry",
    )

    repair_calls = 0

    def _repair_bad(_err: str) -> str:
        nonlocal repair_calls
        repair_calls += 1
        return "{still broken"

    bad_result = runner.execute_with_retry(
        "{not valid json",
        context=ctx,
        repair_fn=_repair_bad,
    )
    assert repair_calls == 1
    assert bad_result.status is ToolCallStatus.FAILED
    assert bad_result.error_code == "INVALID_TOOL_CALL"
    assert bad_result.should_retry is False
    assert bad_result.retry_count == 1
    assert len(log_repo.rows) == 2

    # Valid repair on the single retry succeeds cleanly.
    ok_calls = 0

    def _repair_ok(_err: str) -> str:
        nonlocal ok_calls
        ok_calls += 1
        return '{"tool_name": "get_order_status", "args": {"order_id": "ORD-1001"}}'

    ok_result = runner.execute_with_retry(
        '{"tool_name": "get_order_status", "args": {}}',
        context=ctx,
        repair_fn=_repair_ok,
    )
    assert ok_calls == 1
    assert ok_result.status is ToolCallStatus.EXECUTED
    assert ok_result.data["order_id"] == "ORD-1001"


def test_max_steps_cap_blocks_execution_and_logs_failed() -> None:
    """Hard `max_steps` cap stops execution once `steps_taken >= max_steps`."""
    cust_a = uuid.uuid4()
    ticket_id = uuid.uuid4()
    runner, _, log_repo, _, _ = _make_runner(
        orders=[_make_order("ORD-1001", cust_a)],
        max_steps=5,
    )
    ctx = ToolExecutionContext(
        ticket_id=ticket_id,
        ticket_customer_id=cust_a,
        request_id="req-cap",
        steps_taken=5,
    )

    result = runner.execute(
        tool_name="get_order_status",
        args={"order_id": "ORD-1001"},
        context=ctx,
    )

    assert result.status is ToolCallStatus.FAILED
    assert result.max_steps_reached is True
    assert result.error_code == "MAX_STEPS_EXCEEDED"
    assert result.should_retry is False
    assert result.data == {}
    assert len(log_repo.rows) == 1
    assert log_repo.rows[0].status is ToolCallStatus.FAILED
    assert log_repo.rows[0].tool_name == "max_steps_cap"