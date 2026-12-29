"""Safe Tool Runner with RBAC/ownership checks and HITL gating (`T5.1`, Diagrams 10, 12, 13).

Purpose:
    Enforce least-privilege tool execution in trusted backend code:
    - Validate every tool name and argument payload with strict Pydantic v2
      contracts (`domain.tool_policy.parse_and_validate_tool_call`).
    - Allow **at most 1 retry** on malformed tool-call JSON / schema errors.
    - Enforce a hard `max_steps` cap (`OD-008`, default `5`).
    - Execute read tools (`get_order_status`, `search_kb`) after verifying RBAC
      and object ownership (`order.customer_id == ticket.customer_id`) *before*
      returning any data to the LLM:
      - Denial logs `DENIED` in `tool_call_logs` and appends an immutable
        security event in `audit_logs` with zero order/user data leakage.
      - Success logs `EXECUTED` in `tool_call_logs` and returns scoped data.
    - Gate write tools (`draft_refund`, `escalate_ticket`):
      - **Never** execute side effects or refunds directly.
      - Create a `PENDING` `approval_requests` row (idempotent via unique
        `idempotency_key`), log `GATED` in `tool_call_logs`, record PII-redacted
        proposed arguments in immutable `audit_logs`, and pause execution for
        HITL review.
    - Scrub all persisted/logged strings via `PIIRedactor` (`T2.1`).

Inputs:
    Raw JSON/mapping tool calls (or explicit `tool_name` + `args`), a
    `ToolExecutionContext`, and injected repository/retriever ports.

Outputs:
    `ToolExecutionResult` containing status (`EXECUTED|GATED|DENIED|FAILED`),
    scoped `data` (empty on denial), HITL pause metadata, retry/cap flags, and
    persisted log/audit IDs.

Side effects:
    Reads `orders` and `kb_chunks` (via `rag_retriever`), writes
    `tool_call_logs`, `approval_requests` (gated writes only), and immutable
    `audit_logs` rows (flush-only unless caller commits), and emits PII-safe
    structured JSON logs via `core.logging`.

Errors:
    Expected validation, cap, ownership, and tool runtime errors are captured
    into `ToolExecutionResult` and audited cleanly rather than leaking raw data.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from core.config import get_settings
from core.logging import get_logger
from domain.entities import (
    ApprovalStatus,
    ToolCallStatus,
    UserRole,
)
from domain.guards import compute_payload_fingerprint, validate_idempotency_key
from domain.privacy import PIIRedactor
from domain.tool_policy import (
    DraftRefundArgs,
    EscalateTicketArgs,
    GetOrderStatusArgs,
    ParsedToolCall,
    SearchKBArgs,
    ToolCallValidationError,
    ToolName,
    ToolRiskLevel,
    is_role_allowed_for_tool,
    parse_and_validate_tool_call,
)
from infrastructure.db.guards import IdempotencyGuard
from infrastructure.db.models import ApprovalRequest, AuditLog, Order, ToolCallLog
from infrastructure.db.repositories import (
    ApprovalRequestRepository,
    ImmutableAuditLogRepository,
    MockOrdersRepository,
    ToolCallLogRepository,
)
from infrastructure.security.pii_redaction import PIIRedactionService

_logger = get_logger("infrastructure.tools.runner")

MAX_TOOL_JSON_RETRIES: int = 1
_INVALID_TOOL_FALLBACK_NAME = "invalid_tool_call"
_MAX_STEPS_FALLBACK_NAME = "max_steps_cap"


# ---------------------------------------------------------------------------
# Structural Ports (keeps infrastructure/tools free of application/ imports)
# ---------------------------------------------------------------------------


class OrderLookupPort(Protocol):
    """Minimal ownership-checked order lookup port."""

    def get_for_customer(
        self, *, order_id: str, customer_id: uuid.UUID
    ) -> Order | None: ...

    def exists_by_order_id(self, order_id: str) -> bool: ...


class RAGSearchPort(Protocol):
    """Minimal version-filtered KB search port matching `RAGRetrieverService`."""

    def retrieve(
        self,
        query: str,
        *,
        doc_version: str | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        request_id: str | None = None,
        ticket_id: uuid.UUID | None = None,
    ) -> Any: ...


class ApprovalStorePort(Protocol):
    """Minimal persistence port for `approval_requests` rows."""

    def create(
        self, approval: ApprovalRequest, *, commit: bool = False
    ) -> ApprovalRequest: ...

    def get_by_idempotency_key(self, idempotency_key: str) -> ApprovalRequest | None: ...


class ToolCallLogStorePort(Protocol):
    """Minimal persistence port for `tool_call_logs` rows."""

    def create(self, log: ToolCallLog, *, commit: bool = False) -> ToolCallLog: ...


class AuditLogStorePort(Protocol):
    """Minimal append-only persistence port for immutable `audit_logs` rows."""

    def append(self, entry: AuditLog, *, commit: bool = False) -> AuditLog: ...


# ---------------------------------------------------------------------------
# Context & Result Value Objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ToolExecutionContext:
    """Scoped execution context supplied to `ToolRunner` for each call.

    Attributes:
        ticket_id: Target ticket UUID for auditing, logs, and approval requests.
        ticket_customer_id: Owning customer UUID of the ticket used to enforce
            `order.customer_id == ticket.customer_id`.
        actor_id: Authenticated user UUID, or `None` for automated workflow runs.
        actor_role: Caller's RBAC `UserRole`.
        request_id: Correlation ID (`X-Correlation-ID`) propagated to logs/audits.
        prompt_version: Optional active prompt version recorded in `audit_logs`.
        idempotency_key: Optional caller/orchestrator `Idempotency-Key` used for
            gated write `approval_requests`; derived deterministically if omitted.
        steps_taken: Number of tool steps already completed in the current run.
        max_steps: Optional override for `Settings.max_steps` (`5`, `OD-008`).
        retry_count: Number of malformed-JSON retries already consumed (`0..1`).
    """

    ticket_id: uuid.UUID
    ticket_customer_id: uuid.UUID
    request_id: str
    actor_role: UserRole = UserRole.CUSTOMER
    actor_id: uuid.UUID | None = None
    prompt_version: str | None = None
    idempotency_key: str | None = None
    steps_taken: int = 0
    max_steps: int | None = None
    retry_count: int = 0


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    """Structured result DTO returned by `ToolRunner` without leaking secrets."""

    tool_name: str | None
    risk_level: ToolRiskLevel | None
    status: ToolCallStatus
    data: dict[str, Any] = field(default_factory=dict)
    paused_for_hitl: bool = False
    approval_request_id: uuid.UUID | None = None
    approval_replayed: bool = False
    tool_call_log_id: uuid.UUID | None = None
    audit_log_id: uuid.UUID | None = None
    error_code: str | None = None
    message: str | None = None
    should_retry: bool = False
    max_steps_reached: bool = False
    steps_taken: int = 0
    retry_count: int = 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_approval_idempotency_key(
    *,
    ticket_id: uuid.UUID,
    tool_name: str,
    args_dict: Mapping[str, Any],
    explicit_key: str | None,
) -> str:
    """Return a validated unique `idempotency_key` (`<= 128` chars) for approvals."""
    if explicit_key is not None:
        return validate_idempotency_key(explicit_key)
    digest = compute_payload_fingerprint(
        {
            "ticket_id": str(ticket_id),
            "tool_name": tool_name,
            "tool_args": dict(args_dict),
        }
    )[:24]
    candidate = f"tool:{ticket_id}:{tool_name}:{digest}"
    return validate_idempotency_key(candidate[:128])


def _truncate_text(value: str, *, max_len: int = 240) -> str:
    """Truncate a scrubbed string to avoid oversized log/audit payloads."""
    if len(value) <= max_len:
        return value
    return value[:max_len] + "...[truncated]"


def _safe_raw_summary(
    raw_tool_call: str | Mapping[str, Any],
    redactor: PIIRedactor,
) -> dict[str, Any]:
    """Return a compact, PII-redacted summary of an invalid raw tool call."""
    if isinstance(raw_tool_call, Mapping):
        scrubbed = redactor.redact_payload(raw_tool_call)
        return {"payload_type": "mapping", "keys": sorted(scrubbed.keys())[:20]}
    if isinstance(raw_tool_call, str):
        scrubbed = _truncate_text(redactor.redact(raw_tool_call))
        return {"payload_type": "string", "preview": scrubbed}
    return {"payload_type": type(raw_tool_call).__name__}


# ---------------------------------------------------------------------------
# Safe Tool Runner
# ---------------------------------------------------------------------------


class ToolRunner:
    """Enforces schema validation, RBAC/ownership checks, `max_steps`, and HITL gating."""

    def __init__(
        self,
        *,
        order_repo: OrderLookupPort,
        rag_retriever: RAGSearchPort,
        approval_repo: ApprovalStorePort,
        tool_call_log_repo: ToolCallLogStorePort,
        audit_repo: AuditLogStorePort,
        idempotency_guard: IdempotencyGuard | None = None,
        pii_redactor: PIIRedactor | None = None,
        max_steps: int | None = None,
        max_json_retries: int | None = None,
        prompt_version: str | None = None,
    ) -> None:
        """Initialize `ToolRunner` with explicit ports and guardrail caps.

        Inputs:
            order_repo: Ownership-scoped `MockOrdersRepository` (or fake).
            rag_retriever: Version-filtered `RAGRetrieverService` (or fake).
            approval_repo: `ApprovalRequestRepository` (or fake) for HITL rows.
            tool_call_log_repo: `ToolCallLogRepository` (or fake).
            audit_repo: Append-only `ImmutableAuditLogRepository` (or fake).
            idempotency_guard: Optional `IdempotencyGuard` for savepoint-safe
                approval creation against PostgreSQL unique constraints.
            pii_redactor: Optional `PIIRedactor` (`T2.1`) defaulting to
                `PIIRedactionService`.
            max_steps: Hard per-run step cap (defaults to `Settings.max_steps`, `5`).
            max_json_retries: Bounded malformed-JSON retry cap (clamped to `<= 1`).
            prompt_version: Default prompt version recorded in `audit_logs`.

        Outputs:
            Configured `ToolRunner` instance.

        Side effects:
            None.

        Errors:
            Raises `ValueError` if `max_steps < 1` or `max_json_retries < 0`.
        """
        settings = get_settings()
        effective_max_steps = max_steps if max_steps is not None else settings.max_steps
        if effective_max_steps < 1:
            raise ValueError("max_steps must be >= 1.")

        configured_retries = (
            max_json_retries if max_json_retries is not None else settings.llm_max_retries
        )
        if configured_retries < 0:
            raise ValueError("max_json_retries must be >= 0.")

        self._order_repo = order_repo
        self._rag_retriever = rag_retriever
        self._approval_repo = approval_repo
        self._tool_call_log_repo = tool_call_log_repo
        self._audit_repo = audit_repo
        self._idempotency_guard = idempotency_guard
        self._pii_redactor = pii_redactor or PIIRedactionService(
            enabled=settings.pii_redaction_enabled
        )
        self._max_steps = effective_max_steps
        # Enforce spec guardrail: at most 1 retry on malformed tool-call JSON.
        self._max_json_retries = min(configured_retries, MAX_TOOL_JSON_RETRIES)
        self._prompt_version = prompt_version or settings.prompt_version

    @classmethod
    def from_session(
        cls,
        session: Any,
        *,
        rag_retriever: RAGSearchPort,
        pii_redactor: PIIRedactor | None = None,
        max_steps: int | None = None,
        max_json_retries: int | None = None,
        prompt_version: str | None = None,
    ) -> ToolRunner:
        """Convenience factory wiring SQLAlchemy repositories from `session`."""
        return cls(
            order_repo=MockOrdersRepository(session),
            rag_retriever=rag_retriever,
            approval_repo=ApprovalRequestRepository(session),
            tool_call_log_repo=ToolCallLogRepository(session),
            audit_repo=ImmutableAuditLogRepository(session),
            idempotency_guard=IdempotencyGuard(session),
            pii_redactor=pii_redactor,
            max_steps=max_steps,
            max_json_retries=max_json_retries,
            prompt_version=prompt_version,
        )

    @property
    def max_steps(self) -> int:
        """Return the configured hard step cap (`OD-008`, default `5`)."""
        return self._max_steps

    @property
    def max_json_retries(self) -> int:
        """Return the bounded malformed-JSON retry cap (`<= 1`)."""
        return self._max_json_retries

    def execute(
        self,
        *,
        tool_name: str,
        args: Mapping[str, Any],
        context: ToolExecutionContext,
    ) -> ToolExecutionResult:
        """Validate and dispatch or gate a structured tool call.

        Inputs:
            tool_name: Requested tool identifier.
            args: Tool argument mapping validated against strict Pydantic schema.
            context: Scoped `ToolExecutionContext` for ownership, RBAC, and audits.

        Outputs:
            `ToolExecutionResult`.

        Side effects:
            Delegates to `execute_raw()`.

        Errors:
            Captures expected validation, policy, and tool errors in the result.
        """
        return self.execute_raw(
            {"tool_name": tool_name, "args": dict(args)},
            context=context,
        )

    def execute_raw(
        self,
        raw_tool_call: str | Mapping[str, Any],
        *,
        context: ToolExecutionContext,
    ) -> ToolExecutionResult:
        """Validate and execute or gate a raw JSON/mapping LLM tool call.

        Inputs:
            raw_tool_call: JSON string (optionally Markdown-fenced) or mapping
                containing `{"tool_name": ..., "args": {...}}`.
            context: Scoped `ToolExecutionContext`.

        Outputs:
            `ToolExecutionResult` indicating execution, denial, gating, or
            bounded validation/step-cap failure.

        Side effects:
            Logs every outcome to `tool_call_logs`; appends immutable
            `audit_logs` on security denials and gated write tools; emits
            PII-safe structured JSON telemetry.

        Errors:
            Captures expected failures cleanly inside `ToolExecutionResult`.
        """
        effective_max_steps = (
            context.max_steps if context.max_steps is not None else self._max_steps
        )
        if context.steps_taken >= effective_max_steps:
            return self._handle_max_steps_reached(
                context=context,
                effective_max_steps=effective_max_steps,
            )

        try:
            parsed = parse_and_validate_tool_call(raw_tool_call)
        except ToolCallValidationError as exc:
            return self._handle_validation_failure(
                raw_tool_call=raw_tool_call,
                error=exc,
                context=context,
            )

        return self._dispatch(parsed=parsed, context=context)

    def execute_with_retry(
        self,
        raw_tool_call: str | Mapping[str, Any],
        *,
        context: ToolExecutionContext,
        repair_fn: Callable[[str], str | Mapping[str, Any]] | None = None,
    ) -> ToolExecutionResult:
        """Run a raw tool call allowing **at most 1 retry** on malformed JSON/schema.

        Inputs:
            raw_tool_call: Initial JSON string or mapping from the LLM.
            context: Scoped `ToolExecutionContext`.
            repair_fn: Optional callback invoked at most once with the safe
                validation error message to request a corrected tool-call payload.

        Outputs:
            Final `ToolExecutionResult` after initial attempt and optional single
            retry.

        Side effects:
            Calls `execute_raw()` (and `repair_fn` at most once when
            `result.should_retry` is `True`).

        Errors:
            Captures expected failures cleanly inside `ToolExecutionResult`.
        """
        result = self.execute_raw(raw_tool_call, context=context)
        if not result.should_retry or repair_fn is None:
            return result

        repaired_payload = repair_fn(result.message or "Invalid tool call JSON.")
        retry_context = ToolExecutionContext(
            ticket_id=context.ticket_id,
            ticket_customer_id=context.ticket_customer_id,
            request_id=context.request_id,
            actor_role=context.actor_role,
            actor_id=context.actor_id,
            prompt_version=context.prompt_version,
            idempotency_key=context.idempotency_key,
            steps_taken=context.steps_taken,
            max_steps=context.max_steps,
            retry_count=context.retry_count + 1,
        )
        return self.execute_raw(repaired_payload, context=retry_context)

    # ------------------------------------------------------------------
    # Dispatch & Handlers
    # ------------------------------------------------------------------

    def _dispatch(
        self,
        *,
        parsed: ParsedToolCall,
        context: ToolExecutionContext,
    ) -> ToolExecutionResult:
        """Check RBAC and route a validated tool call to read or gated-write handler."""
        if not is_role_allowed_for_tool(context.actor_role, parsed.tool_name):
            return self._record_denial(
                tool_name=parsed.tool_name.value,
                risk_level=parsed.risk_level,
                input_payload=self._pii_redactor.redact_payload(parsed.args_dict),
                reason="rbac_denied",
                message="Caller role is not authorized to execute this tool.",
                context=context,
            )

        if parsed.requires_hitl:
            return self._gate_write_tool(parsed=parsed, context=context)

        if parsed.tool_name is ToolName.GET_ORDER_STATUS:
            assert isinstance(parsed.args_model, GetOrderStatusArgs)
            return self._execute_get_order_status(
                args=parsed.args_model,
                context=context,
            )

        if parsed.tool_name is ToolName.SEARCH_KB:
            assert isinstance(parsed.args_model, SearchKBArgs)
            return self._execute_search_kb(
                args=parsed.args_model,
                context=context,
            )

        return self._record_denial(
            tool_name=parsed.tool_name.value,
            risk_level=parsed.risk_level,
            input_payload=self._pii_redactor.redact_payload(parsed.args_dict),
            reason="unhandled_tool",
            message="Requested tool is not enabled.",
            context=context,
        )

    def _execute_get_order_status(
        self,
        *,
        args: GetOrderStatusArgs,
        context: ToolExecutionContext,
    ) -> ToolExecutionResult:
        """Execute `get_order_status` with strict customer ownership verification."""
        scrubbed_order_id = self._pii_redactor.redact(args.order_id)
        input_payload = {"order_id": scrubbed_order_id}

        order = self._order_repo.get_for_customer(
            order_id=args.order_id,
            customer_id=context.ticket_customer_id,
        )
        if order is None:
            exists = self._order_repo.exists_by_order_id(args.order_id)
            internal_reason = "ownership_mismatch" if exists else "order_not_found"
            return self._record_denial(
                tool_name=ToolName.GET_ORDER_STATUS.value,
                risk_level=ToolRiskLevel.READ,
                input_payload=input_payload,
                reason=internal_reason,
                # Intentionally identical external message to prevent order enumeration.
                message="Order is not accessible for this ticket.",
                context=context,
            )

        scoped_data: dict[str, Any] = {
            "order_id": order.order_id,
            "status": order.status,
            "amount": str(order.amount),
            "updated_at": order.updated_at.isoformat() if order.updated_at else None,
        }
        tool_log = self._write_tool_log(
            ticket_id=context.ticket_id,
            tool_name=ToolName.GET_ORDER_STATUS.value,
            input_payload=input_payload,
            output_payload=scoped_data,
            status=ToolCallStatus.EXECUTED,
        )
        self._emit_log(
            "info",
            "tool_call_executed",
            context=context,
            tool_name=ToolName.GET_ORDER_STATUS.value,
            status=ToolCallStatus.EXECUTED,
        )
        return ToolExecutionResult(
            tool_name=ToolName.GET_ORDER_STATUS.value,
            risk_level=ToolRiskLevel.READ,
            status=ToolCallStatus.EXECUTED,
            data=scoped_data,
            tool_call_log_id=tool_log.id,
            steps_taken=context.steps_taken + 1,
            retry_count=context.retry_count,
        )

    def _execute_search_kb(
        self,
        *,
        args: SearchKBArgs,
        context: ToolExecutionContext,
    ) -> ToolExecutionResult:
        """Execute `search_kb` against active, version-filtered `pgvector` RAG."""
        scrubbed_query = self._pii_redactor.redact(args.query)
        input_payload: dict[str, Any] = {"query": scrubbed_query}
        if args.doc_version is not None:
            input_payload["doc_version"] = args.doc_version
        if args.top_k is not None:
            input_payload["top_k"] = args.top_k

        try:
            rag_result = self._rag_retriever.retrieve(
                scrubbed_query,
                doc_version=args.doc_version,
                top_k=args.top_k,
                request_id=context.request_id,
                ticket_id=context.ticket_id,
            )
        except Exception as exc:
            error_type = type(exc).__name__
            tool_log = self._write_tool_log(
                ticket_id=context.ticket_id,
                tool_name=ToolName.SEARCH_KB.value,
                input_payload=input_payload,
                output_payload={"error": "rag_retrieval_failed", "error_type": error_type},
                status=ToolCallStatus.FAILED,
            )
            self._emit_log(
                "warning",
                "tool_call_failed",
                context=context,
                tool_name=ToolName.SEARCH_KB.value,
                status=ToolCallStatus.FAILED,
                extra={"error_type": error_type},
            )
            return ToolExecutionResult(
                tool_name=ToolName.SEARCH_KB.value,
                risk_level=ToolRiskLevel.READ,
                status=ToolCallStatus.FAILED,
                error_code="TOOL_EXECUTION_FAILED",
                message="Knowledge base retrieval failed safely.",
                tool_call_log_id=tool_log.id,
                steps_taken=context.steps_taken + 1,
                retry_count=context.retry_count,
            )

        chunks_payload = [
            {
                "chunk_id": str(chunk.chunk_id),
                "doc_id": chunk.doc_id,
                "document_title": chunk.document_title,
                "doc_version": chunk.doc_version,
                "similarity": round(float(chunk.similarity), 4),
                "content": self._pii_redactor.redact(chunk.content),
            }
            for chunk in rag_result.chunks
        ]
        scoped_data: dict[str, Any] = {
            "context_flag": rag_result.context_flag.value,
            "doc_version": rag_result.doc_version,
            "top_similarity": (
                round(float(rag_result.top_similarity), 4)
                if rag_result.top_similarity is not None
                else None
            ),
            "cited_chunk_ids": list(rag_result.cited_chunk_ids),
            "chunks": chunks_payload,
        }
        log_output = {
            "context_flag": scoped_data["context_flag"],
            "doc_version": scoped_data["doc_version"],
            "top_similarity": scoped_data["top_similarity"],
            "cited_chunk_ids": scoped_data["cited_chunk_ids"],
            "retrieved_count": len(chunks_payload),
        }
        tool_log = self._write_tool_log(
            ticket_id=context.ticket_id,
            tool_name=ToolName.SEARCH_KB.value,
            input_payload=input_payload,
            output_payload=log_output,
            status=ToolCallStatus.EXECUTED,
        )
        self._emit_log(
            "info",
            "tool_call_executed",
            context=context,
            tool_name=ToolName.SEARCH_KB.value,
            status=ToolCallStatus.EXECUTED,
            extra={
                "context_flag": scoped_data["context_flag"],
                "retrieved_count": len(chunks_payload),
            },
        )
        return ToolExecutionResult(
            tool_name=ToolName.SEARCH_KB.value,
            risk_level=ToolRiskLevel.READ,
            status=ToolCallStatus.EXECUTED,
            data=scoped_data,
            tool_call_log_id=tool_log.id,
            steps_taken=context.steps_taken + 1,
            retry_count=context.retry_count,
        )

    def _gate_write_tool(
        self,
        *,
        parsed: ParsedToolCall,
        context: ToolExecutionContext,
    ) -> ToolExecutionResult:
        """Pause a write tool (`draft_refund` / `escalate_ticket`) for HITL review.

        Never executes any side effect or refund directly. Creates a `PENDING`
        `approval_requests` row (idempotent by `idempotency_key`), logs `GATED`
        in `tool_call_logs`, and records PII-redacted proposed args in
        immutable `audit_logs`.
        """
        assert isinstance(parsed.args_model, (DraftRefundArgs, EscalateTicketArgs))
        tool_name = parsed.tool_name.value
        scrubbed_args = self._pii_redactor.redact_payload(parsed.args_dict)
        idem_key = _build_approval_idempotency_key(
            ticket_id=context.ticket_id,
            tool_name=tool_name,
            args_dict=scrubbed_args,
            explicit_key=context.idempotency_key,
        )

        created_tool_log: ToolCallLog | None = None
        created_audit_log: AuditLog | None = None

        def _make_approval(validated_key: str) -> ApprovalRequest:
            return ApprovalRequest(
                ticket_id=context.ticket_id,
                tool_name=tool_name,
                tool_args=scrubbed_args,
                status=ApprovalStatus.PENDING,
                approver_id=None,
                idempotency_key=validated_key,
            )

        def _on_create(approval_row: ApprovalRequest) -> None:
            nonlocal created_tool_log, created_audit_log
            created_tool_log = self._write_tool_log(
                ticket_id=context.ticket_id,
                tool_name=tool_name,
                input_payload=scrubbed_args,
                output_payload={
                    "approval_request_id": str(approval_row.id),
                    "approval_status": ApprovalStatus.PENDING.value,
                    "paused_for_hitl": True,
                },
                status=ToolCallStatus.GATED,
            )
            created_audit_log = self._append_audit(
                ticket_id=context.ticket_id,
                actor_id=context.actor_id,
                action="TOOL_EXECUTION_GATED",
                request_id=context.request_id,
                prompt_version=context.prompt_version or self._prompt_version,
                details={
                    "tool_name": tool_name,
                    "proposed_args": scrubbed_args,
                    "approval_request_id": str(approval_row.id),
                    "approval_status": ApprovalStatus.PENDING.value,
                    "idempotency_key": idem_key,
                },
            )

        if self._idempotency_guard is not None:
            outcome = self._idempotency_guard.execute_approval_create(
                idempotency_key=idem_key,
                ticket_id=context.ticket_id,
                tool_name=tool_name,
                tool_args=scrubbed_args,
                create_approval=_make_approval,
                on_create=_on_create,
                commit=False,
            )
            approval = outcome.value
            replayed = outcome.replayed
        else:
            existing = self._approval_repo.get_by_idempotency_key(idem_key)
            if existing is not None:
                approval = existing
                replayed = True
            else:
                approval = self._approval_repo.create(_make_approval(idem_key), commit=False)
                replayed = False
                _on_create(approval)

        self._emit_log(
            "info",
            "tool_call_gated",
            context=context,
            tool_name=tool_name,
            status=ToolCallStatus.GATED,
            extra={
                "approval_request_id": str(approval.id),
                "replayed": replayed,
            },
        )
        return ToolExecutionResult(
            tool_name=tool_name,
            risk_level=ToolRiskLevel.GATED_WRITE,
            status=ToolCallStatus.GATED,
            data={
                "approval_request_id": str(approval.id),
                "status": approval.status.value,
                "tool_name": tool_name,
                "paused_for_hitl": True,
            },
            paused_for_hitl=True,
            approval_request_id=approval.id,
            approval_replayed=replayed,
            tool_call_log_id=created_tool_log.id if created_tool_log else None,
            audit_log_id=created_audit_log.id if created_audit_log else None,
            message="Write tool paused for human-in-the-loop approval.",
            steps_taken=context.steps_taken + 1,
            retry_count=context.retry_count,
        )

    # ------------------------------------------------------------------
    # Failure, Denial & Logging Helpers
    # ------------------------------------------------------------------

    def _record_denial(
        self,
        *,
        tool_name: str,
        risk_level: ToolRiskLevel,
        input_payload: dict[str, Any],
        reason: str,
        message: str,
        context: ToolExecutionContext,
    ) -> ToolExecutionResult:
        """Log `DENIED` in `tool_call_logs` and append security event in `audit_logs`."""
        tool_log = self._write_tool_log(
            ticket_id=context.ticket_id,
            tool_name=tool_name,
            input_payload=input_payload,
            output_payload={"error": "access_denied", "reason": reason},
            status=ToolCallStatus.DENIED,
        )
        audit_log = self._append_audit(
            ticket_id=context.ticket_id,
            actor_id=context.actor_id,
            action="TOOL_ACCESS_DENIED",
            request_id=context.request_id,
            prompt_version=context.prompt_version or self._prompt_version,
            details={
                "tool_name": tool_name,
                "reason": reason,
                "actor_role": context.actor_role.value,
                "input_payload": input_payload,
            },
        )
        self._emit_log(
            "warning",
            "tool_call_denied",
            context=context,
            tool_name=tool_name,
            status=ToolCallStatus.DENIED,
            extra={"reason": reason},
        )
        return ToolExecutionResult(
            tool_name=tool_name,
            risk_level=risk_level,
            status=ToolCallStatus.DENIED,
            data={},  # Zero data leakage on denial.
            tool_call_log_id=tool_log.id,
            audit_log_id=audit_log.id,
            error_code="ACCESS_DENIED",
            message=message,
            steps_taken=context.steps_taken + 1,
            retry_count=context.retry_count,
        )

    def _handle_validation_failure(
        self,
        *,
        raw_tool_call: str | Mapping[str, Any],
        error: ToolCallValidationError,
        context: ToolExecutionContext,
    ) -> ToolExecutionResult:
        """Record malformed tool-call failure and indicate bounded 1-retry eligibility."""
        can_retry = context.retry_count < self._max_json_retries
        safe_message = self._pii_redactor.redact(error.message)
        logged_name = (error.tool_name or _INVALID_TOOL_FALLBACK_NAME)[:64]
        tool_log = self._write_tool_log(
            ticket_id=context.ticket_id,
            tool_name=logged_name,
            input_payload=_safe_raw_summary(raw_tool_call, self._pii_redactor),
            output_payload={
                "error": "invalid_tool_call",
                "reason": error.reason,
                "retry_count": context.retry_count,
                "should_retry": can_retry,
            },
            status=ToolCallStatus.FAILED,
        )
        self._emit_log(
            "warning",
            "tool_call_invalid_json",
            context=context,
            tool_name=logged_name,
            status=ToolCallStatus.FAILED,
            extra={
                "reason": error.reason,
                "retry_count": context.retry_count,
                "should_retry": can_retry,
            },
        )
        return ToolExecutionResult(
            tool_name=error.tool_name,
            risk_level=None,
            status=ToolCallStatus.FAILED,
            data={},
            tool_call_log_id=tool_log.id,
            error_code="INVALID_TOOL_CALL",
            message=safe_message,
            should_retry=can_retry,
            steps_taken=context.steps_taken,
            retry_count=context.retry_count,
        )

    def _handle_max_steps_reached(
        self,
        *,
        context: ToolExecutionContext,
        effective_max_steps: int,
    ) -> ToolExecutionResult:
        """Block execution once `steps_taken >= max_steps` and log the cap event."""
        tool_log = self._write_tool_log(
            ticket_id=context.ticket_id,
            tool_name=_MAX_STEPS_FALLBACK_NAME,
            input_payload={
                "steps_taken": context.steps_taken,
                "max_steps": effective_max_steps,
            },
            output_payload={
                "error": "max_steps_exceeded",
                "max_steps_reached": True,
            },
            status=ToolCallStatus.FAILED,
        )
        self._emit_log(
            "warning",
            "tool_call_max_steps_reached",
            context=context,
            tool_name=_MAX_STEPS_FALLBACK_NAME,
            status=ToolCallStatus.FAILED,
            extra={
                "steps_taken": context.steps_taken,
                "max_steps": effective_max_steps,
            },
        )
        return ToolExecutionResult(
            tool_name=None,
            risk_level=None,
            status=ToolCallStatus.FAILED,
            data={},
            tool_call_log_id=tool_log.id,
            error_code="MAX_STEPS_EXCEEDED",
            message=(
                f"Tool execution halted: max_steps cap reached "
                f"({context.steps_taken}/{effective_max_steps})."
            ),
            should_retry=False,
            max_steps_reached=True,
            steps_taken=context.steps_taken,
            retry_count=context.retry_count,
        )

    def _write_tool_log(
        self,
        *,
        ticket_id: uuid.UUID,
        tool_name: str,
        input_payload: dict[str, Any],
        output_payload: dict[str, Any],
        status: ToolCallStatus,
    ) -> ToolCallLog:
        """Persist a `tool_call_logs` row with PII-scrubbed payloads."""
        entry = ToolCallLog(
            ticket_id=ticket_id,
            tool_name=tool_name[:64],
            input_payload=self._pii_redactor.redact_payload(input_payload),
            output_payload=self._pii_redactor.redact_payload(output_payload),
            status=status,
        )
        return self._tool_call_log_repo.create(entry, commit=False)

    def _append_audit(
        self,
        *,
        ticket_id: uuid.UUID,
        actor_id: uuid.UUID | None,
        action: str,
        request_id: str,
        prompt_version: str | None,
        details: dict[str, Any],
    ) -> AuditLog:
        """Append an immutable `audit_logs` row with PII-scrubbed details."""
        entry = AuditLog(
            ticket_id=ticket_id,
            actor_id=actor_id,
            action=action,
            from_status=None,
            to_status=None,
            prompt_version=prompt_version,
            request_id=request_id,
            details=self._pii_redactor.redact_payload(details),
        )
        return self._audit_repo.append(entry, commit=False)

    def _emit_log(
        self,
        level: str,
        event: str,
        *,
        context: ToolExecutionContext,
        tool_name: str,
        status: ToolCallStatus,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Emit a PII-safe structured JSON log line for tool-runner telemetry."""
        fields: dict[str, Any] = {
            "tool_name": tool_name,
            "tool_status": status.value,
            "actor_role": context.actor_role.value,
            "steps_taken": context.steps_taken,
        }
        if extra:
            fields.update(self._pii_redactor.redact_payload(extra))

        log_fn = getattr(_logger, level, _logger.info)
        log_fn(
            event,
            extra={
                "request_id": context.request_id,
                "ticket_id": str(context.ticket_id),
                "extra_fields": fields,
            },
        )


__all__ = [
    "MAX_TOOL_JSON_RETRIES",
    "ApprovalStorePort",
    "AuditLogStorePort",
    "OrderLookupPort",
    "RAGSearchPort",
    "ToolCallLogStorePort",
    "ToolExecutionContext",
    "ToolExecutionResult",
    "ToolRunner",
]