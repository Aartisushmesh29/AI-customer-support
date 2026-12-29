"""Triage & Draft Orchestrator (`T5.2`, Diagrams 03, 05, 06, 07, 10, 13, 14, 15).

Purpose:
    Coordinate the bounded end-to-end automated ticket workflow across existing
    domain and application services:
    1. Correlate `request_id` and `ticket_id` in context and structured logs.
    2. Defensively PII-scrub ticket text (untrusted input isolation is enforced
       by delimiter fencing inside `ClassificationService` and
       `ReplyDraftingService`).
    3. Run `ClassificationService`:
       - Valid Pydantic output -> `OPEN -> TRIAGED`.
       - Invalid JSON after 1 retry or timeout -> `OPEN -> MANUAL_TRIAGE`
         (`is_fallback=true`).
       - HTTP `429` or open circuit breaker -> preserve `OPEN` (zero false
         audit rows, zero data loss).
    4. Optional policy escalation hook -> `TRIAGED -> ESCALATED`.
    5. Run `RAGRetrieverService` (`is_active=true`, `doc_version`, threshold
       abstention -> `OK | INSUFFICIENT_CONTEXT`).
    6. Execute bounded tool calls via `ToolRunner` enforcing `max_steps=5`
       (`OD-008`), RBAC/ownership checks on read tools (`get_order_status`,
       `search_kb`), and HITL gating on write tools (`draft_refund`,
       `escalate_ticket` creating `PENDING` `approval_requests` without
       executing side effects).
    7. Run `ReplyDraftingService` (`TRIAGED -> DRAFT_READY`, grounded citations
       or explicit abstention draft; transient deferral keeps `TRIAGED`).
    8. Advance `DRAFT_READY -> PENDING_APPROVAL` via `TicketTransitionService`
       with an immutable correlated `audit_logs` entry.

Inputs:
    `ticket_id`, `request_id`, optional `actor_id`, `actor_role`, `doc_version`,
    `proposed_tool_calls`, `tool_planner`, and injected services/ports.

Outputs:
    `OrchestrationResult` summarizing final ticket status, classification,
    RAG retrieval, tool results, draft, approval IDs, step telemetry, and
    machine-readable outcome `reason`.

Side effects:
    Coordinates reads/writes across `tickets`, `ticket_classifications`,
    `ticket_drafts`, `tool_call_logs`, `approval_requests`, and immutable
    `audit_logs` (flush-only unless the caller commits). Emits PII-safe
    structured JSON logs via `core.logging`.

Errors:
    Raises `EntityNotFoundError` if the ticket does not exist; propagates
    unexpected `OptimisticLockConflictError` / `InvalidStateTransitionError`.
    Expected AI, tool, validation, and rate-limit failures are handled via
    explicit fallback queues (`MANUAL_TRIAGE`), deferral (`OPEN`/`TRIAGED`),
    or logged tool statuses (`DENIED`/`GATED`/`FAILED`).
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from sqlalchemy.orm import Session

from application.classification import ClassificationOutcome, ClassificationService
from application.rag_retriever import RAGRetrievalResult, RAGRetrieverService
from application.reply_drafting import ReplyDraftingService, ReplyDraftOutcome
from application.state_transitions import TicketTransitionService
from core.config import get_settings
from core.context import bind_request_context, reset_request_context
from core.logging import get_logger
from domain.entities import TicketStatus, ToolCallStatus, UserRole
from domain.privacy import PIIRedactor
from domain.state_machine import TicketEvent
from infrastructure.db.models import Ticket
from infrastructure.db.repositories import (
    EntityNotFoundError,
    ImmutableAuditLogRepository,
    TicketClassificationRepository,
    TicketDraftRepository,
    TicketRepoProtocol,
    TicketRepository,
)
from infrastructure.llm.ports import EmbeddingAdapter, LLMAdapter
from infrastructure.security.pii_redaction import PIIRedactionService
from infrastructure.tools.runner import (
    ToolExecutionContext,
    ToolExecutionResult,
    ToolRunner,
)

_logger = get_logger("application.orchestrator")


class RAGRetrieverPort(Protocol):
    """Minimal structural port matching `RAGRetrieverService.retrieve()`."""

    def retrieve(
        self,
        query: str,
        *,
        doc_version: str | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        request_id: str | None = None,
        ticket_id: uuid.UUID | None = None,
    ) -> RAGRetrievalResult: ...


@dataclass(frozen=True, slots=True)
class ToolPlanContext:
    """Read-only context passed to an optional `tool_planner` callback."""

    ticket: Ticket
    classification: ClassificationOutcome | None
    rag_result: RAGRetrievalResult
    tool_results: tuple[ToolExecutionResult, ...]
    steps_taken: int
    max_steps: int


ToolPlannerFn = Callable[[ToolPlanContext], str | Mapping[str, Any] | None]
ToolRepairFn = Callable[[str], str | Mapping[str, Any]]
PolicyEscalationFn = Callable[[Ticket, ClassificationOutcome | None], bool]


@dataclass(frozen=True, slots=True)
class OrchestrationResult:
    """Structured outcome returned by `TriageDraftOrchestrator.run()`."""

    ticket: Ticket
    final_status: TicketStatus
    request_id: str
    classification: ClassificationOutcome | None = None
    rag_result: RAGRetrievalResult | None = None
    tool_results: tuple[ToolExecutionResult, ...] = ()
    draft: ReplyDraftOutcome | None = None
    approval_request_ids: tuple[uuid.UUID, ...] = ()
    steps_taken: int = 0
    max_steps: int = 5
    max_steps_reached: bool = False
    paused_for_hitl: bool = False
    escalated: bool = False
    deferred: bool = False
    reason: str = "completed"
    audit_log_id: uuid.UUID | None = None


def _classification_metadata(
    outcome: ClassificationOutcome | None,
) -> dict[str, Any] | None:
    """Extract safe classification summary metadata for reply drafting."""
    if outcome is None or outcome.payload is None:
        return None
    return {
        "category": outcome.payload.category,
        "urgency": outcome.payload.urgency.value,
        "sentiment": outcome.payload.sentiment.value,
        "confidence_score": outcome.payload.confidence_score,
    }


def _coerce_ticket_status(status: TicketStatus | str) -> TicketStatus:
    """Convert raw status strings to `TicketStatus` enum values."""
    return status if isinstance(status, TicketStatus) else TicketStatus(status)


class TriageDraftOrchestrator:
    """Coordinates the bounded automated ticket triage-to-approval pipeline."""

    def __init__(
        self,
        *,
        ticket_repo: TicketRepoProtocol,
        classification_service: ClassificationService,
        rag_retriever: RAGRetrieverPort,
        tool_runner: ToolRunner,
        reply_drafting_service: ReplyDraftingService,
        transition_service: TicketTransitionService,
        pii_redactor: PIIRedactor | None = None,
        max_steps: int | None = None,
        prompt_version: str | None = None,
        policy_escalation_fn: PolicyEscalationFn | None = None,
    ) -> None:
        """Initialize the orchestrator with injected services and guardrail caps.

        Inputs:
            ticket_repo: Repository implementing `TicketRepoProtocol`.
            classification_service: `T3.2` `ClassificationService`.
            rag_retriever: `T4.2` `RAGRetrieverService` (or compatible port).
            tool_runner: `T5.1` `ToolRunner`.
            reply_drafting_service: `T4.3` `ReplyDraftingService`.
            transition_service: `T2.2` audited `TicketTransitionService`.
            pii_redactor: Optional `PIIRedactor` (`T2.1`).
            max_steps: Hard per-run tool step cap (defaults to `Settings.max_steps`,
                `5`, pinned under `OD-008`).
            prompt_version: Active prompt version label (defaults to `Settings.prompt_version`).
            policy_escalation_fn: Optional predicate returning `True` when a
                `TRIAGED` ticket must transition directly to `ESCALATED`.

        Outputs:
            Configured `TriageDraftOrchestrator`.

        Side effects:
            None.

        Errors:
            Raises `ValueError` if `max_steps < 1`.
        """
        settings = get_settings()
        effective_max_steps = max_steps if max_steps is not None else settings.max_steps
        if effective_max_steps < 1:
            raise ValueError("max_steps must be >= 1.")

        self._ticket_repo = ticket_repo
        self._classification_service = classification_service
        self._rag_retriever = rag_retriever
        self._tool_runner = tool_runner
        self._reply_drafting_service = reply_drafting_service
        self._transition_service = transition_service
        self._pii_redactor = pii_redactor or PIIRedactionService(
            enabled=settings.pii_redaction_enabled
        )
        self._max_steps = effective_max_steps
        self._prompt_version = prompt_version or settings.prompt_version
        self._policy_escalation_fn = policy_escalation_fn

    @classmethod
    def from_session(
        cls,
        session: Session,
        *,
        llm_adapter: LLMAdapter,
        embedding_adapter: EmbeddingAdapter,
        pii_redactor: PIIRedactor | None = None,
        max_steps: int | None = None,
        prompt_version: str | None = None,
        policy_escalation_fn: PolicyEscalationFn | None = None,
    ) -> TriageDraftOrchestrator:
        """Convenience factory wiring all Phase 2–5 services from one `Session`."""
        settings = get_settings()
        redactor = pii_redactor or PIIRedactionService(
            enabled=settings.pii_redaction_enabled
        )
        effective_prompt_version = prompt_version or settings.prompt_version
        effective_max_steps = max_steps if max_steps is not None else settings.max_steps

        ticket_repo = TicketRepository(session)
        audit_repo = ImmutableAuditLogRepository(session)
        classification_repo = TicketClassificationRepository(session)
        draft_repo = TicketDraftRepository(session)

        transition_service = TicketTransitionService(
            ticket_repo=ticket_repo,
            audit_repo=audit_repo,
            pii_redactor=redactor,
        )
        classification_service = ClassificationService(
            llm_adapter=llm_adapter,
            classification_repo=classification_repo,
            transition_service=transition_service,
            pii_redactor=redactor,
            prompt_version=effective_prompt_version,
        )
        rag_retriever = RAGRetrieverService.from_session(
            session,
            embedding_adapter=embedding_adapter,
            pii_redactor=redactor,
        )
        tool_runner = ToolRunner.from_session(
            session,
            rag_retriever=rag_retriever,
            pii_redactor=redactor,
            max_steps=effective_max_steps,
            prompt_version=effective_prompt_version,
        )
        reply_drafting_service = ReplyDraftingService(
            llm_adapter=llm_adapter,
            ticket_repo=ticket_repo,
            draft_repo=draft_repo,
            transition_service=transition_service,
            pii_redactor=redactor,
            prompt_version=effective_prompt_version,
        )
        return cls(
            ticket_repo=ticket_repo,
            classification_service=classification_service,
            rag_retriever=rag_retriever,
            tool_runner=tool_runner,
            reply_drafting_service=reply_drafting_service,
            transition_service=transition_service,
            pii_redactor=redactor,
            max_steps=effective_max_steps,
            prompt_version=effective_prompt_version,
            policy_escalation_fn=policy_escalation_fn,
        )

    @property
    def max_steps(self) -> int:
        """Return the configured hard tool-calling step cap (`OD-008`)."""
        return self._max_steps

    def run(
        self,
        ticket_id: uuid.UUID | str,
        request_id: str,
        *,
        actor_id: uuid.UUID | None = None,
        actor_role: UserRole = UserRole.CUSTOMER,
        doc_version: str | None = None,
        proposed_tool_calls: Sequence[str | Mapping[str, Any]] | None = None,
        tool_planner: ToolPlannerFn | None = None,
        tool_repair_fn: ToolRepairFn | None = None,
    ) -> OrchestrationResult:
        """Execute the bounded triage-to-approval pipeline for a ticket.

        Inputs:
            ticket_id: UUID (or UUID string) of the persisted ticket.
            request_id: Correlation ID propagated across logs and `audit_logs`.
            actor_id: Optional acting user UUID (`None` for automated system).
            actor_role: Caller RBAC role passed to `ToolRunner`.
            doc_version: Optional active KB version filter passed to RAG.
            proposed_tool_calls: Optional explicit sequence of raw JSON/mapping
                tool calls to run via `ToolRunner` (bounded by `max_steps`).
            tool_planner: Optional iterative planner callback returning the next
                raw tool call (or `None` to stop).
            tool_repair_fn: Optional callback passed to
                `ToolRunner.execute_with_retry()` for at most 1 JSON retry.

        Outputs:
            `OrchestrationResult` detailing the final status and artifacts.

        Side effects:
            Binds `request_id` / `ticket_id` into logging context, invokes AI,
            RAG, and `ToolRunner` services, flushes DB updates (caller commits),
            and emits PII-safe structured JSON telemetry.

        Errors:
            Raises `EntityNotFoundError` when `ticket_id` does not exist.
            Propagates unexpected `OptimisticLockConflictError` or
            `InvalidStateTransitionError`.
        """
        resolved_ticket_id = (
            ticket_id if isinstance(ticket_id, uuid.UUID) else uuid.UUID(str(ticket_id))
        )
        tokens = bind_request_context(request_id, str(resolved_ticket_id))
        try:
            return self._run_correlated(
                resolved_ticket_id=resolved_ticket_id,
                request_id=request_id,
                actor_id=actor_id,
                actor_role=actor_role,
                doc_version=doc_version,
                proposed_tool_calls=proposed_tool_calls,
                tool_planner=tool_planner,
                tool_repair_fn=tool_repair_fn,
            )
        finally:
            reset_request_context(tokens)

    def _run_correlated(
        self,
        *,
        resolved_ticket_id: uuid.UUID,
        request_id: str,
        actor_id: uuid.UUID | None,
        actor_role: UserRole,
        doc_version: str | None,
        proposed_tool_calls: Sequence[str | Mapping[str, Any]] | None,
        tool_planner: ToolPlannerFn | None,
        tool_repair_fn: ToolRepairFn | None,
    ) -> OrchestrationResult:
        """Execute the pipeline body with `request_id` / `ticket_id` bound."""

        ticket = self._ticket_repo.get_by_id(resolved_ticket_id)
        if ticket is None:
            raise EntityNotFoundError("ticket", resolved_ticket_id)

        current_status = _coerce_ticket_status(ticket.status)
        safe_subject = self._pii_redactor.redact(ticket.subject)
        safe_body = self._pii_redactor.redact(ticket.body_redacted)

        self._emit_log(
            "info",
            "orchestration_started",
            ticket_id=ticket.id,
            request_id=request_id,
            extra={"initial_status": current_status.value, "max_steps": self._max_steps},
        )

        # ------------------------------------------------------------------
        # Step 1: Classification (only when ticket is OPEN)
        # ------------------------------------------------------------------
        classification_outcome: ClassificationOutcome | None = None
        if current_status is TicketStatus.OPEN:
            classification_outcome = self._classification_service.classify(
                ticket_id=ticket.id,
                subject=safe_subject,
                body=safe_body,
                request_id=request_id,
                expected_version=ticket.version,
            )
            ticket = classification_outcome.ticket
            current_status = _coerce_ticket_status(ticket.status)

            if current_status is TicketStatus.MANUAL_TRIAGE:
                return self._finish(
                    OrchestrationResult(
                        ticket=ticket,
                        final_status=current_status,
                        request_id=request_id,
                        classification=classification_outcome,
                        max_steps=self._max_steps,
                        reason=classification_outcome.reason,
                        audit_log_id=(
                            classification_outcome.audit_log.id
                            if classification_outcome.audit_log
                            else None
                        ),
                    )
                )

            if current_status is TicketStatus.OPEN:
                # HTTP 429 or open circuit breaker — preserve OPEN, zero data loss.
                return self._finish(
                    OrchestrationResult(
                        ticket=ticket,
                        final_status=current_status,
                        request_id=request_id,
                        classification=classification_outcome,
                        max_steps=self._max_steps,
                        deferred=True,
                        reason=classification_outcome.reason,
                    )
                )

        if current_status is not TicketStatus.TRIAGED:
            return self._finish(
                OrchestrationResult(
                    ticket=ticket,
                    final_status=current_status,
                    request_id=request_id,
                    classification=classification_outcome,
                    max_steps=self._max_steps,
                    reason=f"skipped_status_{current_status.value.lower()}",
                )
            )

        # ------------------------------------------------------------------
        # Step 2: Optional Policy Escalation (TRIAGED -> ESCALATED)
        # ------------------------------------------------------------------
        if self._policy_escalation_fn is not None and self._policy_escalation_fn(
            ticket, classification_outcome
        ):
            esc_outcome = self._transition_service.transition(
                ticket_id=ticket.id,
                event=TicketEvent.POLICY_ESCALATION,
                request_id=request_id,
                expected_version=ticket.version,
                actor_id=actor_id,
                prompt_version=self._prompt_version,
                action="POLICY_ESCALATION",
                details={"reason": "policy_escalation"},
            )
            return self._finish(
                OrchestrationResult(
                    ticket=esc_outcome.ticket,
                    final_status=_coerce_ticket_status(esc_outcome.ticket.status),
                    request_id=request_id,
                    classification=classification_outcome,
                    max_steps=self._max_steps,
                    escalated=True,
                    reason="escalated_policy",
                    audit_log_id=esc_outcome.audit_log.id if esc_outcome.audit_log else None,
                )
            )

        # ------------------------------------------------------------------
        # Step 3: Version-filtered pgvector RAG Retrieval
        # ------------------------------------------------------------------
        rag_query = f"{safe_subject}\n{safe_body}".strip()
        rag_result = self._rag_retriever.retrieve(
            rag_query,
            doc_version=doc_version,
            request_id=request_id,
            ticket_id=ticket.id,
        )

        # ------------------------------------------------------------------
        # Step 4: Bounded Safe Tool-Calling Loop (max_steps cap)
        # ------------------------------------------------------------------
        tool_results, steps_taken, max_steps_reached, approval_ids, paused_for_hitl = (
            self._run_tool_loop(
                ticket=ticket,
                classification=classification_outcome,
                rag_result=rag_result,
                request_id=request_id,
                actor_id=actor_id,
                actor_role=actor_role,
                proposed_tool_calls=proposed_tool_calls,
                tool_planner=tool_planner,
                tool_repair_fn=tool_repair_fn,
            )
        )

        # ------------------------------------------------------------------
        # Step 5: Grounded Reply Drafting (TRIAGED -> DRAFT_READY)
        # ------------------------------------------------------------------
        draft_outcome = self._reply_drafting_service.draft_reply(
            ticket_id=ticket.id,
            subject=safe_subject,
            body=safe_body,
            retrieval_result=rag_result,
            classification_metadata=_classification_metadata(classification_outcome),
            request_id=request_id,
            expected_version=ticket.version,
            actor_id=actor_id,
            prompt_version=self._prompt_version,
        )
        ticket = draft_outcome.ticket

        if draft_outcome.draft is None:
            # Transient LLM error / 429 / open circuit breaker — keep TRIAGED.
            return self._finish(
                OrchestrationResult(
                    ticket=ticket,
                    final_status=_coerce_ticket_status(ticket.status),
                    request_id=request_id,
                    classification=classification_outcome,
                    rag_result=rag_result,
                    tool_results=tool_results,
                    draft=draft_outcome,
                    approval_request_ids=approval_ids,
                    steps_taken=steps_taken,
                    max_steps=self._max_steps,
                    max_steps_reached=max_steps_reached,
                    paused_for_hitl=paused_for_hitl,
                    deferred=True,
                    reason=draft_outcome.reason,
                )
            )

        # ------------------------------------------------------------------
        # Step 6: Queue for HITL Review (DRAFT_READY -> PENDING_APPROVAL)
        # ------------------------------------------------------------------
        hitl_details: dict[str, Any] = {
            "context_flag": draft_outcome.context_flag.value,
            "cited_chunk_ids": list(draft_outcome.cited_chunk_ids),
            "approval_request_ids": [str(aid) for aid in approval_ids],
            "paused_for_hitl": paused_for_hitl,
            "steps_taken": steps_taken,
            "max_steps": self._max_steps,
            "max_steps_reached": max_steps_reached,
            "tool_statuses": [
                {
                    "tool_name": r.tool_name,
                    "status": r.status.value,
                }
                for r in tool_results
            ],
        }
        pending_outcome = self._transition_service.transition(
            ticket_id=ticket.id,
            event=TicketEvent.REQUIRES_HITL,
            request_id=request_id,
            expected_version=ticket.version,
            actor_id=actor_id,
            prompt_version=self._prompt_version,
            action="QUEUED_FOR_HITL_APPROVAL",
            details=hitl_details,
        )
        final_reason = (
            "max_steps_fallback"
            if max_steps_reached
            else "pending_approval"
        )
        return self._finish(
            OrchestrationResult(
                ticket=pending_outcome.ticket,
                final_status=_coerce_ticket_status(pending_outcome.ticket.status),
                request_id=request_id,
                classification=classification_outcome,
                rag_result=rag_result,
                tool_results=tool_results,
                draft=draft_outcome,
                approval_request_ids=approval_ids,
                steps_taken=steps_taken,
                max_steps=self._max_steps,
                max_steps_reached=max_steps_reached,
                paused_for_hitl=True,
                reason=final_reason,
                audit_log_id=(
                    pending_outcome.audit_log.id if pending_outcome.audit_log else None
                ),
            )
        )

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _run_tool_loop(
        self,
        *,
        ticket: Ticket,
        classification: ClassificationOutcome | None,
        rag_result: RAGRetrievalResult,
        request_id: str,
        actor_id: uuid.UUID | None,
        actor_role: UserRole,
        proposed_tool_calls: Sequence[str | Mapping[str, Any]] | None,
        tool_planner: ToolPlannerFn | None,
        tool_repair_fn: ToolRepairFn | None,
    ) -> tuple[
        tuple[ToolExecutionResult, ...],
        int,
        bool,
        tuple[uuid.UUID, ...],
        bool,
    ]:
        """Run bounded tool calls via `ToolRunner`, enforcing `max_steps` and HITL."""
        results: list[ToolExecutionResult] = []
        approval_ids: list[uuid.UUID] = []
        steps_taken = 0
        max_steps_reached = False
        paused_for_hitl = False

        if proposed_tool_calls is not None:
            for raw_call in proposed_tool_calls:
                ctx = ToolExecutionContext(
                    ticket_id=ticket.id,
                    ticket_customer_id=ticket.customer_id,
                    actor_id=actor_id,
                    actor_role=actor_role,
                    request_id=request_id,
                    prompt_version=self._prompt_version,
                    steps_taken=steps_taken,
                    max_steps=self._max_steps,
                )
                result = self._tool_runner.execute_with_retry(
                    raw_call,
                    context=ctx,
                    repair_fn=tool_repair_fn,
                )
                results.append(result)
                steps_taken = result.steps_taken

                if result.approval_request_id is not None:
                    approval_ids.append(result.approval_request_id)
                if result.paused_for_hitl or result.status is ToolCallStatus.GATED:
                    paused_for_hitl = True
                if result.max_steps_reached:
                    max_steps_reached = True
                    break
        elif tool_planner is not None:
            # Guard loop iterations to at most `max_steps + 1` so cap is enforced cleanly.
            for _ in range(self._max_steps + 1):
                plan_ctx = ToolPlanContext(
                    ticket=ticket,
                    classification=classification,
                    rag_result=rag_result,
                    tool_results=tuple(results),
                    steps_taken=steps_taken,
                    max_steps=self._max_steps,
                )
                next_call = tool_planner(plan_ctx)
                if next_call is None:
                    break

                ctx = ToolExecutionContext(
                    ticket_id=ticket.id,
                    ticket_customer_id=ticket.customer_id,
                    actor_id=actor_id,
                    actor_role=actor_role,
                    request_id=request_id,
                    prompt_version=self._prompt_version,
                    steps_taken=steps_taken,
                    max_steps=self._max_steps,
                )
                result = self._tool_runner.execute_with_retry(
                    next_call,
                    context=ctx,
                    repair_fn=tool_repair_fn,
                )
                results.append(result)
                steps_taken = result.steps_taken

                if result.approval_request_id is not None:
                    approval_ids.append(result.approval_request_id)
                if result.paused_for_hitl or result.status is ToolCallStatus.GATED:
                    paused_for_hitl = True
                    break
                if result.max_steps_reached:
                    max_steps_reached = True
                    break
        elif ticket.order_ref:
            ctx = ToolExecutionContext(
                ticket_id=ticket.id,
                ticket_customer_id=ticket.customer_id,
                actor_id=actor_id,
                actor_role=actor_role,
                request_id=request_id,
                prompt_version=self._prompt_version,
                steps_taken=steps_taken,
                max_steps=self._max_steps,
            )
            result = self._tool_runner.execute(
                tool_name="get_order_status",
                args={"order_id": ticket.order_ref},
                context=ctx,
            )
            results.append(result)
            steps_taken = result.steps_taken
            if result.max_steps_reached:
                max_steps_reached = True

        return (
            tuple(results),
            steps_taken,
            max_steps_reached,
            tuple(approval_ids),
            paused_for_hitl,
        )

    def _finish(self, result: OrchestrationResult) -> OrchestrationResult:
        """Emit correlated completion telemetry and return `result`."""
        self._emit_log(
            "warning" if (result.deferred or result.max_steps_reached) else "info",
            "orchestration_completed",
            ticket_id=result.ticket.id,
            request_id=result.request_id,
            extra={
                "final_status": result.final_status.value,
                "reason": result.reason,
                "steps_taken": result.steps_taken,
                "max_steps": result.max_steps,
                "max_steps_reached": result.max_steps_reached,
                "paused_for_hitl": result.paused_for_hitl,
                "escalated": result.escalated,
                "deferred": result.deferred,
                "approval_count": len(result.approval_request_ids),
            },
        )
        return result

    def _emit_log(
        self,
        level: str,
        event: str,
        *,
        ticket_id: uuid.UUID,
        request_id: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Emit a PII-safe structured JSON log line correlated with IDs."""
        fields = self._pii_redactor.redact_payload(extra) if extra else {}
        log_fn = getattr(_logger, level, _logger.info)
        log_fn(
            event,
            extra={
                "request_id": request_id,
                "ticket_id": str(ticket_id),
                "extra_fields": fields,
            },
        )


__all__ = [
    "OrchestrationResult",
    "PolicyEscalationFn",
    "RAGRetrieverPort",
    "ToolPlanContext",
    "ToolPlannerFn",
    "ToolRepairFn",
    "TriageDraftOrchestrator",
]