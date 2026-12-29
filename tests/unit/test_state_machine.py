"""Unit tests for `T2.2` ticket lifecycle state machine and transition service."""

from __future__ import annotations

import ast
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.errors import register_exception_handlers
from api.middleware.correlation import CorrelationIdMiddleware
from api.middleware.rate_limit import NoOpRateLimiter
from application.state_transitions import (
    DEFAULT_TRANSITION_ACTION,
    TicketTransitionService,
)
from domain.entities import ContextFlag, TicketStatus
from domain.state_machine import (
    TERMINAL_STATES,
    TRANSITION_MATRIX,
    InvalidStateTransitionError,
    TicketEvent,
    allowed_events,
    apply_event,
    can_transition,
    is_terminal_state,
    resolve_next_status,
    validate_target_transition,
)
from infrastructure.db.models import AuditLog
from infrastructure.db.repositories import (
    EntityNotFoundError,
    OptimisticLockConflictError,
)
from infrastructure.security.pii_redaction import PIIRedactionService

ALLOWED_TRANSITIONS: list[tuple[TicketStatus, TicketEvent, TicketStatus]] = [
    (TicketStatus.OPEN, TicketEvent.CLASSIFY_OK, TicketStatus.TRIAGED),
    (TicketStatus.OPEN, TicketEvent.INVALID_JSON_OR_TIMEOUT, TicketStatus.MANUAL_TRIAGE),
    (TicketStatus.OPEN, TicketEvent.RATE_LIMIT_429, TicketStatus.OPEN),
    (TicketStatus.MANUAL_TRIAGE, TicketEvent.AGENT_REQUEUED, TicketStatus.TRIAGED),
    (TicketStatus.MANUAL_TRIAGE, TicketEvent.ESCALATE_IMMEDIATELY, TicketStatus.ESCALATED),
    (
        TicketStatus.TRIAGED,
        TicketEvent.RAG_AND_TOOLS_OK_OR_INSUFFICIENT_CONTEXT,
        TicketStatus.DRAFT_READY,
    ),
    (TicketStatus.TRIAGED, TicketEvent.POLICY_ESCALATION, TicketStatus.ESCALATED),
    (TicketStatus.DRAFT_READY, TicketEvent.REQUIRES_HITL, TicketStatus.PENDING_APPROVAL),
    (TicketStatus.PENDING_APPROVAL, TicketEvent.APPROVED_AND_EXECUTED, TicketStatus.RESOLVED),
    (TicketStatus.PENDING_APPROVAL, TicketEvent.REJECTED_OR_ESCALATED, TicketStatus.ESCALATED),
    (TicketStatus.PENDING_APPROVAL, TicketEvent.AGENT_EDITS_OR_REDRAFT, TicketStatus.TRIAGED),
]

ILLEGAL_PAIRS: list[tuple[TicketStatus, TicketEvent]] = [
    (status, event)
    for status in TicketStatus
    for event in TicketEvent
    if (status, event) not in TRANSITION_MATRIX
]

ILLEGAL_JUMPS: list[tuple[TicketStatus, TicketStatus]] = [
    (TicketStatus.OPEN, TicketStatus.RESOLVED),
    (TicketStatus.OPEN, TicketStatus.DRAFT_READY),
    (TicketStatus.OPEN, TicketStatus.PENDING_APPROVAL),
    (TicketStatus.OPEN, TicketStatus.ESCALATED),
    (TicketStatus.MANUAL_TRIAGE, TicketStatus.RESOLVED),
    (TicketStatus.MANUAL_TRIAGE, TicketStatus.PENDING_APPROVAL),
    (TicketStatus.TRIAGED, TicketStatus.RESOLVED),
    (TicketStatus.TRIAGED, TicketStatus.PENDING_APPROVAL),
    (TicketStatus.DRAFT_READY, TicketStatus.RESOLVED),
    (TicketStatus.DRAFT_READY, TicketStatus.OPEN),
    (TicketStatus.RESOLVED, TicketStatus.OPEN),
    (TicketStatus.RESOLVED, TicketStatus.TRIAGED),
    (TicketStatus.ESCALATED, TicketStatus.OPEN),
    (TicketStatus.ESCALATED, TicketStatus.TRIAGED),
]


def test_domain_state_machine_has_only_pure_imports() -> None:
    """Verify `domain/state_machine.py` has zero DB, FastAPI, or LLM imports."""
    module_path = Path(__file__).resolve().parents[2] / "domain" / "state_machine.py"
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    forbidden_prefixes = ("fastapi", "sqlalchemy", "infrastructure", "api", "application", "httpx")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden_prefixes), alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden_prefixes), node.module


def test_transition_matrix_matches_exact_diagram_06_count() -> None:
    """Guard against accidental additions or omissions in `TRANSITION_MATRIX`."""
    assert len(TRANSITION_MATRIX) == len(ALLOWED_TRANSITIONS)
    for current, event, expected in ALLOWED_TRANSITIONS:
        assert TRANSITION_MATRIX[(current, event)] == expected


@pytest.mark.parametrize(("current", "event", "expected"), ALLOWED_TRANSITIONS)
def test_allowed_transitions(
    current: TicketStatus,
    event: TicketEvent,
    expected: TicketStatus,
) -> None:
    """Every Diagram 06 transition resolves deterministically."""
    assert can_transition(current, event) is True
    assert resolve_next_status(current, event) == expected
    assert resolve_next_status(current, event.value) == expected

    result = apply_event(current, event)
    assert result.from_status == current
    assert result.to_status == expected
    assert result.event == event
    if current == TicketStatus.OPEN and event == TicketEvent.RATE_LIMIT_429:
        assert result.is_state_change is False
        assert result.requires_audit is False
    else:
        assert result.is_state_change is True
        assert result.requires_audit is True


@pytest.mark.parametrize("terminal", sorted(TERMINAL_STATES))
@pytest.mark.parametrize("event", list(TicketEvent))
def test_terminal_states_reject_all_outbound_events(
    terminal: TicketStatus,
    event: TicketEvent,
) -> None:
    """`RESOLVED` and `ESCALATED` permit zero outbound transitions."""
    assert is_terminal_state(terminal) is True
    assert allowed_events(terminal) == ()
    assert can_transition(terminal, event) is False
    with pytest.raises(InvalidStateTransitionError, match="terminal state"):
        resolve_next_status(terminal, event)


@pytest.mark.parametrize(("current", "event"), ILLEGAL_PAIRS)
def test_all_disallowed_state_event_pairs_raise_conflict(
    current: TicketStatus,
    event: TicketEvent,
) -> None:
    """Every `(status, event)` pair outside the matrix raises `InvalidStateTransitionError`."""
    assert can_transition(current, event) is False
    with pytest.raises(InvalidStateTransitionError) as exc_info:
        resolve_next_status(current, event)
    assert exc_info.value.current_status == current
    assert exc_info.value.event == event.value


@pytest.mark.parametrize(("current", "target"), ILLEGAL_JUMPS)
def test_illegal_direct_jumps_raise_conflict(
    current: TicketStatus,
    target: TicketStatus,
) -> None:
    """Direct jumps like `OPEN -> RESOLVED` are rejected explicitly."""
    with pytest.raises(InvalidStateTransitionError) as exc_info:
        validate_target_transition(current, target)
    assert exc_info.value.current_status == current
    assert exc_info.value.target_status == target


def test_unknown_event_raises_invalid_state_transition_error() -> None:
    """Unrecognized event strings raise `InvalidStateTransitionError`."""
    assert can_transition(TicketStatus.OPEN, "skip_to_resolved") is False
    with pytest.raises(InvalidStateTransitionError, match="Unknown ticket event"):
        resolve_next_status(TicketStatus.OPEN, "skip_to_resolved")


def test_insufficient_context_flag_preserved_on_draft_ready() -> None:
    """`TRIAGED -> DRAFT_READY` preserves `INSUFFICIENT_CONTEXT` abstention flag."""
    result = apply_event(
        TicketStatus.TRIAGED,
        TicketEvent.RAG_AND_TOOLS_OK_OR_INSUFFICIENT_CONTEXT,
        context_flag=ContextFlag.INSUFFICIENT_CONTEXT,
    )
    assert result.from_status == TicketStatus.TRIAGED
    assert result.to_status == TicketStatus.DRAFT_READY
    assert result.context_flag == ContextFlag.INSUFFICIENT_CONTEXT
    assert result.requires_audit is True


def test_invalid_state_transition_maps_to_http_409_error_envelope() -> None:
    """`InvalidStateTransitionError` returns HTTP `409 Conflict` via T0.3 envelope."""
    app = FastAPI()
    register_exception_handlers(app)
    app.add_middleware(CorrelationIdMiddleware, rate_limiter=NoOpRateLimiter())

    @app.post("/_test/jump")
    async def jump() -> dict[str, str]:
        next_state = resolve_next_status(
            TicketStatus.OPEN,
            TicketEvent.APPROVED_AND_EXECUTED,
        )
        return {"status": next_state.value}

    client = TestClient(app)
    response = client.post("/_test/jump", headers={"X-Correlation-ID": "req-409-test"})

    assert response.status_code == 409
    assert response.headers["X-Correlation-ID"] == "req-409-test"
    body = response.json()
    assert body["error"]["code"] == "CONFLICT"
    assert body["error"]["request_id"] == "req-409-test"
    assert body["error"]["details"] == {
        "current_status": "OPEN",
        "event": "approved_and_executed",
    }


# ---------------------------------------------------------------------------
# In-memory fakes for `TicketTransitionService` unit tests
# ---------------------------------------------------------------------------


class _FakeTicketRepo:
    def __init__(self, tickets: dict[uuid.UUID, Any]) -> None:
        self._tickets = tickets
        self.update_calls: list[dict[str, Any]] = []

    def get_by_id(self, ticket_id: uuid.UUID) -> Any | None:
        return self._tickets.get(ticket_id)

    def get_by_idempotency_key(self, idempotency_key: str) -> Any | None:
        return None

    def create(self, ticket: Any, *, commit: bool = False) -> Any:
        self._tickets[ticket.id] = ticket
        return ticket

    def list_tickets(self, **kwargs: Any) -> list[Any]:
        return list(self._tickets.values())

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
    ) -> Any:
        self.update_calls.append(
            {
                "ticket_id": ticket_id,
                "expected_version": expected_version,
                "new_status": new_status,
                "commit": commit,
            }
        )
        ticket = self._tickets.get(ticket_id)
        if ticket is None:
            raise EntityNotFoundError("ticket", ticket_id)
        if ticket.version != expected_version:
            raise OptimisticLockConflictError(
                entity_name="ticket",
                entity_id=ticket_id,
                expected_version=expected_version,
                current_version=ticket.version,
            )
        if new_status is not None:
            ticket.status = new_status
        ticket.version += 1
        return ticket


class _FakeAuditRepo:
    def __init__(self) -> None:
        self.entries: list[AuditLog] = []
        self.commit_flags: list[bool] = []

    def append(self, entry: AuditLog, *, commit: bool = False) -> AuditLog:
        self.entries.append(entry)
        self.commit_flags.append(commit)
        return entry

    def list_by_ticket(self, ticket_id: uuid.UUID) -> list[AuditLog]:
        return [e for e in self.entries if e.ticket_id == ticket_id]

    def list_by_request_id(self, request_id: str) -> list[AuditLog]:
        return [e for e in self.entries if e.request_id == request_id]


def test_transition_service_appends_redacted_audit_log_on_state_change() -> None:
    """Valid transitions update status/version and append PII-redacted `audit_logs`."""
    ticket_id = uuid.uuid4()
    actor_id = uuid.uuid4()
    ticket = SimpleNamespace(id=ticket_id, status=TicketStatus.TRIAGED, version=2)
    ticket_repo = _FakeTicketRepo({ticket_id: ticket})
    audit_repo = _FakeAuditRepo()
    service = TicketTransitionService(
        ticket_repo=ticket_repo,
        audit_repo=audit_repo,
        pii_redactor=PIIRedactionService(enabled=True),
    )

    outcome = service.transition(
        ticket_id=ticket_id,
        event=TicketEvent.RAG_AND_TOOLS_OK_OR_INSUFFICIENT_CONTEXT,
        expected_version=2,
        actor_id=actor_id,
        request_id="req-draft-1",
        prompt_version="v1.2",
        context_flag=ContextFlag.INSUFFICIENT_CONTEXT,
        details={"note": "Contact user@example.com or 9876543210; card 4111 1111 1111 1111"},
    )

    assert outcome.ticket.status == TicketStatus.DRAFT_READY
    assert outcome.ticket.version == 3
    assert ticket_repo.update_calls == [
        {
            "ticket_id": ticket_id,
            "expected_version": 2,
            "new_status": TicketStatus.DRAFT_READY,
            "commit": False,
        }
    ]
    assert len(audit_repo.entries) == 1
    assert audit_repo.commit_flags == [False]

    entry = outcome.audit_log
    assert entry is not None
    assert entry.ticket_id == ticket_id
    assert entry.actor_id == actor_id
    assert entry.action == DEFAULT_TRANSITION_ACTION
    assert entry.from_status == "TRIAGED"
    assert entry.to_status == "DRAFT_READY"
    assert entry.prompt_version == "v1.2"
    assert entry.request_id == "req-draft-1"
    assert entry.details["context_flag"] == "INSUFFICIENT_CONTEXT"
    assert entry.details["event"] == "rag_and_tools_ok_or_insufficient_context"
    assert "user@example.com" not in entry.details["note"]
    assert "9876543210" not in entry.details["note"]
    assert "4111 1111 1111 1111" not in entry.details["note"]
    assert "[EMAIL_REDACTED]" in entry.details["note"]
    assert "[PHONE_REDACTED]" in entry.details["note"]
    assert "[CARD_REDACTED]" in entry.details["note"]


def test_transition_service_skips_audit_and_update_on_open_429_retry() -> None:
    """`OPEN -> OPEN` (`rate_limit_429`) preserves the ticket and writes NO audit row."""
    ticket_id = uuid.uuid4()
    ticket = SimpleNamespace(id=ticket_id, status=TicketStatus.OPEN, version=1)
    ticket_repo = _FakeTicketRepo({ticket_id: ticket})
    audit_repo = _FakeAuditRepo()
    service = TicketTransitionService(
        ticket_repo=ticket_repo,
        audit_repo=audit_repo,
        pii_redactor=PIIRedactionService(enabled=True),
    )

    outcome = service.transition(
        ticket_id=ticket_id,
        event=TicketEvent.RATE_LIMIT_429,
        request_id="req-429",
    )

    assert outcome.ticket.status == TicketStatus.OPEN
    assert outcome.ticket.version == 1
    assert outcome.transition.is_state_change is False
    assert outcome.audit_log is None
    assert ticket_repo.update_calls == []
    assert audit_repo.entries == []


def test_transition_service_rejects_illegal_jump_without_mutation_or_audit() -> None:
    """Disallowed transitions raise `InvalidStateTransitionError` with zero side effects."""
    ticket_id = uuid.uuid4()
    ticket = SimpleNamespace(id=ticket_id, status=TicketStatus.OPEN, version=1)
    ticket_repo = _FakeTicketRepo({ticket_id: ticket})
    audit_repo = _FakeAuditRepo()
    service = TicketTransitionService(
        ticket_repo=ticket_repo,
        audit_repo=audit_repo,
        pii_redactor=PIIRedactionService(enabled=True),
    )

    with pytest.raises(InvalidStateTransitionError):
        service.transition(
            ticket_id=ticket_id,
            event=TicketEvent.APPROVED_AND_EXECUTED,
            request_id="req-bad",
        )

    assert ticket.status == TicketStatus.OPEN
    assert ticket.version == 1
    assert ticket_repo.update_calls == []
    assert audit_repo.entries == []


def test_transition_service_rejects_stale_version_without_audit() -> None:
    """Stale `expected_version` raises `OptimisticLockConflictError` with zero audit rows."""
    ticket_id = uuid.uuid4()
    ticket = SimpleNamespace(id=ticket_id, status=TicketStatus.OPEN, version=2)
    ticket_repo = _FakeTicketRepo({ticket_id: ticket})
    audit_repo = _FakeAuditRepo()
    service = TicketTransitionService(
        ticket_repo=ticket_repo,
        audit_repo=audit_repo,
        pii_redactor=PIIRedactionService(enabled=True),
    )

    with pytest.raises(OptimisticLockConflictError):
        service.transition(
            ticket_id=ticket_id,
            event=TicketEvent.CLASSIFY_OK,
            expected_version=1,
            request_id="req-stale",
        )

    assert ticket.status == TicketStatus.OPEN
    assert ticket.version == 2
    assert ticket_repo.update_calls == []
    assert audit_repo.entries == []


def test_transition_service_raises_not_found_for_missing_ticket() -> None:
    """Missing ticket ID raises `EntityNotFoundError` cleanly."""
    service = TicketTransitionService(
        ticket_repo=_FakeTicketRepo({}),
        audit_repo=_FakeAuditRepo(),
        pii_redactor=PIIRedactionService(enabled=True),
    )

    with pytest.raises(EntityNotFoundError):
        service.transition(
            ticket_id=uuid.uuid4(),
            event=TicketEvent.CLASSIFY_OK,
            request_id="req-missing",
        )
