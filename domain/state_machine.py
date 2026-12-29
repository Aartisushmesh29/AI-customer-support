"""Ticket lifecycle state machine (`T2.2`, Diagram 06).

Purpose:
    Enforce deterministic `(current_state, event) -> next_state` transitions
    across the 7 ticket lifecycle states (`OPEN`, `TRIAGED`, `DRAFT_READY`,
    `PENDING_APPROVAL`, `RESOLVED`, `ESCALATED`, `MANUAL_TRIAGE`) using pure
    Python with zero database, FastAPI, or LLM imports.

Inputs / Outputs:
    Accepts `TicketStatus` and `TicketEvent` (or matching event string) and
    returns the next `TicketStatus` or a `TransitionResult` value object.

Side effects:
    None. All helpers are pure and deterministic.

Errors:
    Raises `InvalidStateTransitionError` on disallowed transitions, terminal
    state exits, or unknown event names. Mapped to HTTP `409 Conflict` via the
    `T0.3` error envelope in `api/errors.py`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

from domain.entities import ContextFlag, TicketStatus


class TicketEvent(StrEnum):
    """Canonical domain events driving ticket lifecycle transitions (Diagram 06)."""

    CLASSIFY_OK = "classify_ok"
    INVALID_JSON_OR_TIMEOUT = "invalid_json_or_timeout"
    RATE_LIMIT_429 = "rate_limit_429"
    AGENT_REQUEUED = "agent_requeued"
    ESCALATE_IMMEDIATELY = "escalate_immediately"
    RAG_AND_TOOLS_OK_OR_INSUFFICIENT_CONTEXT = "rag_and_tools_ok_or_insufficient_context"
    POLICY_ESCALATION = "policy_escalation"
    REQUIRES_HITL = "requires_hitl"
    APPROVED_AND_EXECUTED = "approved_and_executed"
    REJECTED_OR_ESCALATED = "rejected_or_escalated"
    AGENT_EDITS_OR_REDRAFT = "agent_edits_or_redraft"


TERMINAL_STATES: frozenset[TicketStatus] = frozenset(
    {
        TicketStatus.RESOLVED,
        TicketStatus.ESCALATED,
    }
)

_RAW_TRANSITION_MATRIX: dict[tuple[TicketStatus, TicketEvent], TicketStatus] = {
    (TicketStatus.OPEN, TicketEvent.CLASSIFY_OK): TicketStatus.TRIAGED,
    (TicketStatus.OPEN, TicketEvent.INVALID_JSON_OR_TIMEOUT): TicketStatus.MANUAL_TRIAGE,
    (TicketStatus.OPEN, TicketEvent.RATE_LIMIT_429): TicketStatus.OPEN,
    (TicketStatus.MANUAL_TRIAGE, TicketEvent.AGENT_REQUEUED): TicketStatus.TRIAGED,
    (TicketStatus.MANUAL_TRIAGE, TicketEvent.ESCALATE_IMMEDIATELY): TicketStatus.ESCALATED,
    (
        TicketStatus.TRIAGED,
        TicketEvent.RAG_AND_TOOLS_OK_OR_INSUFFICIENT_CONTEXT,
    ): TicketStatus.DRAFT_READY,
    (TicketStatus.TRIAGED, TicketEvent.POLICY_ESCALATION): TicketStatus.ESCALATED,
    (TicketStatus.DRAFT_READY, TicketEvent.REQUIRES_HITL): TicketStatus.PENDING_APPROVAL,
    (TicketStatus.PENDING_APPROVAL, TicketEvent.APPROVED_AND_EXECUTED): TicketStatus.RESOLVED,
    (TicketStatus.PENDING_APPROVAL, TicketEvent.REJECTED_OR_ESCALATED): TicketStatus.ESCALATED,
    (TicketStatus.PENDING_APPROVAL, TicketEvent.AGENT_EDITS_OR_REDRAFT): TicketStatus.TRIAGED,
}

TRANSITION_MATRIX: Mapping[tuple[TicketStatus, TicketEvent], TicketStatus] = (
    MappingProxyType(_RAW_TRANSITION_MATRIX)
)


class InvalidStateTransitionError(Exception):
    """Raised when a requested ticket state transition is not permitted.

    Mapped to HTTP `409 Conflict` at the API boundary (`api/errors.py`).
    """

    def __init__(
        self,
        *,
        current_status: TicketStatus,
        event: str,
        target_status: TicketStatus | None = None,
        reason: str | None = None,
    ) -> None:
        """Initialize the conflict error with structured transition metadata."""
        self.current_status = current_status
        self.event = event
        self.target_status = target_status
        if reason is not None:
            message = reason
        elif target_status is not None:
            message = (
                f"Invalid ticket state transition from '{current_status.value}' "
                f"to '{target_status.value}' via event '{event}'."
            )
        else:
            message = (
                f"Invalid ticket state transition from '{current_status.value}' "
                f"via event '{event}'."
            )
        self.message = message
        super().__init__(message)

    def to_details(self) -> dict[str, str]:
        """Return a client-safe structured detail payload for `ErrorEnvelope`."""
        details: dict[str, str] = {
            "current_status": self.current_status.value,
            "event": self.event,
        }
        if self.target_status is not None:
            details["target_status"] = self.target_status.value
        return details


@dataclass(frozen=True, slots=True)
class TransitionResult:
    """Immutable outcome produced by evaluating a state transition rule.

    Attributes:
        from_status: Starting `TicketStatus`.
        to_status: Resolved destination `TicketStatus`.
        event: Canonical `TicketEvent` that triggered the transition.
        context_flag: Optional draft grounding flag preserved on `DRAFT_READY`
            transitions (e.g. `ContextFlag.INSUFFICIENT_CONTEXT`).
    """

    from_status: TicketStatus
    to_status: TicketStatus
    event: TicketEvent
    context_flag: ContextFlag | None = None

    @property
    def is_state_change(self) -> bool:
        """Return `True` when `to_status` differs from `from_status`."""
        return self.to_status != self.from_status

    @property
    def requires_audit(self) -> bool:
        """Return `True` when a state-change `audit_logs` row must be emitted.

        Self-transitions like `OPEN -> OPEN` (`rate_limit_429`) preserve the
        saved ticket without emitting a state-change audit row.
        """
        return self.is_state_change


def _coerce_event(current: TicketStatus, event: TicketEvent | str) -> TicketEvent:
    """Parse an event string into `TicketEvent` or raise a conflict error."""
    if isinstance(event, TicketEvent):
        return event
    try:
        return TicketEvent(event)
    except ValueError as exc:
        raise InvalidStateTransitionError(
            current_status=current,
            event=str(event),
            reason=(
                f"Unknown ticket event '{event}' for state '{current.value}'."
            ),
        ) from exc


def is_terminal_state(status: TicketStatus) -> bool:
    """Return `True` if `status` is terminal (`RESOLVED` or `ESCALATED`)."""
    return status in TERMINAL_STATES


def allowed_events(current: TicketStatus) -> tuple[TicketEvent, ...]:
    """Return all valid outbound `TicketEvent` values from `current`."""
    return tuple(
        event for (state, event) in TRANSITION_MATRIX if state == current
    )


def can_transition(current: TicketStatus, event: TicketEvent | str) -> bool:
    """Return `True` if `(current, event)` is permitted by the transition matrix."""
    try:
        parsed_event = _coerce_event(current, event)
    except InvalidStateTransitionError:
        return False
    return (current, parsed_event) in TRANSITION_MATRIX


def resolve_next_status(current: TicketStatus, event: TicketEvent | str) -> TicketStatus:
    """Resolve the next `TicketStatus` for a `(current, event)` pair.

    Inputs:
        current: Current persisted `TicketStatus`.
        event: Domain event (`TicketEvent` or matching string) triggering the
            transition.

    Outputs:
        The next valid `TicketStatus`.

    Side effects:
        None.

    Errors:
        Raises `InvalidStateTransitionError` on terminal state exits, unknown
        events, or disallowed `(current, event)` pairs.
    """
    if is_terminal_state(current):
        event_value = event.value if isinstance(event, TicketEvent) else str(event)
        raise InvalidStateTransitionError(
            current_status=current,
            event=event_value,
            reason=(
                f"Cannot transition ticket out of terminal state '{current.value}' "
                f"(event '{event_value}')."
            ),
        )

    parsed_event = _coerce_event(current, event)
    next_status = TRANSITION_MATRIX.get((current, parsed_event))
    if next_status is None:
        raise InvalidStateTransitionError(
            current_status=current,
            event=parsed_event.value,
        )
    return next_status


def apply_event(
    current: TicketStatus,
    event: TicketEvent | str,
    *,
    context_flag: ContextFlag | None = None,
) -> TransitionResult:
    """Evaluate a transition and return a structured `TransitionResult`.

    Inputs:
        current: Current persisted `TicketStatus`.
        event: Domain event (`TicketEvent` or matching string).
        context_flag: Optional `ContextFlag` (`OK` or `INSUFFICIENT_CONTEXT`)
            to preserve on `TRIAGED -> DRAFT_READY` transitions.

    Outputs:
        Immutable `TransitionResult` including `is_state_change`,
        `requires_audit`, and preserved `context_flag`.

    Side effects:
        None.

    Errors:
        Raises `InvalidStateTransitionError` on terminal state exits, unknown
        events, or disallowed `(current, event)` pairs.
    """
    parsed_event = _coerce_event(current, event) if not is_terminal_state(current) else None
    next_status = resolve_next_status(current, event)
    assert parsed_event is not None  # guaranteed when resolve_next_status succeeds
    return TransitionResult(
        from_status=current,
        to_status=next_status,
        event=parsed_event,
        context_flag=context_flag,
    )


def validate_target_transition(
    current: TicketStatus,
    target: TicketStatus,
    *,
    event: TicketEvent | str | None = None,
) -> TransitionResult:
    """Validate that a transition from `current` to `target` is permitted.

    Inputs:
        current: Current persisted `TicketStatus`.
        target: Desired destination `TicketStatus`.
        event: Optional explicit event; when omitted, a unique matching event
            from `TRANSITION_MATRIX` is looked up.

    Outputs:
        `TransitionResult` matching `(current, target)`.

    Side effects:
        None.

    Errors:
        Raises `InvalidStateTransitionError` if the jump is disallowed or if
        `event` does not yield `target`.
    """
    if event is not None:
        result = apply_event(current, event)
        if result.to_status != target:
            raise InvalidStateTransitionError(
                current_status=current,
                event=result.event.value,
                target_status=target,
            )
        return result

    if is_terminal_state(current):
        raise InvalidStateTransitionError(
            current_status=current,
            event="direct_jump",
            target_status=target,
            reason=(
                f"Cannot transition ticket out of terminal state '{current.value}' "
                f"to '{target.value}'."
            ),
        )

    for (state, candidate_event), destination in TRANSITION_MATRIX.items():
        if state == current and destination == target:
            return TransitionResult(
                from_status=current,
                to_status=target,
                event=candidate_event,
            )

    raise InvalidStateTransitionError(
        current_status=current,
        event="direct_jump",
        target_status=target,
    )


__all__ = [
    "TERMINAL_STATES",
    "TRANSITION_MATRIX",
    "InvalidStateTransitionError",
    "TicketEvent",
    "TransitionResult",
    "allowed_events",
    "apply_event",
    "can_transition",
    "is_terminal_state",
    "resolve_next_status",
    "validate_target_transition",
]
