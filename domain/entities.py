"""Core domain enums and lightweight data structures.

Purpose:
    Define canonical role names, ticket lifecycle states, approval statuses,
    tool-call log statuses, classification enums, and draft context flags
    synchronized across `AGENTS.md`, `task.md`, and Diagrams 06, 10, 11, and 12.

Inputs / Outputs:
    Pure type definitions; no I/O or runtime side effects.

Errors:
    None.
"""

from enum import StrEnum


class UserRole(StrEnum):
    """Supported RBAC roles for the MVP (Diagram 12)."""

    CUSTOMER = "CUSTOMER"
    SUPPORT_AGENT = "SUPPORT_AGENT"
    ADMIN = "ADMIN"


class TicketStatus(StrEnum):
    """Supported ticket lifecycle states (Diagram 06)."""

    OPEN = "OPEN"
    TRIAGED = "TRIAGED"
    DRAFT_READY = "DRAFT_READY"
    PENDING_APPROVAL = "PENDING_APPROVAL"
    RESOLVED = "RESOLVED"
    ESCALATED = "ESCALATED"
    MANUAL_TRIAGE = "MANUAL_TRIAGE"


class ApprovalStatus(StrEnum):
    """Status values for HITL `approval_requests` rows (Diagram 11)."""

    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class ToolCallStatus(StrEnum):
    """Audit status values for `tool_call_logs` rows (Diagram 10, 11)."""

    EXECUTED = "EXECUTED"
    GATED = "GATED"
    DENIED = "DENIED"
    FAILED = "FAILED"


class ContextFlag(StrEnum):
    """Grounding status recorded on `ticket_drafts.context_flag` (Diagram 09, 11)."""

    OK = "OK"
    INSUFFICIENT_CONTEXT = "INSUFFICIENT_CONTEXT"


class Urgency(StrEnum):
    """Ticket classification urgency enum (`T3.2`)."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class Sentiment(StrEnum):
    """Ticket classification sentiment enum (`T3.2`)."""

    POSITIVE = "POSITIVE"
    NEUTRAL = "NEUTRAL"
    NEGATIVE = "NEGATIVE"
