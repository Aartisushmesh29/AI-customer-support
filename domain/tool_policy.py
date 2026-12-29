"""Tool risk policy, strict Pydantic v2 contracts, and RBAC rules (`T5.1`, Diagram 10, 12, 13).

Purpose:
    Define the pure-Python domain contracts governing MVP tool calling:
    - Canonical tool registry (`ToolName`): read-only tools (`get_order_status`,
      `search_kb`) and HITL-gated write tools (`draft_refund`, `escalate_ticket`).
    - Risk classification (`ToolRiskLevel`, `TOOL_RISK_POLICY`, `requires_hitl_approval`).
    - Strict Pydantic v2 argument and tool-call envelope schemas (`extra="forbid"`).
    - Bounded JSON parsing & validation helper (`parse_and_validate_tool_call`).
    - RBAC authorization helper (`is_role_allowed_for_tool`).
    - Domain error types for malformed tool calls and `max_steps` caps.

Inputs / Outputs:
    Accepts raw JSON strings or mappings representing proposed LLM tool calls
    and returns validated `ParsedToolCall` value objects. Zero database,
    FastAPI, or LLM provider imports.

Side effects:
    None. All functions are pure and deterministic.

Errors:
    - `ToolCallValidationError`: malformed JSON, unknown tool name, or schema
      validation failure (`extra="forbid"`, missing required fields, bad types/bounds).
    - `MaxStepsExceededError`: loop reached the hard `max_steps` cap (`OD-008`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from domain.entities import Urgency, UserRole

_CODE_FENCE_PATTERN = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


class ToolRiskLevel(StrEnum):
    """Risk classification governing whether a tool requires HITL approval."""

    READ = "READ"
    GATED_WRITE = "GATED_WRITE"


class ToolName(StrEnum):
    """Canonical registry of MVP tools allowed inside the platform (Diagram 10)."""

    GET_ORDER_STATUS = "get_order_status"
    SEARCH_KB = "search_kb"
    DRAFT_REFUND = "draft_refund"
    ESCALATE_TICKET = "escalate_ticket"


TOOL_RISK_POLICY: dict[str, ToolRiskLevel] = {
    ToolName.GET_ORDER_STATUS.value: ToolRiskLevel.READ,
    ToolName.SEARCH_KB.value: ToolRiskLevel.READ,
    ToolName.DRAFT_REFUND.value: ToolRiskLevel.GATED_WRITE,
    ToolName.ESCALATE_TICKET.value: ToolRiskLevel.GATED_WRITE,
}

TOOL_ALLOWED_ROLES: Mapping[ToolName, frozenset[UserRole]] = MappingProxyType(
    {
        ToolName.GET_ORDER_STATUS: frozenset(
            {UserRole.CUSTOMER, UserRole.SUPPORT_AGENT, UserRole.ADMIN}
        ),
        ToolName.SEARCH_KB: frozenset(
            {UserRole.CUSTOMER, UserRole.SUPPORT_AGENT, UserRole.ADMIN}
        ),
        ToolName.DRAFT_REFUND: frozenset(
            {UserRole.CUSTOMER, UserRole.SUPPORT_AGENT, UserRole.ADMIN}
        ),
        ToolName.ESCALATE_TICKET: frozenset(
            {UserRole.CUSTOMER, UserRole.SUPPORT_AGENT, UserRole.ADMIN}
        ),
    }
)


# ---------------------------------------------------------------------------
# Strict Pydantic v2 Tool Argument & Envelope Schemas
# ---------------------------------------------------------------------------


class GetOrderStatusArgs(BaseModel):
    """Strict arguments for the `get_order_status` read tool."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    order_id: str = Field(
        min_length=1,
        max_length=64,
        description="Order identifier to look up within the ticket owner's scope.",
    )


class SearchKBArgs(BaseModel):
    """Strict arguments for the `search_kb` read tool."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(
        min_length=1,
        max_length=500,
        description="Natural-language query for active versioned KB retrieval.",
    )
    doc_version: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Optional KB document version filter (e.g., 'v3').",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Optional override for max active chunks returned.",
    )


class DraftRefundArgs(BaseModel):
    """Strict arguments for the HITL-gated `draft_refund` write tool."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    order_id: str = Field(
        min_length=1,
        max_length=64,
        description="Target order identifier for the proposed refund.",
    )
    amount: Decimal = Field(
        gt=Decimal("0"),
        le=Decimal("1000000.00"),
        description="Proposed refund amount (must be strictly positive).",
    )
    reason: str = Field(
        min_length=1,
        max_length=500,
        description="Concise justification for human reviewer evaluation.",
    )

    @field_validator("amount", mode="before")
    @classmethod
    def _reject_boolean_amount(cls, value: Any) -> Any:
        """Reject boolean values that Pydantic could otherwise coerce to 0/1."""
        if isinstance(value, bool):
            raise ValueError("amount must be a numeric value, not a boolean.")
        return value

    @field_validator("amount")
    @classmethod
    def _validate_two_decimal_places(cls, value: Decimal) -> Decimal:
        """Restrict refund amounts to at most 2 fractional decimal digits."""
        exponent = value.normalize().as_tuple().exponent
        if isinstance(exponent, int) and exponent < -2:
            raise ValueError("amount must have at most 2 decimal places.")
        return value


class EscalateTicketArgs(BaseModel):
    """Strict arguments for the HITL-gated `escalate_ticket` write tool."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    reason: str = Field(
        min_length=1,
        max_length=500,
        description="Concise reason explaining why human escalation is needed.",
    )
    target_queue: str = Field(
        default="tier_2_support",
        min_length=1,
        max_length=64,
        description="Destination human queue identifier.",
    )
    priority: Urgency = Field(
        default=Urgency.HIGH,
        description="Proposed escalation priority enum.",
    )


class RawToolCallEnvelope(BaseModel):
    """Strict envelope validating top-level LLM tool-call structure."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    tool_name: ToolName = Field(description="Registered MVP tool name.")
    args: dict[str, Any] = Field(
        default_factory=dict,
        description="Tool-specific argument mapping validated against its schema.",
    )


TOOL_ARG_SCHEMAS: Mapping[ToolName, type[BaseModel]] = MappingProxyType(
    {
        ToolName.GET_ORDER_STATUS: GetOrderStatusArgs,
        ToolName.SEARCH_KB: SearchKBArgs,
        ToolName.DRAFT_REFUND: DraftRefundArgs,
        ToolName.ESCALATE_TICKET: EscalateTicketArgs,
    }
)


# ---------------------------------------------------------------------------
# Exceptions & Value Objects
# ---------------------------------------------------------------------------


class ToolPolicyError(Exception):
    """Base domain exception for tool policy and validation errors."""


class ToolCallValidationError(ToolPolicyError):
    """Raised when a proposed tool call fails JSON, registry, or schema checks."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "schema_validation_failed",
        tool_name: str | None = None,
    ) -> None:
        """Initialize the validation error with a safe machine-readable reason."""
        self.message = message
        self.reason = reason
        self.tool_name = tool_name
        super().__init__(message)


class MaxStepsExceededError(ToolPolicyError):
    """Raised when tool execution would exceed the configured `max_steps` cap."""

    def __init__(self, *, steps_taken: int, max_steps: int) -> None:
        """Initialize the cap error with step telemetry."""
        self.steps_taken = steps_taken
        self.max_steps = max_steps
        super().__init__(
            f"Tool execution blocked: step cap reached ({steps_taken}/{max_steps})."
        )


@dataclass(frozen=True, slots=True)
class ParsedToolCall:
    """Validated tool call ready for policy dispatch inside `ToolRunner`."""

    tool_name: ToolName
    args_model: BaseModel
    args_dict: dict[str, Any]
    risk_level: ToolRiskLevel

    @property
    def requires_hitl(self) -> bool:
        """Return `True` when this tool call must be paused for HITL approval."""
        return self.risk_level is ToolRiskLevel.GATED_WRITE


# ---------------------------------------------------------------------------
# Pure Policy & Parsing Helpers
# ---------------------------------------------------------------------------


def requires_hitl_approval(tool_name: str | ToolName) -> bool:
    """Return whether `tool_name` must be paused for HITL approval.

    Inputs:
        tool_name: Name of the tool requested by the orchestrator.

    Outputs:
        `True` if the tool is gated for human approval, `False` if read-only.

    Side effects:
        None.

    Errors:
        Raises `KeyError` for unknown/unregistered tool names (fail-closed).
    """
    key = tool_name.value if isinstance(tool_name, ToolName) else tool_name
    return TOOL_RISK_POLICY[key] is ToolRiskLevel.GATED_WRITE


def get_tool_risk_level(tool_name: str | ToolName) -> ToolRiskLevel:
    """Return the `ToolRiskLevel` for a registered tool (fail-closed).

    Inputs:
        tool_name: Registered tool name or `ToolName` enum member.

    Outputs:
        `ToolRiskLevel.READ` or `ToolRiskLevel.GATED_WRITE`.

    Side effects:
        None.

    Errors:
        Raises `KeyError` if `tool_name` is not registered.
    """
    key = tool_name.value if isinstance(tool_name, ToolName) else tool_name
    return TOOL_RISK_POLICY[key]


def is_role_allowed_for_tool(role: UserRole, tool_name: ToolName) -> bool:
    """Check whether `role` is permitted to invoke `tool_name` (fail-closed).

    Object ownership (`order.customer_id == ticket.customer_id`) is checked
    separately inside `ToolRunner` before returning any data to the LLM.

    Inputs:
        role: Caller's RBAC `UserRole`.
        tool_name: Validated `ToolName`.

    Outputs:
        `True` if permitted by role policy, `False` otherwise.

    Side effects:
        None.

    Errors:
        None.
    """
    allowed = TOOL_ALLOWED_ROLES.get(tool_name)
    if allowed is None:
        return False
    return role in allowed


def _strip_code_fence(raw_text: str) -> str:
    """Strip an optional single Markdown JSON code fence around model output."""
    match = _CODE_FENCE_PATTERN.match(raw_text)
    if match:
        return match.group(1).strip()
    return raw_text.strip()


def _parse_json_object(raw_payload: str | Mapping[str, Any]) -> dict[str, Any]:
    """Decode raw JSON text (or copy a mapping) into a plain `dict`."""
    if isinstance(raw_payload, Mapping):
        return dict(raw_payload)
    if not isinstance(raw_payload, str):
        raise ToolCallValidationError(
            "Tool call payload must be a JSON string or mapping.",
            reason="invalid_type",
        )
    cleaned = _strip_code_fence(raw_payload)
    if not cleaned:
        raise ToolCallValidationError(
            "Tool call JSON payload must not be empty.",
            reason="empty_json",
        )
    try:
        decoded = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ToolCallValidationError(
            f"Malformed tool call JSON: {exc.msg}.",
            reason="invalid_json",
        ) from exc
    if not isinstance(decoded, dict):
        raise ToolCallValidationError(
            "Tool call JSON root must be an object.",
            reason="invalid_json_root",
        )
    return decoded


def parse_and_validate_tool_call(
    raw_payload: str | Mapping[str, Any],
) -> ParsedToolCall:
    """Parse and strictly validate a tool call envelope and its arguments.

    Inputs:
        raw_payload: Raw JSON string (optionally fenced) or mapping containing
            `{"tool_name": ..., "args": {...}}`.

    Outputs:
        `ParsedToolCall` containing validated `ToolName`, Pydantic `args_model`,
        JSON-serializable `args_dict`, and `ToolRiskLevel`.

    Side effects:
        None.

    Errors:
        Raises `ToolCallValidationError` on malformed JSON, unknown tool names,
        unexpected extra fields, or argument schema/type violations.
    """
    decoded = _parse_json_object(raw_payload)
    raw_name = decoded.get("tool_name")
    candidate_name = str(raw_name) if raw_name is not None else None

    try:
        envelope = RawToolCallEnvelope.model_validate(decoded)
    except ValidationError as exc:
        first_error = exc.errors()[0] if exc.errors() else {}
        field_loc = ".".join(str(p) for p in first_error.get("loc", ()))
        msg = first_error.get("msg", "Invalid tool call envelope.")
        reason = "unknown_tool" if field_loc == "tool_name" else "invalid_envelope"
        raise ToolCallValidationError(
            f"Invalid tool call envelope ({field_loc or 'root'}): {msg}",
            reason=reason,
            tool_name=candidate_name,
        ) from exc

    schema_cls = TOOL_ARG_SCHEMAS[envelope.tool_name]
    try:
        args_model = schema_cls.model_validate(envelope.args)
    except ValidationError as exc:
        first_error = exc.errors()[0] if exc.errors() else {}
        field_loc = ".".join(str(p) for p in first_error.get("loc", ()))
        msg = first_error.get("msg", "Invalid tool arguments.")
        raise ToolCallValidationError(
            f"Invalid arguments for '{envelope.tool_name.value}' "
            f"({field_loc or 'args'}): {msg}",
            reason="invalid_args",
            tool_name=envelope.tool_name.value,
        ) from exc

    risk_level = get_tool_risk_level(envelope.tool_name)
    json_args = args_model.model_dump(mode="json")
    return ParsedToolCall(
        tool_name=envelope.tool_name,
        args_model=args_model,
        args_dict=json_args,
        risk_level=risk_level,
    )


__all__ = [
    "TOOL_ALLOWED_ROLES",
    "TOOL_ARG_SCHEMAS",
    "TOOL_RISK_POLICY",
    "DraftRefundArgs",
    "EscalateTicketArgs",
    "GetOrderStatusArgs",
    "MaxStepsExceededError",
    "ParsedToolCall",
    "RawToolCallEnvelope",
    "SearchKBArgs",
    "ToolCallValidationError",
    "ToolName",
    "ToolPolicyError",
    "ToolRiskLevel",
    "get_tool_risk_level",
    "is_role_allowed_for_tool",
    "parse_and_validate_tool_call",
    "requires_hitl_approval",
]