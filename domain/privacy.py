"""Domain privacy port and redaction metadata models (`T2.1`, Diagram 05, 13, 15).

Purpose:
    Define the inward-facing `PIIRedactor` protocol and immutable
    `RedactionResult` value object so `application/` workflows and `T2.4`
    ticket intake can enforce PII scrubbing without depending on regex
    internals or `infrastructure/security/`.

Inputs / Outputs:
    Pure types and protocols; no I/O or runtime side effects.

Errors:
    None.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

PIIType = Literal["email", "phone", "card"]


@dataclass(frozen=True, slots=True)
class RedactionResult:
    """Structured output returned by a PII redaction pass.

    Attributes:
        redacted_text: Scrubbed text safe for persistence (`tickets.body_redacted`),
            LLM-bound payloads, and structured JSON logs.
        redaction_counts: Mapping of detected PII category (`email`, `phone`,
            `card`) to the number of replacements made. Zero-count categories
            are omitted.
    """

    redacted_text: str
    redaction_counts: dict[str, int] = field(default_factory=dict)

    @property
    def matched_types(self) -> tuple[str, ...]:
        """Return sorted tuple of PII categories masked during redaction."""
        return tuple(sorted(self.redaction_counts.keys()))

    @property
    def was_redacted(self) -> bool:
        """Return `True` when at least one PII span was masked."""
        return any(count > 0 for count in self.redaction_counts.values())


@runtime_checkable
class PIIRedactor(Protocol):
    """Protocol implemented by PII scrubbing adapters (`infrastructure/security/`)."""

    def redact(self, text: str) -> str:
        """Return a PII-scrubbed copy of `text`."""
        ...

    def redact_with_metadata(self, text: str) -> RedactionResult:
        """Return scrubbed text along with category counts and flags."""
        ...

    def redact_payload(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Return a deep copy of a nested mapping with all string values scrubbed."""
        ...


__all__ = ["PIIRedactor", "PIIType", "RedactionResult"]
