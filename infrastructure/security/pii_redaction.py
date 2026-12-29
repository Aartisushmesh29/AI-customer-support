"""Regex-based PII Redaction Service (Privacy Gate) (`T2.1`, Diagrams 02, 03, 05, 13, 15).

Purpose:
    Provide a deterministic, testable, acyclic regex scrubber that masks
    emails, phone numbers (including Indian `+91`, international, spaced, and
    dashed formats), and payment card digit sequences (13-19 digits, plain or
    formatted) before:
    1. Persisting `tickets.body_redacted` (`OD-002`).
    2. Sending payloads to external or local LLMs.
    3. Emitting structured JSON logs to `stdout` via `core.logging`.

Inputs:
    Raw text strings or nested JSON-like mappings/sequences, plus an optional
    `enabled` boolean defaulting to `core.config.get_settings().pii_redaction_enabled`
    (`True`).

Outputs:
    Scrubbed strings, `RedactionResult` metadata (`redacted_text`,
    `redaction_counts`, `matched_types`, `was_redacted`), or deep-copied
    scrubbed payload dictionaries.

Side effects:
    `install_log_redactor()` registers the scrubber callback with
    `core.logging.register_log_redactor()`. All redaction methods themselves
    are pure and never mutate caller inputs.

Errors:
    None. Non-string scalar values inside `redact_payload()` are returned as-is.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from core.config import get_settings
from core.logging import register_log_redactor
from domain.privacy import PIIRedactor, RedactionResult

EMAIL_PLACEHOLDER = "[EMAIL_REDACTED]"
PHONE_PLACEHOLDER = "[PHONE_REDACTED]"
CARD_PLACEHOLDER = "[CARD_REDACTED]"

# 1. Emails (standard local@domain.tld without capturing trailing punctuation).
_EMAIL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9-])"
)

# 2. Payment card candidates: 13-19 digits optionally separated by single spaces or hyphens.
# Guarded against matching inside alphanumeric tokens/UUID segments via lookarounds.
_CARD_CANDIDATE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9-])(?:\d[ -]?){12,18}\d(?![A-Za-z0-9-])"
)

# 3. Phone candidates: optional `+` country code, parentheses, spaces, hyphens, or dots.
# Guarded against matching inside alphanumeric tokens/UUID segments.
_PHONE_CANDIDATE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9-])(?:\+\d{1,3}[\s.\-]?)?(?:\(\d{2,5}\)[\s.\-]?|\d{2,5}[\s.\-])?"
    r"\d{2,5}[\s.\-]?\d{2,5}(?:[\s.\-]?\d{2,5})?(?![A-Za-z0-9-])"
)

_NON_DIGIT_PATTERN = re.compile(r"\D")
_ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _digits_only(value: str) -> str:
    """Return only ASCII digits from `value`."""
    return _NON_DIGIT_PATTERN.sub("", value)


def _is_card_candidate(raw: str) -> bool:
    """Return `True` when a matched numeric sequence has 13-19 card digits."""
    digits = _digits_only(raw)
    return 13 <= len(digits) <= 19


def _is_phone_candidate(raw: str) -> bool:
    """Return `True` when a matched sequence looks like a phone number.

    Avoids false positives on short IDs, semantic versions, ISO dates, and
    arbitrary numbers without phone formatting.
    """
    if _ISO_DATE_PATTERN.match(raw):
        return False
    digits = _digits_only(raw)
    digit_count = len(digits)
    if digit_count < 10 or digit_count > 15:
        return False

    has_plus = raw.startswith("+")
    has_separator = any(ch in raw for ch in (" ", "-", ".", "(", ")"))

    # Bare unformatted digits: allow 10-digit mobile numbers or 12-digit `91XXXXXXXXXX`.
    if not has_plus and not has_separator:
        return digit_count == 10 or (digit_count == 12 and digits.startswith("91"))

    # Formatted or `+` international numbers (e.g., `+91 98765 43210`, `(555) 123-4567`).
    return True


class PIIRedactionService(PIIRedactor):
    """Deterministic regex-based privacy gate for masking customer PII."""

    def __init__(self, *, enabled: bool | None = None) -> None:
        """Initialize the redaction service.

        Inputs:
            enabled: Optional override for `Settings.pii_redaction_enabled`.
                When `None`, reads `get_settings().pii_redaction_enabled`
                (defaults to `True`).

        Outputs:
            Configured `PIIRedactionService` instance.

        Side effects:
            None.

        Errors:
            None.
        """
        self._enabled = get_settings().pii_redaction_enabled if enabled is None else enabled

    @property
    def enabled(self) -> bool:
        """Return whether regex PII scrubbing is active."""
        return self._enabled

    def redact_with_metadata(self, text: str) -> RedactionResult:
        """Scrub PII from `text` and return structured redaction metadata.

        Masking runs in deterministic order (`email` -> `card` -> `phone`) so
        formatted 13-19 digit card numbers are not partially consumed as phone
        numbers.

        Inputs:
            text: Raw text potentially containing emails, phone numbers, or
                card digits.

        Outputs:
            `RedactionResult` containing `redacted_text`, `redaction_counts`,
            `matched_types`, and `was_redacted`.

        Side effects:
            None.

        Errors:
            None.
        """
        if not self._enabled or not text:
            return RedactionResult(redacted_text=text)

        counts: dict[str, int] = {}
        scrubbed = text

        scrubbed, email_count = _EMAIL_PATTERN.subn(EMAIL_PLACEHOLDER, scrubbed)
        if email_count:
            counts["email"] = email_count

        card_count = 0

        def _replace_card(match: re.Match[str]) -> str:
            nonlocal card_count
            raw = match.group(0)
            if _is_card_candidate(raw):
                card_count += 1
                return CARD_PLACEHOLDER
            return raw

        scrubbed = _CARD_CANDIDATE_PATTERN.sub(_replace_card, scrubbed)
        if card_count:
            counts["card"] = card_count

        phone_count = 0

        def _replace_phone(match: re.Match[str]) -> str:
            nonlocal phone_count
            raw = match.group(0)
            if _is_phone_candidate(raw):
                phone_count += 1
                return PHONE_PLACEHOLDER
            return raw

        scrubbed = _PHONE_CANDIDATE_PATTERN.sub(_replace_phone, scrubbed)
        if phone_count:
            counts["phone"] = phone_count

        return RedactionResult(redacted_text=scrubbed, redaction_counts=counts)

    def redact(self, text: str) -> str:
        """Return a PII-scrubbed copy of `text`.

        Inputs:
            text: Raw text potentially containing emails, phone numbers, or
                card digits.

        Outputs:
            Redacted text safe for `tickets.body_redacted`, LLM payloads, and
            structured JSON logs.

        Side effects:
            None.

        Errors:
            None.
        """
        return self.redact_with_metadata(text).redacted_text

    def redact_payload(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Recursively scrub all string values inside a nested mapping.

        Intended for sanitizing LLM-bound payloads and audit/log context dicts
        without mutating caller-owned structures.

        Inputs:
            payload: Arbitrary dictionary-like payload.

        Outputs:
            New dictionary with all nested strings passed through `redact()`.

        Side effects:
            None.

        Errors:
            None.
        """
        return {str(key): self._scrub_value(value) for key, value in payload.items()}

    def _scrub_value(self, value: Any) -> Any:
        """Recursively scrub strings inside nested mappings, lists, or tuples."""
        if isinstance(value, str):
            return self.redact(value)
        if isinstance(value, Mapping):
            return {str(k): self._scrub_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._scrub_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._scrub_value(item) for item in value)
        return value


def install_log_redactor(
    service: PIIRedactionService | None = None,
) -> PIIRedactionService:
    """Install the PII scrubber into `core.logging`'s redaction gate hook.

    Inputs:
        service: Optional pre-configured `PIIRedactionService`. When `None`,
            instantiates one using `get_settings().pii_redaction_enabled`.

    Outputs:
        The installed `PIIRedactionService` instance.

    Side effects:
        Registers `service.redact` with `core.logging.register_log_redactor()`.

    Errors:
        None.
    """
    active_service = service if service is not None else PIIRedactionService()
    register_log_redactor(active_service.redact if active_service.enabled else None)
    return active_service


def sanitize_ticket_body(
    body: str,
    redactor: PIIRedactor | None = None,
) -> RedactionResult:
    """Sanitize a raw ticket body for `tickets.body_redacted` (`OD-002`).

    Inputs:
        body: Raw customer ticket body text.
        redactor: Optional `PIIRedactor` implementation (defaults to
            `PIIRedactionService()`).

    Outputs:
        `RedactionResult` with `redacted_text` and category metadata.

    Side effects:
        None.

    Errors:
        None.
    """
    active_redactor: PIIRedactor = redactor if redactor is not None else PIIRedactionService()
    return active_redactor.redact_with_metadata(body)


__all__ = [
    "CARD_PLACEHOLDER",
    "EMAIL_PLACEHOLDER",
    "PHONE_PLACEHOLDER",
    "PIIRedactionService",
    "PIIRedactor",
    "RedactionResult",
    "install_log_redactor",
    "sanitize_ticket_body",
]
