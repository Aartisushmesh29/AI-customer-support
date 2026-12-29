"""Unit tests for `T2.1` PII Redaction Service (Privacy Gate).

Purpose:
    Verify regex masking for emails, phone numbers (Indian `+91`,
    international, spaced/dashed/parenthesized, bare 10-digit), and card
    digits (13-19 digits, plain and formatted), structured redaction metadata,
    idempotency, false-positive safety on benign identifiers, nested payload
    scrubbing, `PII_REDACTION_ENABLED` toggle behavior, `T0.3` JSON log hook
    integration, and zero circular imports.
"""

from __future__ import annotations

import importlib
import json

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from core.context import CORRELATION_ID_HEADER, set_ticket_id
from core.logging import REDACTED_PLACEHOLDER, get_logger, register_log_redactor
from domain.privacy import PIIRedactor, RedactionResult
from infrastructure.security.pii_redaction import (
    CARD_PLACEHOLDER,
    EMAIL_PLACEHOLDER,
    PHONE_PLACEHOLDER,
    PIIRedactionService,
    install_log_redactor,
    sanitize_ticket_body,
)


def _parse_json_lines(raw_stdout: str) -> list[dict]:
    """Parse single-line JSON log records from captured stdout."""
    records: list[dict] = []
    for line in raw_stdout.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            records.append(json.loads(line))
    return records


@pytest.mark.parametrize(
    "email",
    [
        "alice@example.com",
        "alice.smith+refund@sub.example.co.in",
        "SUPPORT_USER-99@company.org",
    ],
)
def test_masks_emails(email: str) -> None:
    """Emails must be masked and counted under `email`."""
    service = PIIRedactionService(enabled=True)
    result = service.redact_with_metadata(f"Please reply to {email}.")

    assert email not in result.redacted_text
    assert EMAIL_PLACEHOLDER in result.redacted_text
    assert result.redaction_counts == {"email": 1}
    assert result.matched_types == ("email",)
    assert result.was_redacted is True


@pytest.mark.parametrize(
    "phone",
    [
        "+91 98765 43210",
        "+91-98765-43210",
        "+919876543210",
        "91 9876543210",
        "9876543210",
        "+1 (555) 123-4567",
        "+1-555-123-4567",
        "(555) 123-4567",
        "555-123-4567",
        "555.123.4567",
    ],
)
def test_masks_phone_numbers(phone: str) -> None:
    """International, Indian `+91`, formatted, and 10-digit phones must be masked."""
    service = PIIRedactionService(enabled=True)
    result = service.redact_with_metadata(f"Call me at {phone} asap.")

    assert phone not in result.redacted_text
    assert PHONE_PLACEHOLDER in result.redacted_text
    assert result.redaction_counts == {"phone": 1}
    assert result.matched_types == ("phone",)
    assert result.was_redacted is True


@pytest.mark.parametrize(
    "card",
    [
        "4532123456789010",
        "4532-1234-5678-9010",
        "4532 1234 5678 9010",
        "3782 822463 10005",
        "3782-822463-10005",
        "4111 1111 1111 1111 123",
    ],
)
def test_masks_card_digits(card: str) -> None:
    """13-19 digit plain and formatted card sequences must be masked as `card`."""
    service = PIIRedactionService(enabled=True)
    result = service.redact_with_metadata(f"Charged card {card} twice.")

    assert card not in result.redacted_text
    assert CARD_PLACEHOLDER in result.redacted_text
    assert result.redaction_counts == {"card": 1}
    assert result.matched_types == ("card",)
    assert result.was_redacted is True


def test_combined_redaction_counts_and_ordering() -> None:
    """Mixed PII text must redact email, card, and phone without overlap errors."""
    service = PIIRedactionService(enabled=True)
    raw = (
        "Email me at user@example.com or backup@test.org, "
        "call +91 98765 43210, card 4532-1234-5678-9010 was charged."
    )
    result = service.redact_with_metadata(raw)

    assert "user@example.com" not in result.redacted_text
    assert "backup@test.org" not in result.redacted_text
    assert "+91 98765 43210" not in result.redacted_text
    assert "4532-1234-5678-9010" not in result.redacted_text
    assert result.redaction_counts == {"email": 2, "card": 1, "phone": 1}
    assert result.matched_types == ("card", "email", "phone")
    assert result.was_redacted is True


def test_idempotency_on_already_redacted_text() -> None:
    """Redacting an already-redacted string must be a no-op with `was_redacted=False`."""
    service = PIIRedactionService(enabled=True)
    first = service.redact_with_metadata(
        "Email a@b.com, phone +91-98765-43210, card 4532123456789010."
    )
    second = service.redact_with_metadata(first.redacted_text)

    assert second.redacted_text == first.redacted_text
    assert second.was_redacted is False
    assert second.redaction_counts == {}
    assert second.matched_types == ()


@pytest.mark.parametrize(
    "benign",
    [
        "Order ORD-1001 status is SHIPPED.",
        "Ticket TKT-42 moved from OPEN to PENDING_APPROVAL.",
        "request_id=550e8400-e29b-41d4-a716-446655440000",
        "Version 2.1.0 released on 2026-12-28.",
        "latency_ms=14.23 status_code=200",
    ],
)
def test_benign_identifiers_are_not_redacted(benign: str) -> None:
    """Order IDs, statuses, UUIDs, dates, versions, and metrics must stay intact."""
    service = PIIRedactionService(enabled=True)
    result = service.redact_with_metadata(benign)

    assert result.redacted_text == benign
    assert result.was_redacted is False
    assert result.redaction_counts == {}


def test_redact_payload_scrubs_nested_llm_payload_without_mutation() -> None:
    """`redact_payload()` must recursively scrub dicts/lists without mutating input."""
    service = PIIRedactionService(enabled=True)
    payload = {
        "ticket_id": "TKT-99",
        "messages": [
            {"role": "user", "content": "Reach me at dev@example.com or 9876543210"},
        ],
        "meta": {"card": "4532 1234 5678 9010", "version": 1},
        "tags": ("billing", "refund"),
    }

    scrubbed = service.redact_payload(payload)

    assert scrubbed["ticket_id"] == "TKT-99"
    assert scrubbed["messages"][0]["content"] == (
        f"Reach me at {EMAIL_PLACEHOLDER} or {PHONE_PLACEHOLDER}"
    )
    assert scrubbed["meta"]["card"] == CARD_PLACEHOLDER
    assert scrubbed["meta"]["version"] == 1
    assert scrubbed["tags"] == ("billing", "refund")
    # Original payload remains untouched.
    assert "dev@example.com" in payload["messages"][0]["content"]


def test_disabled_toggle_skips_regex_but_keeps_secret_key_masking(monkeypatch, capsys) -> None:
    """`PII_REDACTION_ENABLED=false` disables regex scrubbing but never logs raw secrets."""
    monkeypatch.setenv("PII_REDACTION_ENABLED", "false")
    try:
        app = create_app()

        @app.get("/_test_pii_off")
        def _pii_off() -> dict:
            get_logger("test").info(
                "user email alice@example.com",
                extra={"extra_fields": {"Authorization": "Bearer top-secret-token"}},
            )
            return {"ok": True}

        client = TestClient(app)
        response = client.get(
            "/_test_pii_off",
            headers={CORRELATION_ID_HEADER: "trace-pii-off"},
        )
        assert response.status_code == 200

        raw_out = capsys.readouterr().out
        assert "top-secret-token" not in raw_out
        records = _parse_json_lines(raw_out)
        matches = [r for r in records if r.get("message") == "user email alice@example.com"]
        assert len(matches) == 1
        assert matches[0]["Authorization"] == REDACTED_PLACEHOLDER
        assert matches[0]["request_id"] == "trace-pii-off"
    finally:
        register_log_redactor(None)


def test_log_redactor_hook_preserves_correlation_and_metrics(capsys) -> None:
    """Default `create_app()` must scrub PII from stdout logs while preserving metadata."""
    try:
        app = create_app()

        @app.get("/_test_pii_log")
        def _pii_log() -> dict:
            set_ticket_id("TKT-777")
            try:
                get_logger("test").info(
                    "Ticket from bob@example.com (+91 98765 43210) card 4532-1234-5678-9010",
                    extra={"extra_fields": {"note": "backup 555-123-4567"}},
                )
            finally:
                set_ticket_id(None)
            return {"ok": True}

        client = TestClient(app)
        response = client.get(
            "/_test_pii_log",
            headers={CORRELATION_ID_HEADER: "trace-pii-on"},
        )
        assert response.status_code == 200

        raw_out = capsys.readouterr().out
        assert "bob@example.com" not in raw_out
        assert "+91 98765 43210" not in raw_out
        assert "4532-1234-5678-9010" not in raw_out
        assert "555-123-4567" not in raw_out

        records = _parse_json_lines(raw_out)
        custom = [r for r in records if EMAIL_PLACEHOLDER in r.get("message", "")]
        assert len(custom) == 1
        assert custom[0]["request_id"] == "trace-pii-on"
        assert custom[0]["ticket_id"] == "TKT-777"
        assert custom[0]["note"] == f"backup {PHONE_PLACEHOLDER}"

        access = [r for r in records if r.get("message") == "request_completed"]
        assert len(access) == 1
        assert access[0]["request_id"] == "trace-pii-on"
        assert access[0]["status_code"] == 200
        assert isinstance(access[0]["latency_ms"], int | float)
    finally:
        register_log_redactor(None)


def test_sanitize_ticket_body_and_protocol_conformance() -> None:
    """`PIIRedactionService` must satisfy `domain.privacy.PIIRedactor` protocol."""
    service = PIIRedactionService(enabled=True)
    assert isinstance(service, PIIRedactor)

    result = sanitize_ticket_body("Contact me at jane@example.com", redactor=service)
    assert isinstance(result, RedactionResult)
    assert "jane@example.com" not in result.redacted_text
    assert result.was_redacted is True


def test_install_log_redactor_and_acyclic_imports() -> None:
    """`domain.privacy` and `infrastructure.security.pii_redaction` import cleanly."""
    try:
        assert importlib.import_module("domain.privacy") is not None
        assert importlib.import_module("infrastructure.security.pii_redaction") is not None
        installed = install_log_redactor()
        assert installed.enabled is True
    finally:
        register_log_redactor(None)
