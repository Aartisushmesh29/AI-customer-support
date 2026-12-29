"""Guardrail regression tests for `T2.1` PII privacy gates.

Purpose:
    Assert that raw emails, phone numbers, and card digits never leak across
    the three privacy gates defined by `OD-002` and Diagrams 05, 13, and 15:
    1. Ticket body sanitization (`tickets.body_redacted`).
    2. LLM-bound payload scrubbing.
    3. Structured JSON logs emitted to `stdout`.
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from api.main import create_app
from core.context import CORRELATION_ID_HEADER, set_ticket_id
from core.logging import get_logger, register_log_redactor
from infrastructure.security.pii_redaction import PIIRedactionService, sanitize_ticket_body

SAMPLE_EMAIL = "customer.pii@example.com"
SAMPLE_PHONE = "+91 98765 43210"
SAMPLE_CARD = "4532-1234-5678-9010"


def _assert_no_raw_pii(text: str) -> None:
    """Fail if any sample raw PII value appears in `text`."""
    assert SAMPLE_EMAIL not in text
    assert SAMPLE_PHONE not in text
    assert SAMPLE_CARD not in text


def test_guardrail_no_raw_pii_in_body_redacted_llm_payload_or_logs(capsys) -> None:
    """Raw PII must be stripped from persisted bodies, LLM payloads, and stdout logs."""
    raw_body = (
        f"Refund ORD-1001 please. Email {SAMPLE_EMAIL}, "
        f"phone {SAMPLE_PHONE}, card {SAMPLE_CARD}."
    )

    # Gate 1: Ticket body sanitization (`tickets.body_redacted`).
    body_result = sanitize_ticket_body(raw_body)
    assert body_result.was_redacted is True
    assert body_result.matched_types == ("card", "email", "phone")
    _assert_no_raw_pii(body_result.redacted_text)
    assert "ORD-1001" in body_result.redacted_text

    # Gate 2: LLM-bound payload scrubbing.
    service = PIIRedactionService(enabled=True)
    llm_payload = service.redact_payload(
        {
            "prompt": f"Classify ticket from {SAMPLE_EMAIL}",
            "ticket_text": raw_body,
            "metadata": {"request_id": "req-guardrail-1"},
        }
    )
    _assert_no_raw_pii(json.dumps(llm_payload))
    assert llm_payload["metadata"]["request_id"] == "req-guardrail-1"

    # Gate 3: Structured JSON stdout logs via FastAPI app wiring.
    try:
        app = create_app()

        @app.get("/_guardrail_pii")
        def _emit_pii_log() -> dict:
            set_ticket_id("TKT-GUARDRAIL-1")
            try:
                get_logger("guardrail").info(raw_body)
            finally:
                set_ticket_id(None)
            return {"ok": True}

        client = TestClient(app)
        response = client.get(
            "/_guardrail_pii",
            headers={CORRELATION_ID_HEADER: "req-guardrail-1"},
        )
        assert response.status_code == 200

        raw_stdout = capsys.readouterr().out
        _assert_no_raw_pii(raw_stdout)
        assert "req-guardrail-1" in raw_stdout
        assert "TKT-GUARDRAIL-1" in raw_stdout
    finally:
        register_log_redactor(None)
