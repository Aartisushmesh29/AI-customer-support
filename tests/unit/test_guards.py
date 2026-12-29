"""Unit tests for `T2.3` idempotency and optimistic-locking guards.

Purpose:
    Verify pure-Python domain guards (`domain/guards.py`), canonical payload
    fingerprinting, `IdempotencyGuard` savepoint/replay logic with mocked
    sessions, HTTP `409`/`400` `ErrorEnvelope` mappings (`api/errors.py`), and
    strict inward-flowing module boundaries with zero circular imports.
"""

from __future__ import annotations

import ast
import uuid
from contextlib import nullcontext
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError

from api.errors import register_exception_handlers
from api.middleware.correlation import CorrelationIdMiddleware
from domain.entities import ApprovalStatus, TicketStatus
from domain.guards import (
    IDEMPOTENCY_KEY_HEADER,
    MAX_IDEMPOTENCY_KEY_LENGTH,
    IdempotencyPayloadMismatchError,
    InvalidIdempotencyKeyError,
    OptimisticLockError,
    assert_expected_version,
    assert_payload_fingerprint_match,
    compute_payload_fingerprint,
    validate_idempotency_key,
)
from infrastructure.db.guards import (
    IdempotencyGuard,
    approval_payload_fingerprint,
    ticket_payload_fingerprint,
)
from infrastructure.db.models import ApprovalRequest, Ticket
from infrastructure.db.repositories import OptimisticLockConflictError

ROOT_DIR = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Module boundary checks
# ---------------------------------------------------------------------------


def test_domain_guards_imports_stdlib_only() -> None:
    """`domain/guards.py` must not import FastAPI, SQLAlchemy, or infrastructure."""
    source = (ROOT_DIR / "domain" / "guards.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden_prefixes = ("api", "application", "infrastructure", "fastapi", "sqlalchemy", "core")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden_prefixes), alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden_prefixes), node.module


def test_api_errors_does_not_import_infrastructure() -> None:
    """`api/errors.py` must depend inward on `domain/`, never `infrastructure/`."""
    source = (ROOT_DIR / "api" / "errors.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("infrastructure"), node.module


# ---------------------------------------------------------------------------
# 2. Idempotency-Key validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_key", "expected"),
    [
        ("idem-123", "idem-123"),
        ("  key_with-trim.01  ", "key_with-trim.01"),
        ("a" * MAX_IDEMPOTENCY_KEY_LENGTH, "a" * MAX_IDEMPOTENCY_KEY_LENGTH),
    ],
)
def test_validate_idempotency_key_accepts_valid_keys(raw_key: str, expected: str) -> None:
    """Valid printable ASCII keys are normalized and returned unchanged."""
    assert validate_idempotency_key(raw_key) == expected


@pytest.mark.parametrize(
    ("raw_key", "expected_reason"),
    [
        (None, "missing"),
        ("", "empty"),
        ("   \t  ", "empty"),
        ("a" * (MAX_IDEMPOTENCY_KEY_LENGTH + 1), "too_long"),
        ("key with spaces", "invalid_characters"),
        ("key\r\nInjected", "invalid_characters"),
        ("key\x00null", "invalid_characters"),
        ("key-é", "invalid_characters"),
    ],
)
def test_validate_idempotency_key_rejects_invalid_keys(
    raw_key: str | None,
    expected_reason: str,
) -> None:
    """Missing, blank, overlong, or malformed keys raise `InvalidIdempotencyKeyError`."""
    with pytest.raises(InvalidIdempotencyKeyError) as exc_info:
        validate_idempotency_key(raw_key)
    assert exc_info.value.to_details() == {
        "header": IDEMPOTENCY_KEY_HEADER,
        "reason": expected_reason,
    }


# ---------------------------------------------------------------------------
# 3. Payload fingerprinting
# ---------------------------------------------------------------------------


def test_compute_payload_fingerprint_is_canonical_and_order_independent() -> None:
    """Dict key ordering must not alter the SHA-256 fingerprint."""
    uid = uuid.uuid4()
    fp1 = compute_payload_fingerprint({"b": Decimal("10.00"), "a": uid, "c": {"y": 1, "x": 2}})
    fp2 = compute_payload_fingerprint({"c": {"x": 2, "y": 1}, "a": uid, "b": Decimal("10.00")})
    assert fp1 == fp2
    assert len(fp1) == 64


def test_compute_payload_fingerprint_rejects_non_mapping() -> None:
    """Non-mapping inputs raise `TypeError` explicitly."""
    with pytest.raises(TypeError, match="mapping"):
        compute_payload_fingerprint(["not", "a", "dict"])  # type: ignore[arg-type]


def test_assert_payload_fingerprint_match_raises_on_mismatch() -> None:
    """Mismatched fingerprints raise `IdempotencyPayloadMismatchError`."""
    fp_a = compute_payload_fingerprint({"subject": "Refund"})
    fp_b = compute_payload_fingerprint({"subject": "Cancel"})
    assert_payload_fingerprint_match(
        idempotency_key="idem-1",
        expected_fingerprint=fp_a,
        actual_fingerprint=fp_a,
        entity_name="ticket",
    )
    with pytest.raises(IdempotencyPayloadMismatchError) as exc_info:
        assert_payload_fingerprint_match(
            idempotency_key="idem-1",
            expected_fingerprint=fp_a,
            actual_fingerprint=fp_b,
            entity_name="ticket",
        )
    assert exc_info.value.to_details() == {
        "header": IDEMPOTENCY_KEY_HEADER,
        "idempotency_key": "idem-1",
        "entity": "ticket",
    }


# ---------------------------------------------------------------------------
# 4. Optimistic locking domain guard
# ---------------------------------------------------------------------------


def test_assert_expected_version_accepts_match_and_rejects_stale_or_invalid() -> None:
    """Matching positive versions pass; stale, zero, negative, or bool fail."""
    assert_expected_version(1, 1, entity_name="ticket", entity_id="t-1")
    assert_expected_version(5, 5, entity_name="ticket", entity_id="t-1")

    with pytest.raises(OptimisticLockError) as stale:
        assert_expected_version(3, 2, entity_name="ticket", entity_id="t-1")
    assert stale.value.to_details() == {
        "entity": "ticket",
        "entity_id": "t-1",
        "expected_version": 2,
        "current_version": 3,
    }

    with pytest.raises(OptimisticLockError):
        assert_expected_version(1, 0, entity_name="ticket", entity_id="t-1")

    with pytest.raises(OptimisticLockError):
        assert_expected_version(1, True, entity_name="ticket", entity_id="t-1")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 5. IdempotencyGuard replay, conflict, and race handling (unit)
# ---------------------------------------------------------------------------


def test_guard_replays_ticket_without_calling_create_or_on_create() -> None:
    """Duplicate key with identical payload replays safely with zero side effects."""
    customer_id = uuid.uuid4()
    existing = Ticket(
        id=uuid.uuid4(),
        customer_id=customer_id,
        order_ref="ORD-1001",
        request_id="req-orig",
        subject="Refund request",
        body_redacted="Please refund [EMAIL_REDACTED]",
        status=TicketStatus.OPEN,
        version=1,
        idempotency_key="idem-ticket-replay",
    )
    session = MagicMock()
    lookup = MagicMock()
    lookup.scalar_one_or_none.return_value = existing
    session.execute.return_value = lookup

    create_fn = MagicMock()
    on_create_fn = MagicMock()
    outcome = IdempotencyGuard(session).execute_ticket_create(
        idempotency_key="idem-ticket-replay",
        customer_id=customer_id,
        order_ref="ORD-1001",
        subject="Refund request",
        body_redacted="Please refund [EMAIL_REDACTED]",
        create_ticket=create_fn,
        on_create=on_create_fn,
    )
    assert outcome.replayed is True
    assert outcome.value is existing
    create_fn.assert_not_called()
    on_create_fn.assert_not_called()


def test_guard_rejects_conflicting_ticket_payload_reuse() -> None:
    """Reusing an `Idempotency-Key` with a different subject/body raises conflict."""
    customer_id = uuid.uuid4()
    existing = Ticket(
        id=uuid.uuid4(),
        customer_id=customer_id,
        order_ref="ORD-1001",
        request_id="req-orig",
        subject="Refund request",
        body_redacted="Original body",
        status=TicketStatus.OPEN,
        version=1,
        idempotency_key="idem-ticket-conflict",
    )
    session = MagicMock()
    lookup = MagicMock()
    lookup.scalar_one_or_none.return_value = existing
    session.execute.return_value = lookup

    create_fn = MagicMock()
    with pytest.raises(IdempotencyPayloadMismatchError) as exc_info:
        IdempotencyGuard(session).execute_ticket_create(
            idempotency_key="idem-ticket-conflict",
            customer_id=customer_id,
            order_ref="ORD-1001",
            subject="Different subject",
            body_redacted="Original body",
            create_ticket=create_fn,
        )
    assert "Different subject" not in str(exc_info.value)
    create_fn.assert_not_called()


def test_guard_handles_concurrent_ticket_insert_race() -> None:
    """IntegrityError on insert re-reads the winner and replays if payload matches."""
    customer_id = uuid.uuid4()
    winner = Ticket(
        id=uuid.uuid4(),
        customer_id=customer_id,
        order_ref=None,
        request_id="req-winner",
        subject="Late delivery",
        body_redacted="Where is my order?",
        status=TicketStatus.OPEN,
        version=1,
        idempotency_key="idem-race",
    )
    session = MagicMock()
    session.begin_nested.return_value = nullcontext()
    miss = MagicMock()
    miss.scalar_one_or_none.return_value = None
    hit = MagicMock()
    hit.scalar_one_or_none.return_value = winner
    session.execute.side_effect = [miss, hit]
    session.flush.side_effect = IntegrityError("INSERT", {}, Exception("unique violation"))

    outcome = IdempotencyGuard(session).execute_ticket_create(
        idempotency_key="idem-race",
        customer_id=customer_id,
        order_ref=None,
        subject="Late delivery",
        body_redacted="Where is my order?",
        create_ticket=lambda k: Ticket(
            id=uuid.uuid4(),
            customer_id=customer_id,
            order_ref=None,
            request_id="req-loser",
            subject="Late delivery",
            body_redacted="Where is my order?",
            status=TicketStatus.OPEN,
            version=1,
            idempotency_key=k,
        ),
    )
    assert outcome.replayed is True
    assert outcome.value is winner


def test_guard_replays_and_rejects_conflicting_approval_payload() -> None:
    """Approval idempotency replays identical tool args and rejects mutated args."""
    ticket_id = uuid.uuid4()
    existing = ApprovalRequest(
        id=uuid.uuid4(),
        ticket_id=ticket_id,
        tool_name="draft_refund",
        tool_args={"order_id": "ORD-1001", "amount": "25.00"},
        status=ApprovalStatus.PENDING,
        idempotency_key="idem-approval-1",
    )
    session = MagicMock()
    hit = MagicMock()
    hit.scalar_one_or_none.return_value = existing
    session.execute.return_value = hit

    guard = IdempotencyGuard(session)
    replayed = guard.execute_approval_create(
        idempotency_key="idem-approval-1",
        ticket_id=ticket_id,
        tool_name="draft_refund",
        tool_args={"amount": "25.00", "order_id": "ORD-1001"},
        create_approval=MagicMock(),
    )
    assert replayed.replayed is True
    assert replayed.value is existing

    with pytest.raises(IdempotencyPayloadMismatchError):
        guard.execute_approval_create(
            idempotency_key="idem-approval-1",
            ticket_id=ticket_id,
            tool_name="draft_refund",
            tool_args={"order_id": "ORD-1001", "amount": "999.00"},
            create_approval=MagicMock(),
        )


def test_fingerprint_helpers_are_deterministic() -> None:
    """Ticket and approval fingerprint helpers produce stable 64-char SHA-256 digests."""
    cid = uuid.uuid4()
    tid = uuid.uuid4()
    assert ticket_payload_fingerprint(
        customer_id=cid,
        subject="S",
        body_redacted="B",
        order_ref="ORD-1",
    ) == ticket_payload_fingerprint(
        customer_id=cid,
        subject="S",
        body_redacted="B",
        order_ref="ORD-1",
    )
    assert approval_payload_fingerprint(
        ticket_id=tid,
        tool_name="draft_refund",
        tool_args={"b": 2, "a": 1},
    ) == approval_payload_fingerprint(
        ticket_id=tid,
        tool_name="draft_refund",
        tool_args={"a": 1, "b": 2},
    )


# ---------------------------------------------------------------------------
# 6. FastAPI ErrorEnvelope mapping tests (409 Conflict / 400 Bad Request)
# ---------------------------------------------------------------------------


def _build_error_test_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(CorrelationIdMiddleware)
    register_exception_handlers(app)

    @app.post("/_test/stale-lock")
    def stale_lock() -> dict[str, str]:
        raise OptimisticLockConflictError(
            entity_name="ticket",
            entity_id="t-123",
            expected_version=1,
            current_version=2,
        )

    @app.post("/_test/idem-conflict")
    def idem_conflict() -> dict[str, str]:
        raise IdempotencyPayloadMismatchError(
            idempotency_key="idem-dup-99",
            entity_name="ticket",
        )

    @app.post("/_test/idem-invalid")
    def idem_invalid() -> dict[str, str]:
        raise InvalidIdempotencyKeyError(
            "Idempotency-Key header is required.",
            reason="missing",
        )

    return app


def test_optimistic_lock_conflict_maps_to_http_409_envelope() -> None:
    """`OptimisticLockConflictError` returns HTTP `409 Conflict` in `ErrorEnvelope`."""
    client = TestClient(_build_error_test_app())
    resp = client.post("/_test/stale-lock", headers={"X-Correlation-ID": "corr-409-lock"})
    assert resp.status_code == 409
    assert resp.headers["X-Correlation-ID"] == "corr-409-lock"
    body = resp.json()
    assert body["error"]["code"] == "CONFLICT"
    assert body["error"]["request_id"] == "corr-409-lock"
    assert body["error"]["details"] == {
        "entity": "ticket",
        "entity_id": "t-123",
        "expected_version": 1,
        "current_version": 2,
    }


def test_idempotency_payload_mismatch_maps_to_http_409_envelope() -> None:
    """Conflicting payload reuse returns HTTP `409` with `IDEMPOTENCY_KEY_CONFLICT`."""
    client = TestClient(_build_error_test_app())
    resp = client.post("/_test/idem-conflict", headers={"X-Correlation-ID": "corr-409-idem"})
    assert resp.status_code == 409
    assert resp.headers["X-Correlation-ID"] == "corr-409-idem"
    body = resp.json()
    assert body["error"]["code"] == "IDEMPOTENCY_KEY_CONFLICT"
    assert body["error"]["request_id"] == "corr-409-idem"
    assert body["error"]["details"] == {
        "header": "Idempotency-Key",
        "idempotency_key": "idem-dup-99",
        "entity": "ticket",
    }


def test_invalid_idempotency_key_maps_to_http_400_envelope() -> None:
    """Invalid/missing `Idempotency-Key` returns HTTP `400` with `INVALID_IDEMPOTENCY_KEY`."""
    client = TestClient(_build_error_test_app())
    resp = client.post("/_test/idem-invalid", headers={"X-Correlation-ID": "corr-400-idem"})
    assert resp.status_code == 400
    assert resp.headers["X-Correlation-ID"] == "corr-400-idem"
    body = resp.json()
    assert body["error"]["code"] == "INVALID_IDEMPOTENCY_KEY"
    assert body["error"]["request_id"] == "corr-400-idem"
    assert body["error"]["details"] == {
        "header": "Idempotency-Key",
        "reason": "missing",
    }
