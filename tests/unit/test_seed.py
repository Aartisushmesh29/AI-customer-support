"""Unit tests for the `T1.2` idempotent database seed module.

Purpose:
    Verify password hashing (`scrypt` salted hash, non-plaintext, verification),
    seed fixture invariants (all three RBAC roles, two distinct customers,
    customer-order ownership mapping), `--dry-run` read-only behavior, and
    strict idempotency across repeated runs without requiring a live database.
"""

from __future__ import annotations

import json
import uuid
from decimal import Decimal
from typing import Any

import pytest

from domain.entities import UserRole
from infrastructure.db.models import Order, User
from infrastructure.db.seed import (
    DEFAULT_SEED_ORDERS,
    DEFAULT_SEED_USERS,
    hash_password,
    main,
    seed_database,
    verify_password,
)


class _ScalarResult:
    """Minimal stand-in for SQLAlchemy's `Result.scalar_one_or_none()`."""

    def __init__(self, value: Any) -> None:
        self._value = value

    def scalar_one_or_none(self) -> Any:
        return self._value


class _FakeSession:
    """In-memory fake SQLAlchemy session supporting `select(User/Order)` lookups."""

    def __init__(self) -> None:
        self.users_by_email: dict[str, User] = {}
        self.orders_by_id: dict[str, Order] = {}
        self.pending: list[Any] = []
        self.commits = 0
        self.rollbacks = 0
        self.flushes = 0

    def execute(self, statement: Any) -> _ScalarResult:
        """Evaluate parameterized `User.email` or `Order.order_id` equality queries."""
        column_desc = statement.column_descriptions[0]
        entity = column_desc["entity"]
        params = statement.compile().params

        if entity is User:
            email = next(iter(params.values()))
            return _ScalarResult(self.users_by_email.get(email))
        if entity is Order:
            order_id = next(iter(params.values()))
            return _ScalarResult(self.orders_by_id.get(order_id))
        raise AssertionError(f"Unexpected entity query: {entity}")

    def add(self, obj: Any) -> None:
        self.pending.append(obj)

    def flush(self) -> None:
        self.flushes += 1
        self._persist_pending()

    def commit(self) -> None:
        self.commits += 1
        self._persist_pending()

    def rollback(self) -> None:
        self.rollbacks += 1
        self.pending.clear()

    def close(self) -> None:
        pass

    def _persist_pending(self) -> None:
        for obj in self.pending:
            if isinstance(obj, User):
                self.users_by_email[obj.email] = obj
            elif isinstance(obj, Order):
                self.orders_by_id[obj.order_id] = obj
        self.pending.clear()


def test_default_seed_specs_cover_all_roles_and_distinct_customers() -> None:
    """Seed data must include all 3 roles and >= 2 distinct customer accounts."""
    roles = {user.role for user in DEFAULT_SEED_USERS}
    assert roles == {UserRole.CUSTOMER, UserRole.SUPPORT_AGENT, UserRole.ADMIN}

    customers = [user for user in DEFAULT_SEED_USERS if user.role == UserRole.CUSTOMER]
    assert len(customers) >= 2
    assert len({user.email for user in DEFAULT_SEED_USERS}) == len(DEFAULT_SEED_USERS)
    assert len({user.deterministic_id for user in DEFAULT_SEED_USERS}) == len(DEFAULT_SEED_USERS)

    # Orders must map to at least two distinct customers with non-negative amounts.
    order_owners = {order.customer_email for order in DEFAULT_SEED_ORDERS}
    assert len(order_owners) >= 2
    assert order_owners.issubset({user.email for user in customers})
    assert all(
        isinstance(order.amount, Decimal) and order.amount >= 0
        for order in DEFAULT_SEED_ORDERS
    )
    assert len({order.order_id for order in DEFAULT_SEED_ORDERS}) == len(DEFAULT_SEED_ORDERS)


def test_password_hash_is_salted_non_plaintext_and_verifiable() -> None:
    """`hash_password` must produce unique salted scrypt hashes that verify cleanly."""
    plaintext = "unit-test-password-123"
    hash_one = hash_password(plaintext)
    hash_two = hash_password(plaintext)

    assert plaintext not in hash_one
    assert hash_one != hash_two
    assert hash_one.startswith("scrypt$")
    assert len(hash_one) <= 255
    assert verify_password(plaintext, hash_one) is True
    assert verify_password("wrong-password", hash_one) is False
    assert verify_password(plaintext, "malformed-hash") is False

    with pytest.raises(ValueError, match="empty"):
        hash_password("")


def test_seed_database_dry_run_makes_no_writes() -> None:
    """`dry_run=True` must report planned creations without mutating or committing."""
    session = _FakeSession()
    summary = seed_database(session, dry_run=True)  # type: ignore[arg-type]

    assert summary.dry_run is True
    assert summary.users_created == len(DEFAULT_SEED_USERS)
    assert summary.users_existing == 0
    assert summary.orders_created == len(DEFAULT_SEED_ORDERS)
    assert summary.orders_existing == 0
    assert session.users_by_email == {}
    assert session.orders_by_id == {}
    assert session.commits == 0
    assert session.flushes == 0


def test_seed_database_is_idempotent_and_preserves_ownership() -> None:
    """Running `seed_database` twice yields identical counts and correct ownership."""
    session = _FakeSession()

    first = seed_database(session, password="test-secret-value")  # type: ignore[arg-type]
    assert first.dry_run is False
    assert first.users_created == len(DEFAULT_SEED_USERS)
    assert first.users_existing == 0
    assert first.orders_created == len(DEFAULT_SEED_ORDERS)
    assert first.orders_existing == 0

    original_hashes = {
        email: user.password_hash for email, user in session.users_by_email.items()
    }
    assert all("test-secret-value" not in h for h in original_hashes.values())

    second = seed_database(session, password="different-secret")  # type: ignore[arg-type]
    assert second.users_created == 0
    assert second.users_existing == len(DEFAULT_SEED_USERS)
    assert second.orders_created == 0
    assert second.orders_existing == len(DEFAULT_SEED_ORDERS)

    # Existing password hashes must not be overwritten on re-run.
    assert {
        email: user.password_hash for email, user in session.users_by_email.items()
    } == original_hashes

    # Verify customer-order ownership mapping for cross-user denial tests.
    customer_a = session.users_by_email["customer_a@example.com"]
    customer_b = session.users_by_email["customer_b@example.com"]
    assert isinstance(customer_a.id, uuid.UUID)
    assert customer_a.id != customer_b.id
    assert session.orders_by_id["ORD-1001"].customer_id == customer_a.id
    assert session.orders_by_id["ORD-2001"].customer_id == customer_b.id
    assert session.orders_by_id["ORD-1001"].customer_id != customer_b.id


def test_seed_database_raises_on_role_mismatch() -> None:
    """Existing user with a conflicting role must fail loudly and roll back."""
    session = _FakeSession()
    session.users_by_email["customer_a@example.com"] = User(
        id=uuid.uuid4(),
        email="customer_a@example.com",
        role=UserRole.ADMIN,
        password_hash=hash_password("existing-pass"),
    )

    with pytest.raises(ValueError, match="expected 'CUSTOMER'"):
        seed_database(session)  # type: ignore[arg-type]

    assert session.rollbacks == 1
    assert session.commits == 0


def test_seed_cli_main_prints_json_summary_without_secrets(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI entrypoint must output clean JSON counts without secrets."""
    fake_session = _FakeSession()
    monkeypatch.setattr(
        "infrastructure.db.seed.get_session_factory",
        lambda: lambda: fake_session,
    )

    exit_code = main(["--dry-run"])
    assert exit_code == 0

    output = capsys.readouterr().out.strip()
    payload = json.loads(output)
    assert payload == {
        "dry_run": True,
        "users_created": len(DEFAULT_SEED_USERS),
        "users_existing": 0,
        "orders_created": len(DEFAULT_SEED_ORDERS),
        "orders_existing": 0,
    }
    assert "password" not in output.lower()
    assert "scrypt" not in output.lower()
