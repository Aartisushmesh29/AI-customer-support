"""Idempotent database seed utility and CLI entrypoint (`T1.2`).

Purpose:
    Populate predictable, deterministic local/test identities covering all
    three RBAC roles (`CUSTOMER`, `SUPPORT_AGENT`, `ADMIN`)—including two
    distinct customers (`customer_a` and `customer_b`)—plus mock `orders`
    mapped to distinct customers so ownership and cross-user denial tests work
    consistently across runs.

Inputs:
    An active SQLAlchemy 2.x `Session` (or CLI invocation via
    `python -m infrastructure.db.seed [--dry-run]`). The seed password can be
    overridden via the `SEED_DEFAULT_PASSWORD` environment variable; when unset,
    a local-development-only placeholder is used.

Outputs:
    A `SeedSummary` dataclass reporting `users_created`, `users_existing`,
    `orders_created`, `orders_existing`, and `dry_run`. The CLI prints a JSON
    summary to `stdout` without ever emitting passwords or password hashes.

Side effects:
    When `dry_run=False`, inserts missing `users` and `orders` rows and commits
    the transaction. Never mutates or deletes `audit_logs` or existing users /
    orders. When `dry_run=True`, performs read-only `SELECT` lookups only.

Errors:
    Raises `ValueError` if an existing user matches a seeded email with a
    conflicting `role`, or if an order references an unknown seed email.
    Propagates `SQLAlchemyError` after rolling back the session on DB errors.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from domain.entities import UserRole
from infrastructure.db.models import Order, User
from infrastructure.db.session import get_session_factory
from infrastructure.security.auth import hash_password, verify_password  # noqa: F401

# Stable namespace used to derive deterministic UUIDv5 primary keys for seed users.
SEED_UUID_NAMESPACE = uuid.UUID("7f3b5c4a-9e2d-4c1b-8a6f-1d2e3f4a5b6c")

# Environment variable allowing callers to override the local seed password.
SEED_PASSWORD_ENV_VAR = "SEED_DEFAULT_PASSWORD"
_DEFAULT_LOCAL_SEED_PASSWORD = "LocalSeedPassword!2026"


@dataclass(frozen=True, slots=True)
class SeedUserSpec:
    """Immutable specification for a deterministic seeded user account."""

    email: str
    role: UserRole

    @property
    def deterministic_id(self) -> uuid.UUID:
        """Return a stable UUIDv5 derived from the user's lowercase email."""
        return uuid.uuid5(SEED_UUID_NAMESPACE, f"user:{self.email.lower()}")


@dataclass(frozen=True, slots=True)
class SeedOrderSpec:
    """Immutable specification for a deterministic mock order record."""

    order_id: str
    customer_email: str
    status: str
    amount: Decimal


@dataclass(frozen=True, slots=True)
class SeedSummary:
    """Summary counts produced by a seeding run (never contains credentials)."""

    dry_run: bool
    users_created: int
    users_existing: int
    orders_created: int
    orders_existing: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary counts to a JSON-safe dictionary."""
        return asdict(self)


DEFAULT_SEED_USERS: tuple[SeedUserSpec, ...] = (
    SeedUserSpec(email="customer_a@example.com", role=UserRole.CUSTOMER),
    SeedUserSpec(email="customer_b@example.com", role=UserRole.CUSTOMER),
    SeedUserSpec(email="agent@example.com", role=UserRole.SUPPORT_AGENT),
    SeedUserSpec(email="admin@example.com", role=UserRole.ADMIN),
)

DEFAULT_SEED_ORDERS: tuple[SeedOrderSpec, ...] = (
    SeedOrderSpec(
        order_id="ORD-1001",
        customer_email="customer_a@example.com",
        status="DELIVERED",
        amount=Decimal("49.99"),
    ),
    SeedOrderSpec(
        order_id="ORD-1002",
        customer_email="customer_a@example.com",
        status="PROCESSING",
        amount=Decimal("129.50"),
    ),
    SeedOrderSpec(
        order_id="ORD-2001",
        customer_email="customer_b@example.com",
        status="SHIPPED",
        amount=Decimal("89.00"),
    ),
    SeedOrderSpec(
        order_id="ORD-2002",
        customer_email="customer_b@example.com",
        status="DELIVERED",
        amount=Decimal("199.95"),
    ),
)


def _resolve_seed_password(explicit_password: str | None) -> str:
    """Resolve the seed password from argument, environment, or local default."""
    if explicit_password is not None:
        return explicit_password
    return os.environ.get(SEED_PASSWORD_ENV_VAR, _DEFAULT_LOCAL_SEED_PASSWORD)


def seed_database(
    session: Session,
    *,
    users: Sequence[SeedUserSpec] = DEFAULT_SEED_USERS,
    orders: Sequence[SeedOrderSpec] = DEFAULT_SEED_ORDERS,
    password: str | None = None,
    dry_run: bool = False,
) -> SeedSummary:
    """Idempotently seed users and mock orders using parameterized SQLAlchemy 2.x.

    Inputs:
        session: Active SQLAlchemy `Session` bound to PostgreSQL (or compatible fake).
        users: Sequence of `SeedUserSpec` records to ensure exist.
        orders: Sequence of `SeedOrderSpec` records to ensure exist.
        password: Optional plaintext seed password override for newly created
            users. Falls back to `SEED_DEFAULT_PASSWORD` env var or the local
            development default. Ignored for users that already exist.
        dry_run: When `True`, performs lookup checks only without calling
            `session.add`, `session.flush`, or `session.commit`.

    Outputs:
        `SeedSummary` containing counts of created vs. already-present rows.

    Side effects:
        Inserts missing `User` and `Order` rows and commits when `dry_run=False`.
        Does not read, modify, or delete `audit_logs`.

    Errors:
        Raises `ValueError` if an existing user has the same email with a
        different role, or if an order references an unseeded customer email.
        Rolls back and re-raises on any database exception during commit.
    """
    resolved_password = _resolve_seed_password(password)
    users_created = 0
    users_existing = 0
    orders_created = 0
    orders_existing = 0
    user_ids_by_email: dict[str, uuid.UUID] = {}

    try:
        for user_spec in users:
            existing_user = session.execute(
                select(User).where(User.email == user_spec.email)
            ).scalar_one_or_none()

            if existing_user is not None:
                if existing_user.role != user_spec.role:
                    raise ValueError(
                        f"Existing user '{user_spec.email}' has role "
                        f"'{existing_user.role}', expected '{user_spec.role}'."
                    )
                user_ids_by_email[user_spec.email] = existing_user.id
                users_existing += 1
                continue

            user_id = user_spec.deterministic_id
            user_ids_by_email[user_spec.email] = user_id
            users_created += 1

            if not dry_run:
                session.add(
                    User(
                        id=user_id,
                        email=user_spec.email,
                        role=user_spec.role,
                        password_hash=hash_password(resolved_password),
                    )
                )

        if not dry_run and users_created > 0:
            session.flush()

        for order_spec in orders:
            customer_id = user_ids_by_email.get(order_spec.customer_email)
            if customer_id is None:
                customer = session.execute(
                    select(User).where(User.email == order_spec.customer_email)
                ).scalar_one_or_none()
                if customer is None:
                    raise ValueError(
                        f"Order '{order_spec.order_id}' references unknown customer "
                        f"email '{order_spec.customer_email}'."
                    )
                customer_id = customer.id
                user_ids_by_email[order_spec.customer_email] = customer_id

            existing_order = session.execute(
                select(Order).where(Order.order_id == order_spec.order_id)
            ).scalar_one_or_none()

            if existing_order is not None:
                orders_existing += 1
                continue

            orders_created += 1
            if not dry_run:
                session.add(
                    Order(
                        order_id=order_spec.order_id,
                        customer_id=customer_id,
                        status=order_spec.status,
                        amount=order_spec.amount,
                    )
                )

        if not dry_run:
            session.commit()
    except Exception:
        if not dry_run:
            session.rollback()
        raise

    return SeedSummary(
        dry_run=dry_run,
        users_created=users_created,
        users_existing=users_existing,
        orders_created=orders_created,
        orders_existing=orders_existing,
    )


def _build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for `python -m infrastructure.db.seed`."""
    parser = argparse.ArgumentParser(
        description=(
            "Idempotently seed CUSTOMER, SUPPORT_AGENT, and ADMIN users plus "
            "mock orders for local development and ownership testing."
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect existing rows and print planned counts without writing to the DB.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running the idempotent database seed script.

    Inputs:
        argv: Optional sequence of CLI arguments (defaults to `sys.argv[1:]`).

    Outputs:
        Exit code `0` on success. Prints a JSON `SeedSummary` to `stdout`.

    Side effects:
        Opens a SQLAlchemy session from `get_session_factory()`, executes
        `seed_database()`, and closes the session cleanly. Never logs or prints
        passwords or password hashes.

    Errors:
        Propagates validation or database errors (non-zero exit).
    """
    args = _build_parser().parse_args(argv)
    session = get_session_factory()()
    try:
        summary = seed_database(session, dry_run=args.dry_run)
    finally:
        session.close()

    print(json.dumps(summary.to_dict(), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
