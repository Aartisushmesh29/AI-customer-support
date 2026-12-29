"""Idempotency and optimistic-locking guards (`T2.3`, Diagrams 03, 08, 13, 14).

Purpose:
    Provide pure-Python domain exceptions, validation helpers, and payload
    fingerprinting utilities for `Idempotency-Key` deduplication/replay and
    `version`-column optimistic locking. Zero database, FastAPI, or LLM
    imports.

Inputs / Outputs:
    Accepts raw `Idempotency-Key` header values, structured JSON-like payloads,
    and integer entity `version` values. Returns validated keys, SHA-256 hex
    fingerprints, or raises explicit domain errors mapped to the `T0.3`
    `ErrorEnvelope` at the API boundary.

Side effects:
    None. All functions are pure and deterministic.

Errors:
    - `OptimisticLockError`: stale `version` write (HTTP `409 Conflict`).
    - `InvalidIdempotencyKeyError`: missing, blank, overlong, or malformed
      `Idempotency-Key` header (HTTP `400 Bad Request`).
    - `IdempotencyPayloadMismatchError`: `Idempotency-Key` reused with a
      different request payload fingerprint (HTTP `409 Conflict`).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

T = TypeVar("T")

IDEMPOTENCY_KEY_HEADER: str = "Idempotency-Key"
MIN_IDEMPOTENCY_KEY_LENGTH: int = 1
MAX_IDEMPOTENCY_KEY_LENGTH: int = 128

# Restrict keys to printable non-whitespace ASCII characters (avoids CRLF/control injection).
_VALID_IDEMPOTENCY_KEY_PATTERN = re.compile(r"^[\x21-\x7E]+$")


class OptimisticLockError(Exception):
    """Raised when an update targets a stale ticket or approval `version`.

    Mapped to HTTP `409 Conflict` at the API boundary (`api/errors.py`).
    """

    def __init__(
        self,
        message: str | None = None,
        *,
        entity_name: str = "entity",
        entity_id: object | None = None,
        expected_version: int | None = None,
        current_version: int | None = None,
    ) -> None:
        """Initialize the optimistic-lock conflict error with safe metadata."""
        self.entity_name = entity_name
        self.entity_id = entity_id
        self.expected_version = expected_version
        self.current_version = current_version
        if message is None:
            message = f"Optimistic lock conflict on {entity_name}"
            if entity_id is not None:
                message += f" '{entity_id}'"
            if expected_version is not None:
                message += f": expected version {expected_version}"
                if current_version is not None:
                    message += f", current version is {current_version}"
            message += "."
        self.message = message
        super().__init__(message)

    def to_details(self) -> dict[str, Any]:
        """Return a client-safe structured detail dict for `ErrorEnvelope`."""
        details: dict[str, Any] = {"entity": self.entity_name}
        if self.entity_id is not None:
            details["entity_id"] = str(self.entity_id)
        if self.expected_version is not None:
            details["expected_version"] = self.expected_version
        if self.current_version is not None:
            details["current_version"] = self.current_version
        return details


class IdempotencyError(Exception):
    """Base domain exception for `Idempotency-Key` guard violations."""


class InvalidIdempotencyKeyError(IdempotencyError):
    """Raised when an `Idempotency-Key` value is missing, too long, or invalid.

    Mapped to HTTP `400 Bad Request` at the API boundary (`api/errors.py`).
    """

    def __init__(self, message: str, *, reason: str = "invalid_format") -> None:
        """Initialize the validation error with a client-safe reason code."""
        self.message = message
        self.reason = reason
        super().__init__(message)

    def to_details(self) -> dict[str, str]:
        """Return a client-safe structured detail dict for `ErrorEnvelope`."""
        return {
            "header": IDEMPOTENCY_KEY_HEADER,
            "reason": self.reason,
        }


class IdempotencyPayloadMismatchError(IdempotencyError):
    """Raised when an `Idempotency-Key` is reused with a different payload.

    Mapped to HTTP `409 Conflict` at the API boundary (`api/errors.py`).
    """

    def __init__(
        self,
        *,
        idempotency_key: str,
        entity_name: str = "entity",
        message: str | None = None,
    ) -> None:
        """Initialize the conflict error without exposing raw request payloads."""
        self.idempotency_key = idempotency_key
        self.entity_name = entity_name
        if message is None:
            message = (
                f"Idempotency-Key '{idempotency_key}' was already used for a "
                f"different {entity_name} payload."
            )
        self.message = message
        super().__init__(message)

    def to_details(self) -> dict[str, str]:
        """Return a client-safe structured detail dict for `ErrorEnvelope`."""
        return {
            "header": IDEMPOTENCY_KEY_HEADER,
            "idempotency_key": self.idempotency_key,
            "entity": self.entity_name,
        }


@dataclass(frozen=True, slots=True)
class IdempotencyOutcome(Generic[T]):
    """Result returned by an idempotency-guarded operation.

    Attributes:
        value: Persisted or replayed entity/response object.
        replayed: `True` when a prior result was safely replayed without
            re-executing mutations or appending duplicate `audit_logs`.
        idempotency_key: Validated `Idempotency-Key` value.
        payload_fingerprint: Deterministic SHA-256 hex digest of the payload.
    """

    value: T
    replayed: bool
    idempotency_key: str
    payload_fingerprint: str


def validate_idempotency_key(raw_key: str | None) -> str:
    """Validate and normalize an `Idempotency-Key` header value.

    Inputs:
        raw_key: Raw header string or `None`.

    Outputs:
        Stripped, validated `Idempotency-Key` string (1..128 printable ASCII
        characters, no internal whitespace or control characters).

    Side effects:
        None.

    Errors:
        Raises `InvalidIdempotencyKeyError` when `raw_key` is missing, blank,
        longer than `MAX_IDEMPOTENCY_KEY_LENGTH` (128), or contains invalid
        characters.
    """
    if raw_key is None or not isinstance(raw_key, str):
        raise InvalidIdempotencyKeyError(
            f"{IDEMPOTENCY_KEY_HEADER} header is required.",
            reason="missing",
        )

    cleaned = raw_key.strip()
    if len(cleaned) < MIN_IDEMPOTENCY_KEY_LENGTH:
        raise InvalidIdempotencyKeyError(
            f"{IDEMPOTENCY_KEY_HEADER} header must not be blank.",
            reason="empty",
        )

    if len(cleaned) > MAX_IDEMPOTENCY_KEY_LENGTH:
        raise InvalidIdempotencyKeyError(
            f"{IDEMPOTENCY_KEY_HEADER} header must not exceed "
            f"{MAX_IDEMPOTENCY_KEY_LENGTH} characters.",
            reason="too_long",
        )

    if not _VALID_IDEMPOTENCY_KEY_PATTERN.fullmatch(cleaned):
        raise InvalidIdempotencyKeyError(
            f"{IDEMPOTENCY_KEY_HEADER} header must contain only printable "
            "non-whitespace ASCII characters.",
            reason="invalid_characters",
        )

    return cleaned


def compute_payload_fingerprint(payload: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest for a request payload.

    Inputs:
        payload: JSON-serializable mapping representing the mutating request.

    Outputs:
        64-character lowercase hexadecimal SHA-256 digest.

    Side effects:
        None.

    Errors:
        Raises `TypeError` if `payload` is not a mapping.
    """
    if not isinstance(payload, Mapping):
        raise TypeError("payload must be a mapping to compute a fingerprint.")
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def assert_payload_fingerprint_match(
    *,
    idempotency_key: str,
    expected_fingerprint: str,
    actual_fingerprint: str,
    entity_name: str = "entity",
) -> None:
    """Verify two SHA-256 payload fingerprints match in constant time.

    Inputs:
        idempotency_key: Validated caller `Idempotency-Key`.
        expected_fingerprint: Fingerprint derived from the stored record.
        actual_fingerprint: Fingerprint derived from the incoming request.
        entity_name: Domain entity label used in error metadata.

    Outputs:
        None when fingerprints match (safe replay).

    Side effects:
        None.

    Errors:
        Raises `IdempotencyPayloadMismatchError` when fingerprints differ.
    """
    if not hmac.compare_digest(expected_fingerprint, actual_fingerprint):
        raise IdempotencyPayloadMismatchError(
            idempotency_key=idempotency_key,
            entity_name=entity_name,
        )


def assert_expected_version(
    current_version: int,
    expected_version: int,
    *,
    entity_name: str = "entity",
    entity_id: object | None = None,
) -> None:
    """Validate that the persisted entity version matches the caller's version.

    Inputs:
        current_version: Latest `version` read from persistence.
        expected_version: `version` supplied by the caller.
        entity_name: Optional domain entity name for conflict context.
        entity_id: Optional entity identifier for conflict context.

    Outputs:
        None when versions match.

    Side effects:
        None.

    Errors:
        Raises `OptimisticLockError` when versions differ or when
        `expected_version < 1`.
    """
    if isinstance(expected_version, bool) or expected_version < 1:
        raise OptimisticLockError(
            entity_name=entity_name,
            entity_id=entity_id,
            expected_version=expected_version,
            current_version=current_version,
            message=(
                f"Invalid expected version {expected_version} for {entity_name}; "
                "version must be >= 1."
            ),
        )
    if current_version != expected_version:
        raise OptimisticLockError(
            entity_name=entity_name,
            entity_id=entity_id,
            expected_version=expected_version,
            current_version=current_version,
        )


__all__ = [
    "IDEMPOTENCY_KEY_HEADER",
    "MAX_IDEMPOTENCY_KEY_LENGTH",
    "MIN_IDEMPOTENCY_KEY_LENGTH",
    "IdempotencyError",
    "IdempotencyOutcome",
    "IdempotencyPayloadMismatchError",
    "InvalidIdempotencyKeyError",
    "OptimisticLockError",
    "assert_expected_version",
    "assert_payload_fingerprint_match",
    "compute_payload_fingerprint",
    "validate_idempotency_key",
]
