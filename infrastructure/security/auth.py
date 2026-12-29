"""Password verification and HMAC-signed JWT utilities (`T1.3`, Diagram 12).

Purpose:
    Provide stdlib-only, constant-time `scrypt` password hashing/verification
    (matching the `T1.2` seed scheme) and RFC 7519-compliant HMAC JWT access
    token issuance and validation (`HS256` / `HS384` / `HS512`) backed by
    `core.config.Settings` with zero external crypto dependencies.

Inputs:
    Plaintext passwords, stored `scrypt` hashes, user IDs (`UUID`), `UserRole`
    values, raw bearer JWT strings, and optional `Settings` overrides.

Outputs:
    Encoded password hash strings, boolean verification results, signed JWT
    strings with `expires_in` seconds, and validated `TokenPayload` objects.

Side effects:
    Password hashing draws cryptographically secure salt bytes via
    `secrets.token_bytes`. Token signing/verification performs no I/O and
    never logs passwords, hashes, secrets, or raw bearer tokens.

Errors:
    Raises `ValueError` for empty passwords or unsupported JWT algorithms.
    Raises `ExpiredTokenError` for expired tokens and `InvalidTokenError` for
    malformed, tampered, wrong-algorithm, or missing-claim tokens.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import secrets
import time
import uuid
from dataclasses import dataclass
from typing import Any

from core.config import Settings, get_settings
from domain.entities import UserRole

# Default scrypt parameters matching `T1.2` seeded password hashes (stdlib only).
_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SCRYPT_SALT_BYTES = 16

# Supported HMAC signing algorithms for JWT access tokens.
_SUPPORTED_ALGORITHMS: dict[str, Any] = {
    "HS256": hashlib.sha256,
    "HS384": hashlib.sha384,
    "HS512": hashlib.sha512,
}


class AuthTokenError(ValueError):
    """Base error raised when a JWT access token cannot be accepted."""


class InvalidTokenError(AuthTokenError):
    """Raised when a JWT is malformed, unsigned, or has invalid claims/signature."""


class ExpiredTokenError(AuthTokenError):
    """Raised when a JWT's `exp` claim is in the past."""


@dataclass(frozen=True, slots=True)
class TokenPayload:
    """Validated claims extracted from a signed JWT access token."""

    user_id: uuid.UUID
    role: UserRole
    iat: int
    exp: int


def hash_password(password: str) -> str:
    """Hash a plaintext password using stdlib `hashlib.scrypt` with a random salt.

    Inputs:
        password: Non-empty plaintext password string.

    Outputs:
        Encoded hash string formatted as
        `scrypt$<n>$<r>$<p>$<salt_b64>$<hash_b64>`.

    Side effects:
        Draws random salt bytes via `secrets.token_bytes`.

    Errors:
        Raises `ValueError` if `password` is empty.
    """
    if not password:
        raise ValueError("Password must not be empty.")

    salt = secrets.token_bytes(_SCRYPT_SALT_BYTES)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    salt_b64 = base64.b64encode(salt).decode("ascii")
    digest_b64 = base64.b64encode(digest).decode("ascii")
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt_b64}${digest_b64}"


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored `scrypt` hash string.

    Inputs:
        password: Candidate plaintext password string.
        password_hash: Encoded hash produced by `hash_password()`.

    Outputs:
        `True` if the password matches the stored hash; `False` otherwise.

    Side effects:
        None. Uses constant-time comparison via `hmac.compare_digest`. Never logs
        passwords or hashes.

    Errors:
        Returns `False` on malformed or unsupported hash strings.
    """
    if not password or not password_hash:
        return False

    try:
        scheme, n_str, r_str, p_str, salt_b64, expected_b64 = password_hash.split("$")
        if scheme != "scrypt":
            return False
        salt = base64.b64decode(salt_b64.encode("ascii"))
        expected = base64.b64decode(expected_b64.encode("ascii"))
        candidate = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n_str),
            r=int(r_str),
            p=int(p_str),
            dklen=len(expected),
        )
    except (ValueError, TypeError, binascii.Error):
        return False

    return hmac.compare_digest(candidate, expected)


def _b64url_encode(raw: bytes) -> str:
    """Encode raw bytes using unpadded RFC 7515 base64url encoding."""
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    """Decode unpadded RFC 7515 base64url text into raw bytes."""
    if not encoded:
        raise InvalidTokenError("Token segment must not be empty.")
    padding = "=" * (-len(encoded) % 4)
    try:
        return base64.urlsafe_b64decode((encoded + padding).encode("ascii"))
    except (ValueError, UnicodeEncodeError, binascii.Error) as exc:
        raise InvalidTokenError("Malformed base64url token encoding.") from exc


def _resolve_digest(algorithm: str) -> Any:
    """Return the `hashlib` constructor for an allowed HMAC JWT algorithm."""
    digestmod = _SUPPORTED_ALGORITHMS.get(algorithm)
    if digestmod is None:
        supported = ", ".join(sorted(_SUPPORTED_ALGORITHMS))
        raise ValueError(
            f"Unsupported JWT algorithm '{algorithm}'. Supported: {supported}."
        )
    return digestmod


def create_access_token(
    *,
    user_id: uuid.UUID | str,
    role: UserRole,
    settings: Settings | None = None,
    expires_in_seconds: int | None = None,
    now: int | None = None,
) -> tuple[str, int]:
    """Issue a signed, short-lived JWT access token.

    Inputs:
        user_id: Authenticated user's UUID (or canonical UUID string).
        role: Authenticated user's RBAC role (`CUSTOMER`, `SUPPORT_AGENT`, `ADMIN`).
        settings: Optional `Settings` override; defaults to `get_settings()`.
        expires_in_seconds: Optional lifetime override in seconds; defaults to
            `settings.jwt_access_token_expire_minutes * 60`.
        now: Optional Unix timestamp override (epoch seconds) for deterministic tests.

    Outputs:
        Tuple of `(jwt_token, expires_in_seconds)`.

    Side effects:
        None. Never logs the signing secret or generated token.

    Errors:
        Raises `ValueError` if `user_id` is not a valid UUID, `expires_in_seconds`
        is non-positive, or `settings.jwt_algorithm` is unsupported.
    """
    resolved_settings = settings or get_settings()
    algorithm = resolved_settings.jwt_algorithm
    digestmod = _resolve_digest(algorithm)
    secret = resolved_settings.jwt_secret_key.get_secret_value().encode("utf-8")

    subject = str(uuid.UUID(str(user_id)))
    lifetime = (
        expires_in_seconds
        if expires_in_seconds is not None
        else resolved_settings.jwt_access_token_expire_minutes * 60
    )
    if lifetime <= 0:
        raise ValueError("Token lifetime must be positive.")

    issued_at = int(time.time()) if now is None else int(now)
    expires_at = issued_at + lifetime

    header = {"alg": algorithm, "typ": "JWT"}
    payload = {
        "sub": subject,
        "role": UserRole(role).value,
        "iat": issued_at,
        "exp": expires_at,
    }

    header_b64 = _b64url_encode(
        json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    payload_b64 = _b64url_encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    signature = hmac.new(secret, signing_input, digestmod).digest()
    token = f"{header_b64}.{payload_b64}.{_b64url_encode(signature)}"
    return token, lifetime


def decode_access_token(
    token: str,
    *,
    settings: Settings | None = None,
    now: int | None = None,
) -> TokenPayload:
    """Validate and decode a signed JWT access token.

    Inputs:
        token: Raw JWT string (without the `Bearer ` prefix).
        settings: Optional `Settings` override; defaults to `get_settings()`.
        now: Optional Unix timestamp override (epoch seconds) for deterministic tests.

    Outputs:
        Validated `TokenPayload` containing `user_id`, `role`, `iat`, and `exp`.

    Side effects:
        None. Uses constant-time HMAC comparison via `hmac.compare_digest`.

    Errors:
        Raises `InvalidTokenError` if the token is empty, malformed, uses an
        unexpected algorithm, fails signature verification, or contains invalid
        claims (`sub`, `role`, `iat`, `exp`).
        Raises `ExpiredTokenError` if `exp <= current_timestamp`.
    """
    if not token or not isinstance(token, str):
        raise InvalidTokenError("Missing or empty access token.")

    parts = token.split(".")
    if len(parts) != 3:
        raise InvalidTokenError("Malformed access token.")

    header_b64, payload_b64, signature_b64 = parts

    resolved_settings = settings or get_settings()
    expected_alg = resolved_settings.jwt_algorithm
    digestmod = _resolve_digest(expected_alg)
    secret = resolved_settings.jwt_secret_key.get_secret_value().encode("utf-8")

    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidTokenError("Malformed access token JSON.") from exc

    if not isinstance(header, dict) or not isinstance(payload, dict):
        raise InvalidTokenError("Access token header and payload must be JSON objects.")

    if header.get("alg") != expected_alg:
        raise InvalidTokenError("Unexpected access token signing algorithm.")
    token_type = header.get("typ")
    if token_type is not None and token_type != "JWT":
        raise InvalidTokenError("Unexpected access token type.")

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(secret, signing_input, digestmod).digest()
    actual_sig = _b64url_decode(signature_b64)
    if not hmac.compare_digest(actual_sig, expected_sig):
        raise InvalidTokenError("Invalid access token signature.")

    iat = payload.get("iat")
    exp = payload.get("exp")
    if (
        isinstance(iat, bool)
        or isinstance(exp, bool)
        or not isinstance(iat, int)
        or not isinstance(exp, int)
    ):
        raise InvalidTokenError("Access token must contain integer iat and exp claims.")

    current_ts = int(time.time()) if now is None else int(now)
    if exp <= current_ts:
        raise ExpiredTokenError("Access token has expired.")

    sub = payload.get("sub")
    if not isinstance(sub, str) or not sub:
        raise InvalidTokenError("Access token must contain a non-empty sub claim.")
    try:
        user_id = uuid.UUID(sub)
    except ValueError as exc:
        raise InvalidTokenError("Access token sub claim must be a valid UUID.") from exc

    raw_role = payload.get("role")
    if not isinstance(raw_role, str):
        raise InvalidTokenError("Access token must contain a valid role claim.")
    try:
        role = UserRole(raw_role)
    except ValueError as exc:
        raise InvalidTokenError("Access token contains an unknown role.") from exc

    return TokenPayload(user_id=user_id, role=role, iat=iat, exp=exp)


__all__ = [
    "AuthTokenError",
    "ExpiredTokenError",
    "InvalidTokenError",
    "TokenPayload",
    "create_access_token",
    "decode_access_token",
    "hash_password",
    "verify_password",
]
