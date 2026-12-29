"""Structured JSON logging and PII redaction gate hook (`T0.3`, Diagram 15).

Purpose:
    Emit single-line JSON logs to `stdout` enriched with `request_id`,
    optional `ticket_id`, HTTP method/path/status, and `latency_ms`. Provides a
    pluggable `redact_log_payload` gate so `T2.1` can install the full regex
    PII scrubber without creating circular imports from `core/` into
    `infrastructure/security/`.

Inputs:
    Standard library `logging.LogRecord` objects and optional structured extra
    fields (`method`, `path`, `status_code`, `latency_ms`, `ticket_id`, etc.).

Outputs:
    Single-line UTF-8 JSON strings written to `sys.stdout`.

Side effects:
    `configure_logging()` attaches a JSON `StreamHandler(sys.stdout)` to the
    target logger hierarchy; `register_log_redactor()` updates the module-level
    redaction callback.

Errors:
    Never crashes log emission on non-JSON-serializable values (`default=str`).
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any

from core.context import get_request_id, get_ticket_id

REDACTED_PLACEHOLDER = "[REDACTED]"

# Keys that must never appear unmasked in structured JSON logs.
SENSITIVE_LOG_KEYS: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "password",
        "passwd",
        "secret",
        "jwt_secret_key",
        "token",
        "access_token",
        "refresh_token",
        "api_key",
        "x-api-key",
        "gemini_api_key",
        "credential",
        "credentials",
    }
)

TextRedactor = Callable[[str], str]

_registered_redactor: TextRedactor | None = None
_DEFAULT_LOGGER_NAME = "support_platform"


def register_log_redactor(redactor: TextRedactor | None) -> None:
    """Install or clear the text-level PII redaction hook for logs.

    Inputs:
        redactor: Callable accepting a raw string and returning a scrubbed
            string (e.g., `PIIRedactionService.redact` in `T2.1`), or `None`
            to revert to the basic sensitive-field guard only.

    Outputs:
        None.

    Side effects:
        Updates the module-level `_registered_redactor` hook.

    Errors:
        None.
    """
    global _registered_redactor
    _registered_redactor = redactor


def redact_log_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the privacy gate to a structured log payload mapping.

    In `T0.3` this performs recursive sensitive-key masking (never logging raw
    `Authorization` headers, tokens, passwords, or API keys) and delegates
    string values to any text redactor registered via `register_log_redactor()`.

    Inputs:
        payload: Arbitrary log record dictionary.

    Outputs:
        New dictionary safe for JSON serialization to `stdout`.

    Side effects:
        None (does not mutate `payload`).

    Errors:
        None.
    """
    return {key: _sanitize_value(key, value) for key, value in payload.items()}


def _sanitize_value(key: str, value: Any) -> Any:
    """Recursively mask sensitive keys and pass strings through the redactor."""
    if key.lower() in SENSITIVE_LOG_KEYS:
        return REDACTED_PLACEHOLDER
    if isinstance(value, Mapping):
        return {str(k): _sanitize_value(str(k), v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(key, item) for item in value]
    if isinstance(value, str) and _registered_redactor is not None:
        return _registered_redactor(value)
    return value


class StructuredJsonFormatter(logging.Formatter):
    """Format log records as single-line JSON enriched with correlation IDs."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize `record` into a redacted single-line JSON string.

        Inputs:
            record: Standard library `logging.LogRecord`.

        Outputs:
            Single-line JSON string ready for `stdout`.

        Side effects:
            None.

        Errors:
            None. Uses `default=str` for non-primitive extra values.
        """
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", None) or get_request_id(),
            "method": getattr(record, "method", None),
            "path": getattr(record, "path", None),
            "status_code": getattr(record, "status_code", None),
            "latency_ms": getattr(record, "latency_ms", None),
            "ticket_id": getattr(record, "ticket_id", None) or get_ticket_id(),
            "message": record.getMessage(),
        }

        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, Mapping):
            for key, value in extra_fields.items():
                if key not in payload:
                    payload[key] = value

        sanitized = redact_log_payload(payload)
        return json.dumps(sanitized, default=str, ensure_ascii=False, separators=(",", ":"))


def configure_logging(
    level: str = "INFO",
    logger_name: str = _DEFAULT_LOGGER_NAME,
) -> logging.Logger:
    """Configure the platform logger to emit structured JSON lines to `stdout`.

    Inputs:
        level: Log level name (e.g., `"DEBUG"`, `"INFO"`, `"WARNING"`).
        logger_name: Logger hierarchy root (defaults to `"support_platform"`).

    Outputs:
        Configured `logging.Logger` instance.

    Side effects:
        Replaces handlers on `logger_name` with a single `StreamHandler`
        writing to `sys.stdout` using `StructuredJsonFormatter`, and disables
        propagation to avoid duplicate plain-text lines.

    Errors:
        None. Unknown level names fall back to `logging.INFO`.
    """
    logger = logging.getLogger(logger_name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)
    logger.propagate = False

    for existing in list(logger.handlers):
        logger.removeHandler(existing)

    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setLevel(numeric_level)
    handler.setFormatter(StructuredJsonFormatter())
    logger.addHandler(handler)
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a child logger under the structured `support_platform` hierarchy.

    Inputs:
        name: Optional dotted sub-logger name (e.g., `__name__`).

    Outputs:
        `logging.Logger` instance inheriting the JSON `stdout` handler.

    Side effects:
        None.

    Errors:
        None.
    """
    if not name:
        return logging.getLogger(_DEFAULT_LOGGER_NAME)
    if name.startswith(f"{_DEFAULT_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{_DEFAULT_LOGGER_NAME}.{name}")
