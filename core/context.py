"""Request correlation context powered by `contextvars` (`T0.3`, Diagram 15).

Purpose:
    Store per-request correlation identifiers (`request_id`, optional
    `ticket_id`) in async-safe `contextvars` so middleware, route handlers,
    application services, and structured JSON logs share the same trace IDs
    without threading them through every internal call signature.

Inputs:
    Incoming `X-Correlation-ID` HTTP header values (sanitized and bounded) and
    optional `ticket_id` values bound during ticket/workflow execution.

Outputs:
    Safe correlation ID strings and `contextvars.Token` objects for clean
    teardown in middleware `finally` blocks.

Side effects:
    Mutates task-local `contextvars` state for the active request/coroutine.

Errors:
    Never raises on malformed incoming headers; invalid values are replaced
    with a freshly generated UUIDv4 string.
"""

from __future__ import annotations

import re
import uuid
from contextvars import ContextVar, Token

CORRELATION_ID_HEADER = "X-Correlation-ID"
MAX_CORRELATION_ID_LENGTH = 64
_SAFE_CORRELATION_ID_RE = re.compile(r"^[A-Za-z0-9._:-]+$")

_request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
_ticket_id_var: ContextVar[str | None] = ContextVar("ticket_id", default=None)


def sanitize_or_generate_request_id(raw_value: str | None) -> str:
    """Validate an incoming correlation ID or generate a fresh UUIDv4.

    Inputs:
        raw_value: Untrusted `X-Correlation-ID` header value, or `None`.

    Outputs:
        Bounded ASCII correlation ID matching `[A-Za-z0-9._:-]{1,64}`, or a
        newly generated UUIDv4 string when missing or invalid.

    Side effects:
        None.

    Errors:
        None. Malformed, empty, oversized, or control-character values safely
        fall back to UUIDv4 generation.
    """
    if raw_value is None:
        return str(uuid.uuid4())
    candidate = raw_value.strip()
    if (
        not candidate
        or len(candidate) > MAX_CORRELATION_ID_LENGTH
        or not _SAFE_CORRELATION_ID_RE.fullmatch(candidate)
    ):
        return str(uuid.uuid4())
    return candidate


def get_request_id() -> str | None:
    """Return the active `request_id` bound to the current context, if any.

    Inputs:
        None.

    Outputs:
        The correlation ID string or `None` outside a request context.

    Side effects:
        None.

    Errors:
        None.
    """
    return _request_id_var.get()


def get_ticket_id() -> str | None:
    """Return the active `ticket_id` bound to the current context, if any.

    Inputs:
        None.

    Outputs:
        The ticket ID string or `None` when not bound.

    Side effects:
        None.

    Errors:
        None.
    """
    return _ticket_id_var.get()


def set_ticket_id(ticket_id: str | None) -> Token[str | None]:
    """Bind an optional `ticket_id` into the active request context.

    Inputs:
        ticket_id: Ticket identifier string or `None` to clear.

    Outputs:
        `contextvars.Token` usable to restore the previous value.

    Side effects:
        Updates the task-local `_ticket_id_var`.

    Errors:
        None.
    """
    return _ticket_id_var.set(ticket_id)


def bind_request_context(
    request_id: str,
    ticket_id: str | None = None,
) -> tuple[Token[str | None], Token[str | None]]:
    """Bind `request_id` (and optional `ticket_id`) for the current task.

    Inputs:
        request_id: Sanitized correlation ID for the active request.
        ticket_id: Optional ticket identifier associated with the request.

    Outputs:
        Tuple of `(request_id_token, ticket_id_token)` for deterministic reset.

    Side effects:
        Updates task-local `contextvars`.

    Errors:
        None.
    """
    request_token = _request_id_var.set(request_id)
    ticket_token = _ticket_id_var.set(ticket_id)
    return request_token, ticket_token


def reset_request_context(
    tokens: tuple[Token[str | None], Token[str | None]],
) -> None:
    """Restore previous `request_id` and `ticket_id` context values.

    Inputs:
        tokens: Token pair returned by `bind_request_context()`.

    Outputs:
        None.

    Side effects:
        Resets task-local `contextvars` to their prior state.

    Errors:
        None.
    """
    request_token, ticket_token = tokens
    _request_id_var.reset(request_token)
    _ticket_id_var.reset(ticket_token)
