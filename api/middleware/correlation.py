"""ASGI correlation ID, latency tracking, and access-logging middleware (`T0.3`).

Purpose:
    Wrap every HTTP request in a deterministic correlation lifecycle:
    1. Read incoming `X-Correlation-ID` (sanitized/bounded) or generate UUIDv4.
    2. Bind `request_id` (and resettable `ticket_id`) in `contextvars`.
    3. Optionally invoke the `RateLimiter` hook (`OD-001`), bypassing `/health`.
    4. Inject `X-Correlation-ID` into every response header (including errors).
    5. Measure `latency_ms` and emit one structured JSON log line to `stdout`.

Inputs:
    Standard ASGI `(scope, receive, send)` events.

Outputs:
    Forwarded ASGI responses with `X-Correlation-ID` header attached, or a
    standard JSON `ErrorEnvelope` on `429` / escaped `500` errors.

Side effects:
    Updates task-local `contextvars` for the duration of the request and writes
    a single structured JSON access log to `stdout`.

Errors:
    Escaped unhandled exceptions are converted to a safe `500` JSON error
    envelope (no stack trace leaked) with `X-Correlation-ID` intact.
"""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from api.errors import build_error_payload
from api.middleware.rate_limit import NoOpRateLimiter, RateLimiter
from core.context import (
    CORRELATION_ID_HEADER,
    bind_request_context,
    get_ticket_id,
    reset_request_context,
    sanitize_or_generate_request_id,
)
from core.logging import get_logger

_logger = get_logger("api.access")
_CORRELATION_HEADER_BYTES = CORRELATION_ID_HEADER.lower().encode("latin-1")
_EXEMPT_RATE_LIMIT_PATHS: frozenset[str] = frozenset({"/health"})


def _extract_header(scope: Scope, target_lower: bytes) -> str | None:
    """Return the decoded value of the first matching ASGI request header."""
    for name, value in scope.get("headers", ()):
        if name.lower() == target_lower:
            return value.decode("latin-1", errors="ignore")
    return None


def _upsert_header(
    headers: list[tuple[bytes, bytes]],
    name_lower: bytes,
    value: bytes,
) -> list[tuple[bytes, bytes]]:
    """Return response headers with `name_lower` set to `value` exactly once."""
    filtered = [(k, v) for k, v in headers if k.lower() != name_lower]
    filtered.append((name_lower, value))
    return filtered


class CorrelationIdMiddleware:
    """Pure ASGI middleware for correlation IDs, rate limiting, and access logs."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        """Initialize the middleware around the downstream ASGI app.

        Inputs:
            app: Downstream FastAPI/Starlette ASGI application.
            rate_limiter: Optional `RateLimiter` hook (`NoOpRateLimiter` when
                omitted or when `REDIS_ENABLED=false`).

        Outputs:
            Initialized middleware instance.

        Side effects:
            None.

        Errors:
            None.
        """
        self.app = app
        self._rate_limiter: RateLimiter = rate_limiter or NoOpRateLimiter()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Process an ASGI request with correlation context and access logging.

        Inputs:
            scope: ASGI connection scope.
            receive: ASGI receive callable.
            send: ASGI send callable.

        Outputs:
            None (streams response via `send`).

        Side effects:
            Binds/resets `contextvars` and emits a structured JSON log record.

        Errors:
            Converts unexpected escaped exceptions to a safe `500` envelope.
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        raw_correlation_id = _extract_header(scope, _CORRELATION_HEADER_BYTES)
        request_id = sanitize_or_generate_request_id(raw_correlation_id)
        tokens = bind_request_context(request_id=request_id)

        method = scope.get("method", "UNKNOWN")
        path = scope.get("path", "")
        start = time.perf_counter()
        status_code = 500
        response_started = False

        async def send_with_correlation(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status_code = int(message["status"])
                raw_headers = list(message.get("headers", []))
                message["headers"] = _upsert_header(
                    raw_headers,
                    _CORRELATION_HEADER_BYTES,
                    request_id.encode("latin-1"),
                )
            await send(message)

        try:
            if path not in _EXEMPT_RATE_LIMIT_PATHS:
                client = scope.get("client")
                client_key = client[0] if client else "unknown"
                decision = await self._rate_limiter.check(client_key)
                if not decision.allowed:
                    status_code = 429
                    extra_headers: list[tuple[bytes, bytes]] = []
                    if decision.retry_after_seconds is not None:
                        extra_headers.append(
                            (b"retry-after", str(decision.retry_after_seconds).encode("latin-1"))
                        )
                    await self._send_json_error(
                        send_with_correlation,
                        status_code=429,
                        code="TOO_MANY_REQUESTS",
                        message="Rate limit exceeded. Please retry later.",
                        request_id=request_id,
                        extra_headers=extra_headers,
                    )
                    return

            await self.app(scope, receive, send_with_correlation)
        except Exception as exc:
            status_code = 500
            _logger.error(
                "unhandled_middleware_exception",
                extra={
                    "request_id": request_id,
                    "method": method,
                    "path": path,
                    "status_code": status_code,
                    "extra_fields": {"exception_type": type(exc).__name__},
                },
            )
            if not response_started:
                await self._send_json_error(
                    send_with_correlation,
                    status_code=500,
                    code="INTERNAL_SERVER_ERROR",
                    message="An unexpected internal error occurred.",
                    request_id=request_id,
                )
        finally:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            _logger.info(
                "request_completed",
                extra={
                    "request_id": request_id,
                    "ticket_id": get_ticket_id(),
                    "method": method,
                    "path": path,
                    "status_code": status_code,
                    "latency_ms": latency_ms,
                },
            )
            reset_request_context(tokens)

    @staticmethod
    async def _send_json_error(
        send: Callable[[Message], Awaitable[None]],
        *,
        status_code: int,
        code: str,
        message: str,
        request_id: str,
        extra_headers: list[tuple[bytes, bytes]] | None = None,
    ) -> None:
        """Emit a raw ASGI JSON error envelope response."""
        body = json.dumps(
            build_error_payload(code=code, message=message, request_id=request_id),
            separators=(",", ":"),
        ).encode("utf-8")
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("latin-1")),
            (_CORRELATION_HEADER_BYTES, request_id.encode("latin-1")),
        ]
        if extra_headers:
            headers.extend(extra_headers)
        await send({"type": "http.response.start", "status": status_code, "headers": headers})
        await send({"type": "http.response.body", "body": body})
