"""Standard JSON error envelope builders and FastAPI exception handlers (`T0.3`).

Purpose:
    Ensure HTTP errors (`4xx`), request validation failures (`422`), rate
    limits (`429`), and unhandled exceptions (`500`) all return the consistent
    `ErrorEnvelope` JSON structure with `X-Correlation-ID` preserved and zero
    internal stack-trace or secret leakage.

Inputs:
    FastAPI application instance via `register_exception_handlers(app)`.

Outputs:
    `JSONResponse` payloads conforming to `api.schemas.common.ErrorEnvelope`.

Side effects:
    Registers exception handlers on the supplied `FastAPI` instance and emits
    structured JSON error logs for unhandled exceptions.

Errors:
    Unhandled exceptions are converted into a safe `500 INTERNAL_SERVER_ERROR`
    envelope without re-raising raw traces to clients.
"""

from __future__ import annotations

from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.schemas.common import ErrorDetail, ErrorEnvelope
from core.context import CORRELATION_ID_HEADER, get_request_id, sanitize_or_generate_request_id
from core.logging import get_logger
from domain.guards import (
    IdempotencyPayloadMismatchError,
    InvalidIdempotencyKeyError,
    OptimisticLockError,
)
from domain.state_machine import InvalidStateTransitionError

_logger = get_logger(__name__)


def _http_status_to_error_code(status_code: int) -> str:
    """Map an HTTP status code to a stable uppercase error code string."""
    try:
        return HTTPStatus(status_code).name
    except ValueError:
        return f"HTTP_{status_code}"


def _resolve_request_id(request: Request | None = None) -> str:
    """Return the active `request_id` from context or derive one from headers."""
    active = get_request_id()
    if active:
        return active
    if request is not None:
        return sanitize_or_generate_request_id(request.headers.get(CORRELATION_ID_HEADER))
    return sanitize_or_generate_request_id(None)


def build_error_payload(
    *,
    code: str,
    message: str,
    request_id: str,
    details: Any | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable `ErrorEnvelope` dictionary.

    Inputs:
        code: Stable machine-readable error code.
        message: Client-safe error message.
        request_id: Correlation ID for the request.
        details: Optional structured details (omitted when `None`).

    Outputs:
        Dictionary matching `{"error": {...}}`.

    Side effects:
        None.

    Errors:
        None.
    """
    envelope = ErrorEnvelope(
        error=ErrorDetail(
            code=code,
            message=message,
            request_id=request_id,
            details=details,
        )
    )
    return envelope.model_dump(exclude_none=True)


def build_error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    request_id: str,
    details: Any | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    """Construct a `JSONResponse` carrying the standard error envelope.

    Inputs:
        status_code: HTTP status code.
        code: Machine-readable error code.
        message: Client-safe summary message.
        request_id: Request correlation ID.
        details: Optional structured detail payload.
        headers: Optional additional HTTP headers to preserve.

    Outputs:
        `JSONResponse` with `X-Correlation-ID` set to `request_id`.

    Side effects:
        None.

    Errors:
        None.
    """
    response_headers = dict(headers) if headers else {}
    response_headers[CORRELATION_ID_HEADER] = request_id
    return JSONResponse(
        status_code=status_code,
        content=build_error_payload(
            code=code,
            message=message,
            request_id=request_id,
            details=details,
        ),
        headers=response_headers,
    )


def _sanitize_validation_errors(errors: list[Any]) -> list[dict[str, Any]]:
    """Extract safe field-level validation metadata without raw input secrets."""
    sanitized: list[dict[str, Any]] = []
    for err in errors:
        if not isinstance(err, Mapping):
            continue
        sanitized.append(
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Invalid value")),
                "type": str(err.get("type", "value_error")),
            }
        )
    return sanitized


async def http_exception_handler(
    request: Request,
    exc: StarletteHTTPException,
) -> JSONResponse:
    """Format `HTTPException` responses using the standard error envelope.

    Inputs:
        request: Active FastAPI `Request`.
        exc: Raised `StarletteHTTPException` / `FastAPI HTTPException`.

    Outputs:
        `JSONResponse` preserving status code, headers, and `X-Correlation-ID`.

    Side effects:
        None.

    Errors:
        None.
    """
    request_id = _resolve_request_id(request)
    message = exc.detail if isinstance(exc.detail, str) else "Request failed."
    details = None if isinstance(exc.detail, str) else exc.detail
    return build_error_response(
        status_code=exc.status_code,
        code=_http_status_to_error_code(exc.status_code),
        message=message,
        request_id=request_id,
        details=details,
        headers=exc.headers,
    )


async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Format FastAPI `422` validation errors using the standard error envelope.

    Inputs:
        request: Active FastAPI `Request`.
        exc: Raised `RequestValidationError`.

    Outputs:
        `422 Unprocessable Entity` `JSONResponse` with sanitized field errors.

    Side effects:
        None.

    Errors:
        None.
    """
    request_id = _resolve_request_id(request)
    return build_error_response(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        code="VALIDATION_ERROR",
        message="Request validation failed.",
        request_id=request_id,
        details=_sanitize_validation_errors(list(exc.errors())),
    )


async def invalid_state_transition_handler(
    request: Request,
    exc: InvalidStateTransitionError,
) -> JSONResponse:
    """Format `InvalidStateTransitionError` as HTTP `409 Conflict`.

    Inputs:
        request: Active FastAPI `Request`.
        exc: Raised domain `InvalidStateTransitionError`.

    Outputs:
        `409 Conflict` `JSONResponse` using the standard `ErrorEnvelope` and
        preserving `X-Correlation-ID`.

    Side effects:
        None.

    Errors:
        None.
    """
    request_id = _resolve_request_id(request)
    return build_error_response(
        status_code=status.HTTP_409_CONFLICT,
        code=_http_status_to_error_code(status.HTTP_409_CONFLICT),
        message=str(exc),
        request_id=request_id,
        details=exc.to_details(),
    )


async def optimistic_lock_error_handler(
    request: Request,
    exc: OptimisticLockError,
) -> JSONResponse:
    """Format `OptimisticLockError` (and repository subclass) as HTTP `409 Conflict`.

    Inputs:
        request: Active FastAPI `Request`.
        exc: Raised domain `OptimisticLockError` or
            `infrastructure.db.repositories.OptimisticLockConflictError`.

    Outputs:
        `409 Conflict` `JSONResponse` conforming to `ErrorEnvelope` with
        `X-Correlation-ID` preserved.

    Side effects:
        None.

    Errors:
        None.
    """
    request_id = _resolve_request_id(request)
    return build_error_response(
        status_code=status.HTTP_409_CONFLICT,
        code=_http_status_to_error_code(status.HTTP_409_CONFLICT),
        message=str(exc),
        request_id=request_id,
        details=exc.to_details(),
    )


async def idempotency_payload_mismatch_handler(
    request: Request,
    exc: IdempotencyPayloadMismatchError,
) -> JSONResponse:
    """Format conflicting `Idempotency-Key` payload reuse as HTTP `409 Conflict`.

    Inputs:
        request: Active FastAPI `Request`.
        exc: Raised domain `IdempotencyPayloadMismatchError`.

    Outputs:
        `409 Conflict` `JSONResponse` conforming to `ErrorEnvelope` with code
        `IDEMPOTENCY_KEY_CONFLICT` and zero raw payload leakage.

    Side effects:
        None.

    Errors:
        None.
    """
    request_id = _resolve_request_id(request)
    return build_error_response(
        status_code=status.HTTP_409_CONFLICT,
        code="IDEMPOTENCY_KEY_CONFLICT",
        message=str(exc),
        request_id=request_id,
        details=exc.to_details(),
    )


async def invalid_idempotency_key_handler(
    request: Request,
    exc: InvalidIdempotencyKeyError,
) -> JSONResponse:
    """Format malformed/missing `Idempotency-Key` headers as HTTP `400 Bad Request`.

    Inputs:
        request: Active FastAPI `Request`.
        exc: Raised domain `InvalidIdempotencyKeyError`.

    Outputs:
        `400 Bad Request` `JSONResponse` conforming to `ErrorEnvelope`.

    Side effects:
        None.

    Errors:
        None.
    """
    request_id = _resolve_request_id(request)
    return build_error_response(
        status_code=status.HTTP_400_BAD_REQUEST,
        code="INVALID_IDEMPOTENCY_KEY",
        message=str(exc),
        request_id=request_id,
        details=exc.to_details(),
    )


async def unhandled_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    """Convert unexpected exceptions into a safe `500` error envelope.

    Inputs:
        request: Active FastAPI `Request`.
        exc: Unhandled exception raised inside a route or dependency.

    Outputs:
        Generic `500 INTERNAL_SERVER_ERROR` `JSONResponse` with no stack trace.

    Side effects:
        Logs the exception type server-side via the structured JSON logger.

    Errors:
        None.
    """
    request_id = _resolve_request_id(request)
    _logger.error(
        "unhandled_exception",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": status.HTTP_500_INTERNAL_SERVER_ERROR,
            "extra_fields": {"exception_type": type(exc).__name__},
        },
    )
    return build_error_response(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        code="INTERNAL_SERVER_ERROR",
        message="An unexpected internal error occurred.",
        request_id=request_id,
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Register standard error envelope handlers on the FastAPI app.

    Inputs:
        app: Target `FastAPI` instance.

    Outputs:
        None.

    Side effects:
        Mutates `app.exception_handlers` for HTTP, validation, and unhandled
        exceptions.

    Errors:
        None.
    """
    app.add_exception_handler(InvalidStateTransitionError, invalid_state_transition_handler)
    app.add_exception_handler(OptimisticLockError, optimistic_lock_error_handler)
    app.add_exception_handler(
        IdempotencyPayloadMismatchError,
        idempotency_payload_mismatch_handler,
    )
    app.add_exception_handler(
        InvalidIdempotencyKeyError,
        invalid_idempotency_key_handler,
    )
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
