"""Resilience primitives for LLM and embedding adapters (`T3.1`, Diagrams 14 & 15).

Purpose:
    Provide thread-safe circuit-breaker state management, exponential backoff
    with proportional jitter for HTTP `429` and transient failures, strict
    embedding dimension validation, and PII-safe structured observability
    logging helpers.

Inputs:
    Retry policy parameters, failure thresholds, cooldown durations, callables
    performing provider I/O, and optional `PIIRedactor` hooks.

Outputs:
    Execution results with latency/attempt metadata, validated embedding
    vectors, and structured JSON log entries via `core.logging`.

Side effects:
    Mutates in-memory circuit-breaker state, sleeps between bounded retry
    attempts (via injectable `sleep_fn`), and writes redacted log events.

Errors:
    Raises `CircuitBreakerOpenError`, `EmbeddingDimensionError`, or re-raises
    the last provider exception after bounded retries are exhausted.
"""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, TypeVar

from core.logging import get_logger
from domain.privacy import PIIRedactor
from infrastructure.llm.ports import (
    CircuitBreakerOpenError,
    EmbeddingDimensionError,
    LLMProviderError,
    LLMRateLimitError,
)

T = TypeVar("T")

_logger = get_logger("infrastructure.llm")


class CircuitState(StrEnum):
    """Lifecycle states of the lightweight adapter circuit breaker."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Thread-safe closed/open/half-open circuit breaker for provider calls."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Initialize the circuit breaker.

        Inputs:
            failure_threshold: Consecutive failures required to open the circuit.
            cooldown_seconds: Wait time in `OPEN` state before probing in `HALF_OPEN`.
            clock: Monotonic clock function (injectable for deterministic tests).

        Outputs:
            Initialized `CircuitBreaker` starting in `CLOSED` state.

        Side effects:
            None.

        Errors:
            Raises `ValueError` if `failure_threshold < 1` or `cooldown_seconds < 0`.
        """
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be >= 0")

        self._failure_threshold = failure_threshold
        self._cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at: float | None = None
        self._half_open_probe_in_flight = False

    @property
    def state(self) -> CircuitState:
        """Return current circuit state, transitioning `OPEN -> HALF_OPEN` after cooldown."""
        with self._lock:
            self._maybe_transition_to_half_open()
            return self._state

    @property
    def failure_count(self) -> int:
        """Return the current consecutive failure count."""
        with self._lock:
            return self._failure_count

    def _maybe_transition_to_half_open(self) -> None:
        """Promote `OPEN` to `HALF_OPEN` once `cooldown_seconds` have elapsed."""
        if (
            self._state == CircuitState.OPEN
            and self._opened_at is not None
            and (self._clock() - self._opened_at) >= self._cooldown_seconds
        ):
            self._state = CircuitState.HALF_OPEN
            self._half_open_probe_in_flight = False

    def allow_request(self) -> bool:
        """Return `True` if a call is permitted under the current circuit state."""
        with self._lock:
            self._maybe_transition_to_half_open()
            if self._state == CircuitState.CLOSED:
                return True
            if self._state == CircuitState.OPEN:
                return False
            # HALF_OPEN: allow exactly one probe call at a time.
            if self._half_open_probe_in_flight:
                return False
            self._half_open_probe_in_flight = True
            return True

    def record_success(self) -> None:
        """Reset failure tracking and close the circuit after a successful call."""
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._half_open_probe_in_flight = False

    def record_failure(self) -> CircuitState:
        """Record a failed call and open the circuit if threshold is reached.

        Outputs:
            The resulting `CircuitState` after recording the failure.
        """
        with self._lock:
            self._failure_count += 1
            self._half_open_probe_in_flight = False
            if (
                self._state == CircuitState.HALF_OPEN
                or self._failure_count >= self._failure_threshold
            ):
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
            return self._state

    def reset(self) -> None:
        """Manually reset the breaker back to `CLOSED`."""
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._half_open_probe_in_flight = False


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Bounded retry configuration using exponential backoff with jitter."""

    max_retries: int = 2
    base_delay_seconds: float = 0.25
    max_delay_seconds: float = 4.0
    jitter_ratio: float = 0.25

    def compute_delay(
        self,
        attempt: int,
        *,
        retry_after_seconds: float | None = None,
        rng: Callable[[], float] = random.random,
    ) -> float:
        """Compute sleep duration before retry `attempt` (0-indexed).

        Inputs:
            attempt: Zero-based retry attempt index (0 for delay before retry #1).
            retry_after_seconds: Optional `Retry-After` hint from HTTP `429`.
            rng: Uniform `[0.0, 1.0)` random generator (injectable for tests).

        Outputs:
            Non-negative delay in seconds bounded by `max_delay_seconds`.
        """
        if retry_after_seconds is not None and retry_after_seconds >= 0:
            raw_delay = min(self.max_delay_seconds, retry_after_seconds)
        else:
            raw_delay = min(self.max_delay_seconds, self.base_delay_seconds * (2**attempt))

        if self.jitter_ratio > 0 and raw_delay > 0:
            # Symmetrical jitter in [-jitter_ratio, +jitter_ratio].
            jitter_factor = 1.0 + ((rng() * 2.0) - 1.0) * self.jitter_ratio
            return max(0.0, min(self.max_delay_seconds, raw_delay * jitter_factor))
        return max(0.0, raw_delay)


def _redact_text(text: str, redactor: PIIRedactor | None) -> str:
    """Apply `redactor` if provided, returning scrubbed text safe for logging."""
    if redactor is None:
        return text
    return redactor.redact(text)


def log_llm_event(
    event: str,
    *,
    level: str = "INFO",
    provider: str,
    model: str,
    redactor: PIIRedactor | None = None,
    prompt_version: str | None = None,
    latency_ms: float | None = None,
    status_code: int | None = None,
    attempt: int | None = None,
    error_type: str | None = None,
    error_message: str | None = None,
    is_fallback: bool = False,
    circuit_state: str | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Emit a structured, privacy-gated observability log for an adapter event.

    Raw prompts, API keys, and unredacted PII must never be passed into this
    helper. Any `error_message` or string value in `extra` is additionally
    scrubbed through `redactor` before being handed to `core.logging`.
    """
    fields: dict[str, Any] = {
        "event": event,
        "provider": provider,
        "model": model,
        "is_fallback": is_fallback,
    }
    if prompt_version is not None:
        fields["prompt_version"] = prompt_version
    if latency_ms is not None:
        fields["latency_ms"] = round(latency_ms, 2)
    if status_code is not None:
        fields["status_code"] = status_code
    if attempt is not None:
        fields["attempt"] = attempt
    if error_type is not None:
        fields["error_type"] = error_type
    if error_message is not None:
        fields["error_message"] = _redact_text(error_message, redactor)
    if circuit_state is not None:
        fields["circuit_state"] = circuit_state
    if extra:
        for key, value in extra.items():
            if isinstance(value, str):
                fields[key] = _redact_text(value, redactor)
            else:
                fields[key] = value

    log_method = getattr(_logger, level.lower(), _logger.info)
    log_method(
        event,
        extra={"extra_fields": fields},
    )


def execute_with_resilience(
    operation: Callable[[], T],
    *,
    provider: str,
    model: str,
    retry_policy: RetryPolicy,
    circuit_breaker: CircuitBreaker,
    redactor: PIIRedactor | None = None,
    prompt_version: str | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.perf_counter,
    rng_fn: Callable[[], float] = random.random,
) -> tuple[T, float, int]:
    """Execute a provider call with circuit-breaker checks and bounded retries.

    Inputs:
        operation: Zero-arg callable performing one provider request.
        provider: Logical provider name for logs/errors.
        model: Model identifier for logs/errors.
        retry_policy: Bounded retry and backoff/jitter configuration.
        circuit_breaker: Shared `CircuitBreaker` instance.
        redactor: Optional `PIIRedactor` used to scrub error details in logs.
        prompt_version: Optional prompt version for log correlation.
        sleep_fn: Sleep function (injectable for fast deterministic tests).
        clock_fn: High-resolution timer for latency measurement.
        rng_fn: Random float generator for jitter (injectable for tests).

    Outputs:
        Tuple of `(result, total_latency_ms, attempts_made)`.

    Side effects:
        Updates `circuit_breaker` state, sleeps on retries, and emits structured
        JSON logs.

    Errors:
        Raises `CircuitBreakerOpenError` when short-circuited; re-raises the
        final `LLMProviderError` after bounded retries are exhausted.
    """
    if not circuit_breaker.allow_request():
        log_llm_event(
            "llm_circuit_open",
            level="WARNING",
            provider=provider,
            model=model,
            redactor=redactor,
            prompt_version=prompt_version,
            circuit_state=circuit_breaker.state.value,
        )
        raise CircuitBreakerOpenError(
            f"Circuit breaker is open for provider '{provider}'.",
            provider=provider,
            model=model,
        )

    started_at = clock_fn()
    max_attempts = retry_policy.max_retries + 1

    for attempt_idx in range(max_attempts):
        attempt_number = attempt_idx + 1
        try:
            result = operation()
        except LLMProviderError as exc:
            is_last_attempt = attempt_idx >= retry_policy.max_retries
            if exc.retryable and not is_last_attempt:
                retry_after = (
                    exc.retry_after_seconds if isinstance(exc, LLMRateLimitError) else None
                )
                delay = retry_policy.compute_delay(
                    attempt_idx,
                    retry_after_seconds=retry_after,
                    rng=rng_fn,
                )
                log_llm_event(
                    "llm_retry",
                    level="WARNING",
                    provider=provider,
                    model=model,
                    redactor=redactor,
                    prompt_version=prompt_version,
                    status_code=exc.status_code,
                    attempt=attempt_number,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    extra={"retry_delay_seconds": round(delay, 4)},
                )
                if delay > 0:
                    sleep_fn(delay)
                continue

            if exc.retryable:
                new_state = circuit_breaker.record_failure()
                log_llm_event(
                    "llm_call_failed",
                    level="ERROR",
                    provider=provider,
                    model=model,
                    redactor=redactor,
                    prompt_version=prompt_version,
                    latency_ms=(clock_fn() - started_at) * 1000.0,
                    status_code=exc.status_code,
                    attempt=attempt_number,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    circuit_state=new_state.value,
                )
            else:
                log_llm_event(
                    "llm_call_error",
                    level="ERROR",
                    provider=provider,
                    model=model,
                    redactor=redactor,
                    prompt_version=prompt_version,
                    latency_ms=(clock_fn() - started_at) * 1000.0,
                    status_code=exc.status_code,
                    attempt=attempt_number,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
            raise

        circuit_breaker.record_success()
        latency_ms = max(0.0, (clock_fn() - started_at) * 1000.0)
        return result, latency_ms, attempt_number

    raise AssertionError("Unreachable retry loop termination")  # pragma: no cover


def validate_embedding_dimensions(
    embeddings: list[list[float]],
    expected_dimensions: int,
    *,
    provider: str,
    model: str,
) -> list[list[float]]:
    """Validate that every embedding vector matches `expected_dimensions`.

    Inputs:
        embeddings: Batch of float vectors returned by an adapter.
        expected_dimensions: Required vector length (384 per `OD-003`).
        provider: Provider identifier for error context.
        model: Model identifier for error context.

    Outputs:
        The validated `embeddings` list unchanged.

    Side effects:
        None.

    Errors:
        Raises `EmbeddingDimensionError` on the first vector length mismatch.
    """
    for index, vector in enumerate(embeddings):
        actual = len(vector)
        if actual != expected_dimensions:
            raise EmbeddingDimensionError(
                f"Embedding vector {index} has dimension {actual}, "
                f"expected {expected_dimensions}.",
                provider=provider,
                model=model,
                expected_dimensions=expected_dimensions,
                actual_dimensions=actual,
            )
    return embeddings


__all__ = [
    "CircuitBreaker",
    "CircuitState",
    "RetryPolicy",
    "execute_with_resilience",
    "log_llm_event",
    "validate_embedding_dimensions",
]
