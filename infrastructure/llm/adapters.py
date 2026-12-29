"""Concrete LLM and embedding adapters aligned with `OD-003` (`T3.1`, ADR-005).

Purpose:
    Implement provider-agnostic text generation and embedding adapters for:
    - Gemini Free Tier (`gemini-3.5-flash-lite`, `gemini-embedding-2` @ 384 dims)
    - Optional local Ollama inference
    - Deterministic offline mock fallbacks for ₹0 local dev and CI
    - Composition wrappers (`ResilientLLMAdapter`, `ResilientEmbeddingAdapter`)
      with bounded retries, exponential backoff + jitter, circuit breaking,
      PII redaction before outbound calls/logs, and structured JSON telemetry.

Inputs:
    `LLMRequest` / `EmbeddingRequest` payloads (or convenience `str` /
    `list[str]` inputs), `Settings` configuration, and optional injected
    `PIIRedactor`, `httpx.Client`, `CircuitBreaker`, and `RetryPolicy`.

Outputs:
    Validated `LLMResponse` / `EmbeddingResponse` objects (with exact
    embedding dimension enforcement).

Side effects:
    HTTP adapters make outbound requests via `httpx.Client`; all adapters emit
    privacy-gated structured JSON logs via `core.logging`.

Errors:
    Raises typed exceptions from `infrastructure.llm.ports` (`LLMRateLimitError`,
    `LLMTimeoutError`, `LLMTransientError`, `CircuitBreakerOpenError`,
    `EmbeddingDimensionError`, `LLMProviderError`).
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable
from typing import Any

import httpx

from core.config import Settings, get_settings
from domain.privacy import PIIRedactor
from infrastructure.llm.ports import (
    CircuitBreakerOpenError,
    EmbeddingAdapter,
    EmbeddingDimensionError,
    EmbeddingRequest,
    EmbeddingResponse,
    LLMAdapter,
    LLMProviderError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMTransientError,
    LLMUsage,
)
from infrastructure.llm.resilience import (
    CircuitBreaker,
    RetryPolicy,
    execute_with_resilience,
    log_llm_event,
    validate_embedding_dimensions,
)
from infrastructure.security.pii_redaction import PIIRedactionService

_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def _resolve_redactor(redactor: PIIRedactor | None, settings: Settings) -> PIIRedactor:
    """Return provided redactor or build the default T2.1 `PIIRedactionService`."""
    if redactor is not None:
        return redactor
    return PIIRedactionService(enabled=settings.pii_redaction_enabled)


def _retry_policy_from_settings(settings: Settings) -> RetryPolicy:
    """Build a `RetryPolicy` from validated `Settings` knobs (`OD-008`)."""
    return RetryPolicy(
        max_retries=settings.llm_http_max_retries,
        base_delay_seconds=settings.llm_retry_base_delay_seconds,
        max_delay_seconds=settings.llm_retry_max_delay_seconds,
        jitter_ratio=settings.llm_retry_jitter_ratio,
    )


def _circuit_breaker_from_settings(settings: Settings) -> CircuitBreaker:
    """Build a `CircuitBreaker` from validated `Settings` knobs (`OD-008`)."""
    return CircuitBreaker(
        failure_threshold=settings.circuit_breaker_failure_threshold,
        cooldown_seconds=float(settings.circuit_breaker_cooldown_seconds),
    )


def _parse_retry_after(header_value: str | None) -> float | None:
    """Parse a numeric `Retry-After` HTTP header value in seconds, if valid."""
    if not header_value:
        return None
    try:
        parsed = float(header_value.strip())
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


def _estimate_tokens(text: str) -> int:
    """Return a lightweight deterministic token estimate for offline mocks."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


def _deterministic_embedding(text: str, dimensions: int) -> list[float]:
    """Generate a reproducible L2-normalized vector of length `dimensions`.

    Uses SHA-256 digest expansion so identical text always yields the same
    vector without external model downloads or API calls (₹0 local/CI).
    """
    seed = text.encode("utf-8")
    values: list[float] = []
    counter = 0
    while len(values) < dimensions:
        digest = hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
        for idx in range(0, len(digest), 2):
            if len(values) >= dimensions:
                break
            raw_int = int.from_bytes(digest[idx : idx + 2], "big", signed=False)
            # Map [0, 65535] -> [-1.0, 1.0].
            values.append((raw_int / 32767.5) - 1.0)
        counter += 1

    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


def _extract_gemini_text(payload: dict[str, Any]) -> tuple[str, str | None]:
    """Extract completion text and finish reason from a Gemini JSON response."""
    candidates = payload.get("candidates") or []
    if not candidates:
        return "", None
    first = candidates[0]
    parts = (first.get("content") or {}).get("parts") or []
    text = "".join(str(part.get("text", "")) for part in parts if isinstance(part, dict))
    finish_reason = first.get("finishReason")
    return text, str(finish_reason) if finish_reason is not None else None


def _extract_gemini_usage(payload: dict[str, Any]) -> LLMUsage:
    """Extract token usage counters from Gemini `usageMetadata` when present."""
    usage = payload.get("usageMetadata") or {}
    prompt_tokens = int(usage.get("promptTokenCount") or 0)
    completion_tokens = int(usage.get("candidatesTokenCount") or 0)
    total_tokens = int(usage.get("totalTokenCount") or (prompt_tokens + completion_tokens))
    return LLMUsage(
        prompt_tokens=max(0, prompt_tokens),
        completion_tokens=max(0, completion_tokens),
        total_tokens=max(0, total_tokens),
    )


def _map_http_status_error(
    response: httpx.Response,
    *,
    provider: str,
    model: str,
    redactor: PIIRedactor,
) -> LLMProviderError:
    """Convert a non-2xx `httpx.Response` into a typed `LLMProviderError`."""
    status = response.status_code
    body_excerpt = redactor.redact(response.text[:300]) if response.text else ""
    message = f"{provider} HTTP {status}: {body_excerpt}".strip()
    if status == 429:
        retry_after = _parse_retry_after(response.headers.get("Retry-After"))
        return LLMRateLimitError(
            message,
            provider=provider,
            model=model,
            retry_after_seconds=retry_after,
        )
    if status >= 500:
        return LLMTransientError(
            message,
            provider=provider,
            model=model,
            status_code=status,
        )
    return LLMProviderError(
        message,
        provider=provider,
        model=model,
        status_code=status,
        retryable=False,
    )


class MockLLMAdapter:
    """Deterministic offline mock LLM adapter for local dev and CI (`OD-003`)."""

    provider: str = "mock"

    def __init__(
        self,
        *,
        model: str | None = None,
        response_fn: Callable[[LLMRequest], str] | None = None,
        redactor: PIIRedactor | None = None,
        settings: Settings | None = None,
        is_fallback: bool = False,
    ) -> None:
        """Initialize the deterministic mock LLM adapter."""
        active_settings = settings or get_settings()
        self.model = model or active_settings.llm_mock_model
        self._response_fn = response_fn
        self._redactor = _resolve_redactor(redactor, active_settings)
        self._prompt_version = active_settings.prompt_version
        self._is_fallback = is_fallback

    def generate_response(self, request: LLMRequest) -> LLMResponse:
        """Return a deterministic completion with scrubbed inputs and telemetry."""
        started = time.perf_counter()
        model_name = request.model or self.model
        scrubbed_prompt = self._redactor.redact(request.prompt)
        scrubbed_system = (
            self._redactor.redact(request.system_prompt)
            if request.system_prompt is not None
            else None
        )
        sanitized_request = request.model_copy(
            update={"prompt": scrubbed_prompt, "system_prompt": scrubbed_system}
        )

        if self._response_fn is not None:
            text = self._response_fn(sanitized_request)
        else:
            text = "[MOCK_RESPONSE] Request received safely."

        latency_ms = max(0.0, (time.perf_counter() - started) * 1000.0)
        prompt_tokens = _estimate_tokens(scrubbed_prompt) + (
            _estimate_tokens(scrubbed_system) if scrubbed_system else 0
        )
        completion_tokens = _estimate_tokens(text)
        usage = LLMUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        log_llm_event(
            "llm_call_ok",
            provider=self.provider,
            model=model_name,
            redactor=self._redactor,
            prompt_version=request.prompt_version,
            latency_ms=latency_ms,
            is_fallback=self._is_fallback,
            extra={
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            },
        )
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=model_name,
            prompt_version=request.prompt_version,
            latency_ms=round(latency_ms, 2),
            usage=usage,
            is_fallback=self._is_fallback,
            finish_reason="STOP",
        )

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        """Convenience wrapper returning completion text only."""
        response = self.generate_response(
            LLMRequest(
                prompt=prompt,
                system_prompt=system_prompt,
                model=self.model,
                prompt_version=self._prompt_version,
            )
        )
        return response.text


class MockEmbeddingAdapter:
    """Deterministic offline mock embedding adapter aligned to 384 dims (`OD-003`)."""

    provider: str = "mock"

    def __init__(
        self,
        *,
        model: str | None = None,
        dimensions: int | None = None,
        redactor: PIIRedactor | None = None,
        settings: Settings | None = None,
        is_fallback: bool = False,
    ) -> None:
        """Initialize the deterministic mock embedding adapter."""
        active_settings = settings or get_settings()
        self.model = model or active_settings.embedding_mock_model
        self.dimensions = (
            dimensions if dimensions is not None else active_settings.embedding_dimensions
        )
        self._redactor = _resolve_redactor(redactor, active_settings)
        self._is_fallback = is_fallback

    def embed_response(self, request: EmbeddingRequest) -> EmbeddingResponse:
        """Generate deterministic normalized embeddings of exact length `request.dimensions`."""
        started = time.perf_counter()
        model_name = request.model or self.model
        scrubbed_texts = [self._redactor.redact(text) for text in request.texts]
        vectors = [
            _deterministic_embedding(text, request.dimensions) for text in scrubbed_texts
        ]
        validate_embedding_dimensions(
            vectors,
            request.dimensions,
            provider=self.provider,
            model=model_name,
        )
        latency_ms = max(0.0, (time.perf_counter() - started) * 1000.0)
        prompt_tokens = sum(_estimate_tokens(t) for t in scrubbed_texts)
        usage = LLMUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            total_tokens=prompt_tokens,
        )
        log_llm_event(
            "embedding_call_ok",
            provider=self.provider,
            model=model_name,
            redactor=self._redactor,
            latency_ms=latency_ms,
            is_fallback=self._is_fallback,
            extra={
                "dimensions": request.dimensions,
                "batch_size": len(vectors),
                "total_tokens": usage.total_tokens,
            },
        )
        return EmbeddingResponse(
            embeddings=vectors,
            provider=self.provider,
            model=model_name,
            dimensions=request.dimensions,
            latency_ms=round(latency_ms, 2),
            usage=usage,
            is_fallback=self._is_fallback,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Convenience wrapper returning vectors only at configured dimensions."""
        response = self.embed_response(
            EmbeddingRequest(
                texts=texts,
                model=self.model,
                dimensions=self.dimensions,
            )
        )
        return response.embeddings


class GeminiLLMAdapter:
    """Primary free-tier Gemini LLM adapter (`gemini-3.5-flash-lite`, `OD-003`)."""

    provider: str = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        model: str | None = None,
        timeout_seconds: float | None = None,
        max_tokens: int | None = None,
        prompt_version: str | None = None,
        retry_policy: RetryPolicy | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        redactor: PIIRedactor | None = None,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        settings: Settings | None = None,
    ) -> None:
        """Initialize the Gemini completion adapter with resilience primitives."""
        if not api_key or not api_key.strip():
            raise ValueError("GeminiLLMAdapter requires a non-empty api_key.")
        active_settings = settings or get_settings()
        self._api_key = api_key
        self.model = model or active_settings.llm_model
        self._timeout_seconds = timeout_seconds or active_settings.llm_timeout_seconds
        self._max_tokens = max_tokens or active_settings.llm_max_tokens
        self._prompt_version = prompt_version or active_settings.prompt_version
        self._retry_policy = retry_policy or _retry_policy_from_settings(active_settings)
        self._circuit_breaker = circuit_breaker or _circuit_breaker_from_settings(active_settings)
        self._redactor = _resolve_redactor(redactor, active_settings)
        self._http_client = http_client
        self._sleep_fn = sleep_fn

    def generate_response(self, request: LLMRequest) -> LLMResponse:
        """Call Gemini `generateContent` with PII redaction, retries, and circuit breaker."""
        model_name = request.model or self.model
        timeout = request.timeout_seconds or self._timeout_seconds
        max_tokens = request.max_tokens or self._max_tokens

        scrubbed_prompt = self._redactor.redact(request.prompt)
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": scrubbed_prompt}]}],
            "generationConfig": {
                "temperature": request.temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if request.system_prompt:
            body["systemInstruction"] = {
                "parts": [{"text": self._redactor.redact(request.system_prompt)}]
            }

        url = f"{_GEMINI_API_BASE}/{model_name}:generateContent"
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }

        def _invoke() -> dict[str, Any]:
            try:
                if self._http_client is not None:
                    response = self._http_client.post(
                        url, json=body, headers=headers, timeout=timeout
                    )
                else:
                    with httpx.Client(timeout=timeout) as client:
                        response = client.post(url, json=body, headers=headers)
            except httpx.TimeoutException as exc:
                raise LLMTimeoutError(
                    f"Gemini request timed out after {timeout}s.",
                    provider=self.provider,
                    model=model_name,
                ) from exc
            except httpx.RequestError as exc:
                raise LLMTransientError(
                    f"Gemini network error: {type(exc).__name__}",
                    provider=self.provider,
                    model=model_name,
                ) from exc

            if response.status_code >= 400:
                raise _map_http_status_error(
                    response,
                    provider=self.provider,
                    model=model_name,
                    redactor=self._redactor,
                )
            return response.json()

        payload, latency_ms, attempts = execute_with_resilience(
            _invoke,
            provider=self.provider,
            model=model_name,
            retry_policy=self._retry_policy,
            circuit_breaker=self._circuit_breaker,
            redactor=self._redactor,
            prompt_version=request.prompt_version,
            sleep_fn=self._sleep_fn,
        )
        text, finish_reason = _extract_gemini_text(payload)
        usage = _extract_gemini_usage(payload)
        log_llm_event(
            "llm_call_ok",
            provider=self.provider,
            model=model_name,
            redactor=self._redactor,
            prompt_version=request.prompt_version,
            latency_ms=latency_ms,
            attempt=attempts,
            extra={
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            },
        )
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=model_name,
            prompt_version=request.prompt_version,
            latency_ms=round(latency_ms, 2),
            usage=usage,
            is_fallback=False,
            finish_reason=finish_reason,
        )

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        """Convenience wrapper returning completion text only."""
        return self.generate_response(
            LLMRequest(
                prompt=prompt,
                system_prompt=system_prompt,
                model=self.model,
                prompt_version=self._prompt_version,
            )
        ).text


class GeminiEmbeddingAdapter:
    """Primary Gemini embedding adapter (`gemini-embedding-2`, 384 dims, `OD-003`)."""

    provider: str = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        model: str | None = None,
        dimensions: int | None = None,
        timeout_seconds: float | None = None,
        retry_policy: RetryPolicy | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        redactor: PIIRedactor | None = None,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        settings: Settings | None = None,
    ) -> None:
        """Initialize the Gemini embedding adapter with dimension enforcement."""
        if not api_key or not api_key.strip():
            raise ValueError("GeminiEmbeddingAdapter requires a non-empty api_key.")
        active_settings = settings or get_settings()
        self._api_key = api_key
        self.model = model or active_settings.embedding_model
        self.dimensions = (
            dimensions if dimensions is not None else active_settings.embedding_dimensions
        )
        self._timeout_seconds = timeout_seconds or active_settings.llm_timeout_seconds
        self._retry_policy = retry_policy or _retry_policy_from_settings(active_settings)
        self._circuit_breaker = circuit_breaker or _circuit_breaker_from_settings(active_settings)
        self._redactor = _resolve_redactor(redactor, active_settings)
        self._http_client = http_client
        self._sleep_fn = sleep_fn

    def embed_response(self, request: EmbeddingRequest) -> EmbeddingResponse:
        """Call Gemini `batchEmbedContents` and strictly validate `dimensions`."""
        model_name = request.model or self.model
        timeout = request.timeout_seconds or self._timeout_seconds
        scrubbed_texts = [self._redactor.redact(text) for text in request.texts]
        url = f"{_GEMINI_API_BASE}/{model_name}:batchEmbedContents"
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        body = {
            "requests": [
                {
                    "model": f"models/{model_name}",
                    "content": {"parts": [{"text": text}]},
                    "outputDimensionality": request.dimensions,
                }
                for text in scrubbed_texts
            ]
        }

        def _invoke() -> dict[str, Any]:
            try:
                if self._http_client is not None:
                    response = self._http_client.post(
                        url, json=body, headers=headers, timeout=timeout
                    )
                else:
                    with httpx.Client(timeout=timeout) as client:
                        response = client.post(url, json=body, headers=headers)
            except httpx.TimeoutException as exc:
                raise LLMTimeoutError(
                    f"Gemini embedding request timed out after {timeout}s.",
                    provider=self.provider,
                    model=model_name,
                ) from exc
            except httpx.RequestError as exc:
                raise LLMTransientError(
                    f"Gemini embedding network error: {type(exc).__name__}",
                    provider=self.provider,
                    model=model_name,
                ) from exc

            if response.status_code >= 400:
                raise _map_http_status_error(
                    response,
                    provider=self.provider,
                    model=model_name,
                    redactor=self._redactor,
                )
            return response.json()

        payload, latency_ms, attempts = execute_with_resilience(
            _invoke,
            provider=self.provider,
            model=model_name,
            retry_policy=self._retry_policy,
            circuit_breaker=self._circuit_breaker,
            redactor=self._redactor,
            sleep_fn=self._sleep_fn,
        )
        raw_embeddings = payload.get("embeddings") or []
        vectors = [
            [float(value) for value in (item.get("values") or [])] for item in raw_embeddings
        ]
        if len(vectors) != len(request.texts):
            raise LLMProviderError(
                f"Gemini returned {len(vectors)} embeddings for {len(request.texts)} texts.",
                provider=self.provider,
                model=model_name,
                retryable=False,
            )
        validate_embedding_dimensions(
            vectors,
            request.dimensions,
            provider=self.provider,
            model=model_name,
        )
        usage = LLMUsage(
            prompt_tokens=sum(_estimate_tokens(t) for t in scrubbed_texts),
            completion_tokens=0,
            total_tokens=sum(_estimate_tokens(t) for t in scrubbed_texts),
        )
        log_llm_event(
            "embedding_call_ok",
            provider=self.provider,
            model=model_name,
            redactor=self._redactor,
            latency_ms=latency_ms,
            attempt=attempts,
            extra={
                "dimensions": request.dimensions,
                "batch_size": len(vectors),
                "total_tokens": usage.total_tokens,
            },
        )
        return EmbeddingResponse(
            embeddings=vectors,
            provider=self.provider,
            model=model_name,
            dimensions=request.dimensions,
            latency_ms=round(latency_ms, 2),
            usage=usage,
            is_fallback=False,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Convenience wrapper returning vectors only at configured dimensions."""
        return self.embed_response(
            EmbeddingRequest(
                texts=texts,
                model=self.model,
                dimensions=self.dimensions,
            )
        ).embeddings


class OllamaLLMAdapter:
    """Optional local Ollama LLM adapter (`OD-003`)."""

    provider: str = "ollama"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        prompt_version: str | None = None,
        retry_policy: RetryPolicy | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        redactor: PIIRedactor | None = None,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        settings: Settings | None = None,
    ) -> None:
        """Initialize the local Ollama completion adapter."""
        active_settings = settings or get_settings()
        self._base_url = (base_url or active_settings.ollama_base_url).rstrip("/")
        self.model = model or active_settings.llm_local_model
        self._timeout_seconds = timeout_seconds or active_settings.llm_timeout_seconds
        self._prompt_version = prompt_version or active_settings.prompt_version
        self._retry_policy = retry_policy or _retry_policy_from_settings(active_settings)
        self._circuit_breaker = circuit_breaker or _circuit_breaker_from_settings(active_settings)
        self._redactor = _resolve_redactor(redactor, active_settings)
        self._http_client = http_client
        self._sleep_fn = sleep_fn

    def generate_response(self, request: LLMRequest) -> LLMResponse:
        """Call local Ollama `/api/generate` with PII redaction and resilience."""
        model_name = request.model or self.model
        timeout = request.timeout_seconds or self._timeout_seconds
        body: dict[str, Any] = {
            "model": model_name,
            "prompt": self._redactor.redact(request.prompt),
            "stream": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens or 1024,
            },
        }
        if request.system_prompt:
            body["system"] = self._redactor.redact(request.system_prompt)
        url = f"{self._base_url}/api/generate"

        def _invoke() -> dict[str, Any]:
            try:
                if self._http_client is not None:
                    response = self._http_client.post(url, json=body, timeout=timeout)
                else:
                    with httpx.Client(timeout=timeout) as client:
                        response = client.post(url, json=body)
            except httpx.TimeoutException as exc:
                raise LLMTimeoutError(
                    f"Ollama request timed out after {timeout}s.",
                    provider=self.provider,
                    model=model_name,
                ) from exc
            except httpx.RequestError as exc:
                raise LLMTransientError(
                    f"Ollama network error: {type(exc).__name__}",
                    provider=self.provider,
                    model=model_name,
                ) from exc

            if response.status_code >= 400:
                raise _map_http_status_error(
                    response,
                    provider=self.provider,
                    model=model_name,
                    redactor=self._redactor,
                )
            return response.json()

        payload, latency_ms, attempts = execute_with_resilience(
            _invoke,
            provider=self.provider,
            model=model_name,
            retry_policy=self._retry_policy,
            circuit_breaker=self._circuit_breaker,
            redactor=self._redactor,
            prompt_version=request.prompt_version,
            sleep_fn=self._sleep_fn,
        )
        text = str(payload.get("response", ""))
        prompt_tokens = int(payload.get("prompt_eval_count") or 0)
        completion_tokens = int(payload.get("eval_count") or 0)
        usage = LLMUsage(
            prompt_tokens=max(0, prompt_tokens),
            completion_tokens=max(0, completion_tokens),
            total_tokens=max(0, prompt_tokens + completion_tokens),
        )
        log_llm_event(
            "llm_call_ok",
            provider=self.provider,
            model=model_name,
            redactor=self._redactor,
            prompt_version=request.prompt_version,
            latency_ms=latency_ms,
            attempt=attempts,
            extra={
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            },
        )
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=model_name,
            prompt_version=request.prompt_version,
            latency_ms=round(latency_ms, 2),
            usage=usage,
            is_fallback=False,
            finish_reason="stop" if payload.get("done") else None,
        )

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        """Convenience wrapper returning completion text only."""
        return self.generate_response(
            LLMRequest(
                prompt=prompt,
                system_prompt=system_prompt,
                model=self.model,
                prompt_version=self._prompt_version,
            )
        ).text


class ResilientLLMAdapter:
    """Composition wrapper routing primary failures to an optional fallback adapter."""

    def __init__(
        self,
        primary: LLMAdapter,
        *,
        fallback: LLMAdapter | None = None,
        redactor: PIIRedactor | None = None,
        prompt_version: str = "v1",
    ) -> None:
        """Initialize the resilient LLM adapter wrapper."""
        self._primary = primary
        self._fallback = fallback
        self._redactor = redactor
        self._prompt_version = prompt_version

    def generate_response(self, request: LLMRequest) -> LLMResponse:
        """Invoke `primary` and delegate to `fallback` on transient/open-circuit errors."""
        try:
            return self._primary.generate_response(request)
        except (
            CircuitBreakerOpenError,
            LLMRateLimitError,
            LLMTimeoutError,
            LLMTransientError,
        ) as exc:
            if self._fallback is None:
                raise
            log_llm_event(
                "llm_fallback_triggered",
                level="WARNING",
                provider=exc.provider,
                model=exc.model,
                redactor=self._redactor,
                prompt_version=request.prompt_version,
                status_code=exc.status_code,
                error_type=type(exc).__name__,
                error_message=str(exc),
                is_fallback=True,
            )
            fallback_response = self._fallback.generate_response(request)
            return fallback_response.model_copy(update={"is_fallback": True})

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        """Convenience wrapper returning completion text only."""
        return self.generate_response(
            LLMRequest(
                prompt=prompt,
                system_prompt=system_prompt,
                prompt_version=self._prompt_version,
            )
        ).text


class ResilientEmbeddingAdapter:
    """Composition wrapper routing embedding failures to an optional fallback adapter."""

    def __init__(
        self,
        primary: EmbeddingAdapter,
        *,
        fallback: EmbeddingAdapter | None = None,
        dimensions: int = 384,
        redactor: PIIRedactor | None = None,
    ) -> None:
        """Initialize the resilient embedding adapter wrapper."""
        self._primary = primary
        self._fallback = fallback
        self.dimensions = dimensions
        self._redactor = redactor

    def embed_response(self, request: EmbeddingRequest) -> EmbeddingResponse:
        """Invoke `primary` and delegate to `fallback` on transient/open-circuit errors."""
        try:
            return self._primary.embed_response(request)
        except (
            CircuitBreakerOpenError,
            LLMRateLimitError,
            LLMTimeoutError,
            LLMTransientError,
        ) as exc:
            if self._fallback is None:
                raise
            log_llm_event(
                "embedding_fallback_triggered",
                level="WARNING",
                provider=exc.provider,
                model=exc.model,
                redactor=self._redactor,
                status_code=exc.status_code,
                error_type=type(exc).__name__,
                error_message=str(exc),
                is_fallback=True,
            )
            fallback_response = self._fallback.embed_response(request)
            return fallback_response.model_copy(update={"is_fallback": True})

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Convenience wrapper returning vectors only at configured dimensions."""
        return self.embed_response(
            EmbeddingRequest(texts=texts, dimensions=self.dimensions)
        ).embeddings


def build_llm_adapter(
    settings: Settings | None = None,
    *,
    redactor: PIIRedactor | None = None,
    http_client: httpx.Client | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    enable_fallback: bool = True,
) -> LLMAdapter:
    """Construct the configured `LLMAdapter` from `Settings` (`OD-003`).

    Falls back cleanly to `MockLLMAdapter` when `gemini_api_key` is absent or
    when `enable_fallback=True` and the primary provider fails transiently.
    """
    active_settings = settings or get_settings()
    active_redactor = _resolve_redactor(redactor, active_settings)
    mock_fallback = MockLLMAdapter(
        model=active_settings.llm_mock_model,
        redactor=active_redactor,
        settings=active_settings,
        is_fallback=True,
    )

    provider = active_settings.llm_provider
    if provider == "mock":
        return MockLLMAdapter(
            model=active_settings.llm_mock_model,
            redactor=active_redactor,
            settings=active_settings,
        )

    if provider == "ollama":
        primary: LLMAdapter = OllamaLLMAdapter(
            settings=active_settings,
            redactor=active_redactor,
            http_client=http_client,
            circuit_breaker=circuit_breaker,
        )
    else:
        api_key = (
            active_settings.gemini_api_key.get_secret_value()
            if active_settings.gemini_api_key is not None
            else ""
        )
        if not api_key.strip():
            if not enable_fallback:
                raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
            log_llm_event(
                "llm_missing_api_key_fallback",
                level="WARNING",
                provider="gemini",
                model=active_settings.llm_model,
                redactor=active_redactor,
                is_fallback=True,
            )
            return mock_fallback
        primary = GeminiLLMAdapter(
            api_key=api_key,
            settings=active_settings,
            redactor=active_redactor,
            http_client=http_client,
            circuit_breaker=circuit_breaker,
        )

    return ResilientLLMAdapter(
        primary,
        fallback=mock_fallback if enable_fallback else None,
        redactor=active_redactor,
        prompt_version=active_settings.prompt_version,
    )


def build_embedding_adapter(
    settings: Settings | None = None,
    *,
    redactor: PIIRedactor | None = None,
    http_client: httpx.Client | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    enable_fallback: bool = True,
) -> EmbeddingAdapter:
    """Construct the configured `EmbeddingAdapter` from `Settings` (`OD-003`).

    Enforces `settings.embedding_dimensions` (384) and falls back cleanly to
    `MockEmbeddingAdapter` when `gemini_api_key` is absent or offline mode is
    selected.
    """
    active_settings = settings or get_settings()
    active_redactor = _resolve_redactor(redactor, active_settings)
    mock_fallback = MockEmbeddingAdapter(
        model=active_settings.embedding_mock_model,
        dimensions=active_settings.embedding_dimensions,
        redactor=active_redactor,
        settings=active_settings,
        is_fallback=True,
    )

    provider = active_settings.embedding_provider
    if provider == "mock":
        return MockEmbeddingAdapter(
            model=active_settings.embedding_mock_model,
            dimensions=active_settings.embedding_dimensions,
            redactor=active_redactor,
            settings=active_settings,
        )

    if provider == "gemini":
        api_key = (
            active_settings.gemini_api_key.get_secret_value()
            if active_settings.gemini_api_key is not None
            else ""
        )
        if not api_key.strip():
            if not enable_fallback:
                raise ValueError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini.")
            log_llm_event(
                "embedding_missing_api_key_fallback",
                level="WARNING",
                provider="gemini",
                model=active_settings.embedding_model,
                redactor=active_redactor,
                is_fallback=True,
            )
            return mock_fallback
        primary = GeminiEmbeddingAdapter(
            api_key=api_key,
            settings=active_settings,
            redactor=active_redactor,
            http_client=http_client,
            circuit_breaker=circuit_breaker,
        )
        return ResilientEmbeddingAdapter(
            primary,
            fallback=mock_fallback if enable_fallback else None,
            dimensions=active_settings.embedding_dimensions,
            redactor=active_redactor,
        )

    # Optional local providers (`ollama` / `sentence_transformers`) fall back to mock
    # when not explicitly installed/configured in this ₹0 baseline environment.
    if enable_fallback:
        log_llm_event(
            "embedding_provider_fallback",
            level="WARNING",
            provider=provider,
            model=active_settings.embedding_local_model,
            redactor=active_redactor,
            is_fallback=True,
        )
        return mock_fallback
    raise NotImplementedError(
        f"Embedding provider '{provider}' is not configured in this environment."
    )


__all__ = [
    "EmbeddingDimensionError",
    "GeminiEmbeddingAdapter",
    "GeminiLLMAdapter",
    "MockEmbeddingAdapter",
    "MockLLMAdapter",
    "OllamaLLMAdapter",
    "ResilientEmbeddingAdapter",
    "ResilientLLMAdapter",
    "build_embedding_adapter",
    "build_llm_adapter",
]
