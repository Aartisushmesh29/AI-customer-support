"""Provider-agnostic LLM and embedding adapter ports and contracts (`T3.1`, ADR-005).

Purpose:
    Define explicit Pydantic request/response contracts, typed provider error
    hierarchy, and runtime-checkable `Protocol` interfaces decoupling
    `application/` services from specific LLM or embedding backends
    (Gemini Free Tier, local Ollama, or deterministic mock fallback).

Inputs / Outputs:
    Pure contracts, exceptions, and protocols; no network or database I/O.

Side effects:
    None.

Errors:
    Defines `LLMProviderError` and specialized subclasses for rate-limiting
    (`429`), timeouts, transient failures, open circuit breakers, and
    embedding dimension mismatches.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class LLMProviderError(Exception):
    """Base exception raised by LLM and embedding adapters.

    Attributes:
        provider: Logical provider identifier (e.g., `"gemini"`, `"ollama"`, `"mock"`).
        model: Model identifier involved in the call.
        status_code: Optional HTTP status code returned by the upstream API.
        retryable: Whether the failure is transient and eligible for bounded retry.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: str = "unknown",
        model: str = "unknown",
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        """Initialize a typed provider error."""
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.status_code = status_code
        self.retryable = retryable


class LLMRateLimitError(LLMProviderError):
    """Raised when the upstream provider responds with HTTP `429` rate limit."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "unknown",
        model: str = "unknown",
        retry_after_seconds: float | None = None,
    ) -> None:
        """Initialize a retryable HTTP `429` rate-limit error."""
        super().__init__(
            message,
            provider=provider,
            model=model,
            status_code=429,
            retryable=True,
        )
        self.retry_after_seconds = retry_after_seconds


class LLMTimeoutError(LLMProviderError):
    """Raised when an LLM or embedding request exceeds its timeout budget."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "unknown",
        model: str = "unknown",
    ) -> None:
        """Initialize a retryable timeout error."""
        super().__init__(
            message,
            provider=provider,
            model=model,
            status_code=None,
            retryable=True,
        )


class LLMTransientError(LLMProviderError):
    """Raised for transient network or HTTP `5xx` upstream provider failures."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "unknown",
        model: str = "unknown",
        status_code: int | None = None,
    ) -> None:
        """Initialize a retryable transient network/5xx error."""
        super().__init__(
            message,
            provider=provider,
            model=model,
            status_code=status_code,
            retryable=True,
        )


class CircuitBreakerOpenError(LLMProviderError):
    """Raised immediately when calls are short-circuited by an open breaker."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "unknown",
        model: str = "unknown",
    ) -> None:
        """Initialize a non-retryable open-circuit error."""
        super().__init__(
            message,
            provider=provider,
            model=model,
            status_code=None,
            retryable=False,
        )


class EmbeddingDimensionError(LLMProviderError):
    """Raised when returned embeddings do not match the expected dimension."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "unknown",
        model: str = "unknown",
        expected_dimensions: int,
        actual_dimensions: int,
    ) -> None:
        """Initialize a non-retryable embedding dimension mismatch error."""
        super().__init__(
            message,
            provider=provider,
            model=model,
            status_code=None,
            retryable=False,
        )
        self.expected_dimensions = expected_dimensions
        self.actual_dimensions = actual_dimensions


class LLMUsage(BaseModel):
    """Token usage metadata returned by an LLM or embedding provider."""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class LLMRequest(BaseModel):
    """Typed request payload for text/JSON generation adapters."""

    model_config = ConfigDict(frozen=True)

    prompt: str = Field(min_length=1, description="User or task prompt text.")
    system_prompt: str | None = Field(
        default=None,
        description="Optional trusted system instruction.",
    )
    model: str | None = Field(
        default=None,
        description="Optional model override; defaults to adapter's configured model.",
    )
    prompt_version: str = Field(
        default="v1",
        min_length=1,
        description="Prompt version recorded for observability and audit correlation.",
    )
    max_tokens: int | None = Field(
        default=None,
        ge=1,
        le=8192,
        description="Optional output token cap overriding `Settings.llm_max_tokens`.",
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature (defaults to deterministic 0.0).",
    )
    timeout_seconds: float | None = Field(
        default=None,
        gt=0.0,
        le=120.0,
        description="Optional per-call timeout override in seconds.",
    )
    metadata: dict[str, str] = Field(
        default_factory=dict,
        description="Non-sensitive correlation metadata (e.g., task name).",
    )


class LLMResponse(BaseModel):
    """Typed response returned by text/JSON generation adapters."""

    model_config = ConfigDict(frozen=True)

    text: str = Field(description="Generated completion text.")
    provider: str = Field(description="Provider that served this response.")
    model: str = Field(description="Model identifier used for generation.")
    prompt_version: str = Field(description="Prompt version associated with this call.")
    latency_ms: float = Field(ge=0.0, description="Observed end-to-end call latency in ms.")
    usage: LLMUsage = Field(default_factory=LLMUsage, description="Token usage summary.")
    is_fallback: bool = Field(
        default=False,
        description="True when served by a fallback adapter instead of the primary provider.",
    )
    finish_reason: str | None = Field(
        default=None,
        description="Optional provider completion finish reason.",
    )


class EmbeddingRequest(BaseModel):
    """Typed request payload for batch text embedding adapters."""

    model_config = ConfigDict(frozen=True)

    texts: list[str] = Field(
        min_length=1,
        description="Non-empty list of texts to embed.",
    )
    model: str | None = Field(
        default=None,
        description="Optional model override; defaults to adapter's configured model.",
    )
    dimensions: int = Field(
        default=384,
        ge=1,
        description="Required vector dimensionality aligned to `pgvector` (`OD-003`).",
    )
    timeout_seconds: float | None = Field(
        default=None,
        gt=0.0,
        le=120.0,
        description="Optional per-call timeout override in seconds.",
    )

    @field_validator("texts")
    @classmethod
    def _validate_non_empty_texts(cls, value: list[str]) -> list[str]:
        """Ensure every text item is a non-empty string."""
        if not value:
            raise ValueError("texts must contain at least one item")
        return value


class EmbeddingResponse(BaseModel):
    """Typed response returned by embedding adapters with dimension enforcement."""

    model_config = ConfigDict(frozen=True)

    embeddings: list[list[float]] = Field(description="Batch of fixed-length float vectors.")
    provider: str = Field(description="Provider that served these embeddings.")
    model: str = Field(description="Embedding model identifier.")
    dimensions: int = Field(ge=1, description="Enforced embedding vector length (`OD-003`).")
    latency_ms: float = Field(ge=0.0, description="Observed end-to-end call latency in ms.")
    usage: LLMUsage = Field(default_factory=LLMUsage, description="Token usage summary.")
    is_fallback: bool = Field(
        default=False,
        description="True when served by a fallback adapter instead of the primary provider.",
    )

    @model_validator(mode="after")
    def _validate_vector_dimensions(self) -> EmbeddingResponse:
        """Reject any vector whose length does not equal `self.dimensions`."""
        for index, vector in enumerate(self.embeddings):
            if len(vector) != self.dimensions:
                raise ValueError(
                    f"Embedding at index {index} has length {len(vector)}, "
                    f"expected {self.dimensions}."
                )
        return self


@runtime_checkable
class LLMAdapter(Protocol):
    """Port for text/JSON completion providers with bounded timeout & retries."""

    def generate_response(self, request: LLMRequest) -> LLMResponse:
        """Generate a typed `LLMResponse` from a structured `LLMRequest`.

        Inputs:
            request: Validated `LLMRequest` containing prompt, version, and caps.

        Outputs:
            `LLMResponse` with text, provider/model metadata, latency, and usage.

        Side effects:
            Concrete adapters perform outbound API or local model calls and emit
            privacy-gated structured observability logs.

        Errors:
            Raises `LLMRateLimitError`, `LLMTimeoutError`, `LLMTransientError`,
            `CircuitBreakerOpenError`, or `LLMProviderError`.
        """
        ...

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        """Generate a raw completion string using default request options.

        Inputs:
            prompt: Untrusted or redacted user/task prompt text.
            system_prompt: Optional trusted system instruction string.

        Outputs:
            Raw completion text from the provider.

        Side effects:
            Same as `generate_response()`.

        Errors:
            Same as `generate_response()`.
        """
        ...


@runtime_checkable
class EmbeddingAdapter(Protocol):
    """Port for vector embedding providers aligned to `pgvector` dimensions."""

    def embed_response(self, request: EmbeddingRequest) -> EmbeddingResponse:
        """Embed a batch of texts and return a typed `EmbeddingResponse`.

        Inputs:
            request: Validated `EmbeddingRequest` specifying `texts` and `dimensions`.

        Outputs:
            `EmbeddingResponse` whose vectors strictly match `request.dimensions`.

        Side effects:
            Concrete adapters call the configured embedding backend and emit
            privacy-gated structured observability logs.

        Errors:
            Raises `EmbeddingDimensionError`, `LLMRateLimitError`,
            `LLMTimeoutError`, `LLMTransientError`, or `CircuitBreakerOpenError`.
        """
        ...

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into fixed-length float vectors.

        Inputs:
            texts: Non-empty sequence of input strings to embed.

        Outputs:
            List of float vectors matching the adapter's configured dimensions.

        Side effects:
            Same as `embed_response()`.

        Errors:
            Same as `embed_response()`.
        """
        ...


# Backwards-compatible aliases matching early `T0.1` stubs.
LLMPort = LLMAdapter
EmbeddingPort = EmbeddingAdapter

__all__ = [
    "CircuitBreakerOpenError",
    "EmbeddingAdapter",
    "EmbeddingDimensionError",
    "EmbeddingPort",
    "EmbeddingRequest",
    "EmbeddingResponse",
    "LLMAdapter",
    "LLMPort",
    "LLMProviderError",
    "LLMRateLimitError",
    "LLMRequest",
    "LLMResponse",
    "LLMTimeoutError",
    "LLMTransientError",
    "LLMUsage",
]
