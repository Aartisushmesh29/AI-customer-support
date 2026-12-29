"""LLM and embedding infrastructure package (`T3.1`, ADR-005).

Exports the provider-agnostic ports, request/response contracts, typed error
hierarchy, resilience primitives, concrete adapters, and `Settings`-driven
factory functions.
"""

from infrastructure.llm.adapters import (
    GeminiEmbeddingAdapter,
    GeminiLLMAdapter,
    MockEmbeddingAdapter,
    MockLLMAdapter,
    OllamaLLMAdapter,
    ResilientEmbeddingAdapter,
    ResilientLLMAdapter,
    build_embedding_adapter,
    build_llm_adapter,
)
from infrastructure.llm.ports import (
    CircuitBreakerOpenError,
    EmbeddingAdapter,
    EmbeddingDimensionError,
    EmbeddingPort,
    EmbeddingRequest,
    EmbeddingResponse,
    LLMAdapter,
    LLMPort,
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
    CircuitState,
    RetryPolicy,
    execute_with_resilience,
    validate_embedding_dimensions,
)

__all__ = [
    "CircuitBreaker",
    "CircuitBreakerOpenError",
    "CircuitState",
    "EmbeddingAdapter",
    "EmbeddingDimensionError",
    "EmbeddingPort",
    "EmbeddingRequest",
    "EmbeddingResponse",
    "GeminiEmbeddingAdapter",
    "GeminiLLMAdapter",
    "LLMAdapter",
    "LLMPort",
    "LLMProviderError",
    "LLMRateLimitError",
    "LLMRequest",
    "LLMResponse",
    "LLMTimeoutError",
    "LLMTransientError",
    "LLMUsage",
    "MockEmbeddingAdapter",
    "MockLLMAdapter",
    "OllamaLLMAdapter",
    "ResilientEmbeddingAdapter",
    "ResilientLLMAdapter",
    "RetryPolicy",
    "build_embedding_adapter",
    "build_llm_adapter",
    "execute_with_resilience",
    "validate_embedding_dimensions",
]
