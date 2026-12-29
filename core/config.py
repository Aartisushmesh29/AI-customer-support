"""Environment-driven application settings powered by Pydantic v2.

Purpose:
    Centralize typed configuration loaded from environment variables and an
    optional local `.env` file with explicit validation, pinned `OD-003` model
    and vector defaults, and documented provisional defaults for remaining open
    decisions (`OD-001`, `OD-007`, `OD-008`, `OD-009`).

Inputs:
    Process environment variables and/or a `.env` file in the working directory.

Outputs:
    A validated `Settings` instance via `get_settings()`.

Side effects:
    `get_settings()` caches the constructed `Settings` instance in memory via
    `functools.lru_cache`.

Errors:
    Raises `pydantic.ValidationError` when environment variables violate type
    or range constraints.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration for the AI Customer Support Platform."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application ---
    app_name: str = Field(
        default="ai-customer-support-platform",
        description="Service identifier used in OpenAPI metadata and structured logs.",
    )
    app_env: Literal["local", "test", "staging", "production"] = Field(
        default="local",
        description="Runtime environment label.",
    )
    debug: bool = Field(
        default=False,
        description="Enable debug mode (never enable in production).",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Root structured log level.",
    )

    # --- Persistence (PostgreSQL + pgvector) ---
    database_url: str = Field(
        default="postgresql+psycopg://postgres:postgres@localhost:5432/support_platform",
        description="SQLAlchemy 2.x PostgreSQL connection string.",
    )

    # --- Redis (Optional) — OD-001 ---
    redis_enabled: bool = Field(
        default=False,
        description="Provisional (OD-001): toggle Redis rate limiting, cache, or light queue.",
    )
    redis_url: str | None = Field(
        default="redis://localhost:6379/0",
        description="Optional Redis connection URL when `redis_enabled=True`.",
    )

    # --- Auth / JWT ---
    jwt_secret_key: SecretStr = Field(
        default=SecretStr("change-me-in-local-env-minimum-32-chars"),
        description="Symmetric signing secret for local/MVP JWT tokens.",
    )
    jwt_algorithm: str = Field(
        default="HS256",
        description="JWT signing algorithm.",
    )
    jwt_access_token_expire_minutes: int = Field(
        default=60,
        ge=1,
        le=1440,
        description="Access token lifetime in minutes.",
    )

    # --- LLM & Embeddings — OD-003 (Pinned) ---
    llm_provider: Literal["gemini", "ollama", "mock"] = Field(
        default="mock",
        description="Primary LLM backend; local/CI default is `mock` (OD-003).",
    )
    llm_model: str = Field(
        default="gemini-3.5-flash-lite",
        description="Pinned primary LLM model identifier (OD-003).",
    )
    llm_local_model: str = Field(
        default="gemini-3.5-flash-lite",
        description="Pinned local LLM model identifier (OD-003).",
    )
    llm_mock_model: str = Field(
        default="gemini-3.5-flash-lite",
        description="Pinned mock LLM model identifier for offline tests/CI (OD-003).",
    )
    llm_fallback_provider: Literal["gemini", "ollama", "mock"] = Field(
        default="mock",
        description="Fallback LLM backend used when primary is unavailable.",
    )
    gemini_api_key: SecretStr | None = Field(
        default=None,
        description="Optional Gemini Free Tier API key (not required for mock/ollama).",
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Base URL for optional local Ollama service.",
    )
    embedding_provider: Literal["gemini", "ollama", "sentence_transformers", "mock"] = Field(
        default="mock",
        description="Embedding backend; local/CI default is `mock` (OD-003).",
    )
    embedding_model: str = Field(
        default="gemini-embedding-2",
        description="Pinned primary embedding model identifier (OD-003).",
    )
    embedding_local_model: str = Field(
        default="gemini-embedding-2",
        description="Pinned local embedding model identifier (OD-003).",
    )
    embedding_mock_model: str = Field(
        default="gemini-embedding-2",
        description="Pinned mock embedding model identifier for offline tests/CI (OD-003).",
    )
    embedding_dimensions: int = Field(
        default=384,
        ge=1,
        description=(
            "Pinned pgvector column dimension (OD-003). `gemini-embedding-2` supports "
            "flexible output dimensions in 128-3072 (768/1536/3072 recommended); 384 is "
            "an explicit project choice requiring consistent embedding truncation/config."
        ),
    )

    # --- Resilience & Guardrails — OD-008 ---
    llm_timeout_seconds: float = Field(
        default=15.0,
        gt=0,
        le=120.0,
        description="Provisional (OD-008): HTTP timeout per LLM/embedding request.",
    )
    llm_max_tokens: int = Field(
        default=1024,
        ge=64,
        le=8192,
        description="Provisional (OD-008): max output tokens per completion.",
    )
    llm_max_retries: int = Field(
        default=1,
        ge=0,
        le=5,
        description="Bounded retry count for malformed LLM/tool JSON before fallback.",
    )
    llm_http_max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description=(
            "OD-008: bounded retry count for HTTP 429 / transient network or 5xx "
            "provider errors in the LLM/embedding adapter."
        ),
    )
    llm_retry_base_delay_seconds: float = Field(
        default=0.25,
        ge=0.0,
        le=30.0,
        description="OD-008: base delay (seconds) for exponential backoff on transient errors.",
    )
    llm_retry_max_delay_seconds: float = Field(
        default=4.0,
        ge=0.0,
        le=60.0,
        description="OD-008: maximum delay cap (seconds) for exponential backoff.",
    )
    llm_retry_jitter_ratio: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="OD-008: proportional jitter ratio applied to exponential backoff delays.",
    )
    circuit_breaker_failure_threshold: int = Field(
        default=3,
        ge=1,
        description="Provisional (OD-008): consecutive failures before opening circuit breaker.",
    )
    circuit_breaker_cooldown_seconds: int = Field(
        default=30,
        ge=1,
        description="Provisional (OD-008): cooldown duration while circuit breaker stays open.",
    )
    max_steps: int = Field(
        default=5,
        ge=1,
        le=20,
        description="OD-008 (Pinned): hard step cap for bounded tool-calling loop.",
    )

    # --- RAG Pipeline — OD-007 ---
    rag_chunk_size: int = Field(
        default=500,
        ge=50,
        description="Provisional (OD-007): target character/token size per KB chunk.",
    )
    rag_chunk_overlap: int = Field(
        default=50,
        ge=0,
        description="Provisional (OD-007): overlap between adjacent KB chunks.",
    )
    rag_top_k: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Provisional (OD-007): maximum active KB chunks retrieved per query.",
    )
    rag_similarity_threshold: float = Field(
        default=0.72,
        ge=0.0,
        le=1.0,
        description=(
            "Provisional (OD-007): minimum cosine similarity required before returning "
            "`INSUFFICIENT_CONTEXT`."
        ),
    )

    # --- Prompting, Privacy & Execution — OD-009 ---
    prompt_version: str = Field(
        default="v1",
        min_length=1,
        description="Prompt version recorded in classifications, drafts, and audit logs.",
    )
    pii_redaction_enabled: bool = Field(
        default=True,
        description="Toggle regex PII redaction gate before persistence, LLM calls, and logs.",
    )
    triage_execution_mode: Literal["sync", "fastapi_background", "redis_queue"] = Field(
        default="sync",
        description="Provisional (OD-009): execution strategy after `POST /tickets`.",
    )

    @field_validator("rag_chunk_overlap")
    @classmethod
    def _validate_overlap_smaller_than_chunk(cls, value: int, info) -> int:
        """Ensure chunk overlap is strictly smaller than `rag_chunk_size`."""
        chunk_size = info.data.get("rag_chunk_size")
        if chunk_size is not None and value >= chunk_size:
            raise ValueError("rag_chunk_overlap must be smaller than rag_chunk_size")
        return value

    @field_validator("llm_retry_max_delay_seconds")
    @classmethod
    def _validate_retry_delay_bounds(cls, value: float, info) -> float:
        """Ensure max backoff delay is not smaller than base backoff delay."""
        base_delay = info.data.get("llm_retry_base_delay_seconds")
        if base_delay is not None and value < base_delay:
            raise ValueError(
                "llm_retry_max_delay_seconds must be >= llm_retry_base_delay_seconds"
            )
        return value

    @field_validator("redis_url")
    @classmethod
    def _validate_redis_url_when_enabled(cls, value: str | None, info) -> str | None:
        """Require a non-empty `redis_url` when `redis_enabled` is true."""
        if info.data.get("redis_enabled") and not value:
            raise ValueError("redis_url must be set when redis_enabled is True")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached singleton `Settings` instance.

    Inputs:
        None. Reads configuration from environment variables and `.env`.

    Outputs:
        Validated `Settings` object.

    Side effects:
        Caches the result in process memory; tests can call
        `get_settings.cache_clear()` after mutating environment variables.

    Errors:
        Propagates `pydantic.ValidationError` on invalid configuration.
    """
    return Settings()
