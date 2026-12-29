"""Unit tests for `T3.1` provider-agnostic LLM & embedding adapters and resilience.

Purpose:
    Verify adapter ports/contracts, `OD-003` model and 384-dim vector
    defaults, bounded retries with exponential backoff + jitter on HTTP `429`
    and transient failures, circuit-breaker state transitions and fallback,
    offline mock factories, and zero raw PII/secret leakage in outbound
    payloads and structured JSON logs.
"""

from __future__ import annotations

import json
import logging

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from core.config import Settings
from core.logging import StructuredJsonFormatter, register_log_redactor
from infrastructure.llm import (
    CircuitBreaker,
    CircuitBreakerOpenError,
    CircuitState,
    EmbeddingAdapter,
    EmbeddingDimensionError,
    EmbeddingRequest,
    EmbeddingResponse,
    GeminiEmbeddingAdapter,
    GeminiLLMAdapter,
    LLMAdapter,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    MockEmbeddingAdapter,
    MockLLMAdapter,
    OllamaLLMAdapter,
    ResilientEmbeddingAdapter,
    ResilientLLMAdapter,
    RetryPolicy,
    build_embedding_adapter,
    build_llm_adapter,
)
from infrastructure.security.pii_redaction import PIIRedactionService


def _capture_llm_logs() -> tuple[logging.Logger, list[str]]:
    """Attach an in-memory JSON formatter handler to `support_platform.infrastructure.llm`."""
    logger = logging.getLogger("support_platform.infrastructure.llm")
    records: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(self.format(record))

    handler = _ListHandler()
    handler.setFormatter(StructuredJsonFormatter())
    logger.handlers = [handler]
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    return logger, records


def test_mock_llm_adapter_contract_and_pii_redaction() -> None:
    """MockLLMAdapter conforms to LLMAdapter, redacts PII, and returns usage."""
    captured_prompt: list[str] = []

    def _responder(req: LLMRequest) -> str:
        captured_prompt.append(req.prompt)
        return '{"category":"billing","urgency":"HIGH"}'

    adapter = MockLLMAdapter(
        response_fn=_responder,
        redactor=PIIRedactionService(enabled=True),
        settings=Settings(_env_file=None),
    )
    assert isinstance(adapter, LLMAdapter)

    raw_email = "alice.smith@example.com"
    raw_phone = "+91 98765 43210"
    raw_card = "4111-2222-3333-4444"
    request = LLMRequest(
        prompt=f"Email {raw_email}, phone {raw_phone}, card {raw_card}.",
        prompt_version="v2",
    )
    response = adapter.generate_response(request)

    assert response.provider == "mock"
    assert response.model == "gemini-3.5-flash-lite"
    assert response.prompt_version == "v2"
    assert response.latency_ms >= 0.0
    assert response.usage.total_tokens == (
        response.usage.prompt_tokens + response.usage.completion_tokens
    )
    assert response.is_fallback is False
    assert raw_email not in captured_prompt[0]
    assert raw_phone not in captured_prompt[0]
    assert raw_card not in captured_prompt[0]


def test_mock_embedding_adapter_384_dimensions_and_determinism() -> None:
    """MockEmbeddingAdapter returns reproducible L2-normalized 384-dim vectors."""
    adapter = MockEmbeddingAdapter(settings=Settings(_env_file=None))
    assert isinstance(adapter, EmbeddingAdapter)

    resp_a = adapter.embed_response(EmbeddingRequest(texts=["refund policy v3"], dimensions=384))
    resp_b = adapter.embed_response(EmbeddingRequest(texts=["refund policy v3"], dimensions=384))

    assert resp_a.provider == "mock"
    assert resp_a.model == "gemini-embedding-2"
    assert resp_a.dimensions == 384
    assert len(resp_a.embeddings) == 1
    assert len(resp_a.embeddings[0]) == 384
    assert resp_a.embeddings[0] == resp_b.embeddings[0]


def test_embedding_response_rejects_dimension_mismatch() -> None:
    """EmbeddingResponse validator rejects vectors with wrong length."""
    with pytest.raises(ValidationError, match="expected 384"):
        EmbeddingResponse(
            embeddings=[[0.1, 0.2, 0.3]],
            provider="gemini",
            model="gemini-embedding-2",
            dimensions=384,
            latency_ms=1.0,
        )


def test_gemini_embedding_adapter_validates_dimensions_and_redacts() -> None:
    """GeminiEmbeddingAdapter succeeds on 384 dims and rejects mismatched dims."""
    seen_bodies: list[dict] = []
    seen_headers: list[dict] = []

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(request.content.decode("utf-8")))
        seen_headers.append(dict(request.headers))
        return httpx.Response(
            200,
            json={"embeddings": [{"values": [0.01] * 384}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(_ok_handler))
    adapter = GeminiEmbeddingAdapter(
        api_key="super-secret-gemini-key-123",
        http_client=client,
        redactor=PIIRedactionService(enabled=True),
        settings=Settings(_env_file=None),
    )
    response = adapter.embed_response(
        EmbeddingRequest(texts=["Contact bob@example.com for order"], dimensions=384)
    )
    assert response.dimensions == 384
    assert len(response.embeddings[0]) == 384
    assert "bob@example.com" not in json.dumps(seen_bodies[0])
    assert seen_headers[0]["x-goog-api-key"] == "super-secret-gemini-key-123"
    assert "super-secret-gemini-key-123" not in json.dumps(seen_bodies[0])

    # Now return wrong dimension (128 instead of 384) -> must raise EmbeddingDimensionError.
    bad_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, json={"embeddings": [{"values": [0.5] * 128}]})
        )
    )
    bad_adapter = GeminiEmbeddingAdapter(
        api_key="super-secret-gemini-key-123",
        http_client=bad_client,
        settings=Settings(_env_file=None),
    )
    with pytest.raises(EmbeddingDimensionError) as exc_info:
        bad_adapter.embed(["test"])
    assert exc_info.value.expected_dimensions == 384
    assert exc_info.value.actual_dimensions == 128


def test_gemini_llm_retries_on_429_and_503_with_backoff_and_jitter() -> None:
    """Adapter retries bounded times on 429/503 using exponential backoff + jitter."""
    attempts = 0
    sleep_delays: list[float] = []

    def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "1.0"}, text="rate limited")
        if attempts == 2:
            return httpx.Response(503, text="service unavailable")
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "recovered response"}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 12,
                    "candidatesTokenCount": 4,
                    "totalTokenCount": 16,
                },
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    adapter = GeminiLLMAdapter(
        api_key="test-key",
        http_client=client,
        retry_policy=RetryPolicy(
            max_retries=2,
            base_delay_seconds=0.5,
            max_delay_seconds=4.0,
            jitter_ratio=0.25,
        ),
        sleep_fn=sleep_delays.append,
        settings=Settings(_env_file=None),
    )

    response = adapter.generate_response(LLMRequest(prompt="hello", prompt_version="v1"))
    assert response.text == "recovered response"
    assert response.usage.total_tokens == 16
    assert attempts == 3
    assert len(sleep_delays) == 2
    assert all(0.0 < delay <= 4.0 for delay in sleep_delays)


def test_gemini_llm_timeout_exhausts_retries_and_opens_circuit_breaker() -> None:
    """Repeated timeouts open the circuit breaker and short-circuit subsequent calls."""
    now = 100.0

    def _clock() -> float:
        return now

    breaker = CircuitBreaker(failure_threshold=2, cooldown_seconds=30.0, clock=_clock)
    call_count = 0

    def _timeout_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        raise httpx.ReadTimeout("timed out")

    client = httpx.Client(transport=httpx.MockTransport(_timeout_handler))
    adapter = GeminiLLMAdapter(
        api_key="test-key",
        http_client=client,
        retry_policy=RetryPolicy(max_retries=1, base_delay_seconds=0.0, max_delay_seconds=0.0),
        circuit_breaker=breaker,
        sleep_fn=lambda _d: None,
        settings=Settings(_env_file=None),
    )

    with pytest.raises(LLMTimeoutError):
        adapter.generate("first")
    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 1

    with pytest.raises(LLMTimeoutError):
        adapter.generate("second")
    assert breaker.state == CircuitState.OPEN
    assert call_count == 4  # 2 calls * (1 initial + 1 retry)

    # Next call must fail fast without hitting HTTP transport.
    with pytest.raises(CircuitBreakerOpenError):
        adapter.generate("third")
    assert call_count == 4

    # Advance past cooldown -> HALF_OPEN probe allowed.
    now += 31.0
    assert breaker.state == CircuitState.HALF_OPEN
    assert breaker.allow_request() is True
    assert breaker.allow_request() is False  # only one probe at a time
    breaker.record_failure()
    assert breaker.state == CircuitState.OPEN

    # Cooldown again + success closes breaker.
    now += 31.0
    assert breaker.allow_request() is True
    breaker.record_success()
    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 0


def test_resilient_adapters_fallback_on_open_circuit_and_rate_limit() -> None:
    """Resilient wrappers fall back cleanly to mock when primary raises retryable/open error."""

    class _FailingPrimaryLLM:
        def generate_response(self, request: LLMRequest) -> LLMResponse:
            raise LLMRateLimitError(
                "429 quota exceeded",
                provider="gemini",
                model=request.model or "gemini-3.5-flash-lite",
            )

        def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
            raise LLMRateLimitError("429 quota exceeded", provider="gemini")

    wrapped_llm = ResilientLLMAdapter(
        _FailingPrimaryLLM(),
        fallback=MockLLMAdapter(settings=Settings(_env_file=None), is_fallback=True),
    )
    resp = wrapped_llm.generate_response(LLMRequest(prompt="test"))
    assert resp.is_fallback is True
    assert resp.provider == "mock"

    class _FailingPrimaryEmb:
        def embed_response(self, request: EmbeddingRequest) -> EmbeddingResponse:
            raise CircuitBreakerOpenError("open", provider="gemini", model="gemini-embedding-2")

        def embed(self, texts: list[str]) -> list[list[float]]:
            raise CircuitBreakerOpenError("open", provider="gemini", model="gemini-embedding-2")

    wrapped_emb = ResilientEmbeddingAdapter(
        _FailingPrimaryEmb(),
        fallback=MockEmbeddingAdapter(settings=Settings(_env_file=None), is_fallback=True),
        dimensions=384,
    )
    emb_resp = wrapped_emb.embed_response(EmbeddingRequest(texts=["hello"], dimensions=384))
    assert emb_resp.is_fallback is True
    assert len(emb_resp.embeddings[0]) == 384


def test_ollama_adapter_redacts_and_returns_response() -> None:
    """OllamaLLMAdapter redacts PII before sending to local `/api/generate`."""
    captured: list[dict] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "response": "ollama ok",
                "done": True,
                "prompt_eval_count": 7,
                "eval_count": 3,
            },
        )

    adapter = OllamaLLMAdapter(
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
        redactor=PIIRedactionService(enabled=True),
        settings=Settings(_env_file=None),
    )
    response = adapter.generate_response(
        LLMRequest(prompt="Call me at 9876543210 or mail user@domain.com")
    )
    assert response.provider == "ollama"
    assert response.text == "ollama ok"
    assert response.usage.total_tokens == 10
    assert "9876543210" not in captured[0]["prompt"]
    assert "user@domain.com" not in captured[0]["prompt"]


def test_factory_missing_gemini_key_falls_back_to_mock() -> None:
    """Factories fall back to deterministic mocks when GEMINI_API_KEY is missing."""
    settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        embedding_provider="gemini",
        gemini_api_key=None,
    )
    llm = build_llm_adapter(settings=settings, enable_fallback=True)
    emb = build_embedding_adapter(settings=settings, enable_fallback=True)

    llm_resp = llm.generate_response(LLMRequest(prompt="offline check"))
    emb_resp = emb.embed_response(EmbeddingRequest(texts=["offline check"], dimensions=384))
    assert llm_resp.provider == "mock"
    assert llm_resp.is_fallback is True
    assert emb_resp.provider == "mock"
    assert len(emb_resp.embeddings[0]) == 384

    # Strict mode without fallback must raise ValueError when API key is missing.
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        build_llm_adapter(settings=settings, enable_fallback=False)

    # Configured key builds resilient Gemini wrapper.
    keyed_settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        gemini_api_key=SecretStr("configured-key"),
    )
    keyed_llm = build_llm_adapter(settings=keyed_settings, enable_fallback=True)
    assert isinstance(keyed_llm, ResilientLLMAdapter)


def test_structured_logs_never_leak_raw_pii_or_secrets() -> None:
    """Structured JSON logs emitted by adapters never contain raw PII or API keys."""
    logger, records = _capture_llm_logs()
    redactor = PIIRedactionService(enabled=True)
    register_log_redactor(redactor.redact)
    secret = "AIzaSySecretApiKeyDoNotLog999"
    email = "victim@example.org"
    phone = "+91 99887 76655"
    card = "4532 0151 1283 0366"

    def _error_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            text=f"Quota exceeded for {email} phone {phone} card {card}",
        )

    adapter = GeminiLLMAdapter(
        api_key=secret,
        http_client=httpx.Client(transport=httpx.MockTransport(_error_handler)),
        retry_policy=RetryPolicy(max_retries=1, base_delay_seconds=0.0, max_delay_seconds=0.0),
        redactor=redactor,
        sleep_fn=lambda _d: None,
        settings=Settings(_env_file=None),
    )

    try:
        with pytest.raises(LLMRateLimitError):
            adapter.generate(f"User {email}, {phone}, {card}")
    finally:
        logger.handlers.clear()
        register_log_redactor(None)

    combined = "\n".join(records)
    assert combined
    assert email not in combined
    assert phone not in combined
    assert card not in combined
    assert secret not in combined


def test_settings_rejects_invalid_retry_delay_bounds() -> None:
    """Settings validator rejects max backoff delay smaller than base delay."""
    with pytest.raises(ValidationError, match="llm_retry_max_delay_seconds"):
        Settings(
            _env_file=None,
            llm_retry_base_delay_seconds=2.0,
            llm_retry_max_delay_seconds=1.0,
        )
