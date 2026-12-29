"""Optional Redis-backed rate-limiter hook respecting `OD-001` (`T0.3`).

Purpose:
    Provide a clean, async rate-limiter interface wired to `Settings`
    (`redis_enabled`, `redis_url`). When `REDIS_ENABLED=false` (the default
    zero-budget baseline), returns a safe `NoOpRateLimiter` with zero network
    or memory overhead so the lean `db` + `api` Compose stack runs cleanly.

Inputs:
    `Settings` via `build_rate_limiter(settings)` and a client key (e.g.,
    client IP) passed to `check(key)`.

Outputs:
    `RateLimitDecision(allowed, retry_after_seconds, reason)`.

Side effects:
    `NoOpRateLimiter` has none. `RedisRateLimiter` lazily imports
    `redis.asyncio` and executes an atomic fixed-window increment/expire when
    enabled.

Errors:
    When `fail_open=True` (default), missing `redis` client package or
    transient Redis connection errors log a warning and allow the request so
    API availability is preserved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from core.config import Settings
from core.logging import get_logger

_logger = get_logger(__name__)

DEFAULT_RATE_LIMIT_MAX_REQUESTS = 100
DEFAULT_RATE_LIMIT_WINDOW_SECONDS = 60


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    """Result returned by a `RateLimiter.check()` evaluation."""

    allowed: bool
    retry_after_seconds: int | None = None
    reason: str | None = None


class RateLimiter(Protocol):
    """Abstract interface for request rate limiting hooks."""

    async def check(self, key: str) -> RateLimitDecision:
        """Evaluate whether a request identified by `key` is permitted."""
        ...


class NoOpRateLimiter:
    """Zero-overhead no-op limiter used when `REDIS_ENABLED=false` (`OD-001`)."""

    async def check(self, key: str) -> RateLimitDecision:
        """Always allow the request without external calls or local state.

        Inputs:
            key: Rate-limit bucket key (unused).

        Outputs:
            `RateLimitDecision(allowed=True)`.

        Side effects:
            None.

        Errors:
            None.
        """
        return RateLimitDecision(allowed=True)


class RedisRateLimiter:
    """Optional Redis fixed-window rate limiter activated via `REDIS_ENABLED=true`.

    Uses a lazy import of `redis.asyncio` so the core MVP package does not
    require Redis to be installed or running when `OD-001` keeps it disabled.
    """

    def __init__(
        self,
        redis_url: str,
        *,
        max_requests: int = DEFAULT_RATE_LIMIT_MAX_REQUESTS,
        window_seconds: int = DEFAULT_RATE_LIMIT_WINDOW_SECONDS,
        fail_open: bool = True,
    ) -> None:
        """Configure the Redis-backed limiter without opening connections.

        Inputs:
            redis_url: Redis DSN from `Settings.redis_url`.
            max_requests: Maximum permitted requests per window.
            window_seconds: Fixed window duration in seconds.
            fail_open: When `True`, allow requests if Redis is unreachable.

        Outputs:
            Initialized `RedisRateLimiter` instance.

        Side effects:
            None.

        Errors:
            None.
        """
        self._redis_url = redis_url
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._fail_open = fail_open
        self._client = None

    async def _get_client(self):
        """Lazily create the `redis.asyncio` client on first request."""
        if self._client is None:
            import redis.asyncio as redis_asyncio  # type: ignore[import-not-found]

            self._client = redis_asyncio.from_url(self._redis_url, decode_responses=True)
        return self._client

    async def check(self, key: str) -> RateLimitDecision:
        """Increment the Redis counter for `key` and decide allow vs. `429`.

        Inputs:
            key: Client or route bucket identifier.

        Outputs:
            `RateLimitDecision` allowing the request or indicating `429` with
            `retry_after_seconds`.

        Side effects:
            Calls Redis `INCR` and `EXPIRE` on `ratelimit:<key>` when reachable.

        Errors:
            Logs a warning and fails open (or closed if `fail_open=False`) when
            Redis is unavailable or the optional `redis` library is missing.
        """
        namespaced_key = f"ratelimit:{key}"
        try:
            client = await self._get_client()
            count = await client.incr(namespaced_key)
            if count == 1:
                await client.expire(namespaced_key, self._window_seconds)
            if count > self._max_requests:
                ttl = await client.ttl(namespaced_key)
                retry_after = int(ttl) if isinstance(ttl, int) and ttl > 0 else self._window_seconds
                return RateLimitDecision(
                    allowed=False,
                    retry_after_seconds=retry_after,
                    reason="rate_limit_exceeded",
                )
            return RateLimitDecision(allowed=True)
        except Exception as exc:
            _logger.warning(
                "rate_limiter_unavailable",
                extra={
                    "extra_fields": {
                        "exception_type": type(exc).__name__,
                        "fail_open": self._fail_open,
                    }
                },
            )
            if self._fail_open:
                return RateLimitDecision(allowed=True, reason="redis_fail_open")
            return RateLimitDecision(
                allowed=False,
                retry_after_seconds=self._window_seconds,
                reason="redis_unavailable",
            )


def build_rate_limiter(settings: Settings) -> RateLimiter:
    """Instantiate the appropriate rate limiter from `Settings`.

    Inputs:
        settings: Application `Settings` instance.

    Outputs:
        `NoOpRateLimiter` when `settings.redis_enabled` is `False`, otherwise
        a `RedisRateLimiter` configured with `settings.redis_url`.

    Side effects:
        None.

    Errors:
        None.
    """
    if not settings.redis_enabled or not settings.redis_url:
        return NoOpRateLimiter()
    return RedisRateLimiter(redis_url=settings.redis_url)
