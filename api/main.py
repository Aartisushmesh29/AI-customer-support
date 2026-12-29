"""FastAPI application factory and module-level ASGI entrypoint (`T0.2`–`T0.3`).

Purpose:
    Construct the FastAPI application instance configured from
    `core.config.get_settings()`, configure structured JSON logging to `stdout`,
    register standard error envelope exception handlers, attach correlation /
    optional Redis rate-limit middleware (`OD-001`), and mount the `GET /health`
    router. Phase 1+ routers (`auth`, `tickets`, `approvals`, `admin`) will be
    registered in their target tasks.

Inputs:
    Runtime configuration from `get_settings()` and optional `rate_limiter`
    override for testing.

Outputs:
    `create_app() -> FastAPI` factory and module-level `app` ASGI object.

Side effects:
    Configures the `support_platform` structured JSON logger to write to
    `stdout`. Does not open database, Redis, or external LLM connections at
    import time.

Errors:
    Raises `pydantic.ValidationError` only if environment configuration is
    invalid.
"""

from fastapi import FastAPI

from api.errors import register_exception_handlers
from api.middleware.correlation import CorrelationIdMiddleware
from api.middleware.rate_limit import RateLimiter, build_rate_limiter
from api.routers.admin import router as admin_router
from api.routers.approvals import router as approvals_router
from api.routers.auth import router as auth_router
from api.routers.health import router as health_router
from api.routers.tickets import router as tickets_router
from core.config import get_settings
from core.logging import configure_logging
from infrastructure.security.pii_redaction import PIIRedactionService, install_log_redactor


def create_app(*, rate_limiter: RateLimiter | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance.

    Inputs:
        rate_limiter: Optional `RateLimiter` override; defaults to
            `build_rate_limiter(settings)` (`NoOpRateLimiter` when
            `REDIS_ENABLED=false`).

    Outputs:
        Configured `FastAPI` instance with correlation middleware, error
        envelope handlers, `/health` route, and Swagger UI at `/docs`.

    Side effects:
        Configures structured JSON logging to `stdout` at `settings.log_level`
        and installs the `T2.1` PII redaction hook controlled by
        `settings.pii_redaction_enabled`.

    Errors:
        Propagates `pydantic.ValidationError` on invalid environment settings.
    """
    settings = get_settings()
    configure_logging(level=settings.log_level)
    install_log_redactor(PIIRedactionService(enabled=settings.pii_redaction_enabled))

    application = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description=(
            "Backend-first modular monolith AI customer support and ticket "
            "resolution platform (local-first, zero-budget MVP)."
        ),
        debug=settings.debug,
    )
    register_exception_handlers(application)
    application.add_middleware(
        CorrelationIdMiddleware,
        rate_limiter=rate_limiter if rate_limiter is not None else build_rate_limiter(settings),
    )
    application.include_router(health_router)
    application.include_router(auth_router)
    application.include_router(tickets_router)
    application.include_router(approvals_router)
    application.include_router(admin_router)
    return application


app = create_app()
