"""Healthcheck router (`T0.2`, Diagram 04).

Purpose:
    Expose `GET /health` so Docker Compose and local operators can verify API
    readiness and PostgreSQL connectivity without leaking secrets or DSNs.

Inputs:
    HTTP `GET /health` request (no authentication required).

Outputs:
    `HealthResponse` JSON payload with HTTP `200` when the database is
    reachable, or HTTP `503` when the database check fails.

Side effects:
    Executes a lightweight read-only `SELECT 1` probe against PostgreSQL.

Errors:
    Database exceptions are swallowed inside `check_database_health()` and
    mapped cleanly to HTTP `503 Service Unavailable`.
"""

from fastapi import APIRouter, Response, status

from api.schemas.common import HealthResponse
from core.config import get_settings
from infrastructure.db.session import check_database_health

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service and database healthcheck",
    responses={
        status.HTTP_200_OK: {"description": "Service and database are healthy."},
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "Database is unreachable; service is degraded.",
        },
    },
)
def health_check(response: Response) -> HealthResponse:
    """Return service metadata and PostgreSQL connectivity status.

    Inputs:
        response: FastAPI `Response` used to set HTTP `503` when degraded.

    Outputs:
        `HealthResponse` with `status="ok"`/`database="ok"` (`200`) or
        `status="degraded"`/`database="unavailable"` (`503`).

    Side effects:
        Executes a transient `SELECT 1` query via `check_database_health()`.

    Errors:
        Never exposes database credentials, hostnames, or exception traces.
    """
    settings = get_settings()
    db_ok = check_database_health()
    if not db_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        database="ok" if db_ok else "unavailable",
        app_name=settings.app_name,
        app_env=settings.app_env,
    )
