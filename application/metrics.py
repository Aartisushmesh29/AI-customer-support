"""Admin metrics query service (`T6.1`, Diagrams 03, 05, 12, 15).

Purpose:
    Orchestrate bounded, read-only SQL aggregate metric collection for the
    `ADMIN`-only `GET /admin/metrics` endpoint, enrich telemetry with pinned
    `OD-003` model/embedding configuration metadata (`gemini-3.5-flash-lite`,
    `gemini-embedding-2`, `384` dims), validate query time windows, and emit
    PII-redacted structured JSON logs correlated by `request_id`.

Inputs:
    `AdminMetricsRepoProtocol` (or SQLAlchemy `Session` via `from_session`),
    optional `Settings`, optional `PIIRedactor`, and optional filter bounds
    (`since`, `until`, `prompt_version`, `doc_version`).

Outputs:
    Structured JSON-serializable metrics dictionary with `request_id`,
    `generated_at`, `filters`, `tickets_by_status`, `resolution`, `approvals`,
    `classifications`, `llm_telemetry`, `tool_calls`, and `rag_coverage`.

Side effects:
    Emits one PII-redacted structured JSON log event (`admin_metrics_queried`)
    to `stdout` via `core.logging`. Performs zero database mutations.

Errors:
    Raises `ValueError` when `since > until` or filter strings are blank after
    trimming.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from core.config import Settings, get_settings
from core.logging import get_logger
from domain.privacy import PIIRedactor
from infrastructure.db.repositories import AdminMetricsRepoProtocol, AdminMetricsRepository
from infrastructure.security.pii_redaction import PIIRedactionService

_logger = get_logger("application.metrics")


def _normalize_utc(value: datetime | None) -> datetime | None:
    """Ensure filter timestamps carry explicit UTC timezone info."""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _normalize_optional_label(value: str | None, field_name: str) -> str | None:
    """Trim optional string filters and reject whitespace-only values."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be blank.")
    return stripped


class AdminMetricsService:
    """Read-only application service computing SQL-backed admin metrics."""

    def __init__(
        self,
        *,
        metrics_repo: AdminMetricsRepoProtocol,
        settings: Settings | None = None,
        pii_redactor: PIIRedactor | None = None,
    ) -> None:
        """Initialize the service with repository, settings, and redactor ports.

        Inputs:
            metrics_repo: Repository implementing `AdminMetricsRepoProtocol`.
            settings: Optional `Settings` override (defaults to `get_settings()`).
            pii_redactor: Optional `PIIRedactor` override for log hygiene.

        Outputs:
            Configured `AdminMetricsService`.

        Side effects:
            None.

        Errors:
            None.
        """
        self._repo = metrics_repo
        self._settings = settings if settings is not None else get_settings()
        self._pii_redactor = (
            pii_redactor
            if pii_redactor is not None
            else PIIRedactionService(enabled=self._settings.pii_redaction_enabled)
        )

    @classmethod
    def from_session(
        cls,
        session: Session,
        *,
        settings: Settings | None = None,
        pii_redactor: PIIRedactor | None = None,
    ) -> AdminMetricsService:
        """Construct `AdminMetricsService` backed by a SQLAlchemy `Session`."""
        return cls(
            metrics_repo=AdminMetricsRepository(session),
            settings=settings,
            pii_redactor=pii_redactor,
        )

    def _active_llm_model(self) -> str:
        """Return pinned LLM model name for the configured provider (`OD-003`)."""
        provider = self._settings.llm_provider
        if provider == "ollama":
            return self._settings.llm_local_model
        if provider == "mock":
            return self._settings.llm_mock_model
        return self._settings.llm_model

    def _active_embedding_model(self) -> str:
        """Return pinned embedding model name for the configured provider (`OD-003`)."""
        provider = self._settings.embedding_provider
        if provider in ("ollama", "sentence_transformers"):
            return self._settings.embedding_local_model
        if provider == "mock":
            return self._settings.embedding_mock_model
        return self._settings.embedding_model

    def get_metrics(
        self,
        *,
        request_id: str,
        actor_id: uuid.UUID | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        prompt_version: str | None = None,
        doc_version: str | None = None,
    ) -> dict[str, Any]:
        """Compute filtered SQL metrics enriched with pinned `OD-003` metadata.

        Inputs:
            request_id: Correlation ID propagated from `X-Correlation-ID`.
            actor_id: Optional authenticated `ADMIN` UUID for audit telemetry.
            since: Optional inclusive start timestamp (`UTC`).
            until: Optional inclusive end timestamp (`UTC`).
            prompt_version: Optional prompt version filter.
            doc_version: Optional KB doc version filter.

        Outputs:
            Dictionary matching `api.schemas.admin.AdminMetricsResponse`.

        Side effects:
            Emits one PII-redacted structured JSON log entry via `core.logging`.

        Errors:
            Raises `ValueError` if `since > until` or string filters are blank.
        """
        since_utc = _normalize_utc(since)
        until_utc = _normalize_utc(until)
        if since_utc is not None and until_utc is not None and since_utc > until_utc:
            raise ValueError("`since` must be less than or equal to `until`.")

        clean_prompt_version = _normalize_optional_label(prompt_version, "prompt_version")
        clean_doc_version = _normalize_optional_label(doc_version, "doc_version")

        raw = self._repo.get_full_metrics(
            since=since_utc,
            until=until_utc,
            prompt_version=clean_prompt_version,
            doc_version=clean_doc_version,
        )

        llm_telemetry = {
            "llm_provider": self._settings.llm_provider,
            "llm_model": self._active_llm_model(),
            "embedding_provider": self._settings.embedding_provider,
            "embedding_model": self._active_embedding_model(),
            "embedding_dimensions": self._settings.embedding_dimensions,
            **raw["llm_telemetry"],
        }

        safe_prompt_label = (
            self._pii_redactor.redact(clean_prompt_version)
            if clean_prompt_version is not None
            else None
        )
        safe_doc_label = (
            self._pii_redactor.redact(clean_doc_version)
            if clean_doc_version is not None
            else None
        )

        _logger.info(
            "admin_metrics_queried",
            extra={
                "request_id": request_id,
                "actor_id": str(actor_id) if actor_id is not None else None,
                "filter_since": since_utc.isoformat() if since_utc is not None else None,
                "filter_until": until_utc.isoformat() if until_utc is not None else None,
                "filter_prompt_version": safe_prompt_label,
                "filter_doc_version": safe_doc_label,
                "total_tickets": int(raw["resolution"]["total_tickets"]),
            },
        )

        return {
            "request_id": request_id,
            "generated_at": datetime.now(UTC),
            "filters": {
                "since": since_utc,
                "until": until_utc,
                "prompt_version": clean_prompt_version,
                "doc_version": clean_doc_version,
            },
            "tickets_by_status": raw["tickets_by_status"],
            "resolution": raw["resolution"],
            "approvals": raw["approvals"],
            "classifications": raw["classifications"],
            "llm_telemetry": llm_telemetry,
            "tool_calls": raw["tool_calls"],
            "rag_coverage": raw["rag_coverage"],
        }


__all__ = ["AdminMetricsService"]
