"""Smoke tests for `T0.1` package layout, imports, and Pydantic settings.

Purpose:
    Verify that every skeleton package imports cleanly with no circular imports,
    that `Settings` loads sensible local defaults, and that explicit config
    validation rejects invalid values.
"""

import importlib

import pytest
from pydantic import ValidationError

from core.config import Settings, get_settings
from domain.tool_policy import requires_hitl_approval

ALL_MODULES = [
    "core",
    "core.config",
    "domain",
    "domain.entities",
    "domain.state_machine",
    "domain.tool_policy",
    "domain.guards",
    "application",
    "application.orchestrator",
    "application.classification",
    "application.reply_drafting",
    "application.kb_ingestion",
    "application.rag_retriever",
    "infrastructure",
    "infrastructure.db",
    "infrastructure.db.session",
    "infrastructure.db.models",
    "infrastructure.db.repositories",
    "infrastructure.llm",
    "infrastructure.llm.ports",
    "infrastructure.llm.adapters",
    "infrastructure.tools",
    "infrastructure.tools.runner",
    "infrastructure.security",
    "infrastructure.security.pii_redaction",
    "api",
    "api.main",
    "api.dependencies",
    "api.routers",
    "api.routers.health",
    "api.routers.auth",
    "api.routers.tickets",
    "api.routers.approvals",
    "api.routers.admin",
    "api.schemas",
    "api.schemas.common",
    "api.schemas.auth",
    "api.schemas.tickets",
    "api.schemas.approvals",
    "api.schemas.admin",
]


@pytest.mark.parametrize("module_name", ALL_MODULES)
def test_module_imports_cleanly(module_name: str) -> None:
    """Every T0.1 module must import without errors or circular imports."""
    module = importlib.import_module(module_name)
    assert module is not None


def test_settings_defaults() -> None:
    """Settings should provide safe local-first defaults with no `.env` file."""
    settings = Settings(_env_file=None)
    assert settings.app_env == "local"
    assert settings.llm_provider == "mock"
    assert settings.pii_redaction_enabled is True
    assert settings.redis_enabled is False
    assert settings.max_steps == 5
    assert 0.0 <= settings.rag_similarity_threshold <= 1.0
    assert get_settings().app_name == settings.app_name


def test_settings_validation_rejects_invalid_overlap_and_redis() -> None:
    """Settings validators must reject invalid chunk overlap and missing Redis URL."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, rag_chunk_size=100, rag_chunk_overlap=100)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, redis_enabled=True, redis_url="")


def test_tool_risk_policy_classification() -> None:
    """Read tools must bypass HITL while write tools must be gated."""
    assert requires_hitl_approval("get_order_status") is False
    assert requires_hitl_approval("search_kb") is False
    assert requires_hitl_approval("draft_refund") is True
    assert requires_hitl_approval("escalate_ticket") is True
    with pytest.raises(KeyError):
        requires_hitl_approval("unknown_tool")
