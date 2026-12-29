"""Shared pytest fixtures for the AI Customer Support Platform test suite.

Purpose:
    Ensure cached `Settings` state does not leak between tests.
"""

from collections.abc import Iterator

import pytest

from core.config import get_settings


@pytest.fixture(autouse=True)
def _reset_settings_cache() -> Iterator[None]:
    """Clear the cached `get_settings()` singleton before and after each test."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
