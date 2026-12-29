"""Core shared configuration package for the modular monolith.

This package intentionally has no imports from `api`, `application`, `domain`,
or `infrastructure` so any layer can read validated configuration without
introducing circular imports.
"""

from core.config import Settings, get_settings

__all__ = ["Settings", "get_settings"]
