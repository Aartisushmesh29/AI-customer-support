"""Application layer package for use-case orchestration and AI workflows.

Dependencies flow inward toward `domain/` and `core/`. Concrete persistence,
LLM, tool, and security adapters are injected via protocols/ports.
"""
