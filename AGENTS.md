# AGENTS.md — AI Customer Support & Ticket Resolution Platform

## 1. Project Context & Scope
You are working on a **backend-first, modular monolith** AI customer support platform built on a **₹0 operational budget**. Prioritize correctness, explicit contracts, auditability, and scope discipline over framework abstractions or premature cloud spend.

- **In Scope (MVP / Phases 0–6):** FastAPI + Swagger UI / REST, JWT auth with RBAC (`CUSTOMER`, `SUPPORT_AGENT`, `ADMIN`), ticket CRUD + custom state machine (`OPEN`, `TRIAGED`, `DRAFT_READY`, `PENDING_APPROVAL`, `RESOLVED`, `ESCALATED`, `MANUAL_TRIAGE`), Pydantic-validated classification with 1 retry and `MANUAL_TRIAGE` fallback, `pgvector` RAG over versioned Markdown KB docs (`is_active`, `doc_version`) with citations and `INSUFFICIENT_CONTEXT` abstention, `ADMIN`-only KB re-index endpoint, read tools (`get_order_status`, `search_kb`), HITL-gated write tools (`draft_refund`, `escalate_ticket`), approval endpoints (`POST /approvals/{id}/approve`, `/reject`), PII redaction, idempotency + optimistic locking, immutable `audit_logs` + `tool_call_logs`, basic admin SQL metrics (`GET /admin/metrics`), `pytest` guardrail suite, and GitHub Actions CI.
- **Out of Scope (Do Not Introduce Without Explicit Request):** React/Next.js frontend, multi-tenancy/billing, live email/Slack/WhatsApp webhooks, real payment gateway refunds, LLM fine-tuning, and Kubernetes.

---

## 2. Tech Stack & Boundaries
- **Runtime & API:** Python 3.11+, FastAPI, Uvicorn, Pydantic v2.
- **Persistence & Vectors:** PostgreSQL + `pgvector`, SQLAlchemy 2.x, Alembic.
- **Cache / Queue (Optional Early):** Redis (rate limiting, caching, lightweight background jobs).
- **AI Layer:** Provider-agnostic LLM & embeddings adapter (Gemini Free Tier primary, optional Ollama / Sentence-Transformers or mock fallback); thin custom Python state machine (avoid heavy agent frameworks).
- **Environment & CI:** WSL2 + Docker / Docker Compose, `pytest`, GitHub Actions, deferred AWS Free Tier (verify quotas & billing alerts before provisioning).

### Module Boundaries & Dependency Direction
Keep dependencies flowing inward toward the domain layer; never create circular imports:
- `api/` (FastAPI routers, auth dependencies, request/response schemas) → `application/` (use cases, orchestration) → `domain/` (state machine, entities, policies)
- `infrastructure/` implements ports for `db/` (SQLAlchemy + `pgvector`), `llm/` (provider adapters), `tools/` (ownership-checked runners), and `security/` (PII redaction).

---

## 3. Core Architecture & Diagrams
- **Always use Mermaid syntax** (`flowchart`, `stateDiagram-v2`, `sequenceDiagram`, `erDiagram`) for diagrams in Markdown documentation; avoid ASCII-only diagrams as primary visuals.
- Keep diagram labels, states, and endpoints synchronized with the blueprint.

```mermaid
stateDiagram-v2
    [*] --> OPEN : POST /tickets
    OPEN --> TRIAGED : classify_ok
    OPEN --> MANUAL_TRIAGE : invalid_json_or_timeout
    OPEN --> OPEN : rate_limit_429
    MANUAL_TRIAGE --> TRIAGED : agent_requeued
    MANUAL_TRIAGE --> ESCALATED : escalate_immediately
    TRIAGED --> DRAFT_READY : rag_and_tools_ok_or_insufficient_context
    TRIAGED --> ESCALATED : policy_escalation
    DRAFT_READY --> PENDING_APPROVAL : requires_hitl
    PENDING_APPROVAL --> RESOLVED : approved_and_executed
    PENDING_APPROVAL --> ESCALATED : rejected_or_escalated
    PENDING_APPROVAL --> TRIAGED : agent_edits_or_redraft
    RESOLVED --> [*]
    ESCALATED --> [*]
```