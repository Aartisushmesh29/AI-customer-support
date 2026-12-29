# MVP Implementation Roadmap — AI Customer Support & Ticket Resolution Platform

Rewritten directly from the architecture blueprint in [docs/architecture](file:///home/aarti/projects/AI-customer-support-platform/docs/architecture) (Diagrams 01–15).

## Project Constraints & Ground Truth

- **Budget:** Strictly ₹0 (open-source, local-first via Linux / WSL2 + Docker Compose; free-tier APIs with local/mock fallbacks).
- **Architecture:** Backend-first modular monolith (FastAPI, Swagger UI / REST; Diagrams 01–03).
- **Stack:** Python 3.11+, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2.x, Alembic, PostgreSQL + `pgvector`, optional Redis (rate limit, cache, lightweight queue), optional Ollama / Sentence-Transformers, provider-agnostic LLM & embedding adapter (Gemini Free Tier primary), thin custom Python workflow engine/state machine, `pytest`, GitHub Actions.
- **Roles (Diagrams 01, 12):** `CUSTOMER`, `SUPPORT_AGENT`, `ADMIN`.
- **Ticket States (Diagram 06):** `OPEN`, `TRIAGED`, `DRAFT_READY`, `PENDING_APPROVAL`, `RESOLVED`, `ESCALATED`, `MANUAL_TRIAGE`.
- **Tools (Diagram 10):** Read (`get_order_status`, `search_kb`) and gated write (`draft_refund`, `escalate_ticket`).
- **Out of Scope / Deferred (Diagrams 01–02, 04):** React/Next.js frontend, multi-tenancy/billing, live email/Slack/WhatsApp webhooks, real payment gateway refunds, LLM fine-tuning, Kubernetes, AWS Free Tier deployment (requires eligibility check & budget alerts).

---

## Phase 0 — Environment, Container Stack & Modular Skeleton

**Goal:** Establish a reproducible local-first Docker Compose workspace, clean layered module boundaries, configuration, and cross-cutting API middleware before implementing domain logic.

### T0.1 — Repository Layout & Settings

- **Diagrams:** 02, 03
- **Scope:** Create the modular monolith package layout keeping dependencies flowing inward toward the domain layer:
  - `api/` — routers (`auth`, `tickets`, `approvals`, `admin` including metrics & KB re-index), auth/RBAC dependencies, request/response schemas
  - `application/` — `Triage & Draft Orchestrator` (`max_steps`, bounded retries), `Classification Service`, `Reply Drafting Service`, `KB Ingestion & Chunking Service`
  - `domain/` — `State Machine` (transition matrix + `409 Conflict`), entities, tool risk policy, `Idempotency & Optimistic Lock Guard`
  - `infrastructure/db/` — SQLAlchemy 2.x models, Alembic, repositories (`Ticket & Version Repo`, `Approval Request Repo`, `Immutable Audit Log Repo`, `Mock Orders Repo`, `pgvector Embeddings Repo`, `Admin Metrics SQL Queries`)
  - `infrastructure/llm/` — provider-agnostic LLM & embedding adapter (Gemini Free Tier / Ollama + Sentence-Transformers / mock fallback)
  - `infrastructure/tools/` — `Tool Runner` (read/gated-write executors with RBAC & ownership checks)
  - `infrastructure/security/` — `PII Redaction Service` (regex scrubber)
  - `tests/` — unit, integration, and guardrail regression suites
  Add `pyproject.toml`, `.env.example`, and Pydantic `Settings` (DB URL, JWT secret, LLM provider/fallback flags, similarity threshold, `max_steps`, prompt version, PII toggle).
- **Dependencies:** None.
- **Expected Outcome:** Clean importable Python 3.11+ package structure with zero circular imports and environment-driven configuration.

### T0.2 — Local Container Stack (`docker-compose.yml` & Healthcheck)

- **Diagrams:** 04
- **Scope:** Configure Docker Compose on Linux / WSL2 with:
  - `api` container (Python 3.11+, FastAPI, Uvicorn, Alembic)
  - `db` container (PostgreSQL with `pgvector` extension enabled + named volume `pgdata`)
  - `redis` container (optional profile/service on port `6379` for rate limiting, cache, light queue)
  - `ollama` container (optional profile/service for local LLM / embeddings)
  Add `GET /health` verifying database connectivity.
- **Dependencies:** T0.1.
- **Expected Outcome:** `docker compose up -d` starts `api` and `db` cleanly with persistent `pgdata`; `GET /health` returns DB status `ok`.

### T0.3 — Correlation Middleware, Structured JSON Logging & Error Envelope

- **Diagrams:** 02, 13, 15
- **Scope:** Implement `request_id` (`X-Correlation-ID`) middleware, standard error response envelope, request latency/status tracking, optional Redis-backed rate limiter hook, and structured JSON logger writing to `stdout` with PII redaction gate hooks.
- **Dependencies:** T0.1.
- **Expected Outcome:** Every HTTP response returns `request_id`; structured JSON logs emit correlated fields (`request_id`, `ticket_id`, latency, HTTP status) ready for PII scrubbing; OpenAPI docs (`/docs`) load cleanly.

---

## Phase 1 — Relational + Vector Schema, Repositories & Auth/RBAC

**Goal:** Implement the exact ERD schema in PostgreSQL + `pgvector`, seed realistic test data, build persistence repositories, and enforce JWT authentication and RBAC.

### T1.1 — SQLAlchemy 2.x Models & Initial Alembic Migration

- **Diagrams:** 04, 11
- **Scope:** Create SQLAlchemy 2.x models (parameterized SQL only) and Alembic migration matching Diagram 11:
  - `users` (`id`, `email` UK, `role` enum, `password_hash`, `created_at`)
  - `orders` (`order_id` PK, `customer_id` FK, `status`, `amount`, `updated_at`)
  - `tickets` (`id`, `customer_id` FK, `order_ref` FK nullable, `request_id`, `subject`, `body_redacted`, `status` enum, `version` int, `idempotency_key` UK, `created_at`, `updated_at`)
  - `ticket_classifications` (`id`, `ticket_id` FK, `category`, `urgency`, `sentiment`, `confidence_score`, `prompt_version`, `is_fallback`, `created_at`)
  - `ticket_drafts` (`id`, `ticket_id` FK, `body`, `context_flag` `OK|INSUFFICIENT_CONTEXT`, `cited_chunk_ids` jsonb, `prompt_version`, `created_at`)
  - `approval_requests` (`id`, `ticket_id` FK, `tool_name` `draft_refund|escalate_ticket`, `tool_args` jsonb, `status` `PENDING|APPROVED|REJECTED`, `approver_id` FK nullable, `idempotency_key` UK, `decision_reason`, `decided_at`)
  - `tool_call_logs` (`id`, `ticket_id` FK, `tool_name`, `input_payload` jsonb, `output_payload` jsonb, `status` `EXECUTED|GATED|DENIED|FAILED`, `created_at`)
  - `kb_documents` (`id`, `title`, `doc_version`, `is_active`, `indexed_at`)
  - `kb_chunks` (`id`, `document_id` FK, `content`, `embedding` `pgvector`, `metadata` jsonb, `is_active`, `doc_version`)
  - `audit_logs` (`id`, `ticket_id` FK, `actor_id` FK nullable, `action`, `from_status`, `to_status`, `prompt_version`, `request_id`, `details` jsonb, `created_at` — append-only)
- **Dependencies:** T0.2.
- **Expected Outcome:** `alembic upgrade head` enables `pgvector` and creates all 10 tables with PKs, FKs, unique constraints, and vector column cleanly.

### T1.2 — Idempotent Seed Script

- **Diagrams:** 01, 11, 12
- **Scope:** Write an idempotent seed script populating `CUSTOMER`, `SUPPORT_AGENT`, and `ADMIN` accounts plus mock `orders` mapped to distinct customers (for cross-user ownership testing).
- **Dependencies:** T1.1.
- **Expected Outcome:** Re-running the seed script produces deterministic test users and orders without duplicates.

### T1.3 — Persistence Repositories

- **Diagrams:** 03, 11, 13
- **Scope:** Implement repository interfaces and SQLAlchemy 2.x implementations using parameterized queries only:
  - `Ticket & Version Repo` (supports optimistic lock checks on `version` and lookup by `idempotency_key`)
  - `Approval Request Repo` (with `idempotency_key` uniqueness handling)
  - `Immutable Audit Log Repo` (append-only; no update/delete methods)
  - `Mock Orders Repo` (MVP order lookup scoped by `order_id` and `customer_id`)
  - `pgvector Embeddings Repo` (atomic version swap + `is_active=true` cosine similarity search)
  - `Admin Metrics SQL Queries` (aggregate queries for Phase 5)
  Include persistence helpers for `ticket_classifications`, `ticket_drafts`, and `tool_call_logs`.
- **Dependencies:** T1.1.
- **Expected Outcome:** All DB access is isolated behind repository interfaces; no raw SQL string interpolation exists.

### T1.4 — JWT Authentication & RBAC Guard

- **Diagrams:** 03, 12, 13
- **Scope:** Implement password hashing, token issuance endpoint (`Auth & RBAC Router`), Bearer JWT signature/expiry verification (`401 Unauthorized` on invalid/missing token), and role-checking FastAPI dependencies (`403 Forbidden` on policy violation):
  - `POST /tickets`: `role in (CUSTOMER, ADMIN)` (binds `customer_id`)
  - `GET /tickets?status=PENDING_APPROVAL`, `POST /approvals/*`: `role in (SUPPORT_AGENT, ADMIN)`
  - `GET /admin/metrics`, KB Re-index endpoint: `role == ADMIN`
- **Dependencies:** T1.1, T1.2, T1.3.
- **Expected Outcome:** Protected endpoints enforce `401` vs `403` accurately across all three roles.

---

## Phase 2 — Security Perimeter, State Machine & Ticket Intake

**Goal:** Enforce PII redaction, deterministic ticket state transitions, idempotency, optimistic locking, and ticket intake/listing endpoints.

### T2.1 — PII Redaction Service (Privacy Gate)

- **Diagrams:** 02, 03, 05, 13, 15
- **Scope:** Build regex-based PII scrubber redacting emails, phone numbers, and card digits. Wire it both before persisting `tickets.body_redacted` / calling the LLM and as the privacy gate before emitting structured JSON logs from all components (`API`, `WF`, `RAG`, `LLM`, `TR`).
- **Dependencies:** T0.3.
- **Expected Outcome:** Unit tests confirm zero raw emails, phone numbers, or card digits appear in `body_redacted`, LLM payloads, or `stdout` JSON logs.

### T2.2 — Ticket Lifecycle State Machine

- **Diagrams:** 03, 06, 13
- **Scope:** Implement the explicit `(current_state, event) -> next_state` transition matrix in `domain/`:
  - `OPEN -> TRIAGED` (valid Pydantic classification)
  - `OPEN -> MANUAL_TRIAGE` (invalid JSON after 1 retry / LLM timeout)
  - `OPEN -> OPEN` (rate limit `429`, preserve saved ticket)
  - `MANUAL_TRIAGE -> TRIAGED` (human agent triages)
  - `MANUAL_TRIAGE -> ESCALATED` (escalate immediately)
  - `TRIAGED -> DRAFT_READY` (RAG + read tools + reply drafted, or `INSUFFICIENT_CONTEXT` flagged)
  - `TRIAGED -> ESCALATED` (policy escalation triggered)
  - `DRAFT_READY -> PENDING_APPROVAL` (queued for HITL review / gated tool)
  - `PENDING_APPROVAL -> RESOLVED` (agent approves)
  - `PENDING_APPROVAL -> ESCALATED` (agent rejects / escalates)
  - `PENDING_APPROVAL -> TRIAGED` (agent edits / requests re-draft)
  Reject invalid jumps (e.g. `OPEN -> RESOLVED`) with HTTP `409 Conflict`. Append an `audit_logs` record on every valid transition.
- **Dependencies:** T1.3.
- **Expected Outcome:** Parametrized `pytest` matrix verifies every valid transition, terminal states (`RESOLVED`, `ESCALATED`), and `409 Conflict` on all illegal jumps.

### T2.3 — Idempotency & Optimistic Lock Guard

- **Diagrams:** 03, 08, 13, 14
- **Scope:** Enforce `Idempotency-Key` header deduplication on mutating endpoints (`POST /tickets`, `POST /approvals/*`) returning the prior result on duplicate requests, and enforce `version`-column optimistic locking returning HTTP `409 Conflict` on stale writes.
- **Dependencies:** T1.3, T2.2.
- **Expected Outcome:** Duplicate `Idempotency-Key` requests replay safely without double-executing side effects; concurrent/stale `version` writes return `409 Conflict`.

### T2.4 — Tickets Router (`POST /tickets`, `GET /tickets`)

- **Diagrams:** 01, 03, 05, 07, 12
- **Scope:** Implement:
  - `POST /tickets` (RBAC: `CUSTOMER` / `ADMIN`, `Idempotency-Key`, Pydantic validation, PII redaction, insert `OPEN` ticket with `version=1` & `request_id`, trigger triage workflow, return `201 Created`)
  - `GET /tickets` (filterable by `status`; customers see only their own tickets, `SUPPORT_AGENT` / `ADMIN` can query `PENDING_APPROVAL` and queue payloads with classification, cited chunks, draft, and pending tool args)
- **Dependencies:** T1.4, T2.1, T2.2, T2.3.
- **Expected Outcome:** End-to-end ticket creation and role-scoped listing work with JWT, idempotency, PII redaction, and audit logging.

---

## Phase 3 — LLM Adapter, Resilience & Classification

**Goal:** Build the provider-agnostic LLM/embedding adapter with quota-safe resilience and strict Pydantic-validated ticket classification.

### T3.1 — Provider-Agnostic LLM & Embedding Adapter

- **Diagrams:** 01, 02, 03, 04, 14, 15
- **Scope:** Define abstract LLM & embedding ports with concrete adapters (Gemini Free Tier primary + optional local Ollama / Sentence-Transformers + deterministic mock fallback for offline CI). Implement:
  - Strict token/timeout caps
  - Exponential backoff + jitter on HTTP `429` / transient timeouts
  - Circuit breaker (when open, preserve ticket as `OPEN` — zero data loss)
  - Structured observability logging (provider, token counts, latency, `429`/timeout events)
- **Dependencies:** T0.1, T0.3, T2.1.
- **Expected Outcome:** Services depend only on the adapter interface; simulated `429`/timeout triggers backoff, opens circuit breaker, and logs redacted metrics cleanly.

### T3.2 — Classification Service (Pydantic + Fallback)

- **Diagrams:** 03, 05, 06, 07, 14
- **Scope:** Classify PII-redacted ticket text (isolated as untrusted data) into strict Pydantic schema (`category`, `urgency`: `LOW|MEDIUM|HIGH|CRITICAL`, `sentiment`: `POSITIVE|NEUTRAL|NEGATIVE`, `confidence_score`). Persist results to `ticket_classifications` with `prompt_version` and `is_fallback`. Enforce max 1 retry on malformed JSON / invalid enum:
  - Valid output → transition `OPEN -> TRIAGED`
  - Failure after 1 retry or timeout → transition `OPEN -> MANUAL_TRIAGE` (`is_fallback=true`)
  - HTTP `429` / open circuit breaker → keep ticket `OPEN`
- **Dependencies:** T2.1, T2.2, T3.1.
- **Expected Outcome:** Valid JSON transitions to `TRIAGED`; malformed JSON retries once then routes to `MANUAL_TRIAGE`; `429` preserves `OPEN`.

---

## Phase 4 — Versioned RAG Pipeline & Reply Drafting

**Goal:** Ingest versioned Markdown KB docs atomically into `pgvector`, retrieve only active versions with abstention on low similarity, and generate citation-grounded draft replies.

### T4.1 — KB Ingestion, Chunking & Admin Re-index Endpoint

- **Diagrams:** 01, 03, 09, 12
- **Scope:** Build `KB Ingestion & Chunking Service` that parses versioned Markdown KB docs / anonymized resolved tickets, chunks with metadata (`doc_id`, `doc_version`, `category`, `is_active`), embeds via the adapter, and atomically deactivates prior versions (`is_active=false`) while inserting new `kb_documents` / `kb_chunks` rows. Expose an `ADMIN`-only KB re-index endpoint.
- **Dependencies:** T1.3, T1.4, T3.1.
- **Expected Outcome:** Re-ingesting policy `v3` deactivates `v2` (`is_active=false`) transactionally; non-`ADMIN` callers receive `403 Forbidden`.

### T4.2 — `pgvector` RAG Retriever with Version Filter & Abstention

- **Diagrams:** 03, 05, 07, 09, 14
- **Scope:** Implement cosine similarity search strictly filtered by `WHERE is_active = true` and matching `doc_version`. Compare top scores against the configurable similarity threshold:
  - Above threshold → return top-k snippets + chunk/source IDs
  - Below threshold → return explicit `INSUFFICIENT_CONTEXT` flag (no guessing)
  Log retrieved chunk IDs, `doc_version`, and `INSUFFICIENT_CONTEXT` events.
- **Dependencies:** T4.1.
- **Expected Outcome:** Stale/deactivated KB versions are never returned; low-similarity queries always return `INSUFFICIENT_CONTEXT`.

### T4.3 — Grounded Reply Drafting Service

- **Diagrams:** 03, 05, 07, 09
- **Scope:** Generate draft replies anchored to retrieved chunk citations (or explicit abstention/warning phrasing when `INSUFFICIENT_CONTEXT` is flagged), persist to `ticket_drafts` (`body`, `context_flag`, `cited_chunk_ids`, `prompt_version`), and transition `TRIAGED -> DRAFT_READY`.
- **Dependencies:** T2.2, T3.1, T4.2.
- **Expected Outcome:** Saved drafts always include `prompt_version`, `context_flag`, and valid `cited_chunk_ids` (when `OK`).

---

## Phase 5 — Tool Runner, Orchestrator & HITL Approval Workflow

**Goal:** Enforce least-privilege tool execution with backend ownership checks, orchestrate the full bounded agentic loop, and implement atomic HITL approval endpoints.

### T5.1 — Safe Tool Runner (Read & Gated Write Tools)

- **Diagrams:** 02, 03, 05, 07, 10, 12, 13
- **Scope:** Implement `Tool Runner` with strict Pydantic tool-call validation and tool risk policy:
  - **Read tools (`get_order_status`, `search_kb`):** Verify RBAC and ownership (`order.customer_id == ticket.customer_id`) *before* returning data to the LLM. On denial, log `DENIED` to `tool_call_logs` and audit a security event without leaking data. On success, log `EXECUTED` and return scoped data.
  - **Gated write tools (`draft_refund`, `escalate_ticket`):** *Never* execute directly during agent run. Pause execution, create `approval_requests` row (`status=PENDING`), log `GATED` in `tool_call_logs` + proposed args in `audit_logs`, and queue for HITL.
  - Enforce hard `max_steps` cap and max 1 retry on malformed tool-call JSON.
- **Dependencies:** T1.3, T1.4, T4.2.
- **Expected Outcome:** Cross-user `order_id` access is blocked and logged as `DENIED`; write tools pause safely as `PENDING` approval requests.

### T5.2 — Triage & Draft Orchestrator

- **Diagrams:** 03, 06, 07, 10, 13, 14
- **Scope:** Wire the bounded end-to-end workflow: intake → PII redaction → classification → `pgvector` RAG → tool-calling loop (`max_steps` cap, untrusted ticket text isolation) → reply drafting → `approval_requests` creation → `PENDING_APPROVAL` (or `MANUAL_TRIAGE` / `ESCALATED` / keep `OPEN` on `429`). Correlate every step with `request_id` and `ticket_id`.
- **Dependencies:** T2.1, T3.2, T4.3, T5.1.
- **Expected Outcome:** Submitting a ticket runs the complete automated triage-to-approval pipeline cleanly without exceeding `max_steps` or retry bounds.

### T5.3 — Approvals Router (HITL Endpoints)

- **Diagrams:** 01, 03, 05, 06, 08, 12, 14
- **Scope:** Implement RBAC-protected (`SUPPORT_AGENT` / `ADMIN`) endpoints requiring `Idempotency-Key` and `version`:
  - `POST /approvals/{id}/approve` — validate `PENDING_APPROVAL -> RESOLVED` via state machine (`409` on illegal jump or version mismatch), execute approved gated tool (mock refund recorded in MVP), update ticket/approval, increment `version`, and append immutable `audit_logs` entry inside one atomic transaction. Support optional edited reply text.
  - `POST /approvals/{id}/reject` — validate `PENDING_APPROVAL -> ESCALATED`, record `decision_reason`, update state, increment `version`, and append immutable `audit_logs` entry atomically.
  - Edit / request re-draft transition — validate `PENDING_APPROVAL -> TRIAGED` and re-queue for drafting.
- **Dependencies:** T2.2, T2.3, T5.1, T5.2.
- **Expected Outcome:** Approvals and rejections are atomic, idempotent, optimistically locked, and fully audited.

---

## Phase 6 — Admin Metrics, Guardrail Verification & CI

**Goal:** Expose SQL-backed operational/AI quality metrics, verify all security/resilience edge cases via automated tests, and run CI in GitHub Actions.

### T6.1 — Admin Metrics Endpoint (`GET /admin/metrics`)

- **Diagrams:** 01, 03, 05, 12, 15
- **Scope:** Implement `ADMIN`-only `GET /admin/metrics` backed by SQL queries over `tickets`, `ticket_classifications`, `ticket_drafts`, `approval_requests`, `tool_call_logs`, and `audit_logs` returning:
  - Ticket volume by status
  - Average resolution time
  - AI edit / rejection rate
  - LLM latency summary & timeout / `429` / fallback counts
  - RAG citation coverage & `INSUFFICIENT_CONTEXT` rate
- **Dependencies:** T1.3, T1.4, T5.3.
- **Expected Outcome:** `GET /admin/metrics` returns accurate aggregate JSON metrics for `ADMIN` and `403` for other roles.

### T6.2 — Comprehensive Test Suite & Guardrail Verification

- **Diagrams:** 01, 06, 07, 08, 09, 10, 12, 13, 14, 15
- **Scope:** Write `pytest` unit and integration tests covering every critical path and failure edge case:
  - Customer ticket submission journey (`POST /tickets` → `PENDING_APPROVAL`)
  - HITL approval/rejection/re-draft journeys (`POST /approvals/{id}/approve|reject`)
  - All valid state transitions and `409 Conflict` on invalid jumps / stale `version`
  - Duplicate `Idempotency-Key` replay safety (no double refund)
  - Malformed LLM JSON → 1 retry → `MANUAL_TRIAGE`
  - HTTP `429` / timeout → exponential backoff + circuit breaker → ticket kept `OPEN`
  - `max_steps` cap enforcement in tool-calling loop
  - Stale KB doc version (`is_active=false`) excluded from retrieval
  - Low similarity → `INSUFFICIENT_CONTEXT` abstention
  - Cross-user `order_id` access denied inside `Tool Runner` (`DENIED` logged)
  - Prompt injection text isolated as untrusted data; write tools always gated
  - Zero raw PII (email, phone, card digits) in DB `body_redacted`, LLM payloads, or logs
  - RBAC matrix (`401` vs `403`) across all endpoints
- **Dependencies:** T5.3, T6.1.
- **Expected Outcome:** Entire `pytest` suite passes locally against Dockerized Postgres + `pgvector` and via Swagger UI smoke tests.

### T6.3 — GitHub Actions CI Pipeline

- **Diagrams:** 01, 04
- **Scope:** Add `.github/workflows/ci.yml` running linting, Alembic migration check against a Postgres + `pgvector` service container, and the `pytest` unit/integration/guardrail regression suite on every push and PR.
- **Dependencies:** T6.2.
- **Expected Outcome:** CI passes cleanly on GitHub Actions at ₹0 cost.
