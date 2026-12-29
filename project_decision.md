# Project Decisions (ADR Log) — AI Customer Support & Ticket Resolution Platform

This file records the architectural and technical decisions locked in across [AGENTS.md](file:///home/aarti/projects/AI-customer-support-platform/AGENTS.md), [task.md](file:///home/aarti/projects/AI-customer-support-platform/task.md), and the architecture diagrams in [docs/architecture](file:///home/aarti/projects/AI-customer-support-platform/docs/architecture) (`01`–`15`). Items that are optional, deferred, or still require numeric defaults are tracked under **Open / Pending Decisions**.

---

## Accepted Architectural Decision Records

### ADR-001 — ₹0 Zero-Budget, Local-First Development

- **ID:** `ADR-001`
- **Status:** Accepted
- **Decision:** Develop and run the MVP on a strictly **₹0 operational budget**, local-first inside **Linux via WSL2** using **Docker / Docker Compose**, open-source tooling, and free-tier APIs only with explicit quota/retry caps. Defer **AWS Free Tier** deployment until account eligibility, free-tier expiration, and AWS Budget billing alerts are verified.
- **Context / Reasoning:** Matches production Linux containers, avoids Windows path/tooling friction, eliminates upfront cloud and SaaS costs, and prevents accidental overage charges while proving out core backend and AI engineering requirements.
- **Trade-offs / Consequences:**
  - _Pros:_ Zero recurring cost, reproducible local stack (`api`, `db`, optional `redis`, optional `ollama`), predictable development environment.
  - _Cons:_ No live cloud hosting, managed observability, or production webhooks during MVP; free-tier hosted APIs impose strict rate limits (`429`) and quotas that require fallback handling.

---

### ADR-002 — Backend-First Modular Monolith (Swagger UI / REST Only for MVP)

- **ID:** `ADR-002`
- **Status:** Accepted
- **Decision:** Build a **single-tenant, backend-first modular monolith** using **Python 3.11+**, **FastAPI**, **Uvicorn**, and **Pydantic v2**, with **Swagger UI (`/docs`) / REST** as the MVP interface. Enforce inward-flowing module boundaries with zero circular imports:
  - `api/` (routers for `auth`, `tickets`, `approvals`, `admin` metrics & KB re-index, auth/RBAC dependencies, request/response schemas) → `application/` (orchestrator, classification, reply drafting, KB ingestion) → `domain/` (state machine, tool risk policy, idempotency/optimistic lock guard, entities)
  - `infrastructure/` implements ports for `db/` (SQLAlchemy 2.x + `pgvector`), `llm/` (provider adapters), `tools/` (ownership-checked runners), and `security/` (PII redaction).
  Any React/Next.js or other frontend dashboard is **out of scope / deferred** post-MVP (`OD-010` resolved).
- **Context / Reasoning:** Keeps operational complexity low for a solo/₹0 project while demonstrating production-grade boundaries, async-first typed APIs, native OpenAPI contracts, and maintainability without premature microservices or frontend investment.
- **Trade-offs / Consequences:**
  - _Pros:_ Fast iteration, simple local debugging, strict module boundaries aligned across `AGENTS.md`, `task.md`, and Diagram 03, single deployable unit, zero inter-service network overhead.
  - _Cons:_ No browser dashboard UI in MVP; interaction and smoke testing happen through Swagger UI, REST clients, and automated `pytest` suites.

---

### ADR-003 — PostgreSQL + `pgvector` via SQLAlchemy 2.x + Alembic

- **ID:** `ADR-003`
- **Status:** Accepted
- **Decision:** Use **PostgreSQL** with the **`pgvector`** extension (persistent `pgdata` named volume) as the single transactional database for relational domain data, RBAC metadata, mock orders, approval requests, immutable audit logs, tool call logs, and KB embeddings. Access it exclusively through **SQLAlchemy 2.x** (parameterized SQL only) and manage schema changes via **Alembic** migrations following the **10-table ERD** in Diagram 11 (`users`, `orders`, `tickets`, `ticket_classifications`, `ticket_drafts`, `approval_requests`, `tool_call_logs`, `kb_documents`, `kb_chunks`, `audit_logs`), with unique `idempotency_key` columns directly on `tickets` and `approval_requests` (`OD-005` resolved).
- **Context / Reasoning:** Eliminates the cost, deployment footprint, and synchronization failure modes of operating a separate vector database alongside a relational store. Provides atomic transactions across ticket updates, approval executions, audit log appends, and KB version deactivation/re-indexing.
- **Trade-offs / Consequences:**
  - _Pros:_ One database to run and back up, strong ACID guarantees, parameterized SQL protection, unified metadata filtering (`is_active`, `doc_version`) alongside vector search, exact alignment between `task.md` (`T1.1`) and Diagram 11.
  - _Cons:_ Embedding vector dimensions in `kb_chunks` are now pinned to `384` (`OD-003` resolved); future dimension changes require a schema migration and re-embedding.

---

### ADR-004 — Thin Custom Python State Machine

- **ID:** `ADR-004`
- **Status:** Accepted
- **Decision:** Implement ticket lifecycle orchestration as a **thin custom Python state machine** using an explicit `(current_state, event/action) → next_state` transition matrix instead of heavy orchestration/agent frameworks (e.g., LangChain). Synchronize all 7 states (`OPEN`, `TRIAGED`, `DRAFT_READY`, `PENDING_APPROVAL`, `RESOLVED`, `ESCALATED`, `MANUAL_TRIAGE`) and transitions across `AGENTS.md`, `task.md` (`T2.2`), and Diagram 06 — including `OPEN → OPEN` (`429` rate limit), `MANUAL_TRIAGE → ESCALATED`, `TRIAGED → ESCALATED`, and `PENDING_APPROVAL → TRIAGED` (edit/re-draft loopback) — rejecting invalid jumps (e.g., `OPEN → RESOLVED`) with HTTP **`409 Conflict`**.
- **Context / Reasoning:** Explicit domain code is easier to trace, unit-test (parametrized transition matrices), audit, and debug than opaque framework abstractions. Prevents LLM outputs from skipping review steps or mutating ticket state directly.
- **Trade-offs / Consequences:**
  - _Pros:_ Deterministic transitions, zero framework lock-in, straightforward audit logging of every `from_status` → `to_status` transition, full control over `max_steps` and bounded retries (`OD-006` resolved).
  - _Cons:_ Slightly more explicit boilerplate for workflow wiring.

---

### ADR-005 — Provider-Agnostic LLM & Embedding Adapter

- **ID:** `ADR-005`
- **Status:** Accepted
- **Decision:** Route all LLM completions and embedding calls through a **provider-agnostic adapter interface** supporting a free-tier hosted provider (**Gemini Free Tier**) as primary, optional local inference (**Ollama** / **Sentence-Transformers**), and a deterministic **mock fallback** for offline tests and CI.
- **Context / Reasoning:** Avoids vendor lock-in, protects the ₹0 budget against quota changes or rate limits, and enables deterministic offline testing in `pytest` and GitHub Actions without burning API quotas.
- **Trade-offs / Consequences:**
  - _Pros:_ Swappable providers without changing business logic; clean isolation for strict token/timeout caps, exponential backoff + jitter, circuit breaker, and structured observability logging.
  - _Cons:_ Must maintain compatible Pydantic output validation across providers and keep embeddings consistently configured/truncated to the pinned `384` dimensions (`OD-003` resolved).

---

### ADR-006 — Safety, Security, Privacy & Reliability Guardrails

- **ID:** `ADR-006`
- **Status:** Accepted
- **Decision:** Enforce all safety, security, privacy, and reliability guarantees **in backend code**, never relying on LLM prompts alone:
  - **PII Redaction Service (Privacy Gate):** Regex-based scrubbing of emails, phone numbers, and card digits before storing `tickets.body_redacted` (`OD-002` resolved), calling external LLMs, and emitting structured JSON logs from all components (`API`, `WF`, `RAG`, `LLM`, `TR`).
  - **JWT Auth + RBAC + Ownership Checks:** Bearer JWT authentication (`401` vs. `403`) enforcing `CUSTOMER` (`POST /tickets`), `SUPPORT_AGENT` (`GET /tickets?status=PENDING_APPROVAL`, `POST /approvals/*`), and `ADMIN` (`GET /admin/metrics`, KB re-index endpoint) policies, plus object-ownership verification (`order.customer_id == ticket.customer_id`) **inside the tool runner before returning data to the LLM**.
  - **Read vs. HITL-Gated Write Tools:** Read tools (`get_order_status`, `search_kb`) execute under least-privilege policy and log `EXECUTED` / `DENIED` to `tool_call_logs`. Sensitive write tools (`draft_refund`, `escalate_ticket`) must pause execution, create an `approval_requests` row (`status=PENDING`), log `GATED` to `tool_call_logs`, and transition to `PENDING_APPROVAL` until a `SUPPORT_AGENT` or `ADMIN` calls `POST /approvals/{id}/approve` or `/reject`.
  - **Idempotency & Optimistic Locking:** Require `Idempotency-Key` deduplication (`tickets`, `approval_requests`) and a `version`-column optimistic lock on state-mutating endpoints (returning `409 Conflict` on stale writes; preventing duplicate approvals/refunds).
  - **Bounded Retries & Fallback Queues:** Hard `max_steps` cap on tool loops; strict Pydantic validation (`confidence_score`, enums) with 1 bounded retry on malformed LLM/tool JSON before routing to `MANUAL_TRIAGE` (`is_fallback=true`); exponential backoff + jitter and circuit breaker on HTTP `429` / timeout while keeping tickets saved as `OPEN` (zero data loss).
  - **Versioned RAG & Abstention:** Atomic KB re-indexing (`is_active=false` on superseded versions) and `pgvector` queries strictly filtered by `WHERE is_active = true` and `doc_version`; return **`INSUFFICIENT_CONTEXT`** in `ticket_drafts.context_flag` instead of guessing when similarity falls below threshold.
  - **Immutable Audit Trail & CI Guardrails:** Append-only `audit_logs` recording state transitions, `prompt_version`, `request_id`, `actor_id`, and details; `pytest` + GitHub Actions CI (`T6.2`–`T6.3`) verify all security, state-machine, RAG, and resilience edge cases.
- **Context / Reasoning:** Directly satisfies FR-1 to FR-9, NFR-1 to NFR-4, and Diagrams 05–15.
- **Trade-offs / Consequences:**
  - _Pros:_ Defense in depth against prompt injection, data leakage, duplicate side effects, stale policy hallucinations, and provider outages.
  - _Cons:_ Adds latency and human review overhead for sensitive actions, and requires explicit test coverage across all failure paths.

---

### ADR-007 — Centralized Pydantic v2 `Settings` in `core/config.py`

- **ID:** `ADR-007`
- **Status:** Accepted (`T0.1`)
- **Decision:** Place environment-driven Pydantic v2 `BaseSettings` configuration in `core/config.py` (`Settings` and cached `get_settings()`), with zero imports from `api/`, `application/`, `domain/`, or `infrastructure/`. Default `llm_provider` and `embedding_provider` to `"mock"`, `pii_redaction_enabled` to `True`, and `redis_enabled` to `False` for safe offline local/CI execution. Numeric and mode defaults tied to `OD-001`, `OD-007`, `OD-008`, and `OD-009` are explicitly documented as provisional placeholders in `core/config.py` and `.env.example` rather than silently locked (`OD-003` is now pinned in `T1.1`).
- **Context / Reasoning:** Keeps configuration acyclic and shared across all layers while allowing `pytest` and offline environments to import and validate settings without external credentials or database connections.
- **Trade-offs / Consequences:**
  - _Pros:_ Single typed configuration source with explicit validators (`rag_chunk_overlap < rag_chunk_size`, non-empty `redis_url` when `redis_enabled=True`) and zero circular imports.
  - _Cons:_ Open decisions `OD-001`, `OD-007`, `OD-008`, and `OD-009` still require final values in their target phases (`T0.2`–`T5.2`).

---

### ADR-008 — Stdlib-Only `scrypt` Password Hashing & HMAC JWT Auth (`T1.3`)

- **ID:** `ADR-008`
- **Status:** Accepted (`T1.3`)
- **Decision:** Implement password hashing/verification (`hashlib.scrypt` + `hmac.compare_digest`) and HMAC-signed JWT access tokens (`HS256`/`HS384`/`HS512`, `sub`, `role`, `iat`, `exp`) in `infrastructure/security/auth.py` using Python's standard library with zero added cryptographic dependencies. Reuse the same helpers in `infrastructure/db/seed.py`. Use `HTTPBearer(auto_error=False)` in `api/dependencies.py` so missing, malformed, or expired bearer tokens consistently return `401 Unauthorized` (with `WWW-Authenticate: Bearer`) via the `T0.3` error envelope, while role denials return `403 Forbidden`.
- **Context / Reasoning:** Avoids adding external crypto/JWT packages on a local-first ₹0 budget while enforcing strict `alg` pinning (rejecting `alg: "none"` and mismatched algorithms), constant-time verification, and stateless `get_current_user` claim extraction matching Diagram 12.
- **Trade-offs / Consequences:**
  - _Pros:_ Zero extra dependencies, no Docker rebuild needed, deterministic offline testing, strict `401` vs. `403` error envelopes.
  - _Cons:_ Supports symmetric HMAC signing only (asymmetric RS256/EdDSA or token revocation lists can be added post-MVP if needed).
- **Post-MVP Addition:** Self-service customer registration (`POST /auth/register`) reuses `hash_password()` (`scrypt`), forbids a client-supplied `role` field (`extra="forbid"`), hardcodes `UserRole.CUSTOMER`, normalizes email to lowercase/trimmed, and returns `409 Conflict` via the `T0.3` error envelope on duplicate emails (including savepoint-guarded `IntegrityError` races) without modifying `0001_initial_schema`.

---

### ADR-009 — Idempotency Replay & Payload Conflict via Stored-Field SHA-256 Fingerprints (`T2.3`)

- **ID:** `ADR-009`
- **Status:** Accepted (`T2.3`)
- **Decision:** Enforce `Idempotency-Key` deduplication on `tickets` and `approval_requests` using their existing unique `idempotency_key` columns (`String(128)`) without adding extra tables or altering `0001_initial_schema`. Compare a canonical SHA-256 fingerprint derived from stored payload fields (`customer_id`, `order_ref`, `subject`, `body_redacted` for tickets; `ticket_id`, `tool_name`, `tool_args` for approvals) in constant time (`hmac.compare_digest`):
  - **Matching key + matching fingerprint:** Safely replay the prior record (`replayed=True`) without re-executing mutations, `on_create` hooks, or duplicate `audit_logs`.
  - **Matching key + mismatching fingerprint:** Reject with `IdempotencyPayloadMismatchError`, mapped to HTTP **`409 Conflict`** (`IDEMPOTENCY_KEY_CONFLICT`) in the `T0.3` `ErrorEnvelope` without leaking raw request payloads.
  - **Missing/blank/overlong/malformed key:** Reject with `InvalidIdempotencyKeyError`, mapped to HTTP **`400 Bad Request`** (`INVALID_IDEMPOTENCY_KEY`).
  - **Stale `tickets.version`:** Reject with `OptimisticLockError` / `OptimisticLockConflictError`, mapped to HTTP **`409 Conflict`** (`CONFLICT`).
  Wrap inserts in a nested savepoint (`begin_nested()`) so concurrent unique-constraint races roll back only the inner savepoint and safely re-read the winning row before verifying its fingerprint.
- **Context / Reasoning:** Keeps schema changes frozen at `0001_initial_schema`, ensures retry safety under concurrent clients, prevents payload-swap key reuse, and preserves strict inward-flowing dependencies (`api/errors.py` maps only `domain.guards` exceptions).
- **Trade-offs / Consequences:**
  - _Pros:_ Zero schema migration required, deterministic conflict detection, zero raw PII exposure in error envelopes, race-safe savepoint handling.
  - _Cons:_ Ticket replay comparison operates on `body_redacted` (matching stored PII-redacted content per `OD-002`) rather than retaining raw unredacted request bodies.

---

## Recently Resolved Decisions

The following items previously tracked as open decisions are now locked in across [task.md](file:///home/aarti/projects/AI-customer-support-platform/task.md), [AGENTS.md](file:///home/aarti/projects/AI-customer-support-platform/AGENTS.md), and [docs/architecture](file:///home/aarti/projects/AI-customer-support-platform/docs/architecture):

| ID       | Topic                                        | Resolution                                                                                                                                                                                                                 | Resolved In          |
| :------- | :------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------- |
| `OD-002` | **Raw vs. redacted ticket body persistence** | Persist `tickets.body_redacted` only (scrubbed via PII Redaction Service before DB persistence, LLM calls, and `stdout` JSON logs) per Diagram 11 and `T1.1`/`T2.1`.                                                       | `task.md` (`T1.1`, `T2.1`) |
| `OD-003` | **Exact LLM & embedding models, dimensions & CI mock config** | Pinned in `core/config.py`, `.env.example`, `docker-compose.yml`, and `infrastructure/db/models.py`: primary/local/mock LLM = `gemini-3.5-flash-lite`; primary/local/mock embedding model = `gemini-embedding-2`; `pgvector` dimension = `384` (note: `gemini-embedding-2` supports flexible dimensions in `128–3072` with `768/1536/3072` recommended, so `384` is an explicit project choice requiring consistent embedding truncation/config). | `T1.1` |
| `OD-004` | **Module directory layout reconciliation**   | Standardized on `api/` → `application/` → `domain/` + `infrastructure/{db,llm,tools,security}/` + `tests/`, mapped directly to Diagram 03 components.                                                                      | `task.md` (`T0.1`), `AGENTS.md` |
| `OD-005` | **Database schema table reconciliation**     | Adopted Diagram 11's exact 10 tables (`users`, `orders`, `tickets`, `ticket_classifications`, `ticket_drafts`, `approval_requests`, `tool_call_logs`, `kb_documents`, `kb_chunks`, `audit_logs`) with unique `idempotency_key` columns on `tickets` and `approval_requests`. | `task.md` (`T1.1`) |
| `OD-006` | **MVP tool scope, transitions & fallback**   | Locked 2 read tools (`get_order_status`, `search_kb`) + 2 gated write tools (`draft_refund`, `escalate_ticket`), `MANUAL_TRIAGE` fallback after 1 retry (`confidence_score`), and all Diagram 06 transitions including `OPEN → OPEN` (`429`), `MANUAL_TRIAGE → ESCALATED`, `TRIAGED → ESCALATED`, and `PENDING_APPROVAL → TRIAGED`. | `task.md` (`T2.2`, `T3.2`, `T5.1`–`T5.3`), `AGENTS.md` |
| `OD-007` | **RAG chunking & similarity threshold values** | Pinned in `core/config.py` and `.env.example`: `rag_chunk_size=500` chars, `rag_chunk_overlap=50` chars, `rag_top_k=4`, and `rag_similarity_threshold=0.72` cosine similarity cutoff for `INSUFFICIENT_CONTEXT` abstention. | `T4.1` |
| `OD-008` | **Operational guardrail numeric defaults** | Pinned in `core/config.py` and `.env.example`: `llm_timeout_seconds=15.0`, `llm_max_tokens=1024`, `llm_http_max_retries=2`, `llm_retry_base_delay_seconds=0.25`, `llm_retry_max_delay_seconds=4.0`, `llm_retry_jitter_ratio=0.25`, `circuit_breaker_failure_threshold=3`, `circuit_breaker_cooldown_seconds=30`, `llm_max_retries=1` (malformed JSON), and `max_steps=5` (hard tool-calling loop cap). | `T3.1`, `T5.1` |
| `OD-010` | **Minimal frontend inclusion**               | Removed from MVP scope (`T6.2` is now Comprehensive Test Suite & Guardrail Verification; `T6.3` is GitHub Actions CI). MVP interface is Swagger UI / REST.                                                                 | `task.md`, `AGENTS.md` |

---

## Open / Pending Decisions

The following decisions remain optional, deferred, or need concrete numeric defaults finalized during their target phase:

| ID       | Topic                                                          | Current State in Docs                                                                                                                                                                         | Target Resolution Phase |
| :------- | :------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------- |
| `OD-001` | **Redis adoption timing**                                      | **Provisional (`T0.2` live-verified without Redis):** Included in `docker-compose.yml` behind optional `profiles: ["redis"]` (port `6379`) with `REDIS_ENABLED=false` by default; `db` + `api` verified running lean at ₹0 (`GET /health` → `200 OK`). Activate via `docker compose --profile redis up -d` if Redis rate limiting/queues are adopted in `T0.3`, `T2.4`, or `T5.2`. | Phase 0 (`T0.3`) / Phase 2 (`T2.4`) |
| `OD-009` | **Triage execution mode after `POST /tickets`**                | Default `triage_execution_mode="sync"` hook wired in `TicketService` (`T5.2`, skipped on idempotent replay). FastAPI `BackgroundTasks` / Redis queue modes remain configurable without altering intake idempotency. | Phase 2 (`T2.4`) / Phase 5 (`T5.2`) |
| `OD-011` | **AWS Free Tier deployment**                                   | Explicitly deferred until MVP is stable locally and AWS eligibility, free-tier expiration, and AWS Budget billing alerts are verified.                                                        | Post-MVP                |
