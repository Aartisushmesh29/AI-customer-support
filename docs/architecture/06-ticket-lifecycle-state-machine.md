# 06 — Ticket Lifecycle State Machine

Explicit ticket state-transition matrix enforced in backend domain code. Invalid jumps (e.g., `OPEN` → `RESOLVED`) are rejected with HTTP `409 Conflict`.

```mermaid
stateDiagram-v2
    [*] --> OPEN : POST /tickets (FR-1)

    OPEN --> TRIAGED : AI classification valid (Pydantic)
    OPEN --> MANUAL_TRIAGE : Invalid JSON after 1 retry / LLM timeout
    OPEN --> OPEN : Rate limit 429 (keep saved, retry later)

    MANUAL_TRIAGE --> TRIAGED : Human agent triages
    MANUAL_TRIAGE --> ESCALATED : Escalate immediately

    TRIAGED --> DRAFT_READY : RAG + read tools + reply drafted
    TRIAGED --> DRAFT_READY : Flag INSUFFICIENT_CONTEXT
    TRIAGED --> ESCALATED : Policy escalation triggered

    DRAFT_READY --> PENDING_APPROVAL : Queued for HITL review / gated tool
    PENDING_APPROVAL --> RESOLVED : Agent approves (POST /approvals/{id}/approve)
    PENDING_APPROVAL --> ESCALATED : Agent rejects or escalates (POST /approvals/{id}/reject)
    PENDING_APPROVAL --> TRIAGED : Agent edits / requests re-draft

    RESOLVED --> [*]
    ESCALATED --> [*]
```
