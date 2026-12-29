# 08 — HITL Approval Sequence

Core User Journey 2: Support agent reviews the `PENDING_APPROVAL` queue, inspects AI outputs and gated tool arguments, then approves or rejects with idempotency and optimistic locking.

```mermaid
sequenceDiagram
    autonumber
    participant A as Support Agent
    participant API as FastAPI API
    participant SM as State Machine
    participant TR as Tool Runner
    participant DB as PostgreSQL

    A->>API: GET /tickets?status=PENDING_APPROVAL (JWT)
    API->>API: Verify RBAC role (SUPPORT_AGENT / ADMIN)
    API->>DB: Fetch ticket, classification, chunks, draft, pending tool args
    DB-->>API: Review payload
    API-->>A: 200 OK

    alt Agent Approves (optional edited reply)
        A->>API: POST /approvals/{id}/approve (Idempotency-Key, version)
        API->>API: Verify RBAC & Idempotency-Key uniqueness
        API->>SM: Validate transition PENDING_APPROVAL -> RESOLVED
        alt Invalid state jump or version mismatch
            SM-->>API: Reject
            API-->>A: 409 Conflict
        else Valid transition
            API->>TR: Execute approved gated tool (draft_refund / escalate_ticket)
            TR-->>API: Execution result (mock refund recorded in MVP)
            API->>DB: Atomic tx: update ticket, approval, increment version, append immutable audit log
            DB-->>API: Committed
            API-->>A: 200 OK (status=RESOLVED)
        end
    else Agent Rejects / Escalates
        A->>API: POST /approvals/{id}/reject (Idempotency-Key, reason, version)
        API->>SM: Validate transition PENDING_APPROVAL -> ESCALATED
        API->>DB: Atomic tx: update status=ESCALATED, record rejection reason & audit log
        DB-->>API: Committed
        API-->>A: 200 OK (status=ESCALATED)
    end
```
