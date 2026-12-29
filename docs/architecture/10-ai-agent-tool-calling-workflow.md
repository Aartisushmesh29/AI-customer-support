# 10 — AI Agent Tool-Calling Workflow

Controlled agentic loop with hard `max_steps` cap (NFR-1), strict Pydantic schema validation, backend RBAC/ownership checks, and HITL gating for write tools (FR-6, FR-7).

```mermaid
flowchart TD
    Start["Ticket in TRIAGED State"] --> StepCheck{"steps < max_steps?"}
    StepCheck -->|"No (Cap reached)"| Fallback["Save draft / Escalate to MANUAL_TRIAGE"]
    StepCheck -->|"Yes"| LLM["LLM Adapter (PII-redacted context, untrusted ticket data)"]

    LLM --> Validate{"Valid Tool Call JSON? (Pydantic)"}
    Validate -->|"No"| Retry{"Retry count < 1?"}
    Retry -->|"Yes"| LLM
    Retry -->|"No"| Fallback

    Validate -->|"Yes"| Classify{"Tool Risk Policy"}

    Classify -->|"Read Tool: get_order_status / search_kb"| AuthCheck{"Ownership & RBAC Check"}
    AuthCheck -->|"Denied"| DenyLog["Reject & Log Security Event"]
    DenyLog --> LLM
    AuthCheck -->|"Allowed"| ExecRead["Execute Read Tool (Least Privilege)"]
    ExecRead --> AuditR["Log Tool Input/Output (audit_logs)"]
    AuditR --> StepInc["steps += 1"] --> LLM

    Classify -->|"Write/Sensitive: draft_refund / escalate_ticket"| Gate["Pause Execution — Do NOT Execute"]
    Gate --> CreateApp["Create approval_request + Draft Reply"]
    CreateApp --> AuditW["Log Proposed Tool Args (audit_logs)"]
    AuditW --> Pending["Transition -> PENDING_APPROVAL (HITL)"]
```
