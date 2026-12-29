# 13 — Security & Trust Boundary Diagram

Trust boundaries, prompt injection defenses, PII redaction, least-privilege tool execution, and parameterized SQL controls (NFR-2).

```mermaid
flowchart TB
    subgraph Untrusted["Untrusted Zone"]
        UserInput["User Ticket Body / Order Ref (Potential Prompt Injection)"]
        Webhook["Future External Clients"]
    end

    subgraph Perimeter["API Trust Boundary (FastAPI Middleware)"]
        JWT["JWT Auth + RBAC Guard"]
        Rate["Rate Limiter (Optional Redis)"]
        Val["Pydantic Input Validation"]
        PII["PII Redaction Middleware (Email, Phone, Card Digits)"]
        Idem["Idempotency-Key & Version Check"]
    end

    subgraph TrustedCore["Trusted Backend Core (Policy Enforced in Code)"]
        SM["State Machine (Reject Illegal Jumps: 409)"]
        ToolRunner["Tool Runner (Ownership Check, Least Privilege)"]
        HITLGate["HITL Gate (draft_refund / escalate_ticket Blocked)"]
        ParamSQL["SQLAlchemy 2.x (Parameterized SQL Only)"]
    end

    subgraph DataZone["Private Data Zone (Docker Network)"]
        PG[("PostgreSQL + pgvector + Immutable Audit Logs")]
    end

    subgraph ExternalAI["External / Semi-Trusted AI Zone"]
        LLM["LLM Provider (Treats ticket text strictly as untrusted data)"]
    end

    UserInput --> JWT --> Rate --> Val --> Idem --> PII
    PII --> SM
    SM --> ToolRunner
    ToolRunner --> HITLGate
    ToolRunner --> ParamSQL --> PG
    PII -->|"Redacted prompt + strict system schema"| LLM
    LLM -->|"Untrusted JSON output (re-validated via Pydantic)"| ToolRunner
```
