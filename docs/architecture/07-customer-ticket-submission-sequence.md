# 07 — Customer Ticket Submission Sequence

Core User Journey 1: Customer submits a ticket (`POST /tickets`), backend validates, persists `OPEN`, runs classification, RAG retrieval, read tool `get_order_status`, drafts reply, and pauses at `PENDING_APPROVAL`.

```mermaid
sequenceDiagram
    autonumber
    participant C as Customer
    participant API as FastAPI API
    participant PII as PII Redaction
    participant WF as Workflow Engine
    participant LLM as LLM Adapter
    participant RAG as pgvector RAG
    participant TR as Tool Runner
    participant DB as PostgreSQL

    C->>API: POST /tickets (JWT, Idempotency-Key, order #1042)
    API->>API: Validate JWT (CUSTOMER) & Pydantic schema
    API->>DB: Insert ticket (status=OPEN, ticket_id, request_id, version=1)
    DB-->>API: Saved ticket
    API-->>C: 201 Created (ticket_id, request_id, status=OPEN)

    API->>WF: Trigger triage workflow (max_steps cap)
    WF->>PII: Redact email, phone, card digits
    PII-->>WF: Sanitized ticket text

    WF->>LLM: Classify ticket (category, urgency, sentiment, confidence)
    LLM-->>WF: Structured JSON (validated via Pydantic)
    WF->>DB: Update status=TRIAGED + write audit log

    WF->>RAG: Search active KB (is_active=true, doc_version=v3)
    RAG->>DB: Cosine similarity query
    DB-->>RAG: Top-k chunks + citation IDs (or INSUFFICIENT_CONTEXT)
    RAG-->>WF: Grounded policy context

    WF->>TR: Call get_order_status("1042")
    TR->>TR: Verify ownership/RBAC before returning data
    TR->>DB: Query mock orders table
    DB-->>TR: Order delayed
    TR-->>WF: Scoped order status

    WF->>LLM: Draft reply citing Policy v3 + propose draft_refund
    LLM-->>WF: Draft reply + gated tool args
    WF->>DB: Save draft (DRAFT_READY), create approval request (PENDING_APPROVAL), audit log
```
