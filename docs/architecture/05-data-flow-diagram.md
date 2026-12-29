# 05 — Data Flow Diagram

End-to-end flow of ticket data, PII redaction, RAG chunks, tool results, approval decisions, and audit records (FR-1 to FR-9, NFR-2, NFR-4).

```mermaid
flowchart LR
    Cust["Customer"] -->|"Subject, body, order_ref, Idempotency-Key"| API["FastAPI Intake & Validation"]
    API -->|"Raw ticket (OPEN, ticket_id, request_id)"| DB[("PostgreSQL + pgvector")]
    API -->|"Redact email, phone, card digits"| PII["PII Redaction Middleware"]

    PII -->|"Sanitized text"| Cls["AI Classification"]
    Cls -->|"JSON: category, urgency, sentiment, confidence"| DB

    PII -->|"Query text"| Emb["Embedding Adapter"]
    Emb -->|"Query vector"| VecSearch["pgvector Search (is_active=true, doc_version)"]
    DB --> VecSearch
    VecSearch -->|"Top-k chunks + citations OR INSUFFICIENT_CONTEXT"| Draft["Reply & Tool Drafting"]

    Draft -->|"get_order_status / search_kb"| TR["Tool Runner (RBAC + Ownership Check)"]
    TR -->|"Scoped data"| DB
    TR -->|"Read result"| Draft

    Draft -->|"Draft reply + citations + pending draft_refund/escalate_ticket"| DB
    DB -->|"PENDING_APPROVAL queue"| Agent["Support Agent"]
    Agent -->|"Edit / Approve / Reject + Idempotency-Key"| AppEP["Approvals Endpoint"]
    AppEP -->|"Execute action + immutable audit log"| DB
    DB -->|"SQL metrics (volume, latency, edit rate)"| Admin["Admin"]
    PII -->|"Redacted structured JSON logs"| Logs["Logs & Metrics Sink"]
```
