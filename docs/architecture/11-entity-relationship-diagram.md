# 11 — Entity-Relationship Diagram

Unified relational and vector schema in PostgreSQL + `pgvector` managed via SQLAlchemy 2.x and Alembic.

```mermaid
erDiagram
    USERS ||--o{ TICKETS : "creates"
    USERS ||--o{ ORDERS : "owns"
    USERS ||--o{ APPROVAL_REQUESTS : "reviews"
    USERS ||--o{ AUDIT_LOGS : "acts_in"

    TICKETS ||--o{ TICKET_CLASSIFICATIONS : "has"
    TICKETS ||--o{ TICKET_DRAFTS : "has"
    TICKETS ||--o{ APPROVAL_REQUESTS : "requires"
    TICKETS ||--o{ TOOL_CALL_LOGS : "records"
    TICKETS ||--o{ AUDIT_LOGS : "tracks"
    TICKETS }o--o| ORDERS : "references"

    KB_DOCUMENTS ||--o{ KB_CHUNKS : "contains"
    TICKET_DRAFTS }o--o{ KB_CHUNKS : "cites"

    USERS {
        uuid id PK
        string email UK
        string role "CUSTOMER | SUPPORT_AGENT | ADMIN"
        string password_hash
        timestamp created_at
    }

    TICKETS {
        uuid id PK
        uuid customer_id FK
        string order_ref FK "nullable"
        string request_id
        string subject
        text body_redacted
        string status "OPEN|TRIAGED|DRAFT_READY|PENDING_APPROVAL|RESOLVED|ESCALATED|MANUAL_TRIAGE"
        int version "optimistic lock"
        string idempotency_key UK
        timestamp created_at
        timestamp updated_at
    }

    ORDERS {
        string order_id PK
        uuid customer_id FK
        string status
        numeric amount
        timestamp updated_at
    }

    TICKET_CLASSIFICATIONS {
        uuid id PK
        uuid ticket_id FK
        string category
        string urgency "LOW|MEDIUM|HIGH|CRITICAL"
        string sentiment "POSITIVE|NEUTRAL|NEGATIVE"
        float confidence_score
        string prompt_version
        boolean is_fallback
        timestamp created_at
    }

    TICKET_DRAFTS {
        uuid id PK
        uuid ticket_id FK
        text body
        string context_flag "OK | INSUFFICIENT_CONTEXT"
        jsonb cited_chunk_ids
        string prompt_version
        timestamp created_at
    }

    APPROVAL_REQUESTS {
        uuid id PK
        uuid ticket_id FK
        string tool_name "draft_refund | escalate_ticket"
        jsonb tool_args
        string status "PENDING | APPROVED | REJECTED"
        uuid approver_id FK "nullable"
        string idempotency_key UK
        text decision_reason
        timestamp decided_at
    }

    TOOL_CALL_LOGS {
        uuid id PK
        uuid ticket_id FK
        string tool_name
        jsonb input_payload
        jsonb output_payload
        string status "EXECUTED | GATED | DENIED | FAILED"
        timestamp created_at
    }

    KB_DOCUMENTS {
        uuid id PK
        string title
        string doc_version
        boolean is_active
        timestamp indexed_at
    }

    KB_CHUNKS {
        uuid id PK
        uuid document_id FK
        text content
        vector embedding "pgvector"
        jsonb metadata
        boolean is_active
        string doc_version
    }

    AUDIT_LOGS {
        uuid id PK
        uuid ticket_id FK
        uuid actor_id FK "nullable"
        string action
        string from_status
        string to_status
        string prompt_version
        string request_id
        jsonb details
        timestamp created_at
    }
```
