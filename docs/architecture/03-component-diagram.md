# 03 — Component Diagram

Internal module boundaries inside the FastAPI modular monolith separating API, domain state machine, RAG, tool runner, LLM adapter, and persistence (SQLAlchemy 2.x + Alembic).

```mermaid
flowchart LR
    subgraph API["API Layer"]
        AuthR["Auth & RBAC Router"]
        TicketR["Tickets Router"]
        ApprovalR["Approvals Router"]
        AdminR["Admin Metrics Router"]
    end

    subgraph Domain["Domain & Orchestration"]
        SM["State Machine (Transition Matrix + 409 Conflict)"]
        Orch["Triage & Draft Orchestrator (max_steps / retries)"]
        PII["PII Redaction Service (Regex Middleware)"]
        Idem["Idempotency & Optimistic Lock Guard"]
    end

    subgraph AI["AI & Knowledge Modules"]
        ClassSvc["Classification Service (Pydantic + Fallback)"]
        DraftSvc["Reply Drafting Service (Grounded Citations)"]
        RAGSvc["RAG Retriever (is_active=true, doc_version)"]
        IngestSvc["KB Ingestion & Chunking Service"]
        LLMAdapter["LLM / Embedding Adapter"]
    end

    subgraph Tools["Tool Runner"]
        ReadT["Read Tools: get_order_status, search_kb"]
        WriteT["Gated Write Tools: draft_refund, escalate_ticket"]
    end

    subgraph Persistence["Persistence Layer (SQLAlchemy 2.x)"]
        TicketRepo["Ticket & Version Repo"]
        AuditRepo["Immutable Audit Log Repo"]
        ApprovalRepo["Approval Request Repo"]
        OrderRepo["Mock Orders Repo (MVP)"]
        VecRepo["pgvector Embeddings Repo"]
        MetricsRepo["Admin Metrics SQL Queries"]
    end

    TicketR --> Idem --> SM
    TicketR --> Orch
    ApprovalR --> Idem --> SM
    ApprovalR --> ApprovalRepo
    AdminR --> MetricsRepo
    AuthR --> TicketRepo

    Orch --> PII
    Orch --> ClassSvc --> LLMAdapter
    Orch --> RAGSvc --> VecRepo
    Orch --> ReadT
    Orch --> WriteT
    Orch --> DraftSvc --> LLMAdapter
    IngestSvc --> LLMAdapter
    IngestSvc --> VecRepo

    ReadT --> OrderRepo
    ReadT --> RAGSvc
    WriteT --> ApprovalRepo
    SM --> TicketRepo
    SM --> AuditRepo
```
