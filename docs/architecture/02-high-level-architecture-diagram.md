# 02 — High-Level Architecture Diagram

Modular monolith architecture (NFR-5) aligned to the ₹0 tech stack: FastAPI, PostgreSQL + `pgvector`, optional Redis, provider-agnostic LLM adapter, and custom Python workflow engine.

```mermaid
flowchart TB
    subgraph Clients["Clients (MVP: Swagger UI / REST)"]
        C["Customer / Agent / Admin"]
    end

    subgraph App["FastAPI Application (Python 3.11+ / Pydantic)"]
        MW["Middleware: Auth JWT, request_id, PII Redaction, Idempotency-Key"]
        API["REST Routers: /tickets, /approvals, /admin/metrics"]
        WF["Custom Workflow Engine (State Machine, max_steps cap)"]
        RAG["RAG Pipeline (Chunk, Embed, Top-k Active Filter)"]
        TOOLS["Tool Runner (RBAC, Ownership, Policy Gate)"]
        ADAPTER["Provider-Agnostic LLM & Embedding Adapter"]
        OBS["Structured JSON Logger & Metrics Collector"]
    end

    subgraph Data["Local Data Layer (Docker)"]
        PG["PostgreSQL + pgvector (Tickets, RBAC, Audit Logs, Embeddings, Orders)"]
        RD["Redis (Optional: Rate Limit, Cache, Light Queue)"]
    end

    subgraph Ext["External / Local AI"]
        LLM["Gemini Free Tier OR Ollama / Sentence-Transformers"]
    end

    C --> MW --> API
    API --> WF
    WF --> RAG
    WF --> TOOLS
    WF --> ADAPTER
    RAG --> ADAPTER
    RAG --> PG
    TOOLS --> PG
    API --> PG
    MW -.-> RD
    ADAPTER -->|"Redacted requests, retry + circuit breaker"| LLM
    API --> OBS
    WF --> OBS
    TOOLS --> OBS
    ADAPTER --> OBS
```
