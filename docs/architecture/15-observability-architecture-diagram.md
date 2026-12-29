# 15 — Observability Architecture Diagram

Structured logging, correlation IDs (`request_id`, `ticket_id`), audit persistence, and SQL-backed admin quality/cost metrics (FR-8, FR-9, NFR-4).

```mermaid
flowchart LR
    subgraph Sources["Instrumented Platform Components"]
        API["FastAPI Middleware (request_id, latency, HTTP status)"]
        WF["Workflow Engine (ticket_id, state transition, retries)"]
        RAG["RAG Pipeline (chunk IDs, doc_version, INSUFFICIENT_CONTEXT)"]
        LLM["LLM Adapter (provider, tokens, latency, 429/timeout)"]
        TR["Tool Runner (tool name, RBAC deny, GATED/EXECUTED)"]
    end

    subgraph Redact["Privacy Gate"]
        PII["PII Redaction (No raw email/phone/card in logs)"]
    end

    subgraph Sinks["Observability Storage (₹0 Local-First)"]
        JSONLogs["Structured JSON Logs (stdout: request_id, ticket_id)"]
        AuditDB[("PostgreSQL: audit_logs, tool_call_logs, classifications")]
    end

    subgraph Consumers["Monitoring & Evaluation"]
        MetricsAPI["GET /admin/metrics (RBAC: ADMIN)"]
        Admin["Admin Dashboard / API Consumer"]
    end

    API --> PII
    WF --> PII
    RAG --> PII
    LLM --> PII
    TR --> PII

    PII --> JSONLogs
    WF --> AuditDB
    RAG --> AuditDB
    LLM --> AuditDB
    TR --> AuditDB

    AuditDB --> MetricsAPI
    MetricsAPI -->|"Volume, resolution time, edit/reject rate, latency, timeouts, RAG citations"| Admin
```
