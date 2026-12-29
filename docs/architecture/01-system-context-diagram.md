# 01 — System Context Diagram

High-level view of actors, external systems, and the AI Customer Support & Ticket Resolution Platform (single-tenant MVP, ₹0 local-first budget).

```mermaid
flowchart LR
    Customer["Customer (Role: CUSTOMER)"]
    Agent["Support Agent (Role: SUPPORT_AGENT)"]
    Admin["Admin (Role: ADMIN)"]

    Platform["AI Customer Support & Ticket Resolution Platform (FastAPI Modular Monolith)"]

    LLM["LLM & Embedding Provider (Gemini Free Tier / Local Ollama + Sentence-Transformers)"]
    KB["Versioned Markdown KB Docs (Help Center & Anonymized Resolved Tickets)"]
    CI["GitHub Actions (CI / pytest / Guardrail Checks)"]

    Customer -->|"POST /tickets, GET status (JWT)"| Platform
    Agent -->|"GET queue, POST /approvals/{id}/approve|reject (JWT)"| Platform
    Admin -->|"GET /admin/metrics, Manage KB (JWT)"| Platform

    Platform -->|"PII-redacted prompts, Embeddings"| LLM
    LLM -->|"Structured JSON / Draft / Vectors"| Platform
    KB -->|"Ingest & atomic re-index (is_active, doc_version)"| Platform
    CI -->|"Test & guardrail regression"| Platform

```


