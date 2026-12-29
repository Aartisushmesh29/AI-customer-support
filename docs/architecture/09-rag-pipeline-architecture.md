# 09 — RAG Pipeline Architecture

Versioned knowledge ingestion and retrieval pipeline backed by PostgreSQL + `pgvector` (FR-4), preventing stale policy retrieval and abstaining on low similarity.

```mermaid
flowchart TB
    subgraph Ingest["Ingestion Pipeline (Atomic Re-index)"]
        SRC["Versioned Markdown KB Docs & Anonymized Resolved Tickets"]
        CHUNK["Chunker (Metadata: doc_id, doc_version, category, is_active)"]
        EMB_I["Embedding Adapter (Gemini Free / Sentence-Transformers)"]
        DEACT["Deactivate Old Version (is_active=false, e.g. v2)"]
        STORE[("pgvector Table: kb_chunks")]
    end

    subgraph Query["Retrieval Pipeline"]
        TKT["PII-Redacted Ticket Text / search_kb(query)"]
        EMB_Q["Embedding Adapter (Query Vector)"]
        SEARCH["Vector Search (WHERE is_active=true AND doc_version match)"]
        THRESH{"Similarity >= threshold?"}
        CITE["Return Top-k Snippets + Chunk/Source IDs"]
        ABSTAIN["Flag INSUFFICIENT_CONTEXT (No guessing)"]
        DRAFT["Contextual Reply Drafting (Citations Required)"]
        HUMAN["Escalate / Surface Warning to Support Agent"]
    end

    SRC --> CHUNK --> EMB_I --> STORE
    DEACT --> STORE
    TKT --> EMB_Q --> SEARCH
    STORE --> SEARCH
    SEARCH --> THRESH
    THRESH -->|"Yes"| CITE --> DRAFT
    THRESH -->|"No"| ABSTAIN --> HUMAN
```
