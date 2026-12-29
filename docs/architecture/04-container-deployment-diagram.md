# 04 — Container & Deployment Diagram

Reproducible local-first Docker Compose setup (₹0 budget) running inside Linux / WSL2, with optional Redis and deferred AWS Free Tier target.

```mermaid
flowchart TB
    subgraph Dev["Developer Host (Linux / WSL2)"]
        subgraph Compose["Docker Compose Stack (MVP - ₹0)"]
            API["api container (Python 3.11+, FastAPI, Uvicorn, Alembic)"]
            DB["db container (PostgreSQL + pgvector extension)"]
            REDIS["redis container (Optional: Rate limit, cache, queue)"]
            LOCAL_LLM["ollama container (Optional local LLM / Embeddings)"]
        end
        VOL["Docker Named Volume (pgdata)"]
    end

    subgraph ExternalFree["Free-Tier Services (Quota-Guarded)"]
        GEMINI["Gemini AI Pro / Free Tier API"]
        GHA["GitHub Actions (CI: pytest + guardrail tests)"]
    end

    subgraph Deferred["Deferred Cloud Target (Post-MVP)"]
        AWS["AWS Free Tier (Eligibility + Budget Alerts Required)"]
    end

    API -->|"SQLAlchemy 2.x (port 5432)"| DB
    DB --- VOL
    API -.->|"Optional (port 6379)"| REDIS
    API -.->|"Optional local inference"| LOCAL_LLM
    API -->|"HTTPS (strict token/retry caps)"| GEMINI
    GHA -.->|"Build & test pipeline"| API
    API -.->|"Future deploy"| AWS
```
