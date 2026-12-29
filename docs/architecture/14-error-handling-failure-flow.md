# 14 — Error Handling & Failure Flow

Resilience patterns covering malformed LLM output, `429` rate limits, timeouts, stale/missing RAG context, invalid state jumps (`409`), and duplicate requests (NFR-3).

```mermaid
flowchart TD
    subgraph LLMFailures["LLM / Provider Failures"]
        CallLLM["Invoke LLM Adapter"] --> ErrType{"Result?"}
        ErrType -->|"Malformed JSON / Invalid Enum"| Ret1{"Retry < 1?"}
        Ret1 -->|"Yes"| CallLLM
        Ret1 -->|"No"| Manual["Route to MANUAL_TRIAGE Queue"]

        ErrType -->|"HTTP 429 / Timeout"| Backoff["Exponential Backoff + Jitter"]
        Backoff --> CB{"Circuit Breaker Open?"}
        CB -->|"No"| CallLLM
        CB -->|"Yes"| KeepOpen["Keep Ticket Saved as OPEN (Zero Data Loss)"]
    end

    subgraph RAGFailures["RAG Retrieval Edge Cases"]
        Vec["Vector Search"] --> Sim{"Active Doc & Score OK?"}
        Sim -->|"Outdated v2 blocked"| ActiveOnly["Filter is_active=true"]
        Sim -->|"Low Similarity"| Insuff["Flag INSUFFICIENT_CONTEXT for Human Agent"]
    end

    subgraph StateFailures["State & Concurrency Errors"]
        WriteReq["POST /approvals/* or Status Change"] --> IdemChk{"Duplicate Idempotency-Key?"}
        IdemChk -->|"Yes"| ReturnCached["Return Prior Result (No Double Refund)"]
        IdemChk -->|"No"| VerChk{"Valid Transition & Matching version?"}
        VerChk -->|"No"| C409["Return HTTP 409 Conflict"]
        VerChk -->|"Yes"| Commit["Atomic DB Commit + Audit Log"]
    end
```
