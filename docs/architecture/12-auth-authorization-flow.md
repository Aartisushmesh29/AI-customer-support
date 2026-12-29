# 12 — Authentication & Authorization Flow

JWT-based authentication and RBAC enforcement (FR-2) for `CUSTOMER`, `SUPPORT_AGENT`, and `ADMIN`, including ownership verification inside the tool runner.

```mermaid
flowchart TD
    Req["Incoming HTTP Request + Bearer JWT"] --> Verify{"Valid JWT Signature & Expiry?"}
    Verify -->|"No"| U401["401 Unauthorized"]
    Verify -->|"Yes"| Extract["Extract user_id & role"]

    Extract --> Route{"Endpoint Policy"}

    Route -->|"POST /tickets"| R1{"role in CUSTOMER, ADMIN?"}
    R1 -->|"Yes"| Allow1["Allow + Bind customer_id"]
    R1 -->|"No"| F403["403 Forbidden"]

    Route -->|"GET /tickets?status=PENDING_APPROVAL / POST /approvals/*"| R2{"role in SUPPORT_AGENT, ADMIN?"}
    R2 -->|"Yes"| Allow2["Allow HITL Action"]
    R2 -->|"No"| F403

    Route -->|"GET /admin/metrics / KB Re-index"| R3{"role == ADMIN?"}
    R3 -->|"Yes"| Allow3["Allow Admin Endpoint"]
    R3 -->|"No"| F403

    Allow1 --> ToolAuth["Tool Runner Ownership Check (get_order_status)"]
    ToolAuth --> Own{"order.customer_id == ticket.customer_id?"}
    Own -->|"Yes"| ToolData["Return Scoped Order Data to LLM"]
    Own -->|"No"| DenyTool["Block Access + Log Security Audit"]
```
