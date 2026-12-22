# Enterprise IT Support Agentic RAG Co-Pilot (Nova Retail)

Nova Retail operates a distributed workforce of 3,000 employees across corporate offices, fulfillment centers, and retail locations, generating high volumes of repetitive VPN, MFA, hardware, POS, and SaaS access incidents. This co-pilot delivers fast, grounded, policy-compliant Tier-1/Tier-2 IT support in 1.5s–3.5s using a 100% free / free-tier stack (Groq `llama-3.1-8b-instant`, Gemini `gemini-2.5-flash`, local `sentence-transformers/all-MiniLM-L6-v2`, Pinecone, Tavily, LangFuse, and SQLite).

## 6-Layer Architecture Overview

```text
User Query
  │
  ▼
[1. Orchestrator] ──► Tiered routing (Groq fast path / Gemini synthesis)
  │
  ▼
[2. Parallel Sub-Agents] ──► Skills: vpn_mfa, troubleshooting, web_fallback, ticket_escalation
  │                           (Local MiniLM + Pinecone RAG + Tavily fallback)
  ▼
[3. Verifier Retry Loop] ──► Groundedness & completeness verification (max 2 retries)
  │
  ▼
[4. Guardrails] ──► Input/output policy checks, prompt-injection defense, PII redaction
  │
  ├──► Immediate User Response (1.5s–3.5s target)
  │
  ▼ (Async via FastAPI BackgroundTasks — 0ms added user wait)
[5. 4-Type Evals + Judge] ──► Retrieval, Faithfulness, Helpfulness, Policy + LLM Judge + LangFuse
  │
  ▼
[6. Self-Improving Memory] ──► StoreBackend (InMemoryStore) synced to persistent SQLite
```

## Local Setup

> **Phase 0 Status**: Repository scaffold and governance files (`AGENTS.md`, `PROJECT_STATE.md`) are initialized. Dependency pinning (`requirements.txt`), environment templates (`.env.example`), configuration loading (`app/core/config.py`), and database setup will be completed across the remaining Phase 0 prompts.
