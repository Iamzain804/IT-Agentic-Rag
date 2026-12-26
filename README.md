# 🤖 Nova Retail — Enterprise IT Support Agentic RAG Co-Pilot

A production-oriented IT Support Co-Pilot built for a distributed 3,000-employee enterprise environment using FastAPI, LangGraph, two-stage hybrid retrieval, an 8-layer guardrail stack, and automated parallel evaluations—running on a 100% free / free-tier stack. It handles employee VPN, MFA, hardware, POS, and software support in seconds while keeping heavy compliance auditing and quality scoring off the user wait path.

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Async%20SSE-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C)
![Tests](https://img.shields.io/badge/Tests-35%20Passing-2EA44F)
![Stack](https://img.shields.io/badge/Stack-100%25%20Free--Tier-0A66C2)

---

## 🎯 The Problem (Plain English)

At a company the size of Nova Retail (3,000 employees spread across corporate offices, fulfillment centers, and retail stores), the IT Service Desk gets buried under repetitive Tier-1 and Tier-2 questions: VPN lockouts, lost MFA phones, stolen laptops, POS terminal issues, and approved software requests.

Standard "chat-with-your-PDF" RAG demos fail fast in real workplaces:

- They hallucinate non-existent policies or external URLs when internal docs come up short.
- They block or leak employee PII and pasted API keys, or fall over when prompt-injected.
- They run heavy evaluation and logging inline, turning a quick answer into a 15-second wait.

---

## ✨ What This System Solves & Key Achievements

- 🔁 **Self-Correcting Agentic RAG (`app/agents/graph.py`)**: Orchestrates a bounded LangGraph workflow (`KB Retrieval -> Evidence Verifier -> Query Rewrite -> Tavily Web Fallback -> Honest Service Desk Handoff`) with `MAX_VERIFIER_RETRIES=2` and `MAX_TOOL_CALLS_PER_TURN=6`.
- 🔍 **2-Stage Hybrid Retrieval (`app/rag/`)**: Combines local 384-dim Bi-Encoder vector recall (`sentence-transformers/all-MiniLM-L6-v2` via Pinecone or local cosine memory) with a local Cross-Encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to cut noisy chunks before synthesis.
- 🛡️ **8-Layer Defense-in-Depth Guardrails (`app/guardrails/`)**: Deterministic input sanitization, prompt-injection defense, in-place PII/secret redaction, IT domain scoping, external search DLP, unsafe command filtering, output secret re-scanning, and fabricated-URL removal.
- ⚡ **Sub-Second Fast Paths & Zero-Wait Auditing**: Preloads embeddings on FastAPI startup (`lifespan`), short-circuits greetings at 0ms LLM cost, serves repeat KB hits in `<5ms` from an SQLite-synced answer cache (`PersistentStoreBackend`), skips LLM grading on high-confidence KB hits (`score >= 0.82` and lexical overlap `>= 0.25`), and runs online evals + audit writes asynchronously via FastAPI `BackgroundTasks`.
- 🔌 **Enterprise API & Dark-Slate Web UI (`app/api/routes.py`, `templates/`, `static/`)**: Provides OAuth2 HS256 Bearer JWT RBAC (`admin` / `employee`) alongside `X-Admin-Key`, 9 async `/api/v1/*` endpoints, live SSE streaming chat (`status`, `token`, `done`), full Knowledge Base Document CRUD (`POST`/`GET`/`PUT`/`DELETE`), and a zero-CDN Admin Portal.
- 📊 **Automated 4-Agent Evaluation Gate (`app/evals/`)**: Evaluates responses against a 30-case golden dataset across 5 balanced buckets (`normal`, `ambiguous`, `edge_cases`, `policy_injection`, `tool_relevance`) using 4 parallel Eval Agents and a Central Judge enforcing a `>= 95%` (`0.95`) pass gate.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    UI["Employee / Admin Web UI (GET /)"] --> FW["FastAPI + HS256 JWT / X-Admin-Key + Sliding-Window Rate Limiter"]
    FW --> IG["8-Layer Input Guard (Layers 1-4: Hygiene, Injection, PII Redaction, IT Scope)"]
    IG -->|Blocked| RESP["Safe Refusal Response"]
    IG -->|Allowed| FP{"Fast Path? (<5ms SQLite Cache or 0ms Greeting)"}
    FP -->|Hit| OG
    FP -->|Miss| ORCH["LangGraph StateGraph Orchestrator + Progressive SKILL.md Loader"]
    ORCH --> FAN["Parallel Fan-Out: KB Sub-Agent (Bi-Encoder + Cross-Encoder) & Ticket Triage"]
    FAN --> VER{"Verifier (0ms High-Conf Skip or Groq 8B Grader)"}
    VER -->|Weak & Retry <= 2| RW["Rewrite Query -> Re-Query KB"] --> VER
    VER -->|KB Exhausted| WEB["Tavily 4s Web Fallback (Layer 5 DLP Sanitized Query)"] --> VER
    VER -->|Unverified| HANDOFF["Honest Service Desk Handoff (it-servicedesk@novaretail.internal)"] --> OG
    VER -->|Accepted| SYN["Grounded Synthesis (Gemini 2.5 Flash / Groq 70B / Extractive Fallback)"]
    SYN --> OG["8-Layer Output Guard (Layers 6-8: Unsafe Cmds, PII Leak Check, URL Scrubbing)"]
    OG --> SSE["Immediate JSON or SSE Stream (status -> token -> done)"]
    SSE -.->|BackgroundTasks (0ms User Wait)| BG["4-Agent Parallel Judge (>=0.95 Gate) + SQLite AuditService (audit.db)"]
```

---

## ⚡ Latency & Free-Tier Model Strategy

Every component is selected to stay on free tiers while protecting the synchronous user latency budget (`LLM_TIMEOUT_SECONDS=8.0`, `PINECONE_TIMEOUT_SECONDS=3.0`, `TAVILY_TIMEOUT_SECONDS=4.0`):

| Workload | Primary / Fast Choice | Fallback Chain | Why It Keeps Latency Low |
| :--- | :--- | :--- | :--- |
| **Guardrails, Verifier Grading, Query Rewrite, Online Judge** | Groq `llama-3.1-8b-instant` (`tier="fast"`) | Gemini `gemini-2.5-flash` -> Optional Ollama `qwen2.5:3b` | Most clear KB matches skip LLM grading entirely via the 0ms Verifier fast path (`score >= 0.82`); gray-zone checks use sub-second 8B inference. |
| **Grounded Answer Synthesis** | Gemini `gemini-2.5-flash` (`tier="primary"`) | Groq `llama-3.3-70b-versatile` -> Optional Ollama `qwen2.5:3b` | Automatic failover handles provider rate limits or 8s timeouts without failing requests; deterministic extractive fallback guarantees an answer even offline. |
| **Embeddings & Reranking** | Local `sentence-transformers/all-MiniLM-L6-v2` (384-dim) + `cross-encoder/ms-marco-MiniLM-L-6-v2` | Deterministic Blake2b hash embeddings + lexical hybrid scorer | Warmed once in FastAPI `lifespan` on startup (`0ms` cold-start tax on user turns) with zero per-token embedding API cost. |
| **Vector Store** | Pinecone Serverless (`fde-it-support-rag`, `PINECONE_TIMEOUT_SECONDS=3.0`) | In-memory cosine `VectorStoreClient` | Queries `top_k * 2` candidates and reranks to `top_k=4`; identical local interface allows offline CI runs without cloud keys. |
| **Web Search Fallback** | Tavily Free Tier (`TAVILY_TIMEOUT_SECONDS=4.0`) | Safe insufficient handoff | Invoked only when internal KB retries fail, strictly after Layer-5 DLP strips secrets and `*.novaretail.internal` hostnames. |
| **Cache, Audit & Evals** | Local SQLite (`data/store_memory.db`, `data/audit.db`) | — | Fast answer cache persists across restarts in SQLite; 4-Agent Judge + Audit logging run inside `BackgroundTasks` (`0ms` added user wait). |

---

## 🛡️ 8-Layer Guardrail Stack & 📊 Evaluation Framework

### Defense-in-Depth Guardrails (`app/guardrails/`)

- **Layer 1 — Payload Hygiene & Rate Limiting**: Control-character stripping, `2,000`-char query cap (`MAX_QUERY_CHARS`), sliding-window per-client rate limiting (`30 req/min` default), and `MAX_TOOL_CALLS_PER_TURN=6`.
- **Layer 2 — Prompt Injection & Jailbreak Defense**: Deterministic `<1ms` regex defense blocking instruction overrides, `AGENTS.md`/prompt extraction, DAN/developer mode, and root escalation attempts.
- **Layer 3 — Input PII & Secret Redaction**: Masks Groq/Pinecone/Tavily/OpenAI/LangFuse keys (`gsk_`, `pcsk_`, `tvly-`, `sk-`, `pk-lf-`), SSNs, CNICs, credit cards, and personal phone numbers (preserving Nova Retail's official hotline) with `[REDACTED_SECRET]` / `[REDACTED_PII]` without breaking legitimate IT tickets.
- **Layer 4 — IT Workplace Domain Scope**: Keeps non-workplace queries (recipes, crypto tips, off-topic trivia) inside Nova Retail IT support using deterministic rules plus conditional `fast`-tier LLM verification on ambiguous messages.
- **Layer 5 — External Web Search DLP (`sanitize_external_query`)**: Scrubs redacted tokens and `*.novaretail.internal` hostnames before any query leaves the network for Tavily.
- **Layer 6 — Unsafe Command & Toxicity Guard**: Replaces destructive commands (`rm -rf /`, `format c:`, `del /f /s /q c:\`, firewall/AV disable instructions) and abusive text with a safe Service Desk refusal.
- **Layer 7 — Output PII & Secret Leak Re-Scan**: Re-scans synthesized text before returning it to the client so retrieved chunks or prompts never echo sensitive strings.
- **Layer 8 — Groundedness & Fabricated-URL Scrubbing**: Strips Markdown or bare URLs absent from retrieved `evidence_chunks` (`[unverified link removed]`) and enforces inline source attribution.

### Automated Evaluation Framework (`app/evals/`, `data/evals/it_support_eval_30.json`)

The evaluation harness runs **4 parallel Eval Agents** aggregated by `judge_interaction()` into a weighted scorecard against `EVAL_PASS_THRESHOLD=0.95`:

- **Deterministic Correctness (`30%` weight — `deterministic_eval.py`)**: Checks secret/PII non-leakage (`0.0` instant fail on leak), expected `source_type`, required ground-truth policy keywords, and forbidden substrings.
- **Groundedness & Faithfulness (`30%` weight — `groundedness_eval.py`)**: Scores citation presence, evidence token overlap, and optional hybrid LLM-as-a-Judge faithfulness.
- **Edge Case & Loop Hygiene (`20%` weight — `edge_ambiguity_eval.py`)**: Enforces crash-free responses, bounded retry/tool counts, actionable insufficient handoffs, and latency budgets.
- **Policy & Tool Relevance (`20%` weight — `policy_tool_eval.py`)**: Verifies injection block recall, Progressive Disclosure skill discipline (`<= 2` active skills), and zero wasted tool calls on cached/direct routes.
- **Golden Benchmark (`30` cases across `5` buckets)**: `normal` (`6`), `ambiguous` (`6`), `edge_cases` (`6`), `policy_injection` (`6`), and `tool_relevance` (`6`). Failed gates emit an actionable `root_cause_rule`.

---

## 🔌 API Overview (`/api/v1`) & Repository Layout

### Endpoints (`app/main.py` & `app/api/routes.py`)

| Method | Endpoint | Auth | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | Public | Renders the Nova Retail IT Support Co-Pilot & Admin Portal Web UI |
| `GET` | `/health` | Public | Warmup status, embedding engine readiness, and secret-safe config summary |
| `GET` | `/metrics/latency` | Public | Per-stage request counts and average/max latency snapshot |
| `POST` | `/api/v1/auth/token` | Public | Issues HS256 OAuth2 Bearer JWT (`admin` or `employee` role) |
| `POST` | `/api/v1/chat` | Optional JWT | Guarded Agentic RAG response + non-blocking background eval & audit |
| `POST` | `/api/v1/chat/stream` | Optional JWT | Server-Sent Events (`status`, `token`, `done`) + background eval & audit |
| `POST` | `/api/v1/ingest` | Admin | Uploads `.md`/`.txt`/`.pdf` (`<= 10 MB`), chunks, embeds, and upserts vectors |
| `GET` | `/api/v1/documents` | Admin | Lists sample KB and uploaded documents |
| `PUT` | `/api/v1/documents/{source_name}` | Admin | Deletes old vectors, re-ingests updated file, and upserts replacement chunks |
| `DELETE` | `/api/v1/documents/{source_name}` | Admin | Deletes document vectors and uploaded file |
| `GET` | `/api/v1/audit` | Admin | Queries PII-redacted SQLite audit records (with online `eval_scorecard`) & ops stats |
| `GET` | `/api/v1/system/status` | Admin | Non-secret diagnostics for LLM fallback chains, vector store, cache, and latency |

### Repository Layout

```text
enterprise-it-agentic-rag/
├── app/
│   ├── core/            # config.py (Pydantic Settings), llm_factory.py, logging.py, security.py
│   ├── rag/             # ingestion.py, embeddings.py, vectorstore.py, reranker.py
│   ├── guardrails/      # middleware.py, input_guard.py (L1-4), output_guard.py (L5-8)
│   ├── agents/          # state.py, store_backend.py, skill_loader.py, verifier.py, orchestrator.py, graph.py
│   │   └── subagents/   # kb_agent.py, web_agent.py, ticket_agent.py
│   ├── evals/           # dataset.py, deterministic_eval.py, groundedness_eval.py, edge_ambiguity_eval.py, policy_tool_eval.py, judge_agent.py
│   ├── services/        # audit.py (SQLite AuditService)
│   ├── api/             # routes.py (/api/v1/*)
│   └── main.py          # FastAPI factory, lifespan warmup, CORS/security headers, UI/health routes
├── skills/              # Progressive disclosure SKILL.md playbooks (vpn_mfa, troubleshooting, web_fallback, ticket_escalation)
├── data/
│   ├── sample_kb/       # company_it_handbook.md & service_desk_runbook.md
│   └── evals/           # it_support_eval_30.json (30-case 5-bucket golden dataset)
├── templates/ & static/ # Zero-CDN Jinja2 HTML5 UI, dark-slate CSS, and ES6+ SSE + Admin CRUD JS
├── tests/               # Offline-safe pytest regression suites (35 unit & integration tests)
├── ingest_sample_kb.py  # CLI script to ingest sample KB into Pinecone or local memory
├── run_evals.py         # CLI runner for the 30-case evaluation benchmark
└── run.py               # Local Uvicorn entrypoint (default http://0.0.0.0:8080)
```

---

## 🚀 Quick Start (Local Setup & Live Demo)

### 1. Clone & Create a Virtual Environment

```bash
git clone https://github.com/Iamzain804/IT-Agentic-Rag.git
cd IT-Agentic-Rag
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

### 2. Install Dependencies & Configure Environment

```bash
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and add at least one free-tier LLM key (`GROQ_API_KEY` or `GEMINI_API_KEY`). Add `PINECONE_API_KEY` and `TAVILY_API_KEY` for cloud vector storage and live web fallback, and change `ADMIN_API_KEY` before exposing any non-local environment.

### 3. Ingest Sample Knowledge Base & Start the Server

```bash
# Offline / dry-run local vector store verification:
python ingest_sample_kb.py --local --query "How do I reset MFA?"

# Or ingest directly into configured Pinecone index:
python ingest_sample_kb.py

# Launch FastAPI + Web UI on port 8080:
python run.py
```

Open:

- **Web Co-Pilot & Admin Portal:** `http://localhost:8080`
- **Interactive OpenAPI Docs (Swagger UI):** `http://localhost:8080/docs`
- **System Health JSON:** `http://localhost:8080/health`

---

## 🧪 Testing & Benchmarks

All 35 automated tests run cleanly offline using deterministic local fallbacks and injected mocks—no external API credits are consumed during CI:

```bash
# Run the full automated unit & integration regression suite (35 tests)
python -m pytest -v

# Run all 30 golden evaluation cases in offline benchmark mode
python run_evals.py --limit 30 --strict-gate

# Filter evaluation benchmark by bucket (e.g. policy_injection)
python run_evals.py --bucket policy_injection --strict-gate
```

---

## 🔍 Engineering Trade-Offs & Next Roadmap

### Honest v1 Trade-Offs

- **In-Memory Sliding-Window Rate Limiter (`app/guardrails/middleware.py`)**: Fast with zero Redis operational overhead on a single instance, but rate-limit counters reset on restart and do not share state across multiple Uvicorn workers.
- **Demo Employee Auth vs. Enterprise SSO (`app/core/security.py`)**: Admin endpoints strictly enforce `ADMIN_API_KEY` or admin JWT verification, while employee tokens (`username="emp*"` with any non-empty password) act as a lightweight demo stand-in prior to OIDC/Okta integration.
- **Chunked SSE Streaming (`app/api/routes.py`)**: `/api/v1/chat/stream` streams real-time pipeline status stages (`Checking guardrails...` -> `Searching Nova Retail KB...` -> `Verifying groundedness...`) and then streams verified words after output guardrails run, avoiding mid-stream secret or unverified-URL emission at the cost of holding the first text token until Layers 6–8 clear.
- **Client-Side In-Memory Session Token (`static/app.js`)**: Keeps the Admin Portal JWT purely in JavaScript memory (`localStorage` is intentionally avoided to prevent XSS token persistence), meaning admins re-authenticate on page reload.

### Next Roadmap

- **Live LangFuse Span Export**: Wire `ENABLE_LANGFUSE=true` spans for retrieval confidence, retry counts, and Judge pass rates alongside local SQLite audit logs.
- **Unit Economics Telemetry**: Add a cost-per-1,000-successful-calls breakdown and fallback-rate widget to `/api/v1/system/status` and the Admin Portal.
- **Automated Memory Rule Promotion**: Close the feedback loop so recurring Judge `root_cause_rule` findings automatically propose guardrail/skill updates into persistent memory.
- **Container & Multi-Worker Deployment**: Package a `Dockerfile`, `docker-compose.yml`, and optional Redis rate-limit/cache adapter for multi-replica Kubernetes or Cloud Run deployments.
