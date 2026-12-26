# AGENTS.md — Nova Retail Enterprise IT Support Co-Pilot

## 1. Project Identity
- **Project**: Enterprise IT Support Agentic RAG Co-Pilot
- **Client**: Nova Retail (3,000 employees across corporate HQ, distribution centers, and retail stores)
- **Mission**: Deliver 1.5s–3.5s grounded IT troubleshooting, policy-safe responses, and automated escalation using a 100% free / free-tier stack.

## 2. Locked Tech Stack & Tiered Free Model Routing
- **Fast Path LLM**: Groq (`llama-3.1-8b-instant`) for intent classification, fast guardrail checks, and lightweight sub-agent execution.
- **Reasoning & Synthesis LLM**: Google Gemini (`gemini-2.5-flash`) for orchestration, complex synthesis, Verifier loop checks, and async Judge/Eval scoring.
- **Optional Local LLM**: Ollama for offline/local development fallback.
- **Embeddings**: Local HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (384-dim, local CPU).
- **Vector Store**: Pinecone free tier (384-dim cosine index).
- **Web Fallback**: Tavily free tier (scoped public IT documentation fallback).
- **Observability**: LangFuse free tier + local structured audit persistence.
- **Database**: Local SQLite (`data/*.db`).

## 3. Non-Negotiable Architecture Rules
- **Non-Blocking Post-Processing**: Never block user responses with the 4 Eval Agents, Judge Agent, Self-Improving Memory Agent, or audit writes. Always run them asynchronously via FastAPI `BackgroundTasks` (0ms added to user wait).
- **Bounded Execution & Retries**: Always enforce max tool calls, explicit per-API timeouts on external calls, and a strict Verifier cap of max 2 retries.
- **Persistent Memory Sync**: Always synchronize `StoreBackend` (`InMemoryStore`) writes to persistent SQLite so application restarts never wipe learned memory or session state.
- **Centralized Configuration**: Never hardcode API keys or secrets; always read environment settings through `app/core/config.py`.
- **Clean Python Packaging**: Maintain `__init__.py` docstrings in every package directory so absolute imports (`from app.core...`) resolve reliably across OS environments.

## 4. Learned Rules (Auto-Updated by Loop Engineering)
- `[YYYY-MM-DD] [Category]`: `<Verified rule learned from self-check, eval failure, or production trace>`
- `[2026-12-22] [Packaging]`: `pytest.ini` configures `pythonpath = .` so `from app...` imports work reliably across OS environments.
- `[2026-12-22] [Context Efficiency]`: Keep all `skills/*/SKILL.md` files under 50 lines with YAML frontmatter (`name`, `description`, `triggers`) to prevent context bloat and latency spikes.
- `[2026-12-23] [Retrieval Precision]`: Always run retrieval as a 2-stage pipeline (`top_k * 2` vector recall -> Cross-Encoder / hybrid rerank to `top_k`) for high precision within latency budgets.
- `[2026-12-23] [Offline Testing]`: Keep all unit tests offline-safe using injected mock builders and local vector/reranker fallbacks so CI never depends on external API keys.
- `[2026-12-24] [Cache Hygiene]`: Cache ONLY verified `source_type == "kb"` answers in `PersistentStoreBackend`; never cache weak, web-fallback, or insufficient responses.
- `[2026-12-24] [Latency Fast-Path]`: Always short-circuit high-confidence KB matches (`score >= 0.82` and lexical overlap `>= 0.25`) at the Verifier to eliminate unnecessary LLM grading latency.
- `[2026-12-24] [Defense-in-Depth]`: Enforce 8-layer defense-in-depth guardrails (deterministic <10ms Layers 1–3 & 5–8 + conditional Layer 4) and always sanitize internal domains/secrets before external Tavily search.
- `[2026-12-24] [RBAC & Audit]`: Enforce RBAC (`401` unauthenticated vs `403` non-admin), in-memory UI Bearer tokens, and non-blocking `BackgroundTasks` audit persistence with PII redaction.
- `[2026-12-26] [Eval Architecture]`: Keep the 4 Eval Agents + Central Judge (`>= 0.95` gate) off the synchronous user path via `BackgroundTasks`, and keep deterministic PII/secret leak checks failing immediately at `score=0.0`.
- `[2026-12-26] [Offline Benchmark]`: Run offline 30-case regression benchmarks cleanly using deterministic mock invokers + local `VectorStoreClient`, preserving extractive chunk slices (`[:650]`) so ground-truth keywords and citations stay intact.
