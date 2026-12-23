"""Phase 2 unit and integration tests for StoreBackend, SkillLoader, sub-agents, verifier, and LangGraph."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

from app.agents.graph import run_agentic_rag
from app.agents.skill_loader import SkillLoader
from app.agents.state import RetrievedChunk, SubAgentOutput
from app.agents.store_backend import PersistentStoreBackend
from app.agents.subagents import run_kb_subagent, run_ticket_subagent, run_web_subagent
from app.agents.verifier import verify_evidence
from app.guardrails.middleware import ToolCallBudget
from app.rag.embeddings import get_embedding_engine
from app.rag.ingestion import ingest_directory
from app.rag.reranker import get_reranker
from app.rag.vectorstore import VectorStoreClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _build_seeded_local_store() -> VectorStoreClient:
    chunks = ingest_directory(PROJECT_ROOT / "data" / "sample_kb")
    store = VectorStoreClient(
        embedding_engine=get_embedding_engine(),
        force_local=True,
        reranker=get_reranker(),
    )
    store.upsert_chunks(chunks)
    return store


def test_store_backend_sqlite_restart_persistence_and_ttl(tmp_path: Path) -> None:
    """Verify SQLite restart persistence, normalized fast cache lookup, and TTL expiry."""
    db_file = tmp_path / "test_store.db"
    store1 = PersistentStoreBackend(db_path=db_file)
    store1.put(("user", "emp_42"), "profile", {"dept": "Finance", "os": "Windows"})
    store1.cache_answer(
        "How do I reset VPN?",
        {"answer": "Use Nova SSO portal", "citations": ["company_it_handbook.md"]},
    )

    store2 = PersistentStoreBackend(db_path=db_file)
    assert store2.get(("user", "emp_42"), "profile") == {
        "dept": "Finance",
        "os": "Windows",
    }
    cached = store2.get_cached_answer("  how do i reset vpn  ")
    assert cached is not None
    assert "Nova SSO" in cached["answer"]

    store2.put(("cache", "temp"), "short", {"x": 1}, ttl_seconds=0)
    time.sleep(0.02)
    assert store2.get(("cache", "temp"), "short") is None


def test_skill_loader_progressive_disclosure() -> None:
    """Verify SkillLoader indexes 4 skills and matches only query-relevant SKILL.md files."""
    loader = SkillLoader(PROJECT_ROOT / "skills")
    all_skills = loader.list_skills()
    assert len(all_skills) == 4

    matched_vpn = loader.match_skills("My VPN and MFA authenticator are locked out")
    assert any("vpn" in skill.metadata.name.lower() for skill in matched_vpn)

    matched_laptop = loader.match_skills(
        "My laptop was stolen at the airport, need P1 escalation"
    )
    assert any(
        "ticket" in skill.metadata.name.lower() or "escalat" in skill.metadata.name.lower()
        for skill in matched_laptop
    )

    assert loader.match_skills("what is the weather on mars") == []


def test_parallel_subagents_budget_and_timeout() -> None:
    """Verify parallel KB/Web/Ticket execution, tool budget tracking, and web timeout."""
    store = _build_seeded_local_store()

    def mock_tavily(query: str, limit: int) -> list[dict[str, object]]:
        return [
            {
                "title": "GlobalProtect Troubleshooting",
                "url": "https://docs.paloaltonetworks.com/gp",
                "content": "Restart PanGPS service to resolve VPN tunnel drops.",
                "score": 0.88,
            }
        ]

    def slow_tavily(query: str, limit: int) -> list[dict[str, object]]:
        time.sleep(0.2)
        return []

    async def scenario() -> None:
        budget = ToolCallBudget(max_calls=6)
        kb_res, web_res, tkt_res = await asyncio.gather(
            run_kb_subagent("My laptop was stolen at the airport", vector_store=store, budget=budget),
            run_web_subagent("GlobalProtect VPN tunnel drops", budget=budget, search_fn=mock_tavily),
            run_ticket_subagent("My laptop was stolen at the airport", budget=budget),
        )
        assert kb_res.agent_name == "kb_agent"
        assert len(kb_res.chunks) >= 1 and kb_res.chunks[0].origin == "kb"
        assert web_res.agent_name == "web_agent" and web_res.status == "ok"
        assert web_res.chunks[0].url is not None and web_res.chunks[0].url.startswith("https://")
        assert tkt_res.agent_name == "ticket_agent" and "P1" in tkt_res.summary
        assert "security@novaretail.internal" in tkt_res.chunks[0].content
        assert budget.remaining == 3

        timeout_res = await run_web_subagent(
            "slow query",
            timeout_seconds=0.05,
            search_fn=slow_tavily,
        )
        assert timeout_res.status == "timeout"

    asyncio.run(scenario())


def test_verifier_fast_path_skips_llm_and_enforces_retry_cap() -> None:
    """Verify 0ms fast-path LLM skip and bounded retry -> web fallback -> insufficient transitions."""

    async def must_not_call(*args: object, **kwargs: object) -> object:
        raise AssertionError("Fast path should NOT invoke LLM!")

    async def mock_reject_llm(messages: object, tier: str = "fast", **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            content=json.dumps(
                {
                    "grounded": False,
                    "reason": "Off-topic chunk",
                    "missing_facts": ["MFA reset steps"],
                }
            )
        )

    async def scenario() -> None:
        high_chunk = RetrievedChunk(
            chunk_id="c1",
            source="company_it_handbook.md",
            title="VPN Access",
            content="Reset GlobalProtect VPN via Nova SSO portal",
            score=0.91,
            origin="kb",
        )
        v_fast = await verify_evidence(
            "How do I reset VPN?",
            SubAgentOutput(
                agent_name="kb_agent",
                status="ok",
                chunks=[high_chunk],
                confidence=0.91,
            ),
            source="kb",
            llm_invoker=must_not_call,
        )
        assert v_fast.passed is True and v_fast.action == "accept"

        empty_kb = SubAgentOutput(agent_name="kb_agent", status="weak", chunks=[], confidence=0.0)
        v_retry = await verify_evidence("MFA locked", empty_kb, source="kb", retry_count=0)
        assert v_retry.passed is False and v_retry.action == "retry_rewrite" and v_retry.retry_count == 1

        mid_chunk = RetrievedChunk(
            chunk_id="c2",
            source="company_it_handbook.md",
            title="VPN",
            content="Use SSO portal",
            score=0.55,
            origin="kb",
        )
        v_web = await verify_evidence(
            "MFA locked",
            SubAgentOutput(agent_name="kb_agent", status="ok", chunks=[mid_chunk], confidence=0.55),
            source="kb",
            retry_count=1,
            llm_invoker=mock_reject_llm,
        )
        assert v_web.passed is False and v_web.action == "fallback_web"

        empty_web = SubAgentOutput(agent_name="web_agent", status="weak", chunks=[], confidence=0.0)
        v_insuff = await verify_evidence(
            "MFA locked",
            empty_web,
            source="web",
            retry_count=1,
            web_already_tried=True,
        )
        assert v_insuff.passed is False and v_insuff.action == "insufficient"

    asyncio.run(scenario())


def test_graph_greeting_kb_triage_and_cache_hit(tmp_path: Path) -> None:
    """Verify LangGraph greeting fast-path, KB+Ticket parallel execution, and cache hit."""
    store = _build_seeded_local_store()
    mem = PersistentStoreBackend(db_path=tmp_path / "graph_happy.db")
    skills = SkillLoader(PROJECT_ROOT / "skills")

    async def mock_llm(messages: object, tier: str = "primary", **kwargs: object) -> SimpleNamespace:
        if tier == "fast":
            return SimpleNamespace(
                content=json.dumps({"grounded": True, "reason": "Verified", "missing_facts": []})
            )
        return SimpleNamespace(
            content=(
                "Report stolen laptops within 1 hour to security@novaretail.internal "
                "[company_it_handbook.md]."
            )
        )

    async def scenario() -> None:
        s1 = await run_agentic_rag(
            "Hello!",
            vector_store=store,
            store_backend=mem,
            skill_loader=skills,
            llm_invoker=mock_llm,
        )
        assert s1["source_type"] == "direct" and bool(s1["final_answer"])

        s2 = await run_agentic_rag(
            "My laptop was stolen, what should I do?",
            vector_store=store,
            store_backend=mem,
            skill_loader=skills,
            llm_invoker=mock_llm,
        )
        assert s2["source_type"] == "kb"
        assert len(s2["citations"]) >= 1
        assert len(s2["todos"]) >= 3

        s3 = await run_agentic_rag(
            "my laptop was stolen what should i do",
            vector_store=store,
            store_backend=mem,
            skill_loader=skills,
            llm_invoker=mock_llm,
        )
        assert s3["source_type"] == "cache"
        assert s3["latency"]["cache_hit"] is True

    asyncio.run(scenario())


def test_graph_self_correction_rewrite_and_web_fallback(tmp_path: Path) -> None:
    """Verify empty KB triggers rewrite retry and Tavily web fallback with URL citations."""
    mem = PersistentStoreBackend(db_path=tmp_path / "graph_web.db")
    skills = SkillLoader(PROJECT_ROOT / "skills")
    empty_store = VectorStoreClient(
        embedding_engine=get_embedding_engine(),
        force_local=True,
        reranker=get_reranker(),
    )

    async def mock_llm(messages: object, tier: str = "primary", **kwargs: object) -> SimpleNamespace:
        if tier == "fast":
            if "rewrite" in str(messages).lower():
                return SimpleNamespace(content="Windows 11 DNS flush troubleshooting")
            return SimpleNamespace(
                content=json.dumps({"grounded": True, "reason": "Verified", "missing_facts": []})
            )
        return SimpleNamespace(
            content="Run ipconfig /flushdns to clear DNS cache [External DNS Guide (https://example.com/dns)]."
        )

    def mock_tavily(query: str, limit: int) -> list[dict[str, object]]:
        return [
            {
                "title": "External DNS Guide",
                "url": "https://example.com/dns",
                "content": "Flush DNS cache using ipconfig /flushdns.",
                "score": 0.90,
            }
        ]

    state = asyncio.run(
        run_agentic_rag(
            "How to flush DNS on Windows 11?",
            vector_store=empty_store,
            store_backend=mem,
            skill_loader=skills,
            llm_invoker=mock_llm,
            web_search_fn=mock_tavily,
        )
    )
    assert state["retry_count"] >= 1
    assert state["source_type"] == "web"
    assert any("https://example.com/dns" in citation for citation in state["citations"])


def test_graph_insufficient_evidence_honest_handoff(tmp_path: Path) -> None:
    """Verify empty KB and empty web return honest insufficient Service Desk handoff."""
    mem = PersistentStoreBackend(db_path=tmp_path / "graph_insuff.db")
    skills = SkillLoader(PROJECT_ROOT / "skills")
    empty_store = VectorStoreClient(
        embedding_engine=get_embedding_engine(),
        force_local=True,
        reranker=get_reranker(),
    )

    async def mock_llm(messages: object, tier: str = "primary", **kwargs: object) -> SimpleNamespace:
        if tier == "fast" and "rewrite" in str(messages).lower():
            return SimpleNamespace(content="Nova Retail obscure legacy ERP error code")
        return SimpleNamespace(
            content=json.dumps(
                {
                    "grounded": False,
                    "reason": "No verified evidence",
                    "missing_facts": ["verified KB"],
                }
            )
        )

    state = asyncio.run(
        run_agentic_rag(
            "How do I configure legacy mainframe printer X99?",
            vector_store=empty_store,
            store_backend=mem,
            skill_loader=skills,
            llm_invoker=mock_llm,
            web_search_fn=lambda q, n: [],
        )
    )
    assert state["source_type"] == "insufficient"
    assert "it-servicedesk@novaretail.internal" in state["final_answer"]
