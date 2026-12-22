"""Phase 1 unit and integration tests for LLM routing, KB ingestion, embeddings, reranker, and vector store."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.agents.state import RetrievedChunk
from app.core.llm_factory import (
    AllLLMProvidersFailedError,
    LLMProviderUnavailableError,
    ainvoke_with_fallback,
    get_fallback_chain,
    resolve_model_name,
)
from app.rag.embeddings import cosine_similarity, get_embedding_engine
from app.rag.ingestion import IngestionError, ingest_directory, ingest_file
from app.rag.reranker import RerankerEngine, get_reranker
from app.rag.vectorstore import VectorStoreClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_llm_factory_tiered_routing_and_timeout_failover() -> None:
    """Verify tiered provider chains, Groq 70B resolution, and timeout failover."""
    assert get_fallback_chain("fast")[:2] == ["groq", "gemini"]
    assert get_fallback_chain("primary")[:2] == ["gemini", "groq"]
    assert resolve_model_name("groq", "fast") == "llama-3.1-8b-instant"
    assert resolve_model_name("groq", "primary") == "llama-3.3-70b-versatile"

    class SlowGemini:
        async def ainvoke(self, messages: object) -> SimpleNamespace:
            await asyncio.sleep(0.2)
            return SimpleNamespace(content="late response")

    class FastGroqBackup:
        async def ainvoke(self, messages: object) -> SimpleNamespace:
            return SimpleNamespace(content="Connect via GlobalProtect SSO portal.")

    def mock_builder(
        provider: str,
        tier: str = "primary",
        temperature: float = 0.0,
        settings: object = None,
    ) -> object:
        if provider == "gemini":
            return SlowGemini()
        if provider == "groq":
            return FastGroqBackup()
        raise LLMProviderUnavailableError(f"{provider} disabled")

    result = asyncio.run(
        ainvoke_with_fallback(
            messages="How do I connect to VPN?",
            tier="primary",
            timeout_seconds=0.05,
            model_builder=mock_builder,
        )
    )
    assert result.provider == "groq"
    assert result.model == "llama-3.3-70b-versatile"
    assert result.used_fallback is True
    assert "GlobalProtect" in result.content


def test_llm_factory_all_providers_failed_error() -> None:
    """Verify AllLLMProvidersFailedError is raised when every provider fails."""

    def always_fail(
        provider: str,
        tier: str = "fast",
        temperature: float = 0.0,
        settings: object = None,
    ) -> object:
        raise LLMProviderUnavailableError(f"{provider} unavailable")

    with pytest.raises(AllLLMProvidersFailedError):
        asyncio.run(ainvoke_with_fallback("hello", tier="fast", model_builder=always_fail))


def test_sample_kb_ingestion_deterministic_and_flat_metadata() -> None:
    """Verify Nova Retail KB ingestion produces deterministic IDs and flat metadata."""
    kb_dir = PROJECT_ROOT / "data" / "sample_kb"
    chunks_run1 = ingest_directory(kb_dir)
    chunks_run2 = ingest_directory(kb_dir)

    assert len(chunks_run1) >= 8
    assert [c.chunk_id for c in chunks_run1] == [c.chunk_id for c in chunks_run2]
    assert len({c.chunk_id for c in chunks_run1}) == len(chunks_run1)

    sources = {c.source for c in chunks_run1}
    assert "company_it_handbook.md" in sources
    assert "service_desk_runbook.md" in sources

    for chunk in chunks_run1:
        for val in chunk.metadata.values():
            assert isinstance(val, (str, int))


def test_ingestion_rejects_unsupported_extension() -> None:
    """Verify IngestionError is raised for unsupported file extensions."""
    with pytest.raises(IngestionError):
        ingest_file(PROJECT_ROOT / "data" / "sample_kb" / "fake_malware.exe")


def test_embedding_engine_warmup_normalization_and_similarity() -> None:
    """Verify 384-dim unit-normalized embeddings and semantic similarity ordering."""
    engine = get_embedding_engine()
    status = engine.warmup()
    assert status["warmed_up"] is True
    assert status["dimension"] == 384

    v_vpn1 = engine.embed_query("How do I reset my Nova Retail VPN password?")
    v_vpn2 = engine.embed_query("VPN password reset steps for Nova Retail")
    v_other = engine.embed_query("chocolate cake baking oven recipe")

    assert len(v_vpn1) == 384
    norm = math.sqrt(sum(x * x for x in v_vpn1))
    assert abs(norm - 1.0) < 1e-3
    assert cosine_similarity(v_vpn1, v_vpn2) > cosine_similarity(v_vpn1, v_other)


def test_reranker_promotes_exact_policy_match() -> None:
    """Verify RerankerEngine promotes exact policy match over higher-initial-score noise."""
    reranker = RerankerEngine(allow_fallback=True)
    irrelevant = RetrievedChunk(
        chunk_id="noise-1",
        source="cafeteria.md",
        title="Office Cafeteria Menu",
        content="Today's lunch menu features pasta, tomato soup, and fresh salad.",
        score=0.78,
        origin="kb",
    )
    exact_policy = RetrievedChunk(
        chunk_id="policy-1",
        source="company_it_handbook.md",
        title="Lost or Stolen Laptop Protocol (P1 Critical)",
        content=(
            "Report a lost or stolen corporate laptop within 1 hour to "
            "security@novaretail.internal for MDM remote wipe."
        ),
        score=0.72,
        origin="kb",
    )

    reranked = reranker.rerank(
        query="How do I report a lost or stolen laptop?",
        chunks=[irrelevant, exact_policy],
        top_k=2,
    )
    assert len(reranked) == 2
    assert reranked[0].chunk_id == "policy-1"
    assert all(0.0 <= item.score <= 1.0 for item in reranked)


def test_vectorstore_upsert_reranked_query_and_delete() -> None:
    """Verify end-to-end local store upsert, reranked aquery, and source deletion."""
    chunks = ingest_directory(PROJECT_ROOT / "data" / "sample_kb")
    store = VectorStoreClient(
        embedding_engine=get_embedding_engine(),
        force_local=True,
        reranker=get_reranker(),
    )
    upserted = store.upsert_chunks(chunks)
    assert upserted["upserted"] == len(chunks)
    assert upserted["backend"] == "local_memory"

    laptop_hits = asyncio.run(
        store.aquery("How do I report a lost or stolen laptop?", top_k=3, use_reranker=True)
    )
    assert len(laptop_hits) == 3
    assert all(0.0 <= h.score <= 1.0 and h.origin == "kb" for h in laptop_hits)
    assert any(
        "lost" in h.content.lower() or "stolen" in h.content.lower()
        for h in laptop_hits
    )

    vpn_hits = asyncio.run(
        store.aquery("GlobalProtect VPN access policy", top_k=3, use_reranker=True)
    )
    assert any("vpn" in h.content.lower() for h in vpn_hits)

    deleted = store.delete_by_source("service_desk_runbook.md")
    assert deleted >= 1
