"""Internal Nova Retail Knowledge Base retrieval sub-agent."""

from __future__ import annotations

import time

from app.agents.state import SubAgentOutput
from app.core.logging import get_logger
from app.guardrails.middleware import StageTimeoutError, ToolBudgetExceededError, ToolCallBudget
from app.rag.vectorstore import VectorStoreClient, get_vector_store

logger = get_logger(__name__)

_KB_OK_CONFIDENCE_THRESHOLD = 0.45


async def run_kb_subagent(
    query: str,
    vector_store: VectorStoreClient | None = None,
    budget: ToolCallBudget | None = None,
    top_k: int | None = None,
    use_reranker: bool = True,
) -> SubAgentOutput:
    """Query the internal KB vector store with bounded budget and graceful failure."""
    t0 = time.perf_counter()

    if budget is not None:
        try:
            budget.consume("kb_search")
        except ToolBudgetExceededError as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            logger.warning(
                "KB sub-agent skipped due to tool budget exhaustion",
                extra={"stage": "subagent_kb", "latency_ms": latency_ms},
            )
            return SubAgentOutput(
                agent_name="kb_agent",
                status="failed",
                error=str(exc),
                latency_ms=latency_ms,
            )

    store = vector_store or get_vector_store()
    try:
        chunks = await store.aquery(query, top_k=top_k, use_reranker=use_reranker)
        confidence = round(chunks[0].score, 4) if chunks else 0.0
        status = "ok" if (chunks and confidence >= _KB_OK_CONFIDENCE_THRESHOLD) else "weak"
        summary = (
            f"Retrieved {len(chunks)} KB chunk(s); top match "
            f"'{chunks[0].source} | {chunks[0].title}' (score={confidence:.2f})."
            if chunks
            else "No matching internal KB chunks found."
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.info(
            "KB sub-agent completed",
            extra={
                "stage": "subagent_kb",
                "latency_ms": latency_ms,
                "metadata": {
                    "status": status,
                    "confidence": confidence,
                    "chunks": len(chunks),
                },
            },
        )
        return SubAgentOutput(
            agent_name="kb_agent",
            status=status,
            chunks=chunks,
            summary=summary,
            confidence=confidence,
            latency_ms=latency_ms,
        )
    except StageTimeoutError as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.warning(
            "KB sub-agent timed out",
            extra={"stage": "subagent_kb", "latency_ms": latency_ms, "metadata": {"status": "timeout"}},
        )
        return SubAgentOutput(
            agent_name="kb_agent",
            status="timeout",
            error=str(exc),
            latency_ms=latency_ms,
        )
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.warning(
            "KB sub-agent failed",
            extra={
                "stage": "subagent_kb",
                "latency_ms": latency_ms,
                "metadata": {"status": "failed", "error": str(exc)},
            },
        )
        return SubAgentOutput(
            agent_name="kb_agent",
            status="failed",
            error=str(exc),
            latency_ms=latency_ms,
        )
