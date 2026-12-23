"""Tavily free-tier web search fallback sub-agent with strict timeout and URL citations."""

from __future__ import annotations

import asyncio
import hashlib
import re
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

from app.agents.state import RetrievedChunk, SubAgentOutput
from app.core.config import get_settings
from app.core.logging import get_logger
from app.guardrails.middleware import (
    StageTimeoutError,
    ToolBudgetExceededError,
    ToolCallBudget,
    run_with_timeout,
)
from app.guardrails.output_guard import sanitize_external_query

logger = get_logger(__name__)

_MD_LINK_RE = re.compile(r"^\[[^\]]*\]\((https?://[^)]+)\)$")


def _normalize_url(raw_url: Any) -> str | None:
    if not raw_url:
        return None
    text = str(raw_url).strip()
    match = _MD_LINK_RE.match(text)
    if match:
        return match.group(1)
    return text or None


async def run_web_subagent(
    query: str,
    budget: ToolCallBudget | None = None,
    max_results: int | None = None,
    timeout_seconds: float | None = None,
    search_fn: Callable[[str, int], list[dict[str, Any]]] | None = None,
) -> SubAgentOutput:
    """Run bounded-timeout Tavily web fallback search and return cited RetrievedChunks."""
    t0 = time.perf_counter()
    settings = get_settings()

    if budget is not None:
        try:
            budget.consume("web_search")
        except ToolBudgetExceededError as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            logger.warning(
                "Web sub-agent skipped due to tool budget exhaustion",
                extra={"stage": "subagent_web", "latency_ms": latency_ms},
            )
            return SubAgentOutput(
                agent_name="web_agent",
                status="failed",
                error=str(exc),
                latency_ms=latency_ms,
            )

    limit = max_results if max_results is not None else settings.TAVILY_MAX_RESULTS
    timeout = timeout_seconds if timeout_seconds is not None else settings.TAVILY_TIMEOUT_SECONDS

    fn = search_fn
    if fn is None:
        if not settings.is_tavily_configured:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            logger.warning(
                "Web sub-agent unavailable: Tavily API key not configured",
                extra={"stage": "subagent_web", "latency_ms": latency_ms},
            )
            return SubAgentOutput(
                agent_name="web_agent",
                status="failed",
                error="Tavily API key not configured",
                latency_ms=latency_ms,
            )

        try:
            from tavily import TavilyClient
        except ImportError as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return SubAgentOutput(
                agent_name="web_agent",
                status="failed",
                error=f"tavily-python package not installed: {exc}",
                latency_ms=latency_ms,
            )

        client = TavilyClient(api_key=settings.TAVILY_API_KEY.get_secret_value())

        def _tavily_search(q: str, n: int) -> list[dict[str, Any]]:
            response = client.search(query=q, max_results=n)
            if isinstance(response, dict):
                return list(response.get("results", []))
            return []

        fn = _tavily_search

    try:
        safe_query = sanitize_external_query(query)
        if not safe_query:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return SubAgentOutput(
                agent_name="web_agent",
                status="weak",
                summary="Query contained no safe public search terms after sanitization.",
                latency_ms=latency_ms,
            )

        raw_results, _ = await run_with_timeout(
            asyncio.to_thread(fn, safe_query, limit),
            timeout_seconds=timeout,
            stage_name="tavily_web_search",
        )

        chunks: list[RetrievedChunk] = []
        for idx, item in enumerate(raw_results or []):
            content = str(item.get("content", "")).strip()
            if not content:
                continue

            url = _normalize_url(item.get("url"))
            parsed_host = urlparse(url).netloc if url else ""
            source = parsed_host or url or "web"
            title = str(item.get("title") or "Web Result").strip() or "Web Result"
            raw_score = float(item.get("score", 0.5))
            clamped_score = round(max(0.0, min(1.0, raw_score)), 6)
            hash8 = hashlib.sha256(f"{url}:{content[:100]}".encode("utf-8")).hexdigest()[:8]

            chunks.append(
                RetrievedChunk(
                    chunk_id=f"web_{idx}_{hash8}",
                    source=source,
                    title=title,
                    content=content,
                    score=clamped_score,
                    origin="web",
                    url=url,
                )
            )

        chunks.sort(key=lambda item: item.score, reverse=True)
        confidence = round(chunks[0].score, 4) if chunks else 0.0
        status = "ok" if chunks else "weak"
        summary = (
            f"Retrieved {len(chunks)} web fallback result(s); top source '{chunks[0].source}'."
            if chunks
            else "No valid web fallback results returned."
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.info(
            "Web sub-agent completed",
            extra={
                "stage": "subagent_web",
                "latency_ms": latency_ms,
                "metadata": {"status": status, "chunks": len(chunks), "confidence": confidence},
            },
        )
        return SubAgentOutput(
            agent_name="web_agent",
            status=status,
            chunks=chunks,
            summary=summary,
            confidence=confidence,
            latency_ms=latency_ms,
        )
    except StageTimeoutError as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.warning(
            "Web sub-agent timed out",
            extra={"stage": "subagent_web", "latency_ms": latency_ms, "metadata": {"status": "timeout"}},
        )
        return SubAgentOutput(
            agent_name="web_agent",
            status="timeout",
            error=str(exc),
            latency_ms=latency_ms,
        )
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.warning(
            "Web sub-agent failed",
            extra={
                "stage": "subagent_web",
                "latency_ms": latency_ms,
                "metadata": {"status": "failed", "error": str(exc)},
            },
        )
        return SubAgentOutput(
            agent_name="web_agent",
            status="failed",
            error=str(exc),
            latency_ms=latency_ms,
        )
