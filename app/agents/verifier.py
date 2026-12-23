"""Verifier Agent and bounded Loop-Engineering retry controller."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from app.agents.state import SubAgentOutput, VerifierVerdict
from app.core.config import get_settings
from app.core.llm_factory import ainvoke_with_fallback
from app.core.logging import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
_FALLBACK_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "how",
        "what",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "can",
        "you",
        "your",
        "does",
        "did",
        "will",
        "have",
        "has",
        "not",
        "into",
        "about",
        "when",
        "where",
        "why",
        "who",
    }
)


def _lexical_overlap(query: str, text: str) -> float:
    """Compute normalized token overlap in [0.0, 1.0] between query and evidence text."""
    q_tokens = {tok for tok in _TOKEN_RE.findall(query.lower()) if tok not in _STOPWORDS}
    if not q_tokens:
        q_tokens = {tok for tok in _FALLBACK_TOKEN_RE.findall(query.lower()) if tok not in _STOPWORDS}
    if not q_tokens:
        return 0.0

    t_tokens = set(_FALLBACK_TOKEN_RE.findall(text.lower()))
    overlap = len(q_tokens & t_tokens) / len(q_tokens)
    return max(0.0, min(1.0, overlap))


def _parse_grader_json(raw_text: str) -> tuple[bool, str, list[str]] | None:
    """Safely extract (grounded, reason, missing_facts) from LLM JSON output."""
    if not isinstance(raw_text, str):
        return None
    cleaned = raw_text.strip()
    if not cleaned:
        return None

    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    if not cleaned.startswith("{"):
        start_idx = cleaned.find("{")
        end_idx = cleaned.rfind("}")
        if start_idx != -1 and end_idx > start_idx:
            cleaned = cleaned[start_idx : end_idx + 1]

    try:
        parsed = json.loads(cleaned)
    except (ValueError, TypeError):
        return None

    if not isinstance(parsed, dict) or not isinstance(parsed.get("grounded"), bool):
        return None

    grounded = bool(parsed["grounded"])
    reason = str(parsed.get("reason") or "Evidence graded by fast LLM.").strip()
    raw_missing = parsed.get("missing_facts") or []
    missing_facts = (
        [str(item).strip() for item in raw_missing if str(item).strip()]
        if isinstance(raw_missing, list)
        else []
    )
    return grounded, reason, missing_facts


def _extract_response_text(response: Any) -> str:
    if isinstance(response, str):
        return response
    content = getattr(response, "content", response)
    return "" if content is None else str(content)


def _decide_ungrounded_action(
    source: Literal["kb", "web"],
    retry_count: int,
    max_retries: int,
    web_already_tried: bool,
    reason: str,
    missing_facts: list[str],
) -> VerifierVerdict:
    if source == "kb" and retry_count < 1 and max_retries >= 1:
        return VerifierVerdict(
            passed=False,
            action="retry_rewrite",
            reason=reason,
            missing_facts=missing_facts,
            retry_count=min(retry_count + 1, max_retries),
        )
    if source == "kb" and not web_already_tried:
        return VerifierVerdict(
            passed=False,
            action="fallback_web",
            reason=reason,
            missing_facts=missing_facts,
            retry_count=min(retry_count, max_retries),
        )
    return VerifierVerdict(
        passed=False,
        action="insufficient",
        reason=reason,
        missing_facts=missing_facts,
        retry_count=min(retry_count, max_retries),
    )


async def verify_evidence(
    query: str,
    subagent_output: SubAgentOutput,
    source: Literal["kb", "web"] = "kb",
    retry_count: int = 0,
    web_already_tried: bool = False,
    llm_invoker: Callable[..., Awaitable[Any]] | None = None,
) -> VerifierVerdict:
    """Grade retrieved evidence using 0ms fast-path or Groq 8B with bounded retries."""
    t0 = time.perf_counter()
    settings = get_settings()
    max_retries = settings.MAX_VERIFIER_RETRIES
    fast_threshold = settings.KB_HIGH_CONFIDENCE_THRESHOLD

    verdict: VerifierVerdict

    if not subagent_output.chunks or subagent_output.status in {"failed", "timeout"}:
        if source == "kb" and retry_count == 0 and max_retries >= 1:
            verdict = VerifierVerdict(
                passed=False,
                action="retry_rewrite",
                reason="No usable KB chunks; rewriting query for retry.",
                missing_facts=["relevant internal IT policy"],
                retry_count=1,
            )
        elif source == "kb" and not web_already_tried:
            verdict = VerifierVerdict(
                passed=False,
                action="fallback_web",
                reason="Internal KB yielded no usable evidence after retry; routing to Tavily web fallback.",
                missing_facts=["external technical guidance"],
                retry_count=min(retry_count, max_retries),
            )
        else:
            verdict = VerifierVerdict(
                passed=False,
                action="insufficient",
                reason="Insufficient verified evidence across both internal KB and web search.",
                missing_facts=["verified source"],
                retry_count=min(retry_count, max_retries),
            )
    else:
        top_chunk = subagent_output.chunks[0]
        top_chunks = subagent_output.chunks[:3]
        combined_text = " ".join(f"{c.title} {c.content}" for c in top_chunks)
        overlap = _lexical_overlap(query, combined_text)

        if source == "kb" and top_chunk.score >= fast_threshold and overlap >= 0.25:
            verdict = VerifierVerdict(
                passed=True,
                action="accept",
                reason=(
                    f"Fast-path high-confidence KB match "
                    f"(score={top_chunk.score:.2f}, overlap={overlap:.2f})."
                ),
                missing_facts=[],
                retry_count=min(retry_count, max_retries),
            )
        else:
            evidence_block = "\n".join(
                f"[{idx}] {c.title} ({c.source}, score={c.score:.2f}): {c.content[:400]}"
                for idx, c in enumerate(top_chunks, start=1)
            )
            prompt = (
                "You are an enterprise IT evidence verifier for Nova Retail. "
                "Decide whether the retrieved evidence directly supports answering the query. "
                'Respond ONLY with JSON: {"grounded": bool, "reason": str, "missing_facts": list[str]}.\n\n'
                f"Query: {query}\n"
                f"Evidence:\n{evidence_block}"
            )

            invoker = llm_invoker or ainvoke_with_fallback
            parsed: tuple[bool, str, list[str]] | None = None
            try:
                raw_response = await invoker(prompt, tier="fast")
                parsed = _parse_grader_json(_extract_response_text(raw_response))
            except Exception as exc:
                logger.warning(
                    "Gray-zone LLM grader failed; applying deterministic fallback",
                    extra={"stage": "verifier_grade_fallback", "metadata": {"error": str(exc)}},
                )

            if parsed is not None:
                grounded, reason, missing_facts = parsed
            else:
                grounded = top_chunk.score >= 0.55 and overlap >= 0.20
                reason = (
                    f"Deterministic gray-zone fallback "
                    f"(score={top_chunk.score:.2f}, overlap={overlap:.2f})."
                )
                missing_facts = [] if grounded else ["stronger policy match"]

            if grounded:
                verdict = VerifierVerdict(
                    passed=True,
                    action="accept",
                    reason=reason,
                    missing_facts=[],
                    retry_count=min(retry_count, max_retries),
                )
            else:
                verdict = _decide_ungrounded_action(
                    source=source,
                    retry_count=retry_count,
                    max_retries=max_retries,
                    web_already_tried=web_already_tried,
                    reason=reason,
                    missing_facts=missing_facts,
                )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info(
        "Verifier graded retrieved evidence",
        extra={
            "stage": "verifier_grade",
            "latency_ms": latency_ms,
            "metadata": {
                "source": source,
                "action": verdict.action,
                "passed": verdict.passed,
                "retry_count": verdict.retry_count,
            },
        },
    )
    return verdict


async def rewrite_query(
    original_query: str,
    missing_facts: list[str] | None = None,
    retry_count: int = 1,
    llm_invoker: Callable[..., Awaitable[Any]] | None = None,
) -> str:
    """Rewrite a weak user query into sharper enterprise IT search terms."""
    t0 = time.perf_counter()
    missing_text = ", ".join(missing_facts or []) or "none"
    prompt = (
        "Rewrite the employee IT question into a concise, keyword-rich enterprise IT knowledge base "
        "search query for Nova Retail. Return ONLY the rewritten query text without quotes.\n"
        f"Original query: {original_query}\n"
        f"Missing facts: {missing_text}"
    )

    invoker = llm_invoker or ainvoke_with_fallback
    used_fallback = False
    rewritten = ""

    try:
        raw_response = await invoker(prompt, tier="fast")
        candidate = _extract_response_text(raw_response).strip().strip("\"'")
        rewritten = re.sub(r"\s+", " ", candidate).strip()
    except Exception as exc:
        logger.warning(
            "Query rewriter LLM failed; using deterministic rewrite fallback",
            extra={"stage": "verifier_rewrite_fallback", "metadata": {"error": str(exc)}},
        )

    if not rewritten:
        used_fallback = True
        extra_terms = " ".join(missing_facts or []).strip()
        rewritten = f"Nova Retail IT support {original_query.strip()} {extra_terms}".strip()

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info(
        "Rewrote query for bounded retry",
        extra={
            "stage": "verifier_rewrite",
            "latency_ms": latency_ms,
            "metadata": {
                "retry_count": retry_count,
                "used_fallback": used_fallback,
            },
        },
    )
    return rewritten
