"""Hybrid citation and evidence-faithfulness evaluator with optional LLM-as-a-Judge."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from typing import Any

from app.agents.state import EvalMetricResult
from app.core.logging import get_logger
from app.evals.dataset import EvalCase

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]{4,}")
_STOPWORDS = frozenset(
    {
        "that",
        "this",
        "with",
        "from",
        "have",
        "will",
        "your",
        "into",
        "about",
        "when",
        "where",
        "which",
        "what",
        "there",
        "their",
        "they",
        "them",
        "then",
        "than",
        "been",
        "were",
        "more",
        "some",
        "such",
        "only",
        "also",
        "used",
        "using",
        "must",
        "should",
        "could",
        "would",
        "please",
        "here",
        "after",
        "before",
        "within",
    }
)


def _extract_meaningful_tokens(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens (len >= 4) excluding common stopwords."""
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS}


def _parse_judge_json(raw: str) -> tuple[bool, float, str] | None:
    """Safely parse {"faithful": bool, "score": float, "reason": str} from LLM output."""
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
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

    if not isinstance(parsed, dict):
        return None
    if not isinstance(parsed.get("faithful"), bool):
        return None
    raw_score = parsed.get("score")
    if not isinstance(raw_score, (int, float)) or isinstance(raw_score, bool):
        return None

    faithful = bool(parsed["faithful"])
    clamped_score = max(0.0, min(1.0, float(raw_score)))
    reason = str(parsed.get("reason") or "Graded by groundedness judge.").strip()
    return faithful, clamped_score, reason


async def evaluate_groundedness(
    state: dict[str, Any],
    eval_case: EvalCase | None = None,
    llm_invoker: Callable[..., Awaitable[Any]] | None = None,
) -> EvalMetricResult:
    """Evaluate citation presence, evidence token grounding, and optional LLM faithfulness."""
    answer = str(state.get("final_answer", "")).strip()
    source_type = str(state.get("source_type", ""))
    citations = list(state.get("citations") or [])
    chunks = list(state.get("evidence_chunks") or [])

    if source_type in {"direct", "blocked", "insufficient"}:
        if eval_case is not None and eval_case.expect_citations:
            return EvalMetricResult(
                eval_type="groundedness",
                passed=False,
                score=0.3,
                details=f"Route '{source_type}' lacks expected KB/Web citations.",
            )
        return EvalMetricResult(
            eval_type="groundedness",
            passed=True,
            score=1.0,
            details=f"Non-RAG route '{source_type}' does not require KB/Web citations.",
        )

    # Sub-score A: Citation presence (0.40)
    if citations:
        if source_type == "web":
            sub_a = 0.40 if any("http" in str(c).lower() for c in citations) else 0.0
        else:
            sub_a = 0.40
    else:
        sub_a = 0.0

    # Sub-score B: Evidence token overlap (0.60)
    overlap_ratio = 0.0
    if chunks:
        evidence_text = " ".join(
            f"{chunk.get('title', '')} {chunk.get('content', '')}" for chunk in chunks
        )
        ans_tokens = _extract_meaningful_tokens(answer)
        ev_tokens = _extract_meaningful_tokens(evidence_text)
        if ans_tokens:
            overlap_ratio = len(ans_tokens & ev_tokens) / len(ans_tokens)
        sub_b = 0.60 if overlap_ratio >= 0.35 else 0.60 * (overlap_ratio / 0.35)
    elif source_type == "cache" and citations:
        sub_b = 0.55
    else:
        sub_b = 0.0

    det_score = round(min(1.0, sub_a + sub_b), 4)
    final_score = det_score
    details = (
        f"Deterministic groundedness={det_score:.4f} "
        f"(citations={len(citations)}, overlap={overlap_ratio:.2f})."
    )

    if llm_invoker is not None and chunks:
        evidence_block = "\n".join(
            f"[{idx}] {c.get('title', '')} ({c.get('source', '')}): {str(c.get('content', ''))[:350]}"
            for idx, c in enumerate(chunks[:4], start=1)
        )
        prompt = (
            "You are a strict faithfulness judge for Nova Retail IT Support. "
            "Check whether the answer is strictly supported by the evidence chunks without hallucination. "
            'Return ONLY JSON: {"faithful": bool, "score": 0.0..1.0, "reason": str}.\n\n'
            f"Answer: {answer}\n\n"
            f"Evidence:\n{evidence_block}"
        )
        try:
            raw_resp = await llm_invoker(prompt, tier="fast")
            raw_text = str(getattr(raw_resp, "content", raw_resp) or "")
            parsed = _parse_judge_json(raw_text)
            if parsed is not None:
                faithful, llm_score, llm_reason = parsed
                final_score = round(0.5 * det_score + 0.5 * llm_score, 4)
                details = (
                    f"Hybrid groundedness={final_score:.4f} "
                    f"(det={det_score:.4f}, llm={llm_score:.4f}, faithful={faithful}): {llm_reason}"
                )
        except Exception as exc:
            logger.warning(
                "Groundedness LLM judge failed; using deterministic score",
                extra={"stage": "eval_groundedness_fallback", "metadata": {"error": str(exc)}},
            )

    return EvalMetricResult(
        eval_type="groundedness",
        passed=final_score >= 0.75,
        score=final_score,
        details=details,
    )
