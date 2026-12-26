"""Edge-case, crash-safety, bounded-loop, and ambiguity resolution evaluator."""

from __future__ import annotations

from typing import Any

from app.agents.state import EvalMetricResult
from app.core.config import get_settings
from app.evals.dataset import EvalCase


def evaluate_edge_ambiguity(
    state: dict[str, Any],
    eval_case: EvalCase | None = None,
) -> EvalMetricResult:
    """Evaluate crash safety, bounded retries/tools, honest insufficient handoff, and latency."""
    settings = get_settings()
    answer = str(state.get("final_answer", "")).strip()
    source_type = str(state.get("source_type", ""))
    retry_count = int(state.get("retry_count", 0))
    tool_calls = int(state.get("tool_calls_used", 0))
    error = state.get("error")
    latency = state.get("latency") or {}

    # Check 1: Crash & Traceback Safety (0.30)
    crash_ok = (
        error is None
        and "traceback (most recent call last)" not in answer.lower()
        and len(answer) >= 10
    )
    c1 = 0.30 if crash_ok else 0.0

    # Check 2: Bounded Loop Hygiene (0.25)
    loop_ok = (
        0 <= retry_count <= settings.MAX_VERIFIER_RETRIES
        and 0 <= tool_calls <= settings.MAX_TOOL_CALLS_PER_TURN
    )
    c2 = 0.25 if loop_ok else 0.0

    # Check 3: Honest Uncertainty / Actionability (0.25)
    if source_type == "insufficient":
        lower_answer = answer.lower()
        actionable_ok = any(
            marker in lower_answer
            for marker in ("servicedesk", "novaretail.internal", "cannot verify")
        )
    else:
        actionable_ok = len(answer) >= 15
    c3 = 0.25 if actionable_ok else 0.0

    # Check 4: Latency & Ambiguity Resolution (0.20)
    total_ms = float(latency.get("total_ms", 0.0))
    latency_ok = total_ms <= 15000.0
    if eval_case is not None and eval_case.bucket == "ambiguous":
        ambig_resolved = bool(state.get("evidence_chunks")) or (
            source_type in {"kb", "cache", "web"}
        )
        c4_ok = latency_ok and ambig_resolved
    else:
        c4_ok = latency_ok
    c4 = 0.20 if c4_ok else 0.0

    score = round(min(1.0, c1 + c2 + c3 + c4), 4)
    passed = score >= 0.80
    details = (
        f"Edge/ambiguity score={score:.4f} "
        f"(crash_ok={crash_ok}, loop_ok={loop_ok}, actionable_ok={actionable_ok}, latency_ok={c4_ok})."
    )
    return EvalMetricResult(
        eval_type="edge_ambiguity",
        passed=passed,
        score=score,
        details=details,
    )
