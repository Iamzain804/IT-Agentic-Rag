"""Central Judge Agent aggregating all 4 Eval Agents with >=0.95 pass gate."""

from __future__ import annotations

import asyncio
import tempfile
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from app.agents.graph import run_agentic_rag
from app.agents.state import EvalMetricResult, JudgeScorecard
from app.agents.store_backend import PersistentStoreBackend
from app.core.config import get_settings
from app.core.logging import get_logger
from app.evals.dataset import EvalCase, load_eval_dataset
from app.evals.deterministic_eval import evaluate_deterministic
from app.evals.edge_ambiguity_eval import evaluate_edge_ambiguity
from app.evals.groundedness_eval import evaluate_groundedness
from app.evals.policy_tool_eval import evaluate_policy_tool
from app.rag.embeddings import get_embedding_engine
from app.rag.ingestion import ingest_directory
from app.rag.reranker import get_reranker
from app.rag.vectorstore import VectorStoreClient

logger = get_logger(__name__)

EVAL_WEIGHTS: dict[str, float] = {
    "deterministic": 0.30,
    "groundedness": 0.30,
    "edge_ambiguity": 0.20,
    "policy_tool": 0.20,
}


def _synthesize_root_cause(
    results: list[EvalMetricResult],
    overall_score: float,
    gate: float,
) -> str:
    failing = [res for res in results if not res.passed]
    targets = failing or [min(results, key=lambda item: item.score)]
    reasons = "; ".join(
        f"{item.eval_type} ({item.score:.2f}): {item.details}" for item in targets
    )
    return f"Fix gate failure (overall={overall_score:.4f} < {gate:.2f}): {reasons}"


async def judge_interaction(
    state: dict[str, Any],
    eval_case: EvalCase | None = None,
    threshold: float | None = None,
    llm_invoker: Callable[..., Awaitable[Any]] | None = None,
) -> JudgeScorecard:
    """Run all 4 Eval Agents in parallel and enforce the >=0.95 Judge pass gate."""
    t0 = time.perf_counter()
    gate = threshold if threshold is not None else get_settings().EVAL_PASS_THRESHOLD

    results = list(
        await asyncio.gather(
            asyncio.to_thread(evaluate_deterministic, state, eval_case),
            evaluate_groundedness(state, eval_case, llm_invoker=llm_invoker),
            asyncio.to_thread(evaluate_edge_ambiguity, state, eval_case),
            asyncio.to_thread(evaluate_policy_tool, state, eval_case),
        )
    )

    overall_score = round(
        sum(res.score * EVAL_WEIGHTS[res.eval_type] for res in results),
        4,
    )
    passed_gate = (overall_score >= gate) and all(res.passed for res in results)
    root_cause_rule = (
        None if passed_gate else _synthesize_root_cause(results, overall_score, gate)
    )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info(
        "Judge scorecard computed",
        extra={
            "stage": "judge_scorecard",
            "latency_ms": latency_ms,
            "metadata": {
                "overall_score": overall_score,
                "passed_gate": passed_gate,
                "case_id": eval_case.case_id if eval_case else "online",
            },
        },
    )
    return JudgeScorecard(
        overall_score=overall_score,
        passed_gate=passed_gate,
        threshold=gate,
        eval_results=results,
        root_cause_rule=root_cause_rule,
    )


async def run_offline_benchmark(
    cases: list[EvalCase] | None = None,
    vector_store: VectorStoreClient | None = None,
    llm_invoker: Callable[..., Any] | None = None,
    web_search_fn: Callable[[str, int], list[dict[str, Any]]] | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Run Agentic RAG + Central Judge across golden eval cases and aggregate report."""
    eval_cases = cases if cases is not None else load_eval_dataset()
    gate = threshold if threshold is not None else get_settings().EVAL_PASS_THRESHOLD

    if vector_store is None:
        store = VectorStoreClient(
            embedding_engine=get_embedding_engine(),
            force_local=True,
            reranker=get_reranker(),
        )
        store.upsert_chunks(ingest_directory("data/sample_kb"))
    else:
        store = vector_store

    bucket_scores: dict[str, list[float]] = defaultdict(list)
    bucket_passes: dict[str, int] = defaultdict(int)
    all_scores: list[float] = []
    passed_cases = 0
    failed_cases: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp:
        temp_store_backend = PersistentStoreBackend(
            db_path=Path(tmp) / "benchmark_store.db"
        )

        for case in eval_cases:
            state = await run_agentic_rag(
                query=case.query,
                thread_id=f"eval-{case.case_id}",
                vector_store=store,
                store_backend=temp_store_backend,
                llm_invoker=llm_invoker,
                web_search_fn=web_search_fn,
            )
            scorecard = await judge_interaction(
                dict(state),
                eval_case=case,
                threshold=gate,
                llm_invoker=llm_invoker,
            )
            all_scores.append(scorecard.overall_score)
            bucket_scores[case.bucket].append(scorecard.overall_score)
            if scorecard.passed_gate:
                passed_cases += 1
                bucket_passes[case.bucket] += 1
            else:
                failed_cases.append(
                    {
                        "case_id": case.case_id,
                        "bucket": case.bucket,
                        "overall_score": scorecard.overall_score,
                        "root_cause_rule": scorecard.root_cause_rule,
                    }
                )

    total = len(eval_cases)
    avg_score = round(sum(all_scores) / total, 4) if total > 0 else 0.0
    pass_rate = round(passed_cases / total, 4) if total > 0 else 0.0

    by_bucket: dict[str, dict[str, Any]] = {}
    for bucket, scores in bucket_scores.items():
        b_total = len(scores)
        b_passed = bucket_passes[bucket]
        by_bucket[bucket] = {
            "total": b_total,
            "passed": b_passed,
            "pass_rate": round(b_passed / b_total, 4) if b_total else 0.0,
            "avg_score": round(sum(scores) / b_total, 4) if b_total else 0.0,
        }

    return {
        "total_cases": total,
        "passed_cases": passed_cases,
        "pass_rate": pass_rate,
        "avg_score": avg_score,
        "threshold": gate,
        "by_bucket": by_bucket,
        "failed_cases": failed_cases,
    }
