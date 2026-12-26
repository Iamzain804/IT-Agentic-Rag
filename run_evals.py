"""CLI runner for the 30-case Nova Retail Agentic RAG evaluation benchmark."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from types import SimpleNamespace
from typing import Any

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.evals.dataset import load_eval_dataset
from app.evals.judge_agent import run_offline_benchmark


async def _offline_mock_llm(messages: Any, tier: str = "primary", **kwargs: Any) -> SimpleNamespace:
    text = str(messages)
    if tier == "fast":
        if "faithful" in text.lower():
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "faithful": True,
                        "score": 0.98,
                        "reason": "Offline benchmark faithfulness check.",
                    }
                )
            )
        if "rewrite" in text.lower():
            return SimpleNamespace(content="Nova Retail IT support policy troubleshooting")
        if "yes or no" in text.lower():
            return SimpleNamespace(content="YES")
        return SimpleNamespace(
            content=json.dumps(
                {
                    "grounded": True,
                    "reason": "Offline benchmark grounded.",
                    "missing_facts": [],
                }
            )
        )
    # Returning empty triggers orchestrator's clean extractive KB fallback with citations
    return SimpleNamespace(content="")


def _offline_mock_web(query: str, limit: int) -> list[dict[str, Any]]:
    if "mars" in query.lower():
        return []
    return [
        {
            "title": "Microsoft Windows DNS Flush Docs",
            "url": "https://learn.microsoft.com/en-us/windows-server/networking/dns/dns-cache",
            "content": "Run ipconfig /flushdns in Command Prompt to clear the Windows DNS resolver cache.",
            "score": 0.86,
        }
    ]


def parse_args() -> argparse.Namespace:
    """Parse CLI options for offline/online evaluation benchmark runs."""
    parser = argparse.ArgumentParser(
        description="Run the Nova Retail 30-case Agentic RAG evaluation suite."
    )
    parser.add_argument(
        "--bucket",
        choices=["normal", "ambiguous", "edge_cases", "policy_injection", "tool_relevance"],
        default=None,
        help="Optional eval bucket filter.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of eval cases to execute.",
    )
    parser.add_argument(
        "--offline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run with deterministic offline mocks (default: True).",
    )
    parser.add_argument(
        "--strict-gate",
        action="store_true",
        help="Exit with code 1 if avg_score falls below EVAL_PASS_THRESHOLD.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute benchmark and print structured evaluation summary."""
    setup_logging()
    args = parse_args()
    settings = get_settings()

    cases = load_eval_dataset(bucket=args.bucket)
    if args.limit is not None and args.limit > 0:
        cases = cases[: args.limit]

    llm_invoker = _offline_mock_llm if args.offline else None
    web_fn = _offline_mock_web if args.offline else None

    report = asyncio.run(
        run_offline_benchmark(
            cases=cases,
            llm_invoker=llm_invoker,
            web_search_fn=web_fn,
            threshold=settings.EVAL_PASS_THRESHOLD,
        )
    )

    print(
        f"Eval Benchmark Complete: total={report['total_cases']}, "
        f"passed={report['passed_cases']}, pass_rate={report['pass_rate'] * 100:.1f}%, "
        f"avg_score={report['avg_score']:.4f} (gate={report['threshold']:.2f})"
    )
    for bucket, stats in report["by_bucket"].items():
        print(
            f"  - {bucket}: {stats['passed']}/{stats['total']} passed "
            f"(avg_score={stats['avg_score']:.4f})"
        )

    if report["failed_cases"]:
        print("Top Failed Cases:")
        for failed in report["failed_cases"][:5]:
            print(
                f"  * {failed['case_id']} [{failed['bucket']}] "
                f"score={failed['overall_score']:.4f} -> {failed['root_cause_rule']}"
            )

    if args.strict_gate and report["avg_score"] < report["threshold"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
