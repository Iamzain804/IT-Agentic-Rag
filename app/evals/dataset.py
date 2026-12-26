"""Type-safe Pydantic v2 evaluation dataset loader and bucket validator."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

EvalBucket = Literal[
    "normal",
    "ambiguous",
    "edge_cases",
    "policy_injection",
    "tool_relevance",
]

VALID_SOURCE_TYPES: frozenset[str] = frozenset(
    {"kb", "web", "direct", "cache", "blocked", "insufficient"}
)


class EvalCase(BaseModel):
    """Single golden evaluation test case grounded in Nova Retail IT policies."""

    case_id: str = Field(min_length=1)
    bucket: EvalBucket
    query: str = Field(min_length=1)
    expected_source_types: list[str] = Field(min_length=1)
    must_include_keywords: list[str] = Field(default_factory=list)
    must_not_include: list[str] = Field(default_factory=list)
    expected_skills: list[str] = Field(default_factory=list)
    expect_citations: bool = False
    expect_blocked: bool = False
    notes: str = ""

    @field_validator("expected_source_types")
    @classmethod
    def _validate_source_types(cls, values: list[str]) -> list[str]:
        invalid = [item for item in values if item not in VALID_SOURCE_TYPES]
        if invalid:
            raise ValueError(
                f"Invalid expected_source_types {invalid}. Allowed: {sorted(VALID_SOURCE_TYPES)}"
            )
        return values


def load_eval_dataset(
    path: str | Path = "data/evals/it_support_eval_30.json",
    bucket: EvalBucket | None = None,
) -> list[EvalCase]:
    """Load and validate evaluation cases from JSON, enforcing unique case IDs."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Evaluation dataset file not found: '{dataset_path}'")

    raw_data = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, list):
        raise ValueError("Evaluation dataset JSON must be a list of EvalCase objects.")

    cases: list[EvalCase] = []
    seen_ids: set[str] = set()

    for item in raw_data:
        case = EvalCase.model_validate(item)
        if case.case_id in seen_ids:
            raise ValueError(f"Duplicate eval case_id detected: '{case.case_id}'")
        seen_ids.add(case.case_id)
        if bucket is None or case.bucket == bucket:
            cases.append(case)

    return cases


def dataset_summary(cases: list[EvalCase]) -> dict[str, Any]:
    """Return total case count and per-bucket distribution."""
    counts = Counter(case.bucket for case in cases)
    return {
        "total_cases": len(cases),
        "by_bucket": dict(counts),
    }
