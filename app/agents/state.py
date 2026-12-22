"""Shared Pydantic v2 contracts and LangGraph state definitions."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field


class GuardrailDecision(BaseModel):
    """Input or output guardrail evaluation result."""

    allowed: bool
    blocked_reason: str | None = None
    category: Literal[
        "safe",
        "prompt_injection",
        "pii",
        "off_topic",
        "toxicity",
        "false_claim",
        "rate_limit",
    ] = "safe"
    sanitized_text: str
    latency_ms: float = Field(default=0.0, ge=0.0)


class RetrievedChunk(BaseModel):
    """Single retrieved evidence chunk from KB, web fallback, or semantic cache."""

    chunk_id: str
    source: str
    title: str
    content: str
    score: float = Field(ge=0.0, le=1.0)
    origin: Literal["kb", "web", "cache"]
    url: str | None = None


class SubAgentOutput(BaseModel):
    """Normalized response returned by a retrieval or action sub-agent."""

    agent_name: str
    status: Literal["ok", "weak", "failed", "timeout"]
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    summary: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    error: str | None = None


class VerifierVerdict(BaseModel):
    """Verifier decision controlling acceptance, bounded retry, or escalation."""

    passed: bool
    action: Literal[
        "accept",
        "retry_rewrite",
        "fallback_web",
        "escalate_ticket",
        "insufficient",
    ]
    reason: str
    missing_facts: list[str] = Field(default_factory=list)
    retry_count: int = Field(default=0, ge=0, le=3)


class EvalMetricResult(BaseModel):
    """Individual asynchronous evaluation agent score."""

    eval_type: Literal["deterministic", "groundedness", "edge_ambiguity", "policy_tool"]
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    details: str


class JudgeScorecard(BaseModel):
    """Aggregated LLM-as-a-Judge evaluation scorecard."""

    overall_score: float = Field(ge=0.0, le=1.0)
    passed_gate: bool
    threshold: float = Field(default=0.95, ge=0.5, le=1.0)
    eval_results: list[EvalMetricResult] = Field(default_factory=list)
    root_cause_rule: str | None = None


class LatencyBreakdown(BaseModel):
    """Per-stage latency telemetry for the synchronous user path."""

    total_ms: float = Field(default=0.0, ge=0.0)
    stages_ms: dict[str, float] = Field(default_factory=dict)
    cache_hit: bool = False
    fast_path: bool = False


class AgentState(TypedDict, total=False):
    """Shared LangGraph execution state for the Nova Retail IT Support Co-Pilot."""

    request_id: str
    thread_id: str
    user_query: str
    rewritten_query: str
    route: Literal["kb", "direct", "web", "blocked"]
    active_skills: list[str]
    todos: list[str]
    input_guard: dict[str, Any]
    kb_result: dict[str, Any]
    web_result: dict[str, Any]
    evidence_chunks: list[dict[str, Any]]
    verifier_verdict: dict[str, Any]
    retry_count: int
    tool_calls_used: int
    final_answer: str
    citations: list[str]
    source_type: Literal["kb", "web", "direct", "cache", "blocked", "insufficient"]
    output_guard: dict[str, Any]
    latency: dict[str, Any]
    error: str | None
