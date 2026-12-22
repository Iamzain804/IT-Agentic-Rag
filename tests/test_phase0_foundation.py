"""Phase 0 foundation unit and integration tests for Nova Retail IT Support Co-Pilot."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.agents.state import (
    AgentState,
    EvalMetricResult,
    GuardrailDecision,
    JudgeScorecard,
    LatencyBreakdown,
    RetrievedChunk,
    SubAgentOutput,
    VerifierVerdict,
)
from app.core.config import Settings, get_settings
from app.core.logging import JsonLogFormatter, get_request_id, set_request_id, setup_logging
from app.guardrails.middleware import (
    SlidingWindowRateLimiter,
    StageTimeoutError,
    ToolBudgetExceededError,
    ToolCallBudget,
    run_with_timeout,
)
from app.main import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_project_structure_and_governance_files() -> None:
    """Verify required directories, __init__.py markers, and governance files exist."""
    required_dirs = [
        "app/core",
        "app/rag",
        "app/guardrails",
        "app/agents/subagents",
        "app/evals",
        "app/observability",
        "app/services",
        "app/api",
        "skills/vpn_mfa",
        "skills/troubleshooting",
        "skills/web_fallback",
        "skills/ticket_escalation",
        "data/sample_kb",
        "data/evals",
        "data/uploads",
        "templates",
        "static",
        "tests",
    ]
    required_files = [
        "AGENTS.md",
        "PROJECT_STATE.md",
        ".env.example",
        ".gitignore",
        "requirements.txt",
        "pytest.ini",
        "app/__init__.py",
        "app/core/__init__.py",
        "app/rag/__init__.py",
        "app/guardrails/__init__.py",
        "app/agents/__init__.py",
        "app/agents/subagents/__init__.py",
        "app/evals/__init__.py",
        "app/observability/__init__.py",
        "app/services/__init__.py",
        "app/api/__init__.py",
        "tests/__init__.py",
    ]

    for rel_dir in required_dirs:
        assert (PROJECT_ROOT / rel_dir).is_dir(), f"Missing directory: {rel_dir}"

    for rel_file in required_files:
        path = PROJECT_ROOT / rel_file
        assert path.is_file() and path.stat().st_size > 0, f"Missing/empty file: {rel_file}"

    req_text = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "pinecone-client" not in req_text
    assert "pinecone" in req_text


def test_settings_defaults_bounds_and_secret_masking() -> None:
    """Verify default settings, Pydantic validation bounds, and secret masking."""
    settings = get_settings()
    assert settings.LLM_TIMEOUT_SECONDS == 8.0
    assert settings.PINECONE_TIMEOUT_SECONDS == 3.0
    assert settings.MAX_VERIFIER_RETRIES == 2
    assert settings.EVAL_PASS_THRESHOLD == 0.95

    with pytest.raises(ValidationError):
        Settings(MAX_VERIFIER_RETRIES=99)

    with pytest.raises(ValidationError):
        Settings(LLM_TIMEOUT_SECONDS=0)

    summary = settings.safe_summary()
    summary_text = json.dumps(summary)
    assert "change-me-local-admin-key" not in summary_text
    assert "groq_ready" in summary
    assert "gemini_ready" in summary


def test_json_logging_request_id_and_redaction() -> None:
    """Verify JSON formatting, correlation ID propagation, and secret redaction."""
    setup_logging("INFO")
    setup_logging("INFO")

    previous_id = get_request_id()
    set_request_id("req-phase0-log-01")
    try:
        record = logging.LogRecord(
            name="tests.logging",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Test structured log",
            args=(),
            exc_info=None,
        )
        record.stage = "input_guard"
        record.latency_ms = 14.25
        record.metadata = {
            "api_key": "raw-api-key",
            "client_secret": "raw-secret",
            "nested": {
                "auth_token": "raw-token",
                "db_password": "raw-password",
                "route": "kb",
            },
        }

        formatted = json.loads(JsonLogFormatter().format(record))
        assert formatted["request_id"] == "req-phase0-log-01"
        assert formatted["stage"] == "input_guard"
        assert formatted["latency_ms"] == 14.25
        assert formatted["metadata"]["api_key"] == "[REDACTED]"
        assert formatted["metadata"]["client_secret"] == "[REDACTED]"
        assert formatted["metadata"]["nested"]["auth_token"] == "[REDACTED]"
        assert formatted["metadata"]["nested"]["db_password"] == "[REDACTED]"
        assert formatted["metadata"]["nested"]["route"] == "kb"
    finally:
        set_request_id(previous_id)


def test_agent_state_and_pydantic_contracts() -> None:
    """Verify Pydantic contracts, bounds enforcement, and AgentState TypedDict."""
    guard = GuardrailDecision(
        allowed=True,
        category="safe",
        sanitized_text="How do I reset Okta MFA?",
        latency_ms=8.5,
    )
    chunk = RetrievedChunk(
        chunk_id="chunk-001",
        source="vpn_mfa_policy.md",
        title="Okta MFA Reset",
        content="Use self-service MFA reset with backup factor.",
        score=0.92,
        origin="kb",
    )

    with pytest.raises(ValidationError):
        RetrievedChunk(
            chunk_id="bad",
            source="x.md",
            title="Bad",
            content="Invalid score",
            score=1.5,
            origin="kb",
        )

    sub_out = SubAgentOutput(
        agent_name="kb_agent",
        status="ok",
        chunks=[chunk],
        summary="Matched Okta MFA reset guide.",
        confidence=0.92,
        latency_ms=110.0,
    )
    verdict = VerifierVerdict(
        passed=True,
        action="accept",
        reason="Answer is grounded in internal KB.",
        retry_count=0,
    )
    metric = EvalMetricResult(
        eval_type="groundedness",
        passed=True,
        score=0.98,
        details="All claims cite retrieved chunk.",
    )
    scorecard = JudgeScorecard(
        overall_score=0.97,
        passed_gate=True,
        eval_results=[metric],
    )
    latency = LatencyBreakdown(
        total_ms=245.0,
        stages_ms={"input_guard": 8.5, "kb_agent": 110.0},
        cache_hit=False,
        fast_path=True,
    )

    state: AgentState = {
        "request_id": "req-state-01",
        "thread_id": "thread-01",
        "user_query": "How do I reset Okta MFA?",
        "route": "kb",
        "active_skills": ["vpn_mfa"],
        "input_guard": guard.model_dump(),
        "kb_result": sub_out.model_dump(),
        "evidence_chunks": [chunk.model_dump()],
        "verifier_verdict": verdict.model_dump(),
        "retry_count": 0,
        "tool_calls_used": 1,
        "final_answer": "Use self-service MFA reset.",
        "citations": ["vpn_mfa_policy.md"],
        "source_type": "kb",
        "latency": latency.model_dump(),
        "error": None,
    }

    assert sub_out.model_dump()["status"] == "ok"
    assert scorecard.passed_gate is True
    assert state["verifier_verdict"]["action"] == "accept"


def test_progressive_disclosure_skills_frontmatter() -> None:
    """Verify all 4 SKILL.md files have valid YAML frontmatter and stay concise."""
    skill_paths = [
        PROJECT_ROOT / "skills/vpn_mfa/SKILL.md",
        PROJECT_ROOT / "skills/troubleshooting/SKILL.md",
        PROJECT_ROOT / "skills/web_fallback/SKILL.md",
        PROJECT_ROOT / "skills/ticket_escalation/SKILL.md",
    ]
    for skill_path in skill_paths:
        content = skill_path.read_text(encoding="utf-8")
        lines = content.splitlines()
        assert content.startswith("---"), f"Missing frontmatter start: {skill_path}"
        assert "name:" in content
        assert "description:" in content
        assert "triggers:" in content
        assert len(lines) <= 50, f"Skill exceeds 50 lines ({len(lines)}): {skill_path}"


def test_middleware_tool_budget_rate_limiter_and_timeout() -> None:
    """Verify ToolCallBudget, SlidingWindowRateLimiter, and run_with_timeout."""
    budget = ToolCallBudget(max_calls=2)
    assert budget.consume("kb_search") == 1
    assert budget.remaining == 1
    assert budget.consume("web_search") == 2
    assert budget.remaining == 0

    with pytest.raises(ToolBudgetExceededError):
        budget.consume("extra_tool")

    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60.0)
    assert limiter.check("10.0.0.1") == (True, 0.0)
    assert limiter.check("10.0.0.1") == (True, 0.0)
    allowed, retry_after = limiter.check("10.0.0.1")
    assert allowed is False
    assert retry_after > 0.0

    async def fast_task() -> str:
        await asyncio.sleep(0.01)
        return "ok"

    async def slow_task() -> str:
        await asyncio.sleep(0.2)
        return "late"

    result, elapsed_ms = asyncio.run(run_with_timeout(fast_task(), 0.5, "fast_stage"))
    assert result == "ok"
    assert elapsed_ms >= 0.0

    with pytest.raises(StageTimeoutError):
        asyncio.run(run_with_timeout(slow_task(), 0.05, "slow_stage"))


def test_fastapi_health_metrics_and_headers() -> None:
    """Verify /health, /metrics/latency, secret safety, and X-Request-ID propagation."""
    fastapi_app = create_app()
    with TestClient(fastapi_app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        health_body = r_health.json()
        assert health_body["status"] == "ok"
        assert health_body["warmed_up"] is True
        assert "X-Request-ID" in r_health.headers
        assert "X-Process-Time-Ms" in r_health.headers
        assert "change-me-local-admin-key" not in json.dumps(health_body)

        r_custom = client.get("/health", headers={"X-Request-ID": "custom-req-999"})
        assert r_custom.status_code == 200
        assert r_custom.headers["X-Request-ID"] == "custom-req-999"

        r_metrics = client.get("/metrics/latency")
        assert r_metrics.status_code == 200
        metrics_body = r_metrics.json()
        assert metrics_body["total_requests"] >= 2
        assert "avg_latency_ms" in metrics_body
        assert "p95_latency_ms" in metrics_body
