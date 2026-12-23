"""LangGraph StateGraph wiring the self-correcting Nova Retail Agentic RAG workflow."""

from __future__ import annotations

import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from app.agents.orchestrator import (
    build_insufficient_answer,
    execute_kb_branch,
    plan_and_route,
    synthesize_answer,
)
from app.agents.skill_loader import SkillLoader, get_skill_loader
from app.agents.state import AgentState, LatencyBreakdown, RetrievedChunk, SubAgentOutput
from app.agents.store_backend import PersistentStoreBackend, get_store_backend
from app.agents.subagents import run_web_subagent
from app.agents.verifier import rewrite_query, verify_evidence
from app.core.logging import get_logger, get_request_id
from app.guardrails.input_guard import run_input_guardrails
from app.guardrails.middleware import ToolCallBudget
from app.guardrails.output_guard import run_output_guardrails
from app.rag.vectorstore import VectorStoreClient, get_vector_store

logger = get_logger(__name__)


@dataclass
class _GraphRunContext:
    """Per-invocation runtime dependencies and latency metrics kept outside AgentState."""

    vector_store: VectorStoreClient
    store_backend: PersistentStoreBackend
    skill_loader: SkillLoader
    budget: ToolCallBudget
    llm_invoker: Callable[..., Any] | None = None
    web_search_fn: Callable[[str, int], list[dict[str, Any]]] | None = None
    skills_prompt: str = ""
    needs_ticket_triage: bool = False
    ticket_chunks: list[RetrievedChunk] = field(default_factory=list)
    web_already_tried: bool = False
    cache_hit: bool = False
    fast_path: bool = False
    stages_ms: dict[str, float] = field(default_factory=dict)


_run_ctx_var: ContextVar[_GraphRunContext | None] = ContextVar("_run_ctx_var", default=None)


def _get_ctx() -> _GraphRunContext:
    ctx = _run_ctx_var.get()
    if ctx is None:
        raise RuntimeError("Graph runtime context is not initialized.")
    return ctx


def _record_stage_ms(ctx: _GraphRunContext, stage: str, elapsed_ms: float) -> None:
    ctx.stages_ms[stage] = round(ctx.stages_ms.get(stage, 0.0) + elapsed_ms, 2)


async def _node_input_guard(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    ctx = _get_ctx()
    decision, layers = await run_input_guardrails(
        state["user_query"],
        llm_invoker=ctx.llm_invoker,
    )
    _record_stage_ms(ctx, "input_guard", (time.perf_counter() - t0) * 1000.0)
    guard_payload = {**decision.model_dump(), "layers": layers}

    if not decision.allowed:
        ctx.fast_path = True
        refusal = (
            decision.blocked_reason
            or "Your request was blocked by Nova Retail IT security and scope policies."
        )
        return {
            "input_guard": guard_payload,
            "user_query": decision.sanitized_text,
            "route": "blocked",
            "source_type": "blocked",
            "final_answer": refusal,
            "citations": [],
        }

    return {
        "input_guard": guard_payload,
        "user_query": decision.sanitized_text,
    }


async def _node_plan_and_route(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    ctx = _get_ctx()
    plan = plan_and_route(
        state["user_query"],
        store_backend=ctx.store_backend,
        skill_loader=ctx.skill_loader,
    )
    ctx.skills_prompt = str(plan.get("skills_prompt", ""))
    ctx.needs_ticket_triage = bool(plan.get("needs_ticket_triage", False))
    ctx.cache_hit = bool(plan.get("cache_hit", False))
    ctx.fast_path = bool(plan.get("fast_path", False))
    _record_stage_ms(ctx, "plan_and_route", (time.perf_counter() - t0) * 1000.0)

    update: dict[str, Any] = {
        "route": plan["route"],
        "source_type": plan["source_type"],
        "active_skills": plan["active_skills"],
        "todos": plan["todos"],
        "retry_count": 0,
    }
    if plan["source_type"] in {"cache", "direct"}:
        update["final_answer"] = plan["final_answer"]
        update["citations"] = plan["citations"]
    return update


async def _node_retrieve_kb(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    ctx = _get_ctx()
    query = state.get("rewritten_query") or state["user_query"]
    is_retry = state.get("retry_count", 0) > 0
    run_triage = ctx.needs_ticket_triage and not is_retry

    kb_out, ticket_out = await execute_kb_branch(
        query=query,
        needs_ticket_triage=run_triage,
        vector_store=ctx.vector_store,
        budget=ctx.budget,
    )
    if ticket_out is not None and ticket_out.chunks:
        ctx.ticket_chunks = list(ticket_out.chunks)

    merged_chunks = [*kb_out.chunks, *ctx.ticket_chunks]
    _record_stage_ms(ctx, "retrieve_kb", (time.perf_counter() - t0) * 1000.0)
    return {
        "kb_result": kb_out.model_dump(),
        "evidence_chunks": [c.model_dump() for c in merged_chunks],
        "tool_calls_used": ctx.budget.max_calls - ctx.budget.remaining,
    }


async def _node_verify_kb(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    ctx = _get_ctx()
    kb_out = SubAgentOutput.model_validate(state["kb_result"])
    query = state.get("rewritten_query") or state["user_query"]

    verdict = await verify_evidence(
        query=query,
        subagent_output=kb_out,
        source="kb",
        retry_count=state.get("retry_count", 0),
        web_already_tried=ctx.web_already_tried,
        llm_invoker=ctx.llm_invoker,
    )
    _record_stage_ms(ctx, "verify_kb", (time.perf_counter() - t0) * 1000.0)
    return {
        "verifier_verdict": verdict.model_dump(),
        "retry_count": verdict.retry_count,
    }


async def _node_rewrite_query(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    ctx = _get_ctx()
    missing = list(state.get("verifier_verdict", {}).get("missing_facts", []))
    rewritten = await rewrite_query(
        original_query=state["user_query"],
        missing_facts=missing,
        retry_count=state.get("retry_count", 1),
        llm_invoker=ctx.llm_invoker,
    )
    _record_stage_ms(ctx, "rewrite_query", (time.perf_counter() - t0) * 1000.0)
    return {"rewritten_query": rewritten}


async def _node_search_web(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    ctx = _get_ctx()
    ctx.web_already_tried = True
    query = state.get("rewritten_query") or state["user_query"]

    web_out = await run_web_subagent(
        query=query,
        budget=ctx.budget,
        search_fn=ctx.web_search_fn,
    )
    merged_chunks = [*web_out.chunks, *ctx.ticket_chunks]
    _record_stage_ms(ctx, "search_web", (time.perf_counter() - t0) * 1000.0)
    return {
        "web_result": web_out.model_dump(),
        "evidence_chunks": [c.model_dump() for c in merged_chunks],
        "source_type": "web",
        "tool_calls_used": ctx.budget.max_calls - ctx.budget.remaining,
    }


async def _node_verify_web(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    ctx = _get_ctx()
    web_out = SubAgentOutput.model_validate(state["web_result"])
    query = state.get("rewritten_query") or state["user_query"]

    verdict = await verify_evidence(
        query=query,
        subagent_output=web_out,
        source="web",
        retry_count=state.get("retry_count", 0),
        web_already_tried=True,
        llm_invoker=ctx.llm_invoker,
    )
    _record_stage_ms(ctx, "verify_web", (time.perf_counter() - t0) * 1000.0)
    return {"verifier_verdict": verdict.model_dump()}


async def _node_synthesize(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    ctx = _get_ctx()
    chunks = [RetrievedChunk.model_validate(item) for item in state.get("evidence_chunks", [])]
    source_type = "web" if state.get("source_type") == "web" else "kb"

    answer, citations = await synthesize_answer(
        query=state["user_query"],
        chunks=chunks,
        source_type=source_type,
        skills_prompt=ctx.skills_prompt,
        llm_invoker=ctx.llm_invoker,
    )
    if source_type == "kb" and answer:
        ctx.store_backend.cache_answer(
            state["user_query"],
            {
                "answer": answer,
                "citations": citations,
                "active_skills": list(state.get("active_skills", [])),
            },
        )
    _record_stage_ms(ctx, "synthesize", (time.perf_counter() - t0) * 1000.0)
    return {
        "final_answer": answer,
        "citations": citations,
        "source_type": source_type,
    }


async def _node_output_guard(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    ctx = _get_ctx()
    decision, layers = await run_output_guardrails(
        answer=state.get("final_answer", ""),
        source_type=str(state.get("source_type", "kb")),
        evidence_chunks=list(state.get("evidence_chunks", [])),
    )
    _record_stage_ms(ctx, "output_guard", (time.perf_counter() - t0) * 1000.0)
    return {
        "output_guard": {**decision.model_dump(), "layers": layers},
        "final_answer": decision.sanitized_text,
    }


async def _node_insufficient(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    ctx = _get_ctx()
    answer = build_insufficient_answer(state["user_query"])
    _record_stage_ms(ctx, "insufficient", (time.perf_counter() - t0) * 1000.0)
    return {
        "final_answer": answer,
        "citations": [],
        "source_type": "insufficient",
    }


def _route_after_input_guard(state: AgentState) -> str:
    if state.get("source_type") == "blocked" or state.get("route") == "blocked":
        return "__end__"
    return "plan_and_route"


def _route_after_plan(state: AgentState) -> str:
    if state.get("source_type") in {"cache", "direct"}:
        return "__end__"
    return "retrieve_kb"


def _route_after_verify_kb(state: AgentState) -> str:
    action = str(state.get("verifier_verdict", {}).get("action", "insufficient"))
    if action in {"accept", "retry_rewrite", "fallback_web"}:
        return action
    return "insufficient"


def _route_after_verify_web(state: AgentState) -> str:
    action = str(state.get("verifier_verdict", {}).get("action", "insufficient"))
    return "accept" if action == "accept" else "insufficient"


class _FallbackAsyncGraph:
    """Equivalent async state machine when langgraph is absent in minimal environments."""

    async def ainvoke(self, initial_state: AgentState) -> AgentState:
        state: AgentState = dict(initial_state)  # type: ignore[assignment]
        state.update(await _node_input_guard(state))  # type: ignore[typeddict-item]
        if _route_after_input_guard(state) == "__end__":
            return state

        state.update(await _node_plan_and_route(state))  # type: ignore[typeddict-item]
        if _route_after_plan(state) == "__end__":
            return state

        while True:
            state.update(await _node_retrieve_kb(state))  # type: ignore[typeddict-item]
            state.update(await _node_verify_kb(state))  # type: ignore[typeddict-item]
            action = _route_after_verify_kb(state)
            if action == "accept":
                state.update(await _node_synthesize(state))  # type: ignore[typeddict-item]
                state.update(await _node_output_guard(state))  # type: ignore[typeddict-item]
                return state
            if action == "retry_rewrite":
                state.update(await _node_rewrite_query(state))  # type: ignore[typeddict-item]
                continue
            if action == "fallback_web":
                state.update(await _node_search_web(state))  # type: ignore[typeddict-item]
                state.update(await _node_verify_web(state))  # type: ignore[typeddict-item]
                if _route_after_verify_web(state) == "accept":
                    state.update(await _node_synthesize(state))  # type: ignore[typeddict-item]
                    state.update(await _node_output_guard(state))  # type: ignore[typeddict-item]
                else:
                    state.update(await _node_insufficient(state))  # type: ignore[typeddict-item]
                return state
            state.update(await _node_insufficient(state))  # type: ignore[typeddict-item]
            return state


@lru_cache(maxsize=1)
def get_compiled_rag_graph() -> Any:
    """Compile the LangGraph StateGraph once (or fallback state machine if unavailable)."""
    try:
        from langgraph.graph import END, StateGraph
    except ImportError:
        return _FallbackAsyncGraph()

    builder = StateGraph(AgentState)
    builder.add_node("input_guard", _node_input_guard)
    builder.add_node("plan_and_route", _node_plan_and_route)
    builder.add_node("retrieve_kb", _node_retrieve_kb)
    builder.add_node("verify_kb", _node_verify_kb)
    builder.add_node("rewrite_query", _node_rewrite_query)
    builder.add_node("search_web", _node_search_web)
    builder.add_node("verify_web", _node_verify_web)
    builder.add_node("synthesize", _node_synthesize)
    builder.add_node("output_guard", _node_output_guard)
    builder.add_node("insufficient", _node_insufficient)

    builder.set_entry_point("input_guard")
    builder.add_conditional_edges(
        "input_guard",
        _route_after_input_guard,
        {"__end__": END, "plan_and_route": "plan_and_route"},
    )
    builder.add_conditional_edges(
        "plan_and_route",
        _route_after_plan,
        {"__end__": END, "retrieve_kb": "retrieve_kb"},
    )
    builder.add_edge("retrieve_kb", "verify_kb")
    builder.add_conditional_edges(
        "verify_kb",
        _route_after_verify_kb,
        {
            "accept": "synthesize",
            "retry_rewrite": "rewrite_query",
            "fallback_web": "search_web",
            "insufficient": "insufficient",
        },
    )
    builder.add_edge("rewrite_query", "retrieve_kb")
    builder.add_edge("search_web", "verify_web")
    builder.add_conditional_edges(
        "verify_web",
        _route_after_verify_web,
        {"accept": "synthesize", "insufficient": "insufficient"},
    )
    builder.add_edge("synthesize", "output_guard")
    builder.add_edge("output_guard", END)
    builder.add_edge("insufficient", END)

    return builder.compile()


async def run_agentic_rag(
    query: str,
    thread_id: str = "default",
    request_id: str | None = None,
    vector_store: VectorStoreClient | None = None,
    store_backend: PersistentStoreBackend | None = None,
    skill_loader: SkillLoader | None = None,
    llm_invoker: Callable[..., Any] | None = None,
    web_search_fn: Callable[[str, int], list[dict[str, Any]]] | None = None,
) -> AgentState:
    """Execute the end-to-end LangGraph Agentic RAG workflow and return final AgentState."""
    t0 = time.perf_counter()
    ctx = _GraphRunContext(
        vector_store=vector_store or get_vector_store(),
        store_backend=store_backend or get_store_backend(),
        skill_loader=skill_loader or get_skill_loader(),
        budget=ToolCallBudget(),
        llm_invoker=llm_invoker,
        web_search_fn=web_search_fn,
    )

    initial_state: AgentState = {
        "request_id": request_id or get_request_id(),
        "thread_id": thread_id,
        "user_query": query,
        "retry_count": 0,
        "tool_calls_used": 0,
        "citations": [],
        "active_skills": [],
        "todos": [],
        "evidence_chunks": [],
        "error": None,
    }

    token = _run_ctx_var.set(ctx)
    try:
        graph = get_compiled_rag_graph()
        final_state: AgentState = await graph.ainvoke(initial_state)
    finally:
        _run_ctx_var.reset(token)

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    final_state["latency"] = LatencyBreakdown(
        total_ms=total_ms,
        stages_ms=ctx.stages_ms,
        cache_hit=ctx.cache_hit,
        fast_path=ctx.fast_path,
    ).model_dump()
    final_state["tool_calls_used"] = ctx.budget.max_calls - ctx.budget.remaining

    logger.info(
        "Agentic RAG workflow completed",
        extra={
            "stage": "agentic_graph_complete",
            "latency_ms": total_ms,
            "metadata": {
                "source_type": final_state.get("source_type"),
                "retry_count": final_state.get("retry_count", 0),
                "cache_hit": ctx.cache_hit,
            },
        },
    )
    return final_state
