"""Deep Agent Orchestrator for planning, skill injection, parallel fan-out, and synthesis."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from typing import Any, Literal

from app.agents.skill_loader import SkillLoader
from app.agents.state import RetrievedChunk, SubAgentOutput
from app.agents.store_backend import PersistentStoreBackend
from app.agents.subagents import run_kb_subagent, run_ticket_subagent
from app.core.llm_factory import ainvoke_with_fallback
from app.core.logging import get_logger
from app.guardrails.middleware import ToolCallBudget
from app.rag.vectorstore import VectorStoreClient

logger = get_logger(__name__)

_PUNCT_RE = re.compile(r"[^\w\s]")
_GREETING_PHRASES = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "hiya",
        "thanks",
        "thank you",
        "thx",
        "good morning",
        "good afternoon",
        "good evening",
        "bye",
        "goodbye",
    }
)
_TRIAGE_KEYWORDS = (
    "stolen",
    "lost",
    "breach",
    "outage",
    "ransomware",
    "hacked",
    "ticket",
    "escalate",
    "locked out",
    "phishing",
)


def _is_greeting(query: str) -> bool:
    """Return True for short greetings or thanks that need no KB or LLM call."""
    cleaned = " ".join(_PUNCT_RE.sub(" ", query.lower()).split())
    if not cleaned:
        return False
    if cleaned in _GREETING_PHRASES:
        return True
    words = cleaned.split()
    return len(words) <= 2 and words[0] in {"hi", "hello", "hey", "thanks"}


def _needs_ticket_triage(query: str) -> bool:
    """Return True when the query indicates an urgent incident or escalation request."""
    q_lower = query.lower()
    return any(keyword in q_lower for keyword in _TRIAGE_KEYWORDS)


def plan_and_route(
    query: str,
    store_backend: PersistentStoreBackend,
    skill_loader: SkillLoader,
) -> dict[str, Any]:
    """Check cache/greetings first, then match progressive skills and write todos."""
    cached = store_backend.get_cached_answer(query)
    if cached is not None:
        return {
            "route": "direct",
            "source_type": "cache",
            "final_answer": str(cached.get("answer", "")),
            "citations": list(cached.get("citations", [])),
            "active_skills": list(cached.get("active_skills", [])),
            "todos": ["Serve verified response from Fast Answer Cache"],
            "cache_hit": True,
            "fast_path": True,
            "needs_ticket_triage": False,
            "skills_prompt": "",
        }

    if _is_greeting(query):
        return {
            "route": "direct",
            "source_type": "direct",
            "final_answer": (
                "Hello! I am the Nova Retail IT Support Co-Pilot. "
                "Ask me about GlobalProtect VPN, MFA resets, Outlook sync, "
                "laptop issues, approved software, or P1/P2 escalations."
            ),
            "citations": [],
            "active_skills": [],
            "todos": ["Respond directly to greeting"],
            "cache_hit": False,
            "fast_path": True,
            "needs_ticket_triage": False,
            "skills_prompt": "",
        }

    matched_skills = skill_loader.match_skills(query, max_skills=2)
    triage_needed = _needs_ticket_triage(query)
    todos = [
        "Load matched IT skills",
        "Retrieve internal Nova Retail KB",
        "Verify evidence grounding",
        "Synthesize cited answer",
    ]
    if triage_needed:
        todos.insert(2, "Run P1/P2 Service Desk ticket triage in parallel")

    return {
        "route": "kb",
        "source_type": "kb",
        "active_skills": [skill.metadata.name for skill in matched_skills],
        "skills_prompt": skill_loader.format_skills_for_prompt(matched_skills),
        "todos": todos,
        "needs_ticket_triage": triage_needed,
        "cache_hit": False,
        "fast_path": False,
    }


async def execute_kb_branch(
    query: str,
    needs_ticket_triage: bool,
    vector_store: VectorStoreClient,
    budget: ToolCallBudget,
) -> tuple[SubAgentOutput, SubAgentOutput | None]:
    """Run KB search alone or in parallel with deterministic P1-P3 ticket triage."""
    if needs_ticket_triage:
        kb_out, ticket_out = await asyncio.gather(
            run_kb_subagent(query, vector_store=vector_store, budget=budget),
            run_ticket_subagent(query, budget=budget),
        )
        return kb_out, ticket_out

    kb_out = await run_kb_subagent(query, vector_store=vector_store, budget=budget)
    return kb_out, None


def _build_citations(
    chunks: list[RetrievedChunk],
    source_type: Literal["kb", "web"],
) -> list[str]:
    citations: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.url and (source_type == "web" or chunk.origin == "web"):
            entry = f"{chunk.title} ({chunk.url})"
        else:
            entry = f"{chunk.source} — {chunk.title}"
        if entry not in seen:
            seen.add(entry)
            citations.append(entry)
    return citations


def _extractive_fallback(
    chunks: list[RetrievedChunk],
    citations: list[str],
) -> str:
    bullets = [
        f"- **{chunk.title}** ({chunk.source}): {chunk.content[:650].strip()}"
        for chunk in chunks[:3]
    ]
    body = "\n".join(bullets)
    refs = ", ".join(citations[:3])
    return f"Based on verified Nova Retail documentation:\n{body}\n\nSources: {refs}"


async def synthesize_answer(
    query: str,
    chunks: list[RetrievedChunk],
    source_type: Literal["kb", "web"],
    skills_prompt: str = "",
    llm_invoker: Callable[..., Any] | None = None,
) -> tuple[str, list[str]]:
    """Synthesize a grounded, cited response from verified KB or web chunks."""
    citations = _build_citations(chunks, source_type=source_type)
    if not chunks:
        return build_insufficient_answer(query), citations

    evidence_lines = [
        f"[{idx}] {c.title} (source={c.url or c.source}): {c.content}"
        for idx, c in enumerate(chunks[:5], start=1)
    ]
    skills_section = f"\nActive Skill Guidelines:\n{skills_prompt}\n" if skills_prompt else ""
    prompt = (
        "You are the Nova Retail Enterprise IT Support Co-Pilot (3,000 employees). "
        "Answer the employee concisely and accurately using ONLY the verified evidence below. "
        "Include inline citations referencing the exact document source or URL. "
        "Never invent policies, phone numbers, or SLAs.\n"
        f"{skills_section}\n"
        f"Employee Query: {query}\n\n"
        "Verified Evidence:\n"
        + "\n".join(evidence_lines)
    )

    invoker = llm_invoker or ainvoke_with_fallback
    try:
        raw = await invoker(prompt, tier="primary")
        content = getattr(raw, "content", raw)
        answer = ("" if content is None else str(content)).strip()
        if answer:
            return answer, citations
    except Exception as exc:
        logger.warning(
            "Synthesis LLM failed; returning deterministic extractive summary",
            extra={"stage": "orchestrator_synthesis_fallback", "metadata": {"error": str(exc)}},
        )

    return _extractive_fallback(chunks, citations), citations


def build_insufficient_answer(query: str) -> str:
    """Return an honest escalation fallback when no verified evidence supports an answer."""
    return (
        "I could not find enough verified Nova Retail IT documentation or authoritative guidance "
        f"to reliably resolve: '{query}'. Please escalate this request to the IT Service Desk at "
        "it-servicedesk@novaretail.internal with the following required details:\n"
        "- Employee ID\n"
        "- Department\n"
        "- Device Asset Tag\n"
        "- Priority Level (P1/P2/P3)\n"
        "- Issue Summary"
    )
