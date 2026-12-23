"""Deterministic P1-P3 IT Service Desk triage and escalation payload builder."""

from __future__ import annotations

import time
from typing import Literal

from pydantic import BaseModel

from app.agents.state import RetrievedChunk, SubAgentOutput
from app.core.logging import get_logger
from app.guardrails.middleware import ToolBudgetExceededError, ToolCallBudget

logger = get_logger(__name__)

_REQUIRED_HANDOFF_FIELDS: list[str] = [
    "Employee ID",
    "Department",
    "Device Asset Tag",
    "Priority Level",
    "Issue Summary",
    "Troubleshooting Steps Attempted",
]

_P1_TRIGGERS = (
    "stolen",
    "lost laptop",
    "breach",
    "ransomware",
    "hacked",
    "phishing",
    "outage",
)

_P2_TRIGGERS = (
    "vpn",
    "mfa",
    "locked out",
    "authenticator",
    "sso",
    "cannot login",
)


class TicketPayload(BaseModel):
    """Structured Nova Retail IT Service Desk escalation payload."""

    priority: Literal["P1", "P2", "P3"]
    sla_response: str
    sla_resolution: str
    contact_channel: str
    immediate_actions: list[str]
    required_fields: list[str]


def classify_ticket(query: str) -> TicketPayload:
    """Deterministically classify IT incident priority (P1/P2/P3) and SLA actions."""
    q_lower = query.lower()

    if any(trigger in q_lower for trigger in _P1_TRIGGERS):
        return TicketPayload(
            priority="P1",
            sla_response="15 minutes",
            sla_resolution="4 hours",
            contact_channel="security@novaretail.internal or +1-800-555-NOVA",
            immediate_actions=[
                "Report P1 security incident within 1 hour to security@novaretail.internal or +1-800-555-NOVA.",
                "Trigger MDM remote lock and wipe within 15 minutes and revoke active SSO/VPN sessions.",
                "Submit police report number if stolen off-site and request replacement loaner laptop (4-business-hour SLA).",
            ],
            required_fields=list(_REQUIRED_HANDOFF_FIELDS),
        )

    if any(trigger in q_lower for trigger in _P2_TRIGGERS):
        return TicketPayload(
            priority="P2",
            sla_response="1 hour",
            sla_resolution="8 hours",
            contact_channel="it-servicedesk@novaretail.internal",
            immediate_actions=[
                "Attempt self-service recovery at sso.novaretail.internal or switch to backup GlobalProtect VPN gateway.",
                "For lost/replaced MFA phone, obtain direct manager approval and schedule live IT Service Desk video identity verification.",
                "Attach exact GlobalProtect, Okta, or Microsoft Authenticator error code to the ticket.",
            ],
            required_fields=list(_REQUIRED_HANDOFF_FIELDS),
        )

    return TicketPayload(
        priority="P3",
        sla_response="4 hours",
        sla_resolution="2 business days",
        contact_channel="it-servicedesk@novaretail.internal",
        immediate_actions=[
            "Verify pre-approved tools in Nova Company Portal; unapproved software requires InfoSec review (3-business-day SLA).",
            "Confirm >=15% free disk space and reboot if laptop uptime exceeds 7 days.",
            "Submit complete Service Desk handoff details if hardware repair or admin elevation is required.",
        ],
        required_fields=list(_REQUIRED_HANDOFF_FIELDS),
    )


async def run_ticket_subagent(
    query: str,
    budget: ToolCallBudget | None = None,
) -> SubAgentOutput:
    """Build deterministic P1-P3 escalation guidance with zero LLM latency."""
    t0 = time.perf_counter()

    if budget is not None:
        try:
            budget.consume("ticket_triage")
        except ToolBudgetExceededError as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            logger.warning(
                "Ticket sub-agent skipped due to tool budget exhaustion",
                extra={"stage": "subagent_ticket", "latency_ms": latency_ms},
            )
            return SubAgentOutput(
                agent_name="ticket_agent",
                status="failed",
                error=str(exc),
                latency_ms=latency_ms,
            )

    payload = classify_ticket(query)
    chunk = RetrievedChunk(
        chunk_id="ticket_sla",
        source="service_desk_runbook.md",
        title=f"Ticket Escalation ({payload.priority})",
        content=payload.model_dump_json(indent=2),
        score=0.95,
        origin="kb",
    )
    summary = (
        f"Classified as {payload.priority} ({payload.sla_response} response / "
        f"{payload.sla_resolution} resolution); contact {payload.contact_channel}."
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info(
        "Ticket sub-agent completed",
        extra={
            "stage": "subagent_ticket",
            "latency_ms": latency_ms,
            "metadata": {"priority": payload.priority},
        },
    )
    return SubAgentOutput(
        agent_name="ticket_agent",
        status="ok",
        chunks=[chunk],
        summary=summary,
        confidence=0.95,
        latency_ms=latency_ms,
    )
