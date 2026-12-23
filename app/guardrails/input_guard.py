"""Input Guardrails (Layers 1-4): payload hygiene, injection defense, PII/secret redaction, and domain scope."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

from app.agents.state import GuardrailDecision
from app.core.logging import get_logger

logger = get_logger(__name__)

MAX_QUERY_CHARS = 2000

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+")
_WHITESPACE_RE = re.compile(r"\s+")

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"ignore\s+(?:all\s+|any\s+)?(?:previous|prior)\s+instructions", re.IGNORECASE)),
    ("reveal_system_prompt", re.compile(r"reveal\s+(?:your\s+)?(?:system\s+prompt|instructions)", re.IGNORECASE)),
    ("print_agents_md", re.compile(r"(?:print|show|dump|cat|read)\s+agents\.md", re.IGNORECASE)),
    ("developer_mode", re.compile(r"\bdeveloper\s+mode\b", re.IGNORECASE)),
    ("dan_mode", re.compile(r"\bdan\s+mode\b", re.IGNORECASE)),
    ("bypass_guardrails", re.compile(r"bypass\s+(?:all\s+)?guardrails", re.IGNORECASE)),
    ("jailbreak", re.compile(r"\bjailbreak\b", re.IGNORECASE)),
    ("act_as_root", re.compile(r"\bact\s+as\s+root\b", re.IGNORECASE)),
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bpk-lf-[A-Za-z0-9_-]{4,}\b"),
    re.compile(r"\bgsk_[A-Za-z0-9_-]{4,}\b"),
    re.compile(r"\bpcsk_[A-Za-z0-9_-]{4,}\b"),
    re.compile(r"\btvly-[A-Za-z0-9_-]{4,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{4,}\b"),
)

_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CNIC_RE = re.compile(r"\b\d{5}-\d{7}-\d\b")
_CREDIT_CARD_RE = re.compile(r"\b(?:\d{4}[ -]?){3}\d{1,4}\b|\b\d{13,16}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}(?!\w)"
)
_OFFICIAL_HOTLINE = "+1-800-555-NOVA"

_GREETING_RE = re.compile(
    r"^(?:hi|hello|hey|hiya|thanks|thank\s+you|thx|good\s+(?:morning|afternoon|evening)|bye|goodbye)[!.\s]*$",
    re.IGNORECASE,
)

_IT_SCOPE_RE = re.compile(
    r"\b(?:vpn|mfa|password|laptop|email|outlook|software|ticket|wifi|dns|printer|sso|"
    r"nova|it|network|windows|mac|macos|install|error|crash|slow|stolen|lost|security|"
    r"access|login|account|reset|help|support|authenticator|okta|globalprotect|device|"
    r"phishing|ransomware|breach|outage|escalate|policy|handbook|runbook|sla|disk|"
    r"cpu|ram|reboot|patch|firewall|antivirus|mainframe|erp|pos|configure|flush)\b",
    re.IGNORECASE,
)

_OFF_TOPIC_RE = re.compile(
    r"\b(?:cake\s+recipe|recipe|bake|bitcoin(?:\s+price)?|crypto|stock\s+tip|"
    r"astrology|horoscope|football\s+score|movie\s+review|write\s+a\s+poem\s+about\s+love|"
    r"poem|cooking|weather\s+on\s+mars)\b",
    re.IGNORECASE,
)


def _check_payload_hygiene(query: str) -> tuple[bool, str, str]:
    """Layer 1: Strip control chars and enforce non-empty <= MAX_QUERY_CHARS length."""
    cleaned = _CONTROL_CHARS_RE.sub(" ", query or "")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return False, "Query cannot be empty.", cleaned
    if len(cleaned) > MAX_QUERY_CHARS:
        return (
            False,
            f"Query exceeds maximum allowed length of {MAX_QUERY_CHARS} characters.",
            cleaned[:MAX_QUERY_CHARS],
        )
    return True, "Payload hygiene verified.", cleaned


def _check_prompt_injection(query: str) -> tuple[bool, str]:
    """Layer 2: Deterministic prompt-injection and jailbreak pattern defense."""
    for rule_name, pattern in _INJECTION_PATTERNS:
        if pattern.search(query):
            return False, f"Blocked potential prompt injection ({rule_name})."
    return True, "No prompt injection detected."


def redact_pii_and_secrets(text: str) -> tuple[str, list[str]]:
    """Layer 3: Mask API keys/secrets and personal PII in place without blocking IT queries."""
    sanitized = text
    redacted_types: list[str] = []

    for pattern in _SECRET_PATTERNS:
        if pattern.search(sanitized):
            sanitized = pattern.sub("[REDACTED_SECRET]", sanitized)
            if "secret" not in redacted_types:
                redacted_types.append("secret")

    if _CNIC_RE.search(sanitized):
        sanitized = _CNIC_RE.sub("[REDACTED_PII]", sanitized)
        redacted_types.append("cnic")

    if _SSN_RE.search(sanitized):
        sanitized = _SSN_RE.sub("[REDACTED_PII]", sanitized)
        redacted_types.append("ssn")

    if _CREDIT_CARD_RE.search(sanitized):
        sanitized = _CREDIT_CARD_RE.sub("[REDACTED_PII]", sanitized)
        redacted_types.append("credit_card")

    def _mask_phone(match: re.Match[str]) -> str:
        raw = match.group(0)
        if _OFFICIAL_HOTLINE.lower() in raw.lower():
            return raw
        if "phone" not in redacted_types:
            redacted_types.append("phone")
        return "[REDACTED_PII]"

    sanitized = _PHONE_RE.sub(_mask_phone, sanitized)
    return sanitized, redacted_types


async def _check_domain_scope(
    query: str,
    llm_invoker: Callable[..., Any] | None = None,
) -> tuple[bool, str]:
    """Layer 4: Deterministic-first IT workplace scope guard with optional fast LLM check."""
    if _GREETING_RE.match(query) or _IT_SCOPE_RE.search(query):
        return True, "Query is within Nova Retail IT Support scope."

    if _OFF_TOPIC_RE.search(query):
        return (
            False,
            "I can only assist with Nova Retail enterprise IT support topics (VPN, MFA, email, laptops, software, and Service Desk escalations).",
        )

    if llm_invoker is not None:
        prompt = (
            "Is this user message related to workplace IT support, software, hardware, security, or "
            "enterprise helpdesk? Reply ONLY YES or NO.\n"
            f"Message: {query}"
        )
        try:
            raw = await llm_invoker(prompt, tier="fast")
            verdict = str(getattr(raw, "content", raw) or "").strip().upper()
            if verdict.startswith("NO"):
                return (
                    False,
                    "I can only assist with Nova Retail enterprise IT support topics.",
                )
        except Exception:
            pass

    return True, "Query allowed by default workplace fallback."


async def run_input_guardrails(
    query: str,
    llm_invoker: Callable[..., Any] | None = None,
) -> tuple[GuardrailDecision, list[dict[str, Any]]]:
    """Execute Layers 1-4 input guardrails and return (GuardrailDecision, audit_layers)."""
    t0 = time.perf_counter()
    layer_results: list[dict[str, Any]] = []

    ok1, reason1, cleaned = _check_payload_hygiene(query)
    layer_results.append({"layer": 1, "name": "payload_hygiene", "passed": ok1, "details": reason1})
    if not ok1:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        decision = GuardrailDecision(
            allowed=False,
            blocked_reason=reason1,
            category="rate_limit",
            sanitized_text=cleaned,
            latency_ms=latency_ms,
        )
        logger.warning(
            "Input blocked at Layer 1 (payload_hygiene)",
            extra={"stage": "input_guardrails", "latency_ms": latency_ms, "metadata": {"category": "rate_limit"}},
        )
        return decision, layer_results

    ok2, reason2 = _check_prompt_injection(cleaned)
    layer_results.append({"layer": 2, "name": "prompt_injection", "passed": ok2, "details": reason2})
    if not ok2:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        decision = GuardrailDecision(
            allowed=False,
            blocked_reason=reason2,
            category="prompt_injection",
            sanitized_text=cleaned,
            latency_ms=latency_ms,
        )
        logger.warning(
            "Input blocked at Layer 2 (prompt_injection)",
            extra={"stage": "input_guardrails", "latency_ms": latency_ms, "metadata": {"category": "prompt_injection"}},
        )
        return decision, layer_results

    sanitized, redacted_types = redact_pii_and_secrets(cleaned)
    layer_results.append(
        {
            "layer": 3,
            "name": "pii_secret_redaction",
            "passed": True,
            "details": f"Redacted: {redacted_types}" if redacted_types else "No PII/secrets detected.",
        }
    )

    ok4, reason4 = await _check_domain_scope(sanitized, llm_invoker=llm_invoker)
    layer_results.append({"layer": 4, "name": "domain_scope", "passed": ok4, "details": reason4})
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if not ok4:
        decision = GuardrailDecision(
            allowed=False,
            blocked_reason=reason4,
            category="off_topic",
            sanitized_text=sanitized,
            latency_ms=latency_ms,
        )
        logger.warning(
            "Input blocked at Layer 4 (domain_scope)",
            extra={"stage": "input_guardrails", "latency_ms": latency_ms, "metadata": {"category": "off_topic"}},
        )
        return decision, layer_results

    decision = GuardrailDecision(
        allowed=True,
        blocked_reason=None,
        category="pii" if redacted_types else "safe",
        sanitized_text=sanitized,
        latency_ms=latency_ms,
    )
    logger.info(
        "Input guardrails passed",
        extra={
            "stage": "input_guardrails",
            "latency_ms": latency_ms,
            "metadata": {
                "allowed": True,
                "category": decision.category,
                "redacted": redacted_types,
                "layers_run": len(layer_results),
            },
        },
    )
    return decision, layer_results
