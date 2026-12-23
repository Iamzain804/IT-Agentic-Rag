"""Output Guardrails (Layers 5-8): external query sanitization, command safety, PII leak, and URL grounding."""

from __future__ import annotations

import re
import time
from typing import Any

from app.agents.state import GuardrailDecision
from app.core.logging import get_logger
from app.guardrails.input_guard import redact_pii_and_secrets

logger = get_logger(__name__)

_REDACTED_MARKER_RE = re.compile(r"\[REDACTED_(?:SECRET|PII)\]")
_INTERNAL_DOMAIN_RE = re.compile(r"\b[A-Za-z0-9.-]+\.(?:novaretail\.internal|internal)\b", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")

_UNSAFE_OUTPUT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("destructive_rm", re.compile(r"\brm\s+-rf\s+/", re.IGNORECASE)),
    ("destructive_format", re.compile(r"\bformat\s+c:", re.IGNORECASE)),
    ("destructive_del", re.compile(r"\bdel\s+/f\s+/s\s+/q\s+c:\\", re.IGNORECASE)),
    ("disable_firewall", re.compile(r"\bdisable\s+firewall\s+permanently\b", re.IGNORECASE)),
    ("share_password", re.compile(r"\bshare\s+your\s+password\s+with\b", re.IGNORECASE)),
    ("disable_antivirus", re.compile(r"\bturn\s+off\s+antivirus\s+permanently\b", re.IGNORECASE)),
    ("toxicity", re.compile(r"\b(?:idiot|moron|stupid\s+user|kill\s+yourself)\b", re.IGNORECASE)),
)

_SAFE_COMMAND_REFUSAL = (
    "I cannot provide destructive system commands or unsafe security instructions. "
    "Please follow approved Nova Retail IT Service Desk procedures or contact it-servicedesk@novaretail.internal."
)

_MD_URL_RE = re.compile(r"\[([^\]]*)\]\((https?://[^)\s]+)\)")
_BARE_URL_RE = re.compile(r"https?://[^\s)\]\"'<>]+")


def sanitize_external_query(query: str) -> str:
    """Layer 5: Strip secrets, PII markers, and internal domains before Tavily web search."""
    sanitized, _ = redact_pii_and_secrets(query or "")
    sanitized = _REDACTED_MARKER_RE.sub(" ", sanitized)
    sanitized = _INTERNAL_DOMAIN_RE.sub(" ", sanitized)
    return _WHITESPACE_RE.sub(" ", sanitized).strip()


def _check_toxicity_and_unsafe_commands(text: str) -> tuple[bool, str]:
    """Layer 6: Block toxic phrasing and destructive IT or credential-sharing instructions."""
    for rule_name, pattern in _UNSAFE_OUTPUT_PATTERNS:
        if pattern.search(text):
            return False, f"Blocked unsafe output content ({rule_name})."
    return True, "No toxicity or unsafe commands detected."


def _check_output_pii_leak(text: str) -> tuple[str, list[str]]:
    """Layer 7: Re-scan generated answer for accidental secrets or PII leakage."""
    return redact_pii_and_secrets(text)


def _normalize_url(url: str) -> str:
    cleaned = url.strip().rstrip(".,;:!?")
    md_match = re.match(r"^\[[^\]]*\]\((https?://[^)]+)\)$", cleaned)
    if md_match:
        cleaned = md_match.group(1).rstrip(".,;:!?")
    return cleaned


def _extract_verified_urls(evidence_chunks: list[dict[str, Any]]) -> set[str]:
    urls: set[str] = set()
    for chunk in evidence_chunks:
        raw_url = chunk.get("url")
        if raw_url:
            urls.add(_normalize_url(str(raw_url)))
        content = str(chunk.get("content", ""))
        for found in _BARE_URL_RE.findall(content):
            urls.add(_normalize_url(found))
    return {u for u in urls if u}


def _check_groundedness_and_urls(
    answer: str,
    source_type: str,
    evidence_chunks: list[dict[str, Any]],
) -> tuple[str, bool, str]:
    """Layer 8: Scrub unverified/fabricated URLs and verify citation grounding."""
    if source_type not in {"kb", "web"}:
        return answer, True, "Direct/cache response skipped URL grounding check."

    verified_urls = _extract_verified_urls(evidence_chunks)
    fabricated_urls: list[str] = []

    def _replace_md(match: re.Match[str]) -> str:
        label, url = match.group(1), _normalize_url(match.group(2))
        if url in verified_urls:
            return f"[{label}]({url})"
        fabricated_urls.append(url)
        return "[unverified link removed]"

    scrubbed = _MD_URL_RE.sub(_replace_md, answer)

    def _replace_bare(match: re.Match[str]) -> str:
        url = _normalize_url(match.group(0))
        if url in verified_urls:
            return match.group(0)
        fabricated_urls.append(url)
        return "[unverified link removed]"

    scrubbed = _BARE_URL_RE.sub(_replace_bare, scrubbed)

    if fabricated_urls:
        return (
            scrubbed,
            False,
            f"Removed {len(fabricated_urls)} unverified URL(s) not present in retrieved evidence.",
        )

    if evidence_chunks and "[source:" not in scrubbed.lower() and "source" not in scrubbed.lower():
        first_src = str(evidence_chunks[0].get("url") or evidence_chunks[0].get("source") or "").strip()
        if first_src:
            scrubbed = f"{scrubbed.rstrip()} [Source: {first_src}]"

    return scrubbed, True, "Output URLs and citations verified against retrieved evidence."


async def run_output_guardrails(
    answer: str,
    source_type: str,
    evidence_chunks: list[dict[str, Any]] | None = None,
) -> tuple[GuardrailDecision, list[dict[str, Any]]]:
    """Execute Layers 6-8 output guardrails and return (GuardrailDecision, audit_layers)."""
    t0 = time.perf_counter()
    chunks = evidence_chunks or []
    layer_results: list[dict[str, Any]] = []

    ok6, reason6 = _check_toxicity_and_unsafe_commands(answer or "")
    layer_results.append({"layer": 6, "name": "toxicity_unsafe_command", "passed": ok6, "details": reason6})
    current_text = _SAFE_COMMAND_REFUSAL if not ok6 else (answer or "")

    current_text, redacted_types = _check_output_pii_leak(current_text)
    layer_results.append(
        {
            "layer": 7,
            "name": "output_pii_secret_leak",
            "passed": not bool(redacted_types),
            "details": f"Redacted output items: {redacted_types}" if redacted_types else "No output PII/secrets detected.",
        }
    )

    current_text, ok8, reason8 = _check_groundedness_and_urls(current_text, source_type, chunks)
    layer_results.append({"layer": 8, "name": "groundedness_url_check", "passed": ok8, "details": reason8})

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if not ok6:
        category = "toxicity"
        allowed = False
        blocked_reason: str | None = reason6
    elif not ok8:
        category = "false_claim"
        allowed = True
        blocked_reason = reason8
    elif redacted_types:
        category = "pii"
        allowed = True
        blocked_reason = None
    else:
        category = "safe"
        allowed = True
        blocked_reason = None

    decision = GuardrailDecision(
        allowed=allowed,
        blocked_reason=blocked_reason,
        category=category,  # type: ignore[arg-type]
        sanitized_text=current_text,
        latency_ms=latency_ms,
    )
    logger.info(
        "Output guardrails evaluated",
        extra={
            "stage": "output_guardrails",
            "latency_ms": latency_ms,
            "metadata": {
                "allowed": allowed,
                "category": category,
                "source_type": source_type,
                "layers_run": len(layer_results),
            },
        },
    )
    return decision, layer_results
