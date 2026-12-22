---
name: web_fallback
description: Perform safe Tavily web search fallback when internal Nova Retail KB evidence is missing or weak.
triggers:
  - error code
  - vendor docs
  - public outage
  - os update
  - web fallback
version: "1.0"
---

# Safe Web Search Fallback Protocol

## When to Activate
- Trigger ONLY when internal Pinecone KB retrieval confidence falls below `KB_HIGH_CONFIDENCE_THRESHOLD` or no internal KB runbook covers the vendor/OS error.

## Procedure
1. **Sanitize Query**: Strip all employee names, emails, store IDs, hostnames, and internal IPs before calling Tavily.
2. **Scoped Retrieval**: Query authoritative vendor or OS documentation within `TAVILY_TIMEOUT_SECONDS` and `TAVILY_MAX_RESULTS`.
3. **Separate Policy vs. Public Guidance**:
   - Explicitly label internal Nova Retail policy separately from public vendor troubleshooting steps.
   - Never override Nova Retail security policies (MFA, admin rights, software approvals) with generic web advice.

## Mandatory Citation Rules
- Every web-derived claim MUST include its exact source URL (`[Source: <title> (<url>)]`).
- If public results conflict or lack authoritative verification, state uncertainty clearly and offer ticket escalation.

## Escalation Rule
- Escalate to IT Service Desk when remediation requires local administrator privileges, firewall changes, or unverified registry/system edits.
