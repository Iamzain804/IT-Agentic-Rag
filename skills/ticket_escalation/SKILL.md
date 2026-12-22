---
name: ticket_escalation
description: Handle lost or stolen laptop P1 containment and generate structured IT Service Desk escalation tickets.
triggers:
  - lost laptop
  - stolen
  - missing device
  - escalate
  - ticket
  - service desk
version: "1.0"
---

# Ticket Escalation & Lost/Stolen Device Protocol

## P1 Lost / Stolen Laptop Immediate Containment
1. **Immediate Action (<5 min)**: Instruct the employee to contact IT Security / Service Desk hotline immediately—never wait for email.
2. **Containment Steps**:
   - Trigger remote device lock and wipe via MDM, revoke active SSO/VPN sessions, and rotate corporate credentials.
   - Record last known location, timestamp, and whether disk encryption (BitLocker/FileVault) was active.
   - Require a local police report reference if stolen off-site.

## Structured IT Service Desk Ticket Template
Include all available fields cleanly (never invent missing details):
- **Priority**: `P1` | `P2` | `P3`
- **Category**: `Security / Lost Device` | `VPN / MFA` | `Hardware` | `Software / Access`
- **Affected User & Location**: `<Redacted/Role + Store or Corporate>`
- **Summary & Symptoms**: `<Concise issue description + error codes>`
- **Troubleshooting Attempted**: `<Steps already tried and outcomes>`
- **Citations / References**: `<Internal KB docs or verified URLs>`

## Mandatory Citation & Guardrail Rules
- Cite `[Source: incident_escalation_policy.md]` when referencing SLA or containment mandates.
- Never include raw passwords, SSNs, or full PII in ticket summaries.
