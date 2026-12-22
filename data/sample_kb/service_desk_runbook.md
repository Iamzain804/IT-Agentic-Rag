# Nova Retail IT Service Desk Operational Runbook

## 1. Email and Outlook Sync Troubleshooting
When an employee reports missing emails or Outlook sync stalls, verify webmail access at `mail.novaretail.internal` first to isolate client vs. server issues. If webmail works normally, instruct the user to toggle Offline Mode off, clear the corrupted local **OST cache**, and re-authenticate any expired **MFA session tokens**. Remember that Nova Retail enforces a **25 MB maximum email attachment limit**; larger files must be shared via approved internal cloud storage links.

## 2. Slow Laptop and Performance Triage
For sluggish laptop reports, guide the user to inspect CPU and RAM consumers in **Task Manager** (Windows) or Activity Monitor (macOS) and close idle browser tabs or unscheduled backups. Confirm the system drive maintains at least **15% free disk space**, as lower storage degrades OS virtual memory and endpoint security scans. Require a full system **reboot at least once every 7 days** so queued OS and security patches apply cleanly. Nova Retail's standard corporate **hardware refresh cycle is 36 months**; devices older than 36 months qualify for proactive replacement review.

## 3. Ticket Priority and SLA Matrix
All Service Desk tickets must be classified strictly by business impact and SLA target:
- **P1 Critical (15-min response / 4-hour resolution)**: Store POS or warehouse outages, active security breaches, and lost or stolen laptops.
- **P2 High (1-hour response / 8-hour resolution)**: VPN or MFA lockouts blocking an individual employee from completing core duties with no workaround.
- **P3 Normal (4-hour response / 2-business-day resolution)**: Approved software requests, minor performance degradation, and general how-to inquiries.

## 4. Escalation and Ticket Handoff Format
Every escalation to Tier-2 Infrastructure or IT Security must use the standardized handoff payload with zero fabricated fields:
- **Employee ID**: `<Nova Retail Employee ID>`
- **Department**: `<Corporate / Store # / Fulfillment Center>`
- **Device Asset Tag**: `<Laptop or Endpoint Asset Tag>`
- **Priority Level**: `P1 Critical` | `P2 High` | `P3 Normal`
- **Issue Summary**: `<Concise symptoms and exact error codes>`
- **Troubleshooting Steps Attempted**: `<Completed triage steps and observed results>`
