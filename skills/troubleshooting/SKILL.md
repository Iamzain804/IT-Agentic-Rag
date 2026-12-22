---
name: troubleshooting
description: Resolve email sync issues, slow laptops, approved software requests, and assign IT priority levels.
triggers:
  - email
  - outlook
  - slow
  - laptop
  - software
  - install
  - crash
version: "1.0"
---

# General IT Troubleshooting Protocol

## Procedure
1. **Email Sync Issues**:
   - Verify SSO session status and network reachability; toggle offline mode off and restart the mail client.
   - Check mailbox quota and clear corrupted local OST/cache only per KB steps.
2. **Slow Laptop Triage**:
   - Ask for uptime, high-CPU processes, and pending OS updates; recommend closing heavy tabs and performing a clean reboot.
   - Check disk space (<10% free degrades OS performance) and verify endpoint security scan is not mid-cycle.
3. **Software Install Approval**:
   - Check the Nova Retail Approved Software Catalog first.
   - Unapproved software requires manager + Security review via Service Desk before installation.

## Priority Classification (P1 / P2 / P3)
- **P1 (Critical)**: Store POS outage, multi-user outage, or active security incident (15m SLA).
- **P2 (High)**: Single user completely blocked from core work with no workaround (2h SLA).
- **P3 (Standard)**: Degraded performance, software request, or non-blocking issue (1 business day SLA).

## Mandatory Citation & Escalation
- Cite internal KB sources for every policy or procedure step (`[Source: <filename>]`).
- Escalate to IT Service Desk if hardware failure (disk/RAM/battery) or admin-elevation is required.
