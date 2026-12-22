---
name: vpn_mfa
description: Troubleshoot Nova Retail corporate VPN connections, MFA lockouts, and authenticator resets.
triggers:
  - vpn
  - mfa
  - okta
  - authenticator
  - 2fa
  - lockout
version: "1.0"
---

# VPN & MFA Resolution Protocol

## Procedure
1. **Verify Context**: Confirm whether the employee is on corporate HQ, store Wi-Fi, or remote network, and note the exact VPN/MFA error code.
2. **VPN Connection Triage**:
   - Check internet connectivity and confirm the approved Nova Retail VPN client is updated.
   - Instruct the user to switch to the secondary gateway if timeout/TLS handshake errors persist.
   - Clear stale VPN split-tunnel/DNS cache and re-authenticate via SSO.
3. **MFA Lockout & Authenticator Reset**:
   - Verify whether 5 failed attempts triggered a temporary 15-minute cooldown.
   - For lost/new phones or hardware token failures, do NOT bypass identity verification.
   - Direct the employee to self-service MFA reset only if backup methods are active; otherwise trigger IT Security identity verification.

## Mandatory Citation & Guardrail Rules
- Cite exact internal KB source names (e.g., `[Source: vpn_mfa_policy.md]`).
- Never ask for or log passwords, MFA OTP codes, or session cookies.

## Escalation Rule
- Escalate immediately to **IT Security (P2, or P1 for suspicious MFA prompts)** if repeated lockouts occur, unrecognized push notifications appear, or account compromise is suspected.
