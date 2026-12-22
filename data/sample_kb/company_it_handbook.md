# Nova Retail Enterprise IT Handbook (3,000 Employees)

## 1. VPN Access and Remote Connectivity
All Nova Retail remote employees, store managers, and warehouse leads must connect through the **GlobalProtect VPN** client using corporate SSO at `sso.novaretail.internal` before accessing internal ERP, inventory, or HR portals. Split-tunneling is strictly disabled for Finance, Payroll, and Admin endpoints so all traffic routes through corporate security inspection. If VPN authentication fails or gateway timeouts occur, switch to the backup regional gateway in GlobalProtect and contact `it-servicedesk@novaretail.internal` with your error code.

## 2. Password Reset and Account Lockout Policy
Employees can perform self-service password resets anytime at `sso.novaretail.internal/reset` using an enrolled MFA device. Corporate passwords require a minimum length of **14 characters** with mixed character classes and may not reuse the last 10 passwords. Five consecutive failed login attempts trigger an automatic **15-minute account lockout** to prevent credential-stuffing attacks. Privileged IT and Finance admin accounts must rotate passwords every **90 days**.

## 3. Multi-Factor Authentication (MFA) and Authenticator Reset
Multi-Factor Authentication via **Microsoft Authenticator** or an approved **FIDO2 hardware security key** is mandatory for all corporate SSO, VPN, and email logins. Employees who lose, wipe, or replace their phone cannot reset MFA through automated self-service. An MFA reset for a lost or replaced phone requires **direct manager approval** plus a **live IT Service Desk video identity check** with government or employee photo ID before new device enrollment is issued.

## 4. Software Installation and Approved Tools
Pre-approved productivity and engineering applications—including **VS Code, Slack, Google Chrome, and Zoom**—are self-installed without approval delays through the **Nova Company Portal**. Any unapproved third-party software, browser extension, or CLI tool requires an **IT Service Desk ticket** and an **InfoSec security review** carrying a **3-business-day SLA**. Standard employee laptops do not grant persistent local administrator rights.

## 5. Lost or Stolen Laptop Protocol (P1 Critical)
A lost or stolen corporate laptop is a **P1 Critical** security incident and must be reported within **1 hour** by emailing `security@novaretail.internal` or calling the 24/7 hotline at **+1-800-555-NOVA**. IT Security triggers an **MDM remote lock and wipe within 15 minutes** of notification and revokes all active SSO and VPN sessions. Off-site theft requires filing a local police report and submitting the **police report number** to IT Security. Approved replacement loaner laptops carry a **4-business-hour SLA** for active staff.
