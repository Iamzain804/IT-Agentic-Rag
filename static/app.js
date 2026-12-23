"use strict";

let adminJwt = null;
let pendingUpdateFilename = null;

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function safeHttpUrl(url) {
  if (typeof url !== "string") return null;
  const trimmed = url.trim();
  if (trimmed.startsWith("https://") || trimmed.startsWith("http://")) {
    return trimmed;
  }
  return null;
}

function extractUrlFromCitation(citation) {
  const match = String(citation).match(/\((https?:\/\/[^)\s]+)\)$/);
  return match ? safeHttpUrl(match[1]) : safeHttpUrl(citation);
}

function showToast(message, type = "info") {
  const container = document.getElementById("toast-container");
  if (!container) return;
  const toast = document.createElement("div");
  toast.className = `toast toast-${type}`;
  toast.textContent = message;
  container.appendChild(toast);
  setTimeout(() => toast.remove(), 3500);
}

function scrollToBottom() {
  const container = document.getElementById("chat-messages");
  if (container) {
    container.scrollTop = container.scrollHeight;
  }
}

function appendUserMessage(query) {
  const container = document.getElementById("chat-messages");
  const card = document.createElement("article");
  card.className = "msg-card msg-user";
  card.innerHTML = `<div class="msg-body">${escapeHtml(query)}</div>`;
  container.appendChild(card);
  scrollToBottom();
}

function createAssistantCard() {
  const container = document.getElementById("chat-messages");
  const card = document.createElement("article");
  card.className = "msg-card msg-assistant";
  card.innerHTML = `
    <div class="sse-status">Initializing request...</div>
    <div class="msg-body"></div>
    <div class="msg-meta"></div>
    <div class="citations-row"></div>
    <div class="trace-slot"></div>
  `;
  container.appendChild(card);
  scrollToBottom();
  return card;
}

function renderAssistantMeta(card, payload) {
  const sourceType = String(payload.source_type || "kb").toLowerCase();
  const allowedSources = new Set(["kb", "cache", "web", "direct", "blocked", "insufficient"]);
  const pillClass = allowedSources.has(sourceType) ? `pill-${sourceType}` : "pill-kb";
  const totalMs = Number(payload.latency?.total_ms ?? 0).toFixed(1);
  const guardStatus =
    payload.guardrail_status ||
    (sourceType === "blocked" ? "blocked" : "allowed");

  const metaEl = card.querySelector(".msg-meta");
  metaEl.innerHTML = `
    <span class="pill ${pillClass}">${escapeHtml(sourceType.toUpperCase())}</span>
    <span class="pill pill-guard-safe">guardrail: ${escapeHtml(guardStatus)}</span>
    <span class="pill">${escapeHtml(totalMs)} ms</span>
  `;

  const citations = Array.isArray(payload.citations) ? payload.citations : [];
  const citEl = card.querySelector(".citations-row");
  citEl.innerHTML = citations
    .map((cit) => {
      const url = extractUrlFromCitation(cit);
      if (url) {
        return `<a class="citation-chip" href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(cit)}</a>`;
      }
      return `<span class="citation-chip">${escapeHtml(cit)}</span>`;
    })
    .join("");

  const todos = Array.isArray(payload.todos) ? payload.todos : [];
  const skills = Array.isArray(payload.active_skills) ? payload.active_skills : [];
  const stages = payload.latency?.stages_ms || {};
  const retryCount = Number(payload.retry_count ?? 0);

  const traceEl = card.querySelector(".trace-slot");
  traceEl.innerHTML = `
    <details class="agent-trace">
      <summary>Agent Trace (retries: ${escapeHtml(retryCount)})</summary>
      <div class="trace-grid">
        <div><strong>Active Skills:</strong> ${escapeHtml(skills.length ? skills.join(", ") : "none")}</div>
        <div><strong>Todos:</strong> ${escapeHtml(todos.length ? todos.join(" → ") : "direct fast-path")}</div>
        <div><strong>Stages (ms):</strong> ${escapeHtml(JSON.stringify(stages))}</div>
      </div>
    </details>
  `;
  scrollToBottom();
}

async function fallbackSyncChat(query, card) {
  const statusEl = card.querySelector(".sse-status");
  const bodyEl = card.querySelector(".msg-body");
  statusEl.textContent = "Falling back to synchronous endpoint...";

  const res = await fetch("/api/v1/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
  });
  if (!res.ok) {
    throw new Error(`Chat request failed (${res.status})`);
  }
  const data = await res.json();
  statusEl.textContent = "";
  bodyEl.textContent = data.answer || "";
  renderAssistantMeta(card, {
    ...data,
    guardrail_status: data.guardrails?.input?.category || data.source_type,
  });
}

async function sendMessage(query) {
  const trimmed = query.trim();
  if (!trimmed) return;

  const sendBtn = document.getElementById("send-btn");
  sendBtn.disabled = true;
  appendUserMessage(trimmed);
  const card = createAssistantCard();
  const statusEl = card.querySelector(".sse-status");
  const bodyEl = card.querySelector(".msg-body");

  try {
    const res = await fetch("/api/v1/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: trimmed }),
    });

    if (!res.ok || !res.body) {
      await fallbackSyncChat(trimmed, card);
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        if (!frame.trim()) continue;
        let eventName = "message";
        let dataLine = "";

        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLine += line.slice(5).trim();
          }
        }
        if (!dataLine) continue;
        const parsed = JSON.parse(dataLine);

        if (eventName === "status") {
          statusEl.textContent = parsed.message || "Processing...";
        } else if (eventName === "token") {
          bodyEl.textContent += parsed.token || "";
          scrollToBottom();
        } else if (eventName === "done") {
          statusEl.textContent = "";
          renderAssistantMeta(card, parsed);
        }
      }
    }
  } catch (err) {
    try {
      await fallbackSyncChat(trimmed, card);
    } catch (fallbackErr) {
      statusEl.textContent = "";
      bodyEl.textContent = `Request failed: ${fallbackErr.message}`;
      showToast("Failed to reach IT Support Co-Pilot API.", "error");
    }
  } finally {
    sendBtn.disabled = false;
  }
}

async function loadHealth() {
  const pill = document.getElementById("health-pill");
  const text = document.getElementById("health-text");
  try {
    const res = await fetch("/health");
    if (!res.ok) throw new Error("Health check failed");
    const data = await res.json();
    const mode = data.embeddings?.mode || "ready";
    pill.classList.remove("health-loading", "health-error");
    pill.classList.add(data.warmed_up ? "health-warm" : "health-loading");
    text.textContent = data.warmed_up ? `Warm • ${mode}` : "Warming...";
  } catch {
    pill.classList.remove("health-loading", "health-warm");
    pill.classList.add("health-error");
    text.textContent = "Offline";
  }
}

function authHeaders() {
  return adminJwt ? { Authorization: `Bearer ${adminJwt}` } : {};
}

async function adminLogin(username, password) {
  const form = new URLSearchParams();
  form.set("username", username);
  form.set("password", password);

  const res = await fetch("/api/v1/auth/token", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: form.toString(),
  });
  if (!res.ok) {
    throw new Error("Invalid admin credentials.");
  }
  const data = await res.json();
  if (data.role !== "admin") {
    throw new Error("Admin role is required for the Admin Portal.");
  }
  adminJwt = data.access_token;
  document.getElementById("admin-login-section").classList.add("hidden");
  document.getElementById("admin-authed-section").classList.remove("hidden");
  showToast("Admin authenticated (JWT kept in memory).", "success");
  await Promise.all([loadDocuments(), loadAudit()]);
}

function adminLogout() {
  adminJwt = null;
  document.getElementById("admin-authed-section").classList.add("hidden");
  document.getElementById("admin-login-section").classList.remove("hidden");
  document.getElementById("admin-password").value = "";
  showToast("Logged out of Admin Portal.", "info");
}

async function loadDocuments() {
  const tbody = document.getElementById("docs-table-body");
  if (!adminJwt) return;

  const res = await fetch("/api/v1/documents", { headers: authHeaders() });
  if (!res.ok) {
    tbody.innerHTML = `<tr><td colspan="4" class="muted-cell">Failed to load documents.</td></tr>`;
    return;
  }
  const data = await res.json();
  const docs = data.documents || [];
  if (!docs.length) {
    tbody.innerHTML = `<tr><td colspan="4" class="muted-cell">No documents found.</td></tr>`;
    return;
  }

  tbody.innerHTML = docs
    .map((doc) => {
      const safeName = escapeHtml(doc.filename);
      const sizeKb = (Number(doc.size_bytes || 0) / 1024).toFixed(1);
      return `
        <tr>
          <td>${safeName}</td>
          <td><span class="pill">${escapeHtml(doc.location)}</span></td>
          <td>${escapeHtml(sizeKb)} KB</td>
          <td>
            <div class="action-group">
              <button type="button" class="btn btn-secondary btn-sm js-update-doc" data-filename="${safeName}">Update</button>
              <button type="button" class="btn btn-danger btn-sm js-delete-doc" data-filename="${safeName}">Delete</button>
            </div>
          </td>
        </tr>
      `;
    })
    .join("");
}

async function uploadDocument(file, namespace) {
  if (!adminJwt) return;
  const form = new FormData();
  form.append("file", file);
  if (namespace.trim()) {
    form.append("namespace", namespace.trim());
  }

  const res = await fetch("/api/v1/ingest", {
    method: "POST",
    headers: authHeaders(),
    body: form,
  });
  const body = await res.json();
  if (!res.ok) {
    throw new Error(body.detail || "Upload failed");
  }
  showToast(`Ingested ${body.filename} (${body.chunks_upserted} chunks).`, "success");
  await loadDocuments();
}

async function updateDocument(filename, file) {
  if (!adminJwt) return;
  const form = new FormData();
  form.append("file", file);

  const res = await fetch(`/api/v1/documents/${encodeURIComponent(filename)}`, {
    method: "PUT",
    headers: authHeaders(),
    body: form,
  });
  const body = await res.json();
  if (!res.ok) {
    throw new Error(body.detail || "Update failed");
  }
  showToast(`Updated ${body.filename} (${body.chunks_upserted} chunks).`, "success");
  await loadDocuments();
}

async function deleteDocument(filename) {
  if (!adminJwt) return;
  const res = await fetch(`/api/v1/documents/${encodeURIComponent(filename)}`, {
    method: "DELETE",
    headers: authHeaders(),
  });
  const body = await res.json();
  if (!res.ok) {
    throw new Error(body.detail || "Delete failed");
  }
  showToast(`Deleted ${body.filename} vectors.`, "success");
  await loadDocuments();
}

async function loadAudit() {
  if (!adminJwt) return;
  const res = await fetch("/api/v1/audit?limit=15", { headers: authHeaders() });
  if (!res.ok) return;

  const data = await res.json();
  const summary = data.summary || {};
  document.getElementById("kpi-total").textContent = String(summary.total_queries ?? 0);
  document.getElementById("kpi-blocked").textContent = String(summary.blocked_count ?? 0);
  document.getElementById("kpi-cache").textContent = `${Number(summary.cache_hit_rate_pct ?? 0).toFixed(1)}%`;
  document.getElementById("kpi-latency").textContent = `${Number(summary.avg_latency_ms ?? 0).toFixed(1)} ms`;

  const tbody = document.getElementById("audit-table-body");
  const records = data.records || [];
  if (!records.length) {
    tbody.innerHTML = `<tr><td colspan="4" class="muted-cell">No audit records yet.</td></tr>`;
    return;
  }

  tbody.innerHTML = records
    .map((rec) => {
      const q = rec.question.length > 48 ? `${rec.question.slice(0, 48)}...` : rec.question;
      return `
        <tr>
          <td>${escapeHtml(q)}</td>
          <td><span class="pill">${escapeHtml(rec.source_type)}</span></td>
          <td>${escapeHtml(rec.guardrail_status)}</td>
          <td>${escapeHtml(Number(rec.latency_ms ?? 0).toFixed(1))} ms</td>
        </tr>
      `;
    })
    .join("");
}

function toggleDrawer(open) {
  const drawer = document.getElementById("admin-drawer");
  const backdrop = document.getElementById("drawer-backdrop");
  drawer.classList.toggle("hidden", !open);
  backdrop.classList.toggle("hidden", !open);
}

document.addEventListener("DOMContentLoaded", () => {
  loadHealth();

  const chatForm = document.getElementById("chat-form");
  const chatInput = document.getElementById("chat-input");

  chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = chatInput.value;
    chatInput.value = "";
    await sendMessage(q);
  });

  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      chatForm.requestSubmit();
    }
  });

  document.querySelectorAll(".starter-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const q = btn.getAttribute("data-query") || "";
      sendMessage(q);
    });
  });

  document.getElementById("open-admin-btn").addEventListener("click", () => toggleDrawer(true));
  document.getElementById("close-admin-btn").addEventListener("click", () => toggleDrawer(false));
  document.getElementById("drawer-backdrop").addEventListener("click", () => toggleDrawer(false));

  document.getElementById("admin-login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const username = document.getElementById("admin-username").value.trim();
    const password = document.getElementById("admin-password").value;
    try {
      await adminLogin(username, password);
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  document.getElementById("admin-logout-btn").addEventListener("click", adminLogout);
  document.getElementById("refresh-docs-btn").addEventListener("click", loadDocuments);
  document.getElementById("refresh-audit-btn").addEventListener("click", loadAudit);

  document.getElementById("upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById("upload-file");
    const nsInput = document.getElementById("upload-namespace");
    if (!fileInput.files.length) return;
    try {
      await uploadDocument(fileInput.files[0], nsInput.value);
      fileInput.value = "";
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  const rowFileInput = document.getElementById("row-update-file");
  document.getElementById("docs-table-body").addEventListener("click", async (e) => {
    const updateBtn = e.target.closest(".js-update-doc");
    if (updateBtn) {
      pendingUpdateFilename = updateBtn.getAttribute("data-filename");
      rowFileInput.click();
      return;
    }

    const deleteBtn = e.target.closest(".js-delete-doc");
    if (deleteBtn) {
      const filename = deleteBtn.getAttribute("data-filename");
      try {
        await deleteDocument(filename);
      } catch (err) {
        showToast(err.message, "error");
      }
    }
  });

  rowFileInput.addEventListener("change", async () => {
    if (!pendingUpdateFilename || !rowFileInput.files.length) return;
    try {
      await updateDocument(pendingUpdateFilename, rowFileInput.files[0]);
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      pendingUpdateFilename = null;
      rowFileInput.value = "";
    }
  });
});
