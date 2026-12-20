// public/app.js
import { loadModels, detectElement, filterAndCount, drawAnnotated } from "./detector.js";

const STORAGE_KEY = "fitness_detector_history_v1";
const MODEL_VERSION = "v1.0";
const VALID_MODEL_IDS = new Set(["gym", "calisthenics", "bodybuilding"]);
const ALLOWED_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
const ALLOWED_EXT = /\.(jpe?g|png|webp)$/i;
const MAX_FILE_BYTES = 10 * 1024 * 1024;

let models = [];
let supabaseClient = null;
let supabaseConfigured = false;
let currentUser = null;
let activeRecords = [];
let authMode = "signin"; // "signin" | "signup"

let singleState = null; // { img, origW, origH, boxes, perModel, modelId, fileName, inferenceMs }
let batchResults = [];  // [{ card, canvas, img, origW, origH, boxes, statusEl, chipsEl }]
let camStream = null;
let camRunning = false;
let camBusy = false;
let camLastBoxes = [];
let camLastMs = 0;
let camLastModelId = null;
let camLastFrameSize = null;
let camFrames = 0;
let camFpsStart = 0;

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function normalizeSourceType(sourceType) {
  const s = String(sourceType || "").trim().toLowerCase();
  if (s === "webcam" || s === "camera" || s === "live") return "camera";
  if (s === "batch") return "batch";
  return "upload";
}

function showBanner(msg) {
  const el = $("globalBanner");
  if (!el) return;
  el.textContent = msg;
  el.classList.remove("hidden");
}

function clearBanner() {
  const el = $("globalBanner");
  if (!el) return;
  el.textContent = "";
  el.classList.add("hidden");
}

function setStatus(el, text, mode = "") {
  if (!el) return;
  el.textContent = text;
  el.className = `status ${mode}`.trim();
}

function formatCounts(counts) {
  const entries = Object.entries(counts || {});
  return entries.length ? entries.map(([k, v]) => `${k}: ${v}`).join(", ") : "0 objects";
}

function fmtTime(iso) {
  return new Date(iso).toLocaleString();
}

function renderChips(container, counts, total, threshold) {
  container.innerHTML = "";
  if (total === 0) {
    const chip = document.createElement("span");
    chip.className = "chip zero";
    chip.textContent = `0 objects above ${Math.round(threshold * 100)}%`;
    container.appendChild(chip);
    return;
  }
  const totalChip = document.createElement("span");
  totalChip.className = "chip";
  totalChip.textContent = `Total: ${total}`;
  container.appendChild(totalChip);
  for (const [label, count] of Object.entries(counts)) {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = `${label}: ${count}`;
    container.appendChild(chip);
  }
}

/* ---------- Self-Contained Auth Bar & Modal ---------- */
function injectAuthUi() {
  if ($("authBar")) return;

  const style = document.createElement("style");
  style.id = "authUiStyles";
  style.textContent = `
    .auth-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 10px 14px;
      margin-bottom: 14px;
      background: #ffffff;
      color: #111827;
      border: 1px solid #e5e7eb;
      border-radius: 10px;
      font-size: 14px;
    }
    .auth-bar-info {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    .auth-bar-actions {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    .auth-pill {
      display: inline-block;
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      background: #f3f4f6;
      color: #374151;
    }
    .auth-pill.live {
      background: #dcfce7;
      color: #166534;
    }
    .auth-mode-tabs {
      display: flex;
      gap: 8px;
      margin-bottom: 12px;
    }
    .auth-form {
      display: grid;
      gap: 10px;
    }
    .auth-form label {
      display: grid;
      gap: 4px;
      font-size: 13px;
      font-weight: 600;
    }
    .auth-form input {
      width: 100%;
      box-sizing: border-box;
      padding: 8px 10px;
      border: 1px solid #d1d5db;
      border-radius: 8px;
      font-size: 14px;
    }
    .auth-msg {
      min-height: 18px;
      font-size: 13px;
      color: #b91c1c;
    }
    .auth-msg.ok {
      color: #166534;
    }
  `;
  document.head.appendChild(style);

  const bar = document.createElement("div");
  bar.id = "authBar";
  bar.className = "auth-bar";
  bar.innerHTML = `
    <div class="auth-bar-info">
      <span id="authModePill" class="auth-pill">Local History</span>
      <span id="authStatusText">Checking Supabase connection...</span>
    </div>
    <div class="auth-bar-actions">
      <button id="btnOpenSignIn" class="btn primary sm" type="button">Sign In</button>
      <button id="btnOpenSignUp" class="btn secondary sm" type="button">Sign Up</button>
      <button id="btnSignOut" class="btn danger sm hidden" type="button">Sign Out</button>
    </div>
  `;

  const banner = $("globalBanner");
  if (banner && banner.parentNode) {
    banner.parentNode.insertBefore(bar, banner);
  } else {
    document.body.prepend(bar);
  }

  const modal = document.createElement("div");
  modal.id = "authModal";
  modal.className = "modal hidden";
  modal.setAttribute("role", "dialog");
  modal.setAttribute("aria-modal", "true");
  modal.innerHTML = `
    <div class="modal-card">
      <div class="modal-head">
        <h2 id="authModalTitle">Sign In</h2>
        <button id="btnAuthClose" class="btn secondary sm" type="button">Close</button>
      </div>
      <div class="auth-mode-tabs">
        <button id="tabSignIn" class="btn primary sm" type="button">Sign In</button>
        <button id="tabSignUp" class="btn secondary sm" type="button">Create Account</button>
      </div>
      <form id="authForm" class="auth-form">
        <label id="authNameWrap" class="hidden">Full Name
          <input id="authFullName" type="text" autocomplete="name" placeholder="e.g. Dustine Sebastian" />
        </label>
        <label>Email
          <input id="authEmail" type="email" autocomplete="email" required placeholder="you@example.com" />
        </label>
        <label>Password
          <input id="authPassword" type="password" autocomplete="current-password" minlength="6" required placeholder="Minimum 6 characters" />
        </label>
        <div id="authMsg" class="auth-msg" role="alert"></div>
        <button id="btnAuthSubmit" class="btn primary" type="submit">Sign In</button>
      </form>
    </div>
  `;
  document.body.appendChild(modal);

  $("btnOpenSignIn").onclick = () => openAuthModal("signin");
  $("btnOpenSignUp").onclick = () => openAuthModal("signup");
  $("btnSignOut").onclick = handleSignOut;
  $("btnAuthClose").onclick = closeAuthModal;
  $("tabSignIn").onclick = () => setAuthMode("signin");
  $("tabSignUp").onclick = () => setAuthMode("signup");
  $("authForm").onsubmit = handleAuthSubmit;
  modal.onclick = (e) => {
    if (e.target === modal) closeAuthModal();
  };
}

function setAuthMode(mode) {
  authMode = mode === "signup" ? "signup" : "signin";
  const isSignup = authMode === "signup";
  $("authModalTitle").textContent = isSignup ? "Create Account" : "Sign In";
  $("btnAuthSubmit").textContent = isSignup ? "Sign Up" : "Sign In";
  $("authNameWrap").classList.toggle("hidden", !isSignup);
  $("authPassword").setAttribute("autocomplete", isSignup ? "new-password" : "current-password");
  $("tabSignIn").className = `btn sm ${isSignup ? "secondary" : "primary"}`;
  $("tabSignUp").className = `btn sm ${isSignup ? "primary" : "secondary"}`;
  $("authMsg").textContent = "";
  $("authMsg").className = "auth-msg";
}

function openAuthModal(mode = "signin") {
  if (!supabaseClient) {
    showBanner("Supabase Auth is unavailable. Check /api/config and confirm supabase-js@2 loads above app.js.");
    return;
  }
  setAuthMode(mode);
  $("authModal").classList.remove("hidden");
  $("authEmail").focus();
}

function closeAuthModal() {
  $("authModal")?.classList.add("hidden");
}

function updateAuthUi() {
  const pill = $("authModePill");
  const text = $("authStatusText");
  const badge = $("storageBadge");
  const btnIn = $("btnOpenSignIn");
  const btnUp = $("btnOpenSignUp");
  const btnOut = $("btnSignOut");
  if (!pill || !text) return;

  if (currentUser && supabaseClient) {
    const label = currentUser.user_metadata?.full_name || currentUser.email || "Signed-in user";
    pill.textContent = "Supabase Live";
    pill.className = "auth-pill live";
    text.textContent = `Signed in as ${label} — detections save to public.detections.`;
    if (badge) {
      badge.textContent = "Supabase Live";
      badge.className = "badge live";
    }
    btnIn.classList.add("hidden");
    btnUp.classList.add("hidden");
    btnOut.classList.remove("hidden");
  } else if (supabaseConfigured && supabaseClient) {
    pill.textContent = "Local History";
    pill.className = "auth-pill";
    text.textContent = "Sign in to save detections to your Supabase account (currently using browser storage).";
    if (badge) {
      badge.textContent = "Local History";
      badge.className = "badge";
    }
    btnIn.classList.remove("hidden");
    btnUp.classList.remove("hidden");
    btnOut.classList.add("hidden");
  } else {
    pill.textContent = "Local History";
    pill.className = "auth-pill";
    text.textContent = "Supabase not configured — detections save locally in this browser.";
    if (badge) {
      badge.textContent = "Local History";
      badge.className = "badge";
    }
    btnIn.disabled = true;
    btnUp.disabled = true;
    btnOut.classList.add("hidden");
  }
}

async function handleAuthSubmit(e) {
  e.preventDefault();
  if (!supabaseClient) return;

  const email = $("authEmail").value.trim();
  const password = $("authPassword").value;
  const fullName = $("authFullName").value.trim();
  const msgEl = $("authMsg");
  const submitBtn = $("btnAuthSubmit");

  submitBtn.disabled = true;
  msgEl.className = "auth-msg";
  msgEl.textContent = authMode === "signup" ? "Creating account..." : "Signing in...";

  try {
    if (authMode === "signup") {
      const { data, error } = await supabaseClient.auth.signUp({
        email,
        password,
        options: { data: { full_name: fullName } },
      });
      if (error) throw error;
      if (!data.session) {
        msgEl.className = "auth-msg ok";
        msgEl.textContent = "Account created! Confirm your email (or disable Confirm email in Supabase Auth settings for testing), then sign in.";
        return;
      }
      currentUser = data.user || data.session.user;
      updateAuthUi();
      closeAuthModal();
      clearBanner();
      await refreshRecords();
    } else {
      const { data, error } = await supabaseClient.auth.signInWithPassword({
        email,
        password,
      });
      if (error) throw error;
      currentUser = data.user || data.session?.user || null;
      updateAuthUi();
      closeAuthModal();
      clearBanner();
      await refreshRecords();
    }
    $("authPassword").value = "";
  } catch (err) {
    msgEl.className = "auth-msg";
    msgEl.textContent = err.message || "Authentication failed.";
  } finally {
    submitBtn.disabled = false;
  }
}

async function handleSignOut() {
  if (!supabaseClient) return;
  const { error } = await supabaseClient.auth.signOut();
  if (error) {
    showBanner(`Sign out failed: ${error.message}`);
    return;
  }
  currentUser = null;
  updateAuthUi();
  await refreshRecords();
}

/* ---------- Storage Layer (Supabase + localStorage Fallback) ---------- */
function readLocalHistory() {
  try {
    const parsed = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveLocalHistory(rows) {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(rows.slice(0, 500)));
}

function appendLocalRecords(newRows) {
  const existing = readLocalHistory();
  const mapped = newRows.map((r) => ({
    id: crypto.randomUUID(),
    created_at: new Date().toISOString(),
    ...r,
  }));
  const combined = [...mapped, ...existing].slice(0, 500);
  saveLocalHistory(combined);
  return mapped;
}

async function refreshRecords() {
  if (supabaseClient && currentUser) {
    const { data, error } = await supabaseClient
      .from("detections")
      .select("*")
      .order("created_at", { ascending: false })
      .limit(500);

    if (error) {
      showBanner(`Could not load Supabase detections: ${error.message}`);
      activeRecords = readLocalHistory();
    } else {
      activeRecords = Array.isArray(data) ? data : [];
    }
  } else {
    activeRecords = readLocalHistory();
  }
  renderDashboard();
  renderHistory();
}

async function recordPerModelResults({ perModel, sourceType, imageName, threshold, batchId = null }) {
  const dbSourceType = normalizeSourceType(sourceType);
  const sharedBatchId = batchId || (perModel.length > 1 ? crypto.randomUUID() : null);

  const payloads = perModel.map((item) => {
    const filtered = filterAndCount(item.boxes, threshold);
    return {
      batch_id: sharedBatchId,
      model_id: String(item.modelId || "").toLowerCase(),
      model_version: MODEL_VERSION,
      source_type: dbSourceType,
      image_name: imageName,
      confidence_threshold: +Number(threshold).toFixed(3),
      inference_ms: +Number(item.inferenceMs || 0).toFixed(2),
      total_objects: filtered.total,
      class_counts: filtered.counts,
      predictions: filtered.visible.map((b) => ({
        label: b.label,
        score: +b.score.toFixed(4),
        bbox: [Math.round(b.x1), Math.round(b.y1), Math.round(b.x2), Math.round(b.y2)],
      })),
    };
  });

  const allValidModels = payloads.every((p) => VALID_MODEL_IDS.has(p.model_id));

  if (supabaseClient && currentUser && allValidModels) {
    const dbRows = payloads.map((p) => ({
      user_id: currentUser.id,
      ...p,
    }));

    const { data, error } = await supabaseClient
      .from("detections")
      .insert(dbRows)
      .select();

    if (error) {
      showBanner(`Supabase insert failed (${error.message}). Saved to Local History as fallback.`);
      const savedLocal = appendLocalRecords(payloads);
      activeRecords = [...savedLocal, ...activeRecords].slice(0, 500);
    } else {
      clearBanner();
      const inserted = Array.isArray(data) ? data : [];
      activeRecords = [...inserted, ...activeRecords].slice(0, 500);
    }
  } else {
    if (supabaseClient && currentUser && !allValidModels) {
      showBanner("Skipped Supabase insert: model ID must be gym, calisthenics, or bodybuilding.");
    }
    const savedLocal = appendLocalRecords(payloads);
    activeRecords = [...savedLocal, ...activeRecords].slice(0, 500);
  }

  renderDashboard();
  renderHistory();
}

async function initSupabase() {
  injectAuthUi();
  try {
    const res = await fetch("/api/config", { cache: "no-store" });
    if (!res.ok) {
      throw new Error(`/api/config returned HTTP ${res.status}`);
    }
    const cfg = await res.json();
    const url = (cfg.supabaseUrl || cfg.url || "").trim();
    const anonKey = (cfg.supabaseAnonKey || cfg.anonKey || "").trim();

    if (!url || !anonKey) {
      supabaseConfigured = false;
      updateAuthUi();
      return;
    }
    if (!window.supabase || typeof window.supabase.createClient !== "function") {
      supabaseConfigured = false;
      showBanner("Supabase JS library failed to load. Confirm the supabase-js@2 <script> tag sits above ./app.js in public/index.html.");
      updateAuthUi();
      return;
    }

    supabaseConfigured = true;
    supabaseClient = window.supabase.createClient(url, anonKey);

    let initialSyncDone = false;
    supabaseClient.auth.onAuthStateChange((_event, session) => {
      const nextUser = session?.user || null;
      const changed = (nextUser?.id || null) !== (currentUser?.id || null);
      currentUser = nextUser;
      updateAuthUi();
      if (initialSyncDone && changed) {
        setTimeout(() => {
          refreshRecords();
        }, 0);
      }
    });

    const { data: { session } } = await supabaseClient.auth.getSession();
    currentUser = session?.user || null;
    initialSyncDone = true;
    updateAuthUi();
  } catch (err) {
    supabaseConfigured = false;
    updateAuthUi();
    showBanner(`Config notice: ${err.message}. Running in Local History mode.`);
  }
}

/* ---------- File & Image Helpers ---------- */
function isValidImageFile(file) {
  return (ALLOWED_TYPES.has(file.type) || ALLOWED_EXT.test(file.name)) && file.size <= MAX_FILE_BYTES;
}

function loadImageFile(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error(`Could not decode image "${file.name}". File may be corrupt.`));
    };
    img.src = url;
  });
}

function getSelectedModels(selectId) {
  const val = $(selectId).value;
  return val === "all" ? models : models.filter((m) => m.id === val);
}

function downloadCanvasPng(canvas, prefix) {
  canvas.toBlob((blob) => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${prefix}_${Date.now()}_annotated.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }, "image/png");
}

/* ---------- Navigation ---------- */
function switchView(viewName) {
  if (viewName !== "webcam" && camRunning) {
    stopCamera("Camera paused while switching tabs.");
  }
  document.querySelectorAll(".nav-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === viewName);
  });
  document.querySelectorAll(".view").forEach((v) => {
    v.classList.toggle("active", v.id === `view-${viewName}`);
  });
  if (viewName === "dashboard") renderDashboard();
  if (viewName === "history") renderHistory();
}

/* ---------- Dashboard ---------- */
function renderDashboard() {
  const rows = activeRecords;
  const totalRuns = rows.length;
  const totalObjects = rows.reduce((sum, r) => sum + (Number(r.total_objects) || 0), 0);
  const avgMs = totalRuns
    ? (rows.reduce((sum, r) => sum + (Number(r.inference_ms) || 0), 0) / totalRuns).toFixed(1)
    : "0";

  const catTotals = {};
  for (const r of rows) {
    for (const [k, v] of Object.entries(r.class_counts || {})) {
      catTotals[k] = (catTotals[k] || 0) + (Number(v) || 0);
    }
  }
  const topCat = Object.entries(catTotals).sort((a, b) => b[1] - a[1])[0]?.[0] || "—";

  $("dashRuns").textContent = String(totalRuns);
  $("dashObjects").textContent = String(totalObjects);
  $("dashAvgMs").textContent = `${avgMs} ms`;
  $("dashTopModel").textContent = topCat;

  $("dashModels").innerHTML = models.map((m) => `
    <div class="card">
      <strong>${escapeHtml(m.title)}</strong>
      <p class="muted">ID: ${escapeHtml(m.id)} • Input: ${m.size}×${m.size}</p>
      <p class="muted">Classes: ${escapeHtml(m.labels.join(", "))}</p>
    </div>
  `).join("");

  const recent = rows.slice(0, 6);
  $("dashRecentBody").innerHTML = recent.length
    ? recent.map((r) => `
      <tr>
        <td>${escapeHtml(fmtTime(r.created_at))}</td>
        <td>${escapeHtml(r.source_type)}</td>
        <td>${escapeHtml(r.model_id)}</td>
        <td>${escapeHtml(r.image_name)}</td>
        <td>${Math.round(Number(r.confidence_threshold) * 100)}%</td>
        <td>${escapeHtml(formatCounts(r.class_counts))}</td>
        <td>${Number(r.inference_ms).toFixed(1)} ms</td>
      </tr>
    `).join("")
    : `<tr><td colspan="7" class="muted">No detections saved yet. Run Single Image, Batch Detection, or Live Webcam.</td></tr>`;
}

/* ---------- Single Image Detection ---------- */
function renderSingleOutput() {
  if (!singleState) return;
  const threshold = Number($("singleThresh").value) / 100;
  const res = filterAndCount(singleState.boxes, threshold);
  drawAnnotated($("singleCanvas"), singleState.img, singleState.origW, singleState.origH, res.visible);
  renderChips($("singleCounts"), res.counts, res.total, threshold);
  $("singleMeta").textContent = `Client-side inference: ${singleState.inferenceMs} ms (excludes network)`;

  if (res.total === 0) {
    setStatus($("singleStatus"), `No object detected above ${Math.round(threshold * 100)}% threshold.`, "empty");
  } else {
    setStatus($("singleStatus"), `Detected ${res.total} object(s) in "${singleState.fileName}".`);
  }
}

async function runSingleDetection() {
  const file = $("singleFile").files?.[0];
  if (!file) {
    setStatus($("singleStatus"), "Please upload a JPG, PNG, or WebP image first.", "error");
    return;
  }
  if (!isValidImageFile(file)) {
    setStatus($("singleStatus"), `Invalid file "${file.name}". Use JPG, PNG, or WebP under 10 MB.`, "error");
    return;
  }
  const chosen = getSelectedModels("singleModel");
  if (!chosen.length) {
    setStatus($("singleStatus"), "No models loaded yet. Check /api/models.", "error");
    return;
  }

  $("btnSingleRun").disabled = true;
  setStatus($("singleStatus"), "Running ONNX inference in your browser...");

  try {
    const img = await loadImageFile(file);
    const perModel = [];
    let combinedBoxes = [];
    let totalMs = 0;

    for (const model of chosen) {
      const { boxes, inferenceMs } = await detectElement(model, img, img.naturalWidth, img.naturalHeight);
      perModel.push({ modelId: model.id, boxes, inferenceMs });
      combinedBoxes = combinedBoxes.concat(boxes);
      totalMs += inferenceMs;
    }

    const threshold = Number($("singleThresh").value) / 100;
    singleState = {
      img,
      origW: img.naturalWidth,
      origH: img.naturalHeight,
      boxes: combinedBoxes,
      perModel,
      modelId: $("singleModel").value,
      fileName: file.name,
      inferenceMs: +totalMs.toFixed(2),
    };
    renderSingleOutput();
    $("btnSingleDownload").disabled = false;

    await recordPerModelResults({
      perModel,
      sourceType: "upload",
      imageName: file.name,
      threshold,
    });
  } catch (err) {
    setStatus($("singleStatus"), err.message || "Detection failed.", "error");
  } finally {
    $("btnSingleRun").disabled = false;
  }
}

/* ---------- Batch Detection ---------- */
function refreshBatchThreshold() {
  const threshold = Number($("batchThresh").value) / 100;
  for (const item of batchResults) {
    const res = filterAndCount(item.boxes, threshold);
    drawAnnotated(item.canvas, item.img, item.origW, item.origH, res.visible);
    renderChips(item.chipsEl, res.counts, res.total, threshold);
    if (res.total === 0) {
      setStatus(item.statusEl, `No object detected above ${Math.round(threshold * 100)}% threshold.`, "empty");
    } else {
      setStatus(item.statusEl, `${res.total} object(s) detected.`);
    }
  }
}

async function runBatchDetection() {
  const files = Array.from($("batchFiles").files || []);
  if (!files.length) {
    setStatus($("batchStatus"), "Select one or more JPG, PNG, or WebP images first.", "error");
    return;
  }
  const chosen = getSelectedModels("batchModel");
  if (!chosen.length) {
    setStatus($("batchStatus"), "No models loaded yet. Check /api/models.", "error");
    return;
  }

  $("btnBatchRun").disabled = true;
  $("batchGrid").innerHTML = "";
  batchResults = [];

  const batchId = crypto.randomUUID();
  const threshold = Number($("batchThresh").value) / 100;
  let processed = 0;

  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    setStatus($("batchStatus"), `Processing image ${i + 1} of ${files.length}: ${file.name}...`);

    const card = document.createElement("div");
    card.className = "card batch-card";

    if (!isValidImageFile(file)) {
      card.classList.add("error-card");
      card.innerHTML = `<strong>${escapeHtml(file.name)}</strong><p>Skipped: invalid file type or exceeds 10 MB. Use JPG, PNG, or WebP.</p>`;
      $("batchGrid").appendChild(card);
      continue;
    }

    try {
      const img = await loadImageFile(file);
      const perModel = [];
      let combinedBoxes = [];
      let totalMs = 0;

      for (const model of chosen) {
        const { boxes, inferenceMs } = await detectElement(model, img, img.naturalWidth, img.naturalHeight);
        perModel.push({ modelId: model.id, boxes, inferenceMs });
        combinedBoxes = combinedBoxes.concat(boxes);
        totalMs += inferenceMs;
      }

      totalMs = +totalMs.toFixed(2);
      const res = filterAndCount(combinedBoxes, threshold);

      const title = document.createElement("strong");
      title.textContent = file.name;
      const canvas = document.createElement("canvas");
      drawAnnotated(canvas, img, img.naturalWidth, img.naturalHeight, res.visible);
      const statusEl = document.createElement("div");
      setStatus(
        statusEl,
        res.total === 0
          ? `No object detected above ${Math.round(threshold * 100)}% threshold.`
          : `${res.total} object(s) detected.`,
        res.total === 0 ? "empty" : ""
      );
      const chipsEl = document.createElement("div");
      chipsEl.className = "chips";
      renderChips(chipsEl, res.counts, res.total, threshold);
      const metaEl = document.createElement("span");
      metaEl.className = "muted";
      metaEl.textContent = `Client-side inference: ${totalMs} ms`;
      const dlBtn = document.createElement("button");
      dlBtn.className = "btn secondary sm";
      dlBtn.textContent = "Download PNG";
      dlBtn.onclick = () => downloadCanvasPng(canvas, `batch_${i + 1}`);

      card.append(title, canvas, statusEl, chipsEl, metaEl, dlBtn);
      $("batchGrid").appendChild(card);

      batchResults.push({
        card, canvas, img, origW: img.naturalWidth, origH: img.naturalHeight,
        boxes: combinedBoxes, statusEl, chipsEl,
      });

      await recordPerModelResults({
        perModel,
        sourceType: "batch",
        imageName: file.name,
        threshold,
        batchId,
      });
      processed++;
    } catch (err) {
      card.classList.add("error-card");
      card.innerHTML = `<strong>${escapeHtml(file.name)}</strong><p>${escapeHtml(err.message)}</p>`;
      $("batchGrid").appendChild(card);
    }
  }

  setStatus($("batchStatus"), `Batch finished: ${processed}/${files.length} image(s) processed and saved to History.`);
  $("btnBatchRun").disabled = false;
}

/* ---------- Live Webcam Detection ---------- */
async function startCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus($("camStatus"), "Webcam API unavailable. Open this page via HTTPS (Vercel) or http://localhost.", "error");
    return;
  }
  if (!models.length) {
    setStatus($("camStatus"), "No models loaded yet. Check /api/models.", "error");
    return;
  }

  stopCamera();
  const facing = $("camFacing").value;
  setStatus($("camStatus"), "Requesting camera permission...");

  try {
    camStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: facing, width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    const video = $("camVideo");
    video.srcObject = camStream;
    await video.play();

    camRunning = true;
    camBusy = false;
    camFrames = 0;
    camFpsStart = performance.now();

    $("btnCamStart").disabled = true;
    $("btnCamStop").disabled = false;
    $("btnCamSnapSave").disabled = !camLastFrameSize;
    $("btnCamDownload").disabled = !camLastFrameSize;
    setStatus($("camStatus"), "Live detection active. Move objects in and out of the frame.");

    const loop = async () => {
      if (!camRunning) return;
      if (!camBusy && video.readyState >= 2 && video.videoWidth > 0) {
        camBusy = true;
        try {
          const model = models.find((m) => m.id === $("camModel").value) || models[0];
          const threshold = Number($("camThresh").value) / 100;
          const { boxes, inferenceMs } = await detectElement(model, video, video.videoWidth, video.videoHeight);

          camLastBoxes = boxes;
          camLastMs = inferenceMs;
          camLastModelId = model.id;
          camLastFrameSize = { w: video.videoWidth, h: video.videoHeight };

          $("btnCamSnapSave").disabled = false;
          $("btnCamDownload").disabled = false;

          const res = filterAndCount(boxes, threshold);
          drawAnnotated($("camCanvas"), video, video.videoWidth, video.videoHeight, res.visible);
          renderChips($("camCounts"), res.counts, res.total, threshold);

          $("camMs").textContent = `Inference: ${inferenceMs} ms`;
          camFrames++;
          const elapsed = performance.now() - camFpsStart;
          if (elapsed >= 1000) {
            $("camFps").textContent = `FPS: ${((camFrames * 1000) / elapsed).toFixed(1)}`;
            camFrames = 0;
            camFpsStart = performance.now();
          }

          if (res.total === 0) {
            setStatus($("camStatus"), `Live camera running — no object detected above ${Math.round(threshold * 100)}%.`, "empty");
          } else {
            setStatus($("camStatus"), `Live camera running — ${res.total} object(s) detected.`);
          }
        } catch (err) {
          stopCamera(`Live detection error: ${err.message}`, "error");
          return;
        } finally {
          camBusy = false;
        }
      }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  } catch (err) {
    let msg = `Unable to open camera (${err.name}): ${err.message}`;
    if (err.name === "NotAllowedError") {
      msg = "Camera permission denied. Allow camera access in your browser site settings and retry.";
    } else if (err.name === "NotReadableError") {
      msg = "Camera is already in use by another app (e.g., Zoom, Teams, Camera). Close it and retry.";
    } else if (err.name === "OverconstrainedError") {
      msg = "Selected camera lens is unavailable on this device. Switch Camera option and retry.";
    }
    setStatus($("camStatus"), msg, "error");
  }
}

function stopCamera(msg = "Camera stopped.", mode = "") {
  camRunning = false;
  camBusy = false;
  if (camStream) {
    camStream.getTracks().forEach((t) => t.stop());
    camStream = null;
  }
  const video = $("camVideo");
  if (video) video.srcObject = null;

  $("btnCamStart").disabled = false;
  $("btnCamStop").disabled = true;
  $("btnCamSnapSave").disabled = !camLastFrameSize;
  $("btnCamDownload").disabled = !camLastFrameSize;
  setStatus($("camStatus"), msg, mode);
}

async function saveWebcamSnapshot() {
  if (!camLastFrameSize || !camLastModelId) return;
  const threshold = Number($("camThresh").value) / 100;
  const imageName = `webcam_snapshot_${new Date().toTimeString().slice(0, 8).replaceAll(":", "-")}`;

  $("btnCamSnapSave").disabled = true;
  try {
    await recordPerModelResults({
      perModel: [{ modelId: camLastModelId, boxes: camLastBoxes, inferenceMs: camLastMs }],
      sourceType: "webcam", // normalized to "camera" for SQL CHECK constraint
      imageName,
      threshold,
    });
    setStatus($("camStatus"), "Snapshot saved to Detection History.");
  } finally {
    $("btnCamSnapSave").disabled = !camLastFrameSize;
  }
}

/* ---------- History & CSV Export ---------- */
function getFilteredHistory() {
  const q = $("histSearch").value.trim().toLowerCase();
  const model = $("histModel").value;
  const source = normalizeSourceOrAll($("histSource").value);

  return activeRecords.filter((r) => {
    if (model !== "all" && r.model_id !== model) return false;
    if (source !== "all" && normalizeSourceType(r.source_type) !== source) return false;
    if (q && !String(r.image_name || "").toLowerCase().includes(q)) return false;
    return true;
  });
}

function normalizeSourceOrAll(val) {
  return val === "all" ? "all" : normalizeSourceType(val);
}

function renderHistory() {
  const rows = getFilteredHistory();
  $("histCount").textContent = String(rows.length);

  if (!rows.length) {
    $("histBody").innerHTML = `<tr><td colspan="8" class="muted">No matching history records found.</td></tr>`;
    return;
  }

  $("histBody").innerHTML = rows.map((r) => `
    <tr>
      <td>${escapeHtml(fmtTime(r.created_at))}</td>
      <td>${escapeHtml(r.source_type)}</td>
      <td>${escapeHtml(r.model_id)}</td>
      <td>${escapeHtml(r.image_name)}</td>
      <td>${Math.round(Number(r.confidence_threshold) * 100)}%</td>
      <td>${escapeHtml(formatCounts(r.class_counts))}</td>
      <td>${Number(r.inference_ms).toFixed(1)} ms</td>
      <td>
        <button class="btn secondary sm" data-detail="${escapeHtml(r.id)}">View</button>
        <button class="btn danger sm" data-delete="${escapeHtml(r.id)}">Delete</button>
      </td>
    </tr>
  `).join("");
}

function openDetailModal(id) {
  const row = activeRecords.find((r) => String(r.id) === String(id));
  if (!row) return;
  $("detailTitle").textContent = `${row.image_name} (${row.source_type})`;
  $("detailBody").innerHTML = `
    <p><strong>Model:</strong> ${escapeHtml(row.model_id)} | <strong>Threshold:</strong> ${Math.round(Number(row.confidence_threshold) * 100)}% | <strong>Inference:</strong> ${Number(row.inference_ms).toFixed(2)} ms</p>
    <p><strong>Saved At:</strong> ${escapeHtml(fmtTime(row.created_at))}${row.batch_id ? ` | <strong>Batch ID:</strong> ${escapeHtml(row.batch_id)}` : ""}</p>
    <p><strong>Counts:</strong> ${escapeHtml(formatCounts(row.class_counts))}</p>
    <pre>${escapeHtml(JSON.stringify(row.predictions || [], null, 2))}</pre>
  `;
  $("detailModal").classList.remove("hidden");
}

async function deleteRecord(id) {
  if (supabaseClient && currentUser) {
    const { error } = await supabaseClient.from("detections").delete().eq("id", id);
    if (error) {
      showBanner(`Could not delete record from Supabase: ${error.message}`);
      return;
    }
    activeRecords = activeRecords.filter((r) => String(r.id) !== String(id));
  } else {
    const next = readLocalHistory().filter((r) => String(r.id) !== String(id));
    saveLocalHistory(next);
    activeRecords = next;
  }
  renderDashboard();
  renderHistory();
}

async function clearAllHistory() {
  const scopeLabel = supabaseClient && currentUser
    ? "all of your saved detections in Supabase?"
    : "all saved detection history from this browser?";
  if (!confirm(`Delete ${scopeLabel}`)) return;

  if (supabaseClient && currentUser) {
    const { error } = await supabaseClient
      .from("detections")
      .delete()
      .eq("user_id", currentUser.id);
    if (error) {
      showBanner(`Could not clear Supabase history: ${error.message}`);
      return;
    }
    await refreshRecords();
  } else {
    saveLocalHistory([]);
    activeRecords = [];
    renderDashboard();
    renderHistory();
  }
}

function exportHistoryCsv() {
  const rows = getFilteredHistory();
  if (!rows.length) {
    showBanner("No history records to export.");
    return;
  }
  const headers = [
    "id", "created_at", "batch_id", "source_type", "model_id", "model_version",
    "image_name", "confidence_threshold", "inference_ms", "total_objects", "class_counts",
  ];
  const esc = (v) => `"${String(v ?? "").replaceAll('"', '""')}"`;
  const csv = [
    headers.join(","),
    ...rows.map((r) => headers.map((h) => esc(typeof r[h] === "object" ? JSON.stringify(r[h]) : r[h])).join(",")),
  ].join("\n");

  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `detection_history_${new Date().toISOString().slice(0, 10)}.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/* ---------- Init ---------- */
function populateModelSelects() {
  const multiOpts = [
    `<option value="all">All listed detectors</option>`,
    ...models.map((m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.title)}</option>`),
  ].join("");

  $("singleModel").innerHTML = multiOpts;
  $("batchModel").innerHTML = multiOpts;
  $("histModel").innerHTML = `<option value="all">All Models</option>` +
    models.map((m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.title)}</option>`).join("");
  $("camModel").innerHTML = models
    .map((m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.title)}</option>`)
    .join("");
}

async function init() {
  document.querySelectorAll(".nav-btn").forEach((b) => {
    b.addEventListener("click", () => switchView(b.dataset.view));
  });
  $("btnQuickBatch").onclick = () => switchView("batch");
  $("btnQuickWebcam").onclick = () => switchView("webcam");

  $("singleThresh").oninput = () => {
    $("singleThreshVal").textContent = `${$("singleThresh").value}%`;
    renderSingleOutput();
  };
  $("batchThresh").oninput = () => {
    $("batchThreshVal").textContent = `${$("batchThresh").value}%`;
    refreshBatchThreshold();
  };
  $("camThresh").oninput = () => {
    $("camThreshVal").textContent = `${$("camThresh").value}%`;
    if (camLastFrameSize) {
      const threshold = Number($("camThresh").value) / 100;
      const res = filterAndCount(camLastBoxes, threshold);
      renderChips($("camCounts"), res.counts, res.total, threshold);
    }
  };

  $("btnSingleRun").onclick = runSingleDetection;
  $("btnSingleDownload").onclick = () => downloadCanvasPng($("singleCanvas"), "single");

  $("btnBatchRun").onclick = runBatchDetection;
  $("btnBatchClear").onclick = () => {
    $("batchGrid").innerHTML = "";
    batchResults = [];
    $("batchFiles").value = "";
    setStatus($("batchStatus"), "Cleared.");
  };

  $("btnCamStart").onclick = startCamera;
  $("btnCamStop").onclick = () => stopCamera();
  $("camFacing").onchange = () => { if (camRunning) startCamera(); };
  $("btnCamSnapSave").onclick = saveWebcamSnapshot;
  $("btnCamDownload").onclick = () => downloadCanvasPng($("camCanvas"), "webcam");

  $("histSearch").oninput = renderHistory;
  $("histModel").onchange = renderHistory;
  $("histSource").onchange = renderHistory;
  $("btnHistExport").onclick = exportHistoryCsv;
  $("btnHistClear").onclick = clearAllHistory;
  $("histBody").onclick = (e) => {
    const viewId = e.target.dataset?.detail;
    const delId = e.target.dataset?.delete;
    if (viewId) openDetailModal(viewId);
    if (delId) deleteRecord(delId);
  };
  $("btnDetailClose").onclick = () => $("detailModal").classList.add("hidden");
  $("detailModal").onclick = (e) => {
    if (e.target === $("detailModal")) $("detailModal").classList.add("hidden");
  };

  try {
    models = await loadModels();
    populateModelSelects();
  } catch (err) {
    showBanner(`Could not load models: ${err.message}. Check /api/models.`);
  }

  await initSupabase();
  await refreshRecords();
}

init();