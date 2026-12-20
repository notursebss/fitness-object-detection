// public/app.js
import {
  loadModels,
  getSession,
  letterboxImage,
  detectElement,
  runDetection,
  filterAndCount,
  drawAnnotated,
} from "./detector.js";

const STORAGE_KEY = "fitness_detector_history_v1";
const MAX_HISTORY = 150;

const VIEW_MAP = {
  dashboard: "view-dashboard",
  detect: "view-detect",
  single: "view-detect",
  batch: "view-batch",
  webcam: "view-webcam",
  history: "view-history",
};

const state = {
  models: [],
  activeView: "dashboard",
  threshold: 0.25,
  iouThreshold: 0.45,
  history: loadHistory(),
  webcamStream: null,
  webcamRunning: false,
  webcamRafId: null,
  webcamLastFrameAt: 0,
  webcamFps: 0,
  singleSourceEl: null,
  singleSourceName: "",
  singleSourceType: "upload",
  singleOrigW: 0,
  singleOrigH: 0,
  singleBoxes: [],
  singleInferenceMs: 0,
  singleModelTitle: "",
  supabaseConfig: null,
};

const $ = (id) => document.getElementById(id);

function loadHistory() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveHistory() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.history.slice(0, MAX_HISTORY)));
  } catch {
    // Ignore storage quota errors
  }
}

function showBanner(message) {
  const el = $("globalBanner");
  if (!el) return;
  if (!message) {
    el.textContent = "";
    el.classList.add("hidden");
    return;
  }
  el.textContent = message;
  el.classList.remove("hidden");
}

function setStatus(id, message, mode = "") {
  const el = $(id);
  if (!el) return;
  el.textContent = message;
  el.className = mode ? `status ${mode}` : "status";
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function normalizeViewName(raw) {
  const key = String(raw || "").trim().toLowerCase().replace(/^view-/, "");
  if (key === "single-image" || key === "single") return "detect";
  if (key === "batch-detection") return "batch";
  if (key === "live-webcam") return "webcam";
  return VIEW_MAP[key] ? key : "dashboard";
}

function switchView(rawViewName) {
  const viewName = normalizeViewName(rawViewName);
  state.activeView = viewName;
  const targetSectionId = VIEW_MAP[viewName];

  document.querySelectorAll("section[id^='view-'], .view").forEach((section) => {
    const isActive = section.id === targetSectionId;
    section.classList.toggle("active", isActive);
    section.classList.toggle("hidden", !isActive);
  });

  document.querySelectorAll("[data-view], .nav-btn").forEach((btn) => {
    const btnKey = normalizeViewName(btn.dataset.view || btn.textContent);
    btn.classList.toggle("active", btnKey === viewName);
  });

  if (viewName !== "webcam") {
    stopWebcam();
  }
}

function syncThresholds(value) {
  const num = Number(value);
  if (Number.isNaN(num)) return;
  state.threshold = Math.min(0.95, Math.max(0.05, num));
  const formatted = state.threshold.toFixed(2);

  for (const id of ["singleThresh", "batchThresh", "camThresh"]) {
    const el = $(id);
    if (el && Number(el.value) !== state.threshold) el.value = String(state.threshold);
  }
  for (const id of ["singleThreshVal", "batchThreshVal", "camThreshVal"]) {
    const el = $(id);
    if (el) el.textContent = formatted;
  }

  if (state.singleSourceEl && state.singleBoxes.length) {
    renderSingleAnnotations(false);
  }
}

function getSelectedModels(selectId) {
  const sel = $(selectId);
  const val = sel ? sel.value : "all";
  if (!val || val === "all") return state.models;
  return state.models.filter((m) => m.id === val);
}

function populateModelSelects() {
  const detectorSelectIds = ["singleModel", "batchModel", "camModel"];
  for (const id of detectorSelectIds) {
    const sel = $(id);
    if (!sel) continue;
    const prev = sel.value;
    sel.innerHTML = [
      `<option value="all">All models (${state.models.length})</option>`,
      ...state.models.map(
        (m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.title || m.id)}</option>`
      ),
    ].join("");
    if (prev && [...sel.options].some((o) => o.value === prev)) sel.value = prev;
  }

  const histSel = $("histModel");
  if (histSel) {
    const prev = histSel.value;
    histSel.innerHTML = [
      `<option value="all">All models</option>`,
      ...state.models.map(
        (m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.title || m.id)}</option>`
      ),
    ].join("");
    if (prev && [...histSel.options].some((o) => o.value === prev)) histSel.value = prev;
  }
}

function renderLoadedModels() {
  const container = $("dashModels");
  if (!container) return;
  if (!state.models.length) {
    container.innerHTML = `<p class="muted">No models loaded.</p>`;
    return;
  }
  container.innerHTML = state.models
    .map(
      (m) => `
      <div class="card model-card">
        <strong>${escapeHtml(m.title || m.id)}</strong>
        <div class="muted">ID: ${escapeHtml(m.id)} · Size: ${m.size || 320}×${m.size || 320}</div>
        <div class="muted">File: ${escapeHtml(m.file || "")}</div>
      </div>`
    )
    .join("");
}

function getFilteredHistory() {
  const q = ($("histSearch")?.value || "").trim().toLowerCase();
  const modelFilter = $("histModel")?.value || "all";
  const sourceFilter = $("histSource")?.value || "all";

  return state.history.filter((item) => {
    if (modelFilter !== "all" && item.modelId !== modelFilter && !(item.modelTitle || "").toLowerCase().includes(modelFilter.toLowerCase())) {
      return false;
    }
    if (sourceFilter !== "all" && item.sourceType !== sourceFilter) {
      return false;
    }
    if (!q) return true;
    return (
      String(item.imageName || "").toLowerCase().includes(q) ||
      String(item.modelTitle || "").toLowerCase().includes(q) ||
      String(item.sourceType || "").toLowerCase().includes(q) ||
      Object.keys(item.counts || {}).some((k) => k.toLowerCase().includes(q))
    );
  });
}

function renderHistoryRows(tbodyId, rows) {
  const tbody = $(tbodyId);
  if (!tbody) return;
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="muted">No detections recorded yet.</td></tr>`;
    return;
  }
  tbody.innerHTML = rows
    .map((item) => {
      const countsText =
        Object.entries(item.counts || {})
          .map(([k, v]) => `${k}: ${v}`)
          .join(", ") || "None";
      return `
        <tr>
          <td>${escapeHtml(new Date(item.createdAt).toLocaleString())}</td>
          <td>${escapeHtml(item.sourceType)}</td>
          <td>${escapeHtml(item.modelTitle)}</td>
          <td>${escapeHtml(item.imageName)}</td>
          <td>${escapeHtml(countsText)} (${Number(item.totalObjects || 0)})</td>
          <td>${Number(item.inferenceMs || 0).toFixed(1)} ms</td>
          <td><button type="button" class="btn sm secondary" data-detail-id="${escapeHtml(item.id)}">View</button></td>
        </tr>`;
    })
    .join("");
}

function renderDashboard() {
  const totalRuns = state.history.length;
  const totalObjects = state.history.reduce((sum, item) => sum + Number(item.totalObjects || 0), 0);
  const avgMs = totalRuns
    ? (state.history.reduce((sum, item) => sum + Number(item.inferenceMs || 0), 0) / totalRuns).toFixed(1)
    : "0";

  const totalsByModel = {};
  for (const item of state.history) {
    const key = item.modelTitle || item.modelId || "Unknown";
    totalsByModel[key] = (totalsByModel[key] || 0) + Number(item.totalObjects || 0);
  }
  const topModel = Object.entries(totalsByModel).sort((a, b) => b[1] - a[1])[0]?.[0] || "—";

  if ($("dashRuns")) $("dashRuns").textContent = String(totalRuns);
  if ($("dashObjects")) $("dashObjects").textContent = String(totalObjects);
  if ($("dashAvgMs")) $("dashAvgMs").textContent = `${avgMs} ms`;
  if ($("dashTopModel")) $("dashTopModel").textContent = topModel;

  renderLoadedModels();
  renderHistoryRows("dashRecentBody", state.history.slice(0, 8));
}

function renderHistoryView() {
  const filtered = getFilteredHistory();
  if ($("histCount")) $("histCount").textContent = String(filtered.length);
  renderHistoryRows("histBody", filtered);
}

function recordDetection(entry) {
  const item = {
    id: crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    createdAt: new Date().toISOString(),
    ...entry,
  };
  state.history.unshift(item);
  state.history = state.history.slice(0, MAX_HISTORY);
  saveHistory();
  renderDashboard();
  renderHistoryView();
}

function renderChips(containerId, counts, total) {
  const el = $(containerId);
  if (!el) return;
  if (!total) {
    el.innerHTML = `<span class="chip zero">No objects detected</span>`;
    return;
  }
  el.innerHTML = Object.entries(counts)
    .map(([label, count]) => `<span class="chip">${escapeHtml(label)}: ${count}</span>`)
    .join("");
}

async function runModelsOnElement(models, sourceEl, origW, origH) {
  const allBoxes = [];
  let totalMs = 0;
  const titles = [];
  const ids = [];

  for (const model of models) {
    await getSession(model);
    const result =
      typeof detectElement === "function"
        ? await detectElement(model, sourceEl, origW, origH, state.iouThreshold)
        : await runDetection(model, sourceEl, origW, origH, state.iouThreshold);

    const boxes = Array.isArray(result?.boxes) ? result.boxes : Array.isArray(result) ? result : [];
    const ms = Number(result?.inferenceMs ?? 0);
    totalMs += ms;
    titles.push(model.title || model.id);
    ids.push(model.id);
    allBoxes.push(...boxes);
  }

  return {
    boxes: allBoxes,
    inferenceMs: +totalMs.toFixed(2),
    modelTitle: titles.join(" + ") || "None",
    modelId: ids.length === 1 ? ids[0] : "all",
  };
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
      reject(new Error(`Unsupported or corrupted image: ${file.name}`));
    };
    img.src = url;
  });
}

function renderSingleAnnotations(shouldRecord = false) {
  const { visible, counts, total } = filterAndCount(state.singleBoxes, state.threshold);
  const canvas = $("singleCanvas");
  if (canvas && state.singleSourceEl) {
    drawAnnotated(canvas, state.singleSourceEl, state.singleOrigW, state.singleOrigH, visible);
  }
  renderChips("singleCounts", counts, total);
  if ($("singleMeta")) {
    $("singleMeta").textContent = `${state.singleOrigW}×${state.singleOrigH} · ${state.singleInferenceMs.toFixed(1)} ms`;
  }
  setStatus(
    "singleStatus",
    total
      ? `Detected ${total} object(s) in ${state.singleInferenceMs.toFixed(1)} ms.`
      : "No objects detected above threshold.",
    total ? "" : "empty"
  );

  if (shouldRecord) {
    recordDetection({
      sourceType: state.singleSourceType,
      modelId: $("singleModel")?.value || "all",
      modelTitle: state.singleModelTitle || "Detector",
      imageName: state.singleSourceName || "image",
      threshold: state.threshold,
      inferenceMs: state.singleInferenceMs,
      totalObjects: total,
      counts,
      predictions: visible,
    });
  }
}

async function handleSingleFile(file) {
  if (!file) return;
  try {
    setStatus("singleStatus", `Loading ${file.name}...`);
    const img = await loadImageFile(file);
    state.singleSourceEl = img;
    state.singleSourceName = file.name;
    state.singleSourceType = "upload";
    state.singleOrigW = img.naturalWidth || img.width;
    state.singleOrigH = img.naturalHeight || img.height;
    state.singleBoxes = [];

    const canvas = $("singleCanvas");
    if (canvas) {
      drawAnnotated(canvas, img, state.singleOrigW, state.singleOrigH, []);
    }
    await runSingleDetection(true);
  } catch (err) {
    console.error(err);
    setStatus("singleStatus", err.message || "Failed to load image.", "error");
  }
}

async function runSingleDetection(shouldRecord = true) {
  if (!state.singleSourceEl) {
    setStatus("singleStatus", "Choose an image first.", "empty");
    return;
  }
  const models = getSelectedModels("singleModel");
  if (!models.length) {
    setStatus("singleStatus", "No detection models loaded.", "error");
    return;
  }

  try {
    setStatus("singleStatus", "Running ONNX inference...");
    if (typeof letterboxImage === "function") {
      letterboxImage(state.singleSourceEl, models[0].size || 320);
    }
    const { boxes, inferenceMs, modelTitle } = await runModelsOnElement(
      models,
      state.singleSourceEl,
      state.singleOrigW,
      state.singleOrigH
    );
    state.singleBoxes = boxes;
    state.singleInferenceMs = inferenceMs;
    state.singleModelTitle = modelTitle;
    renderSingleAnnotations(shouldRecord);
  } catch (err) {
    console.error(err);
    setStatus("singleStatus", err.message || "Detection failed.", "error");
    showBanner(`Detection error: ${err.message}`);
  }
}

function downloadCanvas(canvasId, filename) {
  const canvas = $(canvasId);
  if (!canvas) return;
  const link = document.createElement("a");
  link.download = filename;
  link.href = canvas.toDataURL("image/png");
  link.click();
}

async function handleBatchFiles(files) {
  const list = Array.from(files || []);
  if (!list.length) return;
  const models = getSelectedModels("batchModel");
  const grid = $("batchGrid");

  if (!models.length) {
    setStatus("batchStatus", "No detection models loaded.", "error");
    return;
  }

  setStatus("batchStatus", `Processing ${list.length} file(s)...`);

  for (const file of list) {
    const card = document.createElement("div");
    card.className = "card batch-card";
    const title = document.createElement("strong");
    title.textContent = file.name;
    const meta = document.createElement("div");
    meta.className = "muted";

    if (!file.type.startsWith("image/")) {
      meta.textContent = "Skipped (not an image file).";
      card.append(title, meta);
      grid?.appendChild(card);
      continue;
    }

    const canvas = document.createElement("canvas");
    meta.textContent = "Running...";
    card.append(title, canvas, meta);
    grid?.appendChild(card);

    try {
      const img = await loadImageFile(file);
      const origW = img.naturalWidth || img.width;
      const origH = img.naturalHeight || img.height;
      const { boxes, inferenceMs, modelTitle, modelId } = await runModelsOnElement(
        models,
        img,
        origW,
        origH
      );
      const { visible, counts, total } = filterAndCount(boxes, state.threshold);
      drawAnnotated(canvas, img, origW, origH, visible);

      const summary =
        Object.entries(counts)
          .map(([k, v]) => `${k}: ${v}`)
          .join(", ") || "No objects detected";
      meta.textContent = `${summary} · ${inferenceMs.toFixed(1)} ms`;

      recordDetection({
        sourceType: "batch",
        modelId,
        modelTitle,
        imageName: file.name,
        threshold: state.threshold,
        inferenceMs,
        totalObjects: total,
        counts,
        predictions: visible,
      });
    } catch (err) {
      card.classList.add("error-card");
      meta.textContent = err.message || "Batch item failed.";
    }
  }

  setStatus("batchStatus", `Finished batch of ${list.length} file(s).`);
}

function stopWebcam() {
  state.webcamRunning = false;
  if (state.webcamRafId) {
    cancelAnimationFrame(state.webcamRafId);
    state.webcamRafId = null;
  }
  if (state.webcamStream) {
    state.webcamStream.getTracks().forEach((t) => t.stop());
    state.webcamStream = null;
  }
  const video = $("camVideo");
  if (video) video.srcObject = null;
}

async function startWebcam() {
  if (state.webcamRunning) return;
  const video = $("camVideo");
  const canvas = $("camCanvas");
  if (!navigator.mediaDevices?.getUserMedia || !video) {
    setStatus("camStatus", "Camera API not available in this browser.", "error");
    return;
  }

  const facingMode = $("camFacing")?.value || "user";
  try {
    setStatus("camStatus", "Requesting camera permission...");
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    state.webcamStream = stream;
    video.srcObject = stream;
    await video.play();

    state.webcamRunning = true;
    state.webcamLastFrameAt = performance.now();
    setStatus("camStatus", "Live webcam running.");

    const tick = async (now) => {
      if (!state.webcamRunning) return;
      const models = getSelectedModels("camModel");
      const origW = video.videoWidth || 640;
      const origH = video.videoHeight || 480;

      if (origW && origH && models.length) {
        try {
          const { boxes, inferenceMs } = await runModelsOnElement(models, video, origW, origH);
          const { visible, counts, total } = filterAndCount(boxes, state.threshold);
          if (canvas) {
            drawAnnotated(canvas, video, origW, origH, visible);
          }
          renderChips("camCounts", counts, total);
          if ($("camMs")) $("camMs").textContent = `${inferenceMs.toFixed(1)} ms`;

          const dt = Math.max(1, now - state.webcamLastFrameAt);
          state.webcamFps = state.webcamFps * 0.8 + (1000 / dt) * 0.2;
          state.webcamLastFrameAt = now;
          if ($("camFps")) $("camFps").textContent = `${state.webcamFps.toFixed(1)} FPS`;
        } catch (err) {
          console.error(err);
          setStatus("camStatus", err.message || "Webcam frame error.", "error");
        }
      }
      state.webcamRafId = requestAnimationFrame(tick);
    };

    state.webcamRafId = requestAnimationFrame(tick);
  } catch (err) {
    console.error(err);
    setStatus("camStatus", err.message || "Camera permission denied or unavailable.", "error");
  }
}

async function saveWebcamSnapshot() {
  const video = $("camVideo");
  const canvas = $("camCanvas");
  if (!video || !state.webcamRunning) {
    setStatus("camStatus", "Start the webcam before saving a snapshot.", "empty");
    return;
  }
  const models = getSelectedModels("camModel");
  const origW = video.videoWidth || 640;
  const origH = video.videoHeight || 480;
  const { boxes, inferenceMs, modelTitle, modelId } = await runModelsOnElement(
    models,
    video,
    origW,
    origH
  );
  const { visible, counts, total } = filterAndCount(boxes, state.threshold);
  if (canvas) drawAnnotated(canvas, video, origW, origH, visible);

  recordDetection({
    sourceType: "webcam",
    modelId,
    modelTitle,
    imageName: `webcam-${new Date().toISOString().replace(/[:.]/g, "-")}.png`,
    threshold: state.threshold,
    inferenceMs,
    totalObjects: total,
    counts,
    predictions: visible,
  });
  setStatus("camStatus", `Snapshot saved (${total} object(s)).`);
}

function exportHistoryCsv() {
  const rows = getFilteredHistory();
  const headers = [
    "id",
    "createdAt",
    "sourceType",
    "modelTitle",
    "imageName",
    "threshold",
    "totalObjects",
    "inferenceMs",
    "counts",
  ];
  const csvLines = [
    headers.join(","),
    ...rows.map((r) =>
      [
        r.id,
        r.createdAt,
        r.sourceType,
        r.modelTitle,
        r.imageName,
        r.threshold,
        r.totalObjects,
        r.inferenceMs,
        JSON.stringify(r.counts || {}),
      ]
        .map((val) => `"${String(val ?? "").replaceAll('"', '""')}"`)
        .join(",")
    ),
  ];

  const blob = new Blob([csvLines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `fitness-detections-${Date.now()}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

function openDetailsModal(id) {
  const item = state.history.find((h) => h.id === id);
  const modal = $("detailModal");
  const title = $("detailTitle");
  const body = $("detailBody");
  if (!item || !modal || !body) return;
  if (title) title.textContent = `${item.imageName} (${item.sourceType})`;
  body.innerHTML = `<pre>${escapeHtml(JSON.stringify(item, null, 2))}</pre>`;
  modal.classList.remove("hidden");
}

function bindEvents() {
  document.addEventListener("click", (e) => {
    const viewBtn = e.target.closest("[data-view]");
    if (viewBtn) {
      switchView(viewBtn.dataset.view);
      return;
    }
    const detailBtn = e.target.closest("[data-detail-id]");
    if (detailBtn) {
      openDetailsModal(detailBtn.dataset.detailId);
    }
  });

  $("btnQuickBatch")?.addEventListener("click", () => {
    switchView("batch");
    $("batchFiles")?.click();
  });

  $("btnQuickWebcam")?.addEventListener("click", () => {
    switchView("webcam");
    startWebcam();
  });

  $("singleFile")?.addEventListener("change", (e) => {
    handleSingleFile(e.target.files?.[0]);
  });
  $("btnSingleRun")?.addEventListener("click", () => runSingleDetection(true));
  $("btnSingleDownload")?.addEventListener("click", () =>
    downloadCanvas("singleCanvas", `detected-${state.singleSourceName || "image"}.png`)
  );

  $("batchFiles")?.addEventListener("change", (e) => {
    handleBatchFiles(e.target.files);
  });
  $("btnBatchRun")?.addEventListener("click", () => {
    const files = $("batchFiles")?.files;
    if (files?.length) handleBatchFiles(files);
    else $("batchFiles")?.click();
  });
  $("btnBatchClear")?.addEventListener("click", () => {
    if ($("batchGrid")) $("batchGrid").innerHTML = "";
    if ($("batchFiles")) $("batchFiles").value = "";
    setStatus("batchStatus", "Batch cleared.", "empty");
  });

  $("btnCamStart")?.addEventListener("click", startWebcam);
  $("btnCamStop")?.addEventListener("click", () => {
    stopWebcam();
    setStatus("camStatus", "Webcam stopped.", "empty");
  });
  $("btnCamSnapSave")?.addEventListener("click", saveWebcamSnapshot);
  $("btnCamDownload")?.addEventListener("click", () =>
    downloadCanvas("camCanvas", `webcam-${Date.now()}.png`)
  );

  for (const id of ["singleThresh", "batchThresh", "camThresh"]) {
    $(id)?.addEventListener("input", (e) => syncThresholds(e.target.value));
  }

  $("histSearch")?.addEventListener("input", renderHistoryView);
  $("histModel")?.addEventListener("change", renderHistoryView);
  $("histSource")?.addEventListener("change", renderHistoryView);
  $("btnHistExport")?.addEventListener("click", exportHistoryCsv);
  $("btnHistClear")?.addEventListener("click", () => {
    state.history = [];
    saveHistory();
    renderDashboard();
    renderHistoryView();
  });

  $("btnDetailClose")?.addEventListener("click", () => $("detailModal")?.classList.add("hidden"));
  $("detailModal")?.addEventListener("click", (e) => {
    if (e.target.id === "detailModal") e.currentTarget.classList.add("hidden");
  });
}

async function initConfigBadge() {
  const badge = $("storageBadge");
  try {
    const res = await fetch("/api/config", { cache: "no-store" });
    if (!res.ok) return;
    const cfg = await res.json();
    state.supabaseConfig = cfg;
    if (badge && cfg?.url) {
      badge.textContent = "Supabase Ready";
      badge.classList.add("connected");
    }
  } catch {
    // Keep Local History badge
  }
}

async function init() {
  bindEvents();
  syncThresholds(state.threshold);
  switchView(state.activeView);
  renderDashboard();
  renderHistoryView();
  await initConfigBadge();

  try {
    showBanner("");
    if (typeof loadModels !== "function") {
      throw new Error("loadModels export missing from ./detector.js");
    }
    state.models = await loadModels();
    populateModelSelects();
    renderLoadedModels();
  } catch (err) {
    console.error("[init] loadModels failed:", err);
    showBanner(`Could not load models: ${err?.message || err}. Check /api/models.`);
  }
}

init();