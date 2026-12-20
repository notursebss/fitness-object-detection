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
const MAX_HISTORY = 100;

const state = {
  models: [],
  activeView: "dashboard",
  threshold: 0.25,
  iouThreshold: 0.45,
  history: loadHistory(),
  webcamStream: null,
  webcamRunning: false,
  webcamRafId: null,
  singleSourceEl: null,
  singleSourceName: "",
  singleSourceType: "upload",
  singleOrigW: 0,
  singleOrigH: 0,
  singleBoxes: [],
  singleInferenceMs: 0,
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
  const el = $("errorBanner") || $("banner") || document.querySelector(".banner");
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

function switchView(viewName) {
  state.activeView = viewName;
  document.querySelectorAll(".view").forEach((view) => {
    const matches = view.dataset.view === viewName || view.id === `${viewName}View` || view.id === `view-${viewName}`;
    view.classList.toggle("active", matches);
  });
  document.querySelectorAll("[data-view], .nav-btn").forEach((btn) => {
    const target = btn.dataset.view || btn.textContent.trim().toLowerCase().replace(/\s+/g, "-");
    const active =
      btn.dataset.view === viewName ||
      (viewName === "dashboard" && target === "dashboard") ||
      (viewName === "single" && (target === "single" || target === "single-image")) ||
      (viewName === "batch" && (target === "batch" || target === "batch-detection")) ||
      (viewName === "webcam" && (target === "webcam" || target === "live-webcam")) ||
      (viewName === "history" && target === "history");
    btn.classList.toggle("active", active);
  });

  if (viewName !== "webcam") {
    stopWebcam();
  }
}

function getSelectedModels(selectId) {
  const sel = $(selectId);
  const val = sel ? sel.value : "all";
  if (!val || val === "all") return state.models;
  return state.models.filter((m) => m.id === val);
}

function populateModelSelects() {
  const selects = ["modelSelect", "singleModelSelect", "batchModelSelect", "webcamModelSelect"]
    .map($)
    .filter(Boolean);

  for (const sel of selects) {
    const previous = sel.value;
    const options = [
      `<option value="all">All listed detectors (${state.models.length})</option>`,
      ...state.models.map(
        (m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.title)} (${escapeHtml(m.id)})</option>`
      ),
    ];
    sel.innerHTML = options.join("");
    if (previous && [...sel.options].some((o) => o.value === previous)) {
      sel.value = previous;
    }
  }
}

function renderLoadedModels() {
  const container = $("loadedModels") || $("modelsGrid");
  if (!container) return;
  if (!state.models.length) {
    container.innerHTML = `<p class="muted">No models loaded.</p>`;
    return;
  }
  container.innerHTML = state.models
    .map(
      (m) => `
      <div class="card">
        <strong>${escapeHtml(m.title)}</strong>
        <div class="muted">ID: ${escapeHtml(m.id)} · Input: ${m.size}×${m.size}</div>
        <div class="muted">File: ${escapeHtml(m.file)}</div>
      </div>`
    )
    .join("");
}

function renderDashboard() {
  const totalRuns = state.history.length;
  const totalObjects = state.history.reduce((sum, item) => sum + (item.totalObjects || 0), 0);
  const avgMs = totalRuns
    ? (state.history.reduce((sum, item) => sum + (item.inferenceMs || 0), 0) / totalRuns).toFixed(1)
    : "0";

  const categoryTotals = {};
  for (const item of state.history) {
    const counts = item.counts || {};
    for (const [label, count] of Object.entries(counts)) {
      categoryTotals[label] = (categoryTotals[label] || 0) + Number(count || 0);
    }
  }
  const topCategory =
    Object.entries(categoryTotals).sort((a, b) => b[1] - a[1])[0]?.[0] || "—";

  if ($("statRuns")) $("statRuns").textContent = String(totalRuns);
  if ($("statObjects")) $("statObjects").textContent = String(totalObjects);
  if ($("statInference")) $("statInference").textContent = `${avgMs} ms`;
  if ($("statTopCategory")) $("statTopCategory").textContent = topCategory;

  renderLoadedModels();
  renderHistoryTable("recentDetectionsBody", state.history.slice(0, 10));
}

function renderHistoryTable(tbodyId, rows) {
  const tbody = $(tbodyId) || document.querySelector("tbody");
  if (!tbody) return;
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="8" class="muted">No detections recorded yet.</td></tr>`;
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
          <td>${Number(item.threshold).toFixed(2)}</td>
          <td>${escapeHtml(countsText)} (${item.totalObjects})</td>
          <td>${Number(item.inferenceMs || 0).toFixed(1)} ms</td>
          <td><button class="btn sm secondary" data-detail-id="${escapeHtml(item.id)}">Details</button></td>
        </tr>`;
    })
    .join("");
}

function recordDetection(entry) {
  const item = {
    id: crypto.randomUUID ? crypto.randomUUID() : String(Date.now() + Math.random()),
    createdAt: new Date().toISOString(),
    ...entry,
  };
  state.history.unshift(item);
  state.history = state.history.slice(0, MAX_HISTORY);
  saveHistory();
  renderDashboard();
  renderHistoryTable("historyTableBody", state.history);
}

function renderChips(containerId, counts, total) {
  const el = $(containerId);
  if (!el) return;
  if (!total) {
    el.innerHTML = `<span class="chip zero">No object detected</span>`;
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

  for (const model of models) {
    const { boxes, inferenceMs } = await detectElement(
      model,
      sourceEl,
      origW,
      origH,
      state.iouThreshold
    );
    totalMs += inferenceMs;
    titles.push(model.title || model.id);
    allBoxes.push(...boxes);
  }

  return {
    boxes: allBoxes,
    inferenceMs: +totalMs.toFixed(2),
    modelTitle: titles.join(" + "),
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
      reject(new Error(`Failed to decode image: ${file.name}`));
    };
    img.src = url;
  });
}

async function handleSingleFile(file) {
  if (!file) return;
  const img = await loadImageFile(file);
  state.singleSourceEl = img;
  state.singleSourceName = file.name;
  state.singleSourceType = "upload";
  state.singleOrigW = img.naturalWidth || img.width;
  state.singleOrigH = img.naturalHeight || img.height;

  const canvas = $("singleCanvas");
  if (canvas) {
    drawAnnotated(canvas, img, state.singleOrigW, state.singleOrigH, []);
  }
  await runSingleDetection(true);
}

async function runSingleDetection(shouldRecord = true) {
  if (!state.singleSourceEl) {
    setStatus("singleStatus", "Choose an image first.", "empty");
    return;
  }
  const models = getSelectedModels("singleModelSelect") || getSelectedModels("modelSelect");
  if (!models.length) {
    setStatus("singleStatus", "No detection models available.", "error");
    return;
  }

  try {
    setStatus("singleStatus", "Running ONNX Runtime Web inference...");
    // Warm/verify letterbox & session availability
    await Promise.all(models.map((m) => getSession(m)));
    letterboxImage(state.singleSourceEl, models[0].size || 320);

    const { boxes, inferenceMs, modelTitle } = await runModelsOnElement(
      models,
      state.singleSourceEl,
      state.singleOrigW,
      state.singleOrigH
    );
    state.singleBoxes = boxes;
    state.singleInferenceMs = inferenceMs;

    const { visible, counts, total } = filterAndCount(boxes, state.threshold);
    const canvas = $("singleCanvas");
    if (canvas) {
      drawAnnotated(canvas, state.singleSourceEl, state.singleOrigW, state.singleOrigH, visible);
    }

    renderChips("singleChips", counts, total);
    if ($("singleInferenceMs")) $("singleInferenceMs").textContent = `${inferenceMs} ms`;
    setStatus(
      "singleStatus",
      total ? `Detected ${total} object(s) in ${inferenceMs} ms.` : "No object detected above threshold.",
      total ? "" : "empty"
    );

    if (shouldRecord) {
      recordDetection({
        sourceType: state.singleSourceType,
        modelTitle,
        imageName: state.singleSourceName || "image",
        threshold: state.threshold,
        inferenceMs,
        totalObjects: total,
        counts,
        predictions: visible,
      });
    }
  } catch (err) {
    console.error(err);
    setStatus("singleStatus", err.message || "Detection failed.", "error");
    showBanner(err.message);
  }
}

async function handleBatchFiles(files) {
  const list = Array.from(files || []);
  if (!list.length) return;
  const models = getSelectedModels("batchModelSelect") || getSelectedModels("modelSelect");
  const grid = $("batchGrid");
  if (grid) grid.innerHTML = "";

  setStatus("batchStatus", `Processing ${list.length} image(s)...`);

  for (const file of list) {
    const card = document.createElement("div");
    card.className = "card batch-card";
    const canvas = document.createElement("canvas");
    const title = document.createElement("strong");
    title.textContent = file.name;
    const meta = document.createElement("div");
    meta.className = "muted";
    meta.textContent = "Running...";
    card.append(title, canvas, meta);
    if (grid) grid.appendChild(card);

    try {
      const img = await loadImageFile(file);
      const origW = img.naturalWidth || img.width;
      const origH = img.naturalHeight || img.height;
      const { boxes, inferenceMs, modelTitle } = await runModelsOnElement(models, img, origW, origH);
      const { visible, counts, total } = filterAndCount(boxes, state.threshold);
      drawAnnotated(canvas, img, origW, origH, visible);

      const summary = Object.entries(counts)
        .map(([k, v]) => `${k}: ${v}`)
        .join(", ") || "No object detected";
      meta.textContent = `${summary} · ${inferenceMs} ms`;

      recordDetection({
        sourceType: "batch",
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

  setStatus("batchStatus", `Completed batch of ${list.length} image(s).`);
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
}

async function startWebcam() {
  if (state.webcamRunning) return;
  const video = $("webcamVideo");
  const canvas = $("webcamCanvas");
  if (!navigator.mediaDevices?.getUserMedia || !video) {
    setStatus("webcamStatus", "Camera API unavailable in this browser.", "error");
    return;
  }

  try {
    setStatus("webcamStatus", "Requesting camera permission...");
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment" },
      audio: false,
    });
    state.webcamStream = stream;
    video.srcObject = stream;
    await video.play();
    state.webcamRunning = true;
    setStatus("webcamStatus", "Live webcam detection running.");

    const tick = async () => {
      if (!state.webcamRunning) return;
      const models = getSelectedModels("webcamModelSelect") || getSelectedModels("modelSelect");
      const origW = video.videoWidth || 640;
      const origH = video.videoHeight || 480;

      if (origW && origH && models.length) {
        try {
          const { boxes, inferenceMs } = await runModelsOnElement(models, video, origW, origH);
          const { visible, counts, total } = filterAndCount(boxes, state.threshold);
          if (canvas) {
            drawAnnotated(canvas, video, origW, origH, visible);
          }
          renderChips("webcamChips", counts, total);
          if ($("webcamInferenceMs")) $("webcamInferenceMs").textContent = `${inferenceMs} ms`;
        } catch (err) {
          setStatus("webcamStatus", err.message || "Webcam frame error.", "error");
        }
      }
      state.webcamRafId = requestAnimationFrame(tick);
    };

    state.webcamRafId = requestAnimationFrame(tick);
  } catch (err) {
    setStatus("webcamStatus", err.message || "Camera permission denied.", "error");
  }
}

function openDetailsModal(id) {
  const item = state.history.find((h) => h.id === id);
  const modal = $("detailModal");
  const pre = $("detailJson");
  if (!item || !modal || !pre) return;
  pre.textContent = JSON.stringify(item, null, 2);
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

  $("openWebcamBtn")?.addEventListener("click", () => {
    switchView("webcam");
    startWebcam();
  });
  $("startWebcamBtn")?.addEventListener("click", startWebcam);
  $("stopWebcamBtn")?.addEventListener("click", () => {
    stopWebcam();
    setStatus("webcamStatus", "Webcam stopped.", "empty");
  });

  $("batchUploadBtn")?.addEventListener("click", () => {
    switchView("batch");
    $("batchFileInput")?.click();
  });

  $("singleFileInput")?.addEventListener("change", (e) => {
    handleSingleFile(e.target.files?.[0]);
  });
  $("runSingleBtn")?.addEventListener("click", () => runSingleDetection(true));

  $("batchFileInput")?.addEventListener("change", (e) => {
    handleBatchFiles(e.target.files);
  });

  const thresholdInput = $("thresholdRange") || $("confidenceThreshold");
  thresholdInput?.addEventListener("input", (e) => {
    state.threshold = Number(e.target.value);
    if ($("thresholdValue")) $("thresholdValue").textContent = state.threshold.toFixed(2);
    if (state.singleSourceEl && state.singleBoxes.length) {
      const { visible, counts, total } = filterAndCount(state.singleBoxes, state.threshold);
      const canvas = $("singleCanvas");
      if (canvas) {
        drawAnnotated(canvas, state.singleSourceEl, state.singleOrigW, state.singleOrigH, visible);
      }
      renderChips("singleChips", counts, total);
    }
  });

  $("historySearch")?.addEventListener("input", (e) => {
    const q = e.target.value.trim().toLowerCase();
    const filtered = !q
      ? state.history
      : state.history.filter(
          (item) =>
            String(item.imageName || "").toLowerCase().includes(q) ||
            String(item.modelTitle || "").toLowerCase().includes(q) ||
            String(item.sourceType || "").toLowerCase().includes(q)
        );
    renderHistoryTable("historyTableBody", filtered);
  });

  $("clearHistoryBtn")?.addEventListener("click", () => {
    state.history = [];
    saveHistory();
    renderDashboard();
    renderHistoryTable("historyTableBody", []);
  });

  $("closeModalBtn")?.addEventListener("click", () => {
    $("detailModal")?.classList.add("hidden");
  });
  $("detailModal")?.addEventListener("click", (e) => {
    if (e.target.id === "detailModal") {
      e.currentTarget.classList.add("hidden");
    }
  });
}

async function initConfigBadge() {
  const badge = $("envBadge");
  try {
    const res = await fetch("/api/config", { cache: "no-store" });
    if (!res.ok) return;
    const cfg = await res.json();
    state.supabaseConfig = cfg;
    if (badge && cfg?.url) {
      badge.textContent = "Supabase Configured";
      badge.classList.add("connected");
    }
  } catch {
    // Optional endpoint
  }
}

async function init() {
  bindEvents();
  switchView(state.activeView);
  renderDashboard();
  renderHistoryTable("historyTableBody", state.history);
  await initConfigBadge();

  try {
    showBanner("");
    state.models = await loadModels();
    populateModelSelects();
    renderLoadedModels();
  } catch (err) {
    console.error(err);
    showBanner(`Could not load models: ${err.message}. Check /api/models.`);
  }
}

init();