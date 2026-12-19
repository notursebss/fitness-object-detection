// public/app.js
import { loadModels, detectElement, filterAndCount, drawAnnotated } from "./detector.js";

const STORAGE_KEY = "fitness_detector_history_v1";
const ALLOWED_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
const ALLOWED_EXT = /\.(jpe?g|png|webp)$/i;
const MAX_FILE_BYTES = 10 * 1024 * 1024;

let models = [];
let singleState = null; // { img, origW, origH, boxes, modelId, fileName, inferenceMs }
let batchResults = [];  // [{ card, canvas, img, origW, origH, boxes, statusEl, chipsEl, metaEl, thresholdRef }]
let camStream = null;
let camRunning = false;
let camBusy = false;
let camLastBoxes = [];
let camLastMs = 0;
let camFrames = 0;
let camFpsStart = 0;
let camLastFrameSize = null;

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function showBanner(msg) {
  const el = $("globalBanner");
  el.textContent = msg;
  el.classList.remove("hidden");
}

function clearBanner() {
  $("globalBanner").classList.add("hidden");
}

function setStatus(el, text, mode = "") {
  el.textContent = text;
  el.className = `status ${mode}`.trim();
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

/* ---------- History Store (localStorage; swap with Supabase Auth + DB for Finals) ---------- */
function readHistory() {
  try {
    const parsed = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveHistory(rows) {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(rows.slice(0, 500)));
}

function addDetectionRecord(record) {
  const rows = readHistory();
  const entry = {
    id: crypto.randomUUID(),
    created_at: new Date().toISOString(),
    ...record,
  };
  rows.unshift(entry);
  saveHistory(rows);
  renderDashboard();
  renderHistory();
  return entry;
}

function formatCounts(counts) {
  const entries = Object.entries(counts || {});
  return entries.length ? entries.map(([k, v]) => `${k}: ${v}`).join(", ") : "0 objects";
}

function fmtTime(iso) {
  return new Date(iso).toLocaleString();
}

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
  const rows = readHistory();
  const totalRuns = rows.length;
  const totalObjects = rows.reduce((sum, r) => sum + (Number(r.total_objects) || 0), 0);
  const avgMs = totalRuns
    ? (rows.reduce((sum, r) => sum + (Number(r.inference_ms) || 0), 0) / totalRuns).toFixed(1)
    : "0";

  const catTotals = {};
  for (const r of rows) {
    for (const [k, v] of Object.entries(r.class_counts || {})) {
      catTotals[k] = (catTotals[k] || 0) + v;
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
        <td>${Math.round(r.confidence_threshold * 100)}%</td>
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

  $("btnSingleRun").disabled = true;
  setStatus($("singleStatus"), "Running ONNX inference in your browser...");

  try {
    const img = await loadImageFile(file);
    const chosen = getSelectedModels("singleModel");
    let combinedBoxes = [];
    let totalMs = 0;

    for (const model of chosen) {
      const { boxes, inferenceMs } = await detectElement(model, img, img.naturalWidth, img.naturalHeight);
      combinedBoxes = combinedBoxes.concat(boxes);
      totalMs += inferenceMs;
    }

    const threshold = Number($("singleThresh").value) / 100;
    const filtered = filterAndCount(combinedBoxes, threshold);

    singleState = {
      img,
      origW: img.naturalWidth,
      origH: img.naturalHeight,
      boxes: combinedBoxes,
      modelId: $("singleModel").value,
      fileName: file.name,
      inferenceMs: +totalMs.toFixed(2),
    };
    renderSingleOutput();
    $("btnSingleDownload").disabled = false;

    addDetectionRecord({
      batch_id: null,
      model_id: singleState.modelId,
      source_type: "upload",
      image_name: file.name,
      confidence_threshold: threshold,
      inference_ms: singleState.inferenceMs,
      total_objects: filtered.total,
      class_counts: filtered.counts,
      predictions: filtered.visible.map((b) => ({
        label: b.label,
        score: +b.score.toFixed(4),
        bbox: [Math.round(b.x1), Math.round(b.y1), Math.round(b.x2), Math.round(b.y2)],
      })),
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

  $("btnBatchRun").disabled = true;
  $("batchGrid").innerHTML = "";
  batchResults = [];

  const batchId = crypto.randomUUID();
  const chosen = getSelectedModels("batchModel");
  const modelKey = $("batchModel").value;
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
      let combinedBoxes = [];
      let totalMs = 0;

      for (const model of chosen) {
        const { boxes, inferenceMs } = await detectElement(model, img, img.naturalWidth, img.naturalHeight);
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

      addDetectionRecord({
        batch_id: batchId,
        model_id: modelKey,
        source_type: "batch",
        image_name: file.name,
        confidence_threshold: threshold,
        inference_ms: totalMs,
        total_objects: res.total,
        class_counts: res.counts,
        predictions: res.visible.map((b) => ({
          label: b.label,
          score: +b.score.toFixed(4),
          bbox: [Math.round(b.x1), Math.round(b.y1), Math.round(b.x2), Math.round(b.y2)],
        })),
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
    $("btnCamSnapSave").disabled = false;
    $("btnCamDownload").disabled = false;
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
          camLastFrameSize = { w: video.videoWidth, h: video.videoHeight };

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
  $("btnCamSnapSave").disabled = true;
  $("btnCamDownload").disabled = !camLastFrameSize;
  setStatus($("camStatus"), msg, mode);
}

function saveWebcamSnapshot() {
  if (!camLastFrameSize) return;
  const threshold = Number($("camThresh").value) / 100;
  const res = filterAndCount(camLastBoxes, threshold);
  const modelId = $("camModel").value;

  addDetectionRecord({
    batch_id: null,
    model_id: modelId,
    source_type: "camera",
    image_name: `webcam_snapshot_${new Date().toTimeString().slice(0, 8).replaceAll(":", "-")}`,
    confidence_threshold: threshold,
    inference_ms: camLastMs,
    total_objects: res.total,
    class_counts: res.counts,
    predictions: res.visible.map((b) => ({
      label: b.label,
      score: +b.score.toFixed(4),
      bbox: [Math.round(b.x1), Math.round(b.y1), Math.round(b.x2), Math.round(b.y2)],
    })),
  });
  setStatus($("camStatus"), "Snapshot saved to Detection History.");
}

/* ---------- History & CSV Export ---------- */
function getFilteredHistory() {
  const q = $("histSearch").value.trim().toLowerCase();
  const model = $("histModel").value;
  const source = $("histSource").value;

  return readHistory().filter((r) => {
    if (model !== "all" && r.model_id !== model) return false;
    if (source !== "all" && r.source_type !== source) return false;
    if (q && !String(r.image_name || "").toLowerCase().includes(q)) return false;
    return true;
  });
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
      <td>${Math.round(r.confidence_threshold * 100)}%</td>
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
  const row = readHistory().find((r) => r.id === id);
  if (!row) return;
  $("detailTitle").textContent = `${row.image_name} (${row.source_type})`;
  $("detailBody").innerHTML = `
    <p><strong>Model:</strong> ${escapeHtml(row.model_id)} | <strong>Threshold:</strong> ${Math.round(row.confidence_threshold * 100)}% | <strong>Inference:</strong> ${Number(row.inference_ms).toFixed(2)} ms</p>
    <p><strong>Saved At:</strong> ${escapeHtml(fmtTime(row.created_at))}${row.batch_id ? ` | <strong>Batch ID:</strong> ${escapeHtml(row.batch_id)}` : ""}</p>
    <p><strong>Counts:</strong> ${escapeHtml(formatCounts(row.class_counts))}</p>
    <pre>${escapeHtml(JSON.stringify(row.predictions || [], null, 2))}</pre>
  `;
  $("detailModal").classList.remove("hidden");
}

function exportHistoryCsv() {
  const rows = getFilteredHistory();
  if (!rows.length) {
    showBanner("No history records to export.");
    return;
  }
  const headers = ["id", "created_at", "batch_id", "source_type", "model_id", "image_name", "confidence_threshold", "inference_ms", "total_objects", "class_counts"];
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
  const singleOpts = [
    `<option value="all">All listed detectors</option>`,
    ...models.map((m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.title)}</option>`),
  ].join("");

  $("singleModel").innerHTML = singleOpts;
  $("batchModel").innerHTML = singleOpts;
  $("histModel").innerHTML = `<option value="all">All Models</option>` +
    models.map((m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.title)}</option>`).join("");
  // Live webcam defaults to a single model for smooth FPS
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
  $("btnHistClear").onclick = () => {
    if (confirm("Delete all saved detection history from this browser?")) {
      saveHistory([]);
      renderDashboard();
      renderHistory();
    }
  };
  $("histBody").onclick = (e) => {
    const viewId = e.target.dataset?.detail;
    const delId = e.target.dataset?.delete;
    if (viewId) openDetailModal(viewId);
    if (delId) {
      saveHistory(readHistory().filter((r) => r.id !== delId));
      renderDashboard();
      renderHistory();
    }
  };
  $("btnDetailClose").onclick = () => $("detailModal").classList.add("hidden");
  $("detailModal").onclick = (e) => {
    if (e.target === $("detailModal")) $("detailModal").classList.add("hidden");
  };

  try {
    models = await loadModels();
    populateModelSelects();
    renderDashboard();
    renderHistory();
    clearBanner();
  } catch (err) {
    showBanner(`Could not load models: ${err.message}. Check /api/models.`);
  }
}

init();