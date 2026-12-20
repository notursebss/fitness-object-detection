// public/detector.js
const sessions = new Map();

const CLASS_COLORS = {
  gym: "#22c55e",
  calisthenics: "#3b82f6",
  bodybuilding: "#f97316",
};

const offscreen = document.createElement("canvas");
const offCtx = offscreen.getContext("2d", { willReadFrequently: true });

export async function loadModels() {
  const res = await fetch("/api/models", { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`Failed to load /api/models (HTTP ${res.status})`);
  }
  const raw = await res.json();
  const list = Array.isArray(raw) ? raw : raw.models || raw.detectors || [];
  if (!list.length) {
    throw new Error("No models returned by /api/models.");
  }
  return list.map((m) => ({
    id: String(m.id || m.name || m.title).toLowerCase(),
    title: m.title || m.label || m.id,
    file: m.file || m.path || m.url || `/models/${m.id}.onnx`,
    size: Number(m.size || m.inputSize || 320),
    labels: Array.isArray(m.labels) && m.labels.length
      ? m.labels
      : [m.label || m.id],
  }));
}

export async function getSession(model) {
  if (!window.ort) {
    throw new Error("ONNX Runtime Web (ort) did not load. Check /vendor/ort.wasm.min.js.");
  }
  if (!sessions.has(model.id)) {
    if (window.ort.env?.wasm) {
      window.ort.env.wasm.wasmPaths = "/vendor/";
      window.ort.env.wasm.numThreads = 1;
    }

    const res = await fetch(model.file, { cache: "no-store" });
    if (!res.ok) {
      throw new Error(`Could not fetch ${model.file} (HTTP ${res.status} ${res.statusText}).`);
    }
    const contentType = res.headers.get("content-type") || "";
    if (contentType.includes("text/html")) {
      throw new Error(`${model.file} returned HTML instead of a binary .onnx file.`);
    }
    const bytes = new Uint8Array(await res.arrayBuffer());
    if (bytes.byteLength < 1024) {
      throw new Error(`${model.file} is too small or empty (${bytes.byteLength} bytes).`);
    }

    const session = await window.ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
    });
    sessions.set(model.id, session);
  }
  return sessions.get(model.id);
}

function prepareLetterbox(sourceEl, origW, origH, size = 320) {
  offscreen.width = size;
  offscreen.height = size;
  offCtx.fillStyle = "rgb(114, 114, 114)";
  offCtx.fillRect(0, 0, size, size);

  const srcW = sourceEl.videoWidth || sourceEl.naturalWidth || sourceEl.width || origW;
  const srcH = sourceEl.videoHeight || sourceEl.naturalHeight || sourceEl.height || origH;
  const scale = Math.min(size / srcW, size / srcH);
  const drawW = Math.round(srcW * scale);
  const drawH = Math.round(srcH * scale);
  const padX = Math.floor((size - drawW) / 2);
  const padY = Math.floor((size - drawH) / 2);

  offCtx.drawImage(sourceEl, 0, 0, srcW, srcH, padX, padY, drawW, drawH);

  const { data } = offCtx.getImageData(0, 0, size, size);
  const area = size * size;
  const input = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    input[i] = data[i * 4] / 255;
    input[area + i] = data[i * 4 + 1] / 255;
    input[2 * area + i] = data[i * 4 + 2] / 255;
  }

  return {
    tensor: new window.ort.Tensor("float32", input, [1, 3, size, size]),
    scale,
    padX,
    padY,
    offsetX: padX,
    offsetY: padY,
    origW: srcW,
    origH: srcH,
  };
}

export function letterboxImage(sourceEl, size = 320) {
  const srcW = sourceEl.videoWidth || sourceEl.naturalWidth || sourceEl.width;
  const srcH = sourceEl.videoHeight || sourceEl.naturalHeight || sourceEl.height;
  return prepareLetterbox(sourceEl, srcW, srcH, size);
}

function iou(a, b) {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

function nms(candidates, iouThresh = 0.45) {
  const sorted = [...candidates].sort((a, b) => b.score - a.score);
  const keep = [];
  for (const box of sorted) {
    if (keep.every((k) => k.label !== box.label || iou(k, box) < iouThresh)) {
      keep.push(box);
    }
  }
  return keep;
}

export async function detectElement(model, sourceEl, origW, origH, iouThresh = 0.45) {
  const size = Number(model.size || 320);
  const session = await getSession(model);
  const frame = prepareLetterbox(sourceEl, origW, origH, size);

  const t0 = performance.now();
  const output = await session.run({ [session.inputNames[0]]: frame.tensor });
  const inferenceMs = +(performance.now() - t0).toFixed(2);

  const out = output[session.outputNames[0]];
  const [, d1, d2] = out.dims;
  const transposed = d1 > d2;
  const channels = transposed ? d2 : d1;
  const numBoxes = transposed ? d1 : d2;
  const numClasses = Math.max(1, channels - 4);
  const data = out.data;
  const labels = Array.isArray(model.labels) && model.labels.length
    ? model.labels
    : [model.title || model.id];

  const at = (ch, idx) => (transposed ? data[idx * channels + ch] : data[ch * numBoxes + idx]);
  const candidates = [];

  for (let i = 0; i < numBoxes; i++) {
    let bestCls = 0;
    let bestScore = 0;
    for (let c = 0; c < numClasses; c++) {
      const score = at(4 + c, i);
      if (score > bestScore) {
        bestScore = score;
        bestCls = c;
      }
    }
    if (bestScore < 0.05) continue;

    const cx = at(0, i);
    const cy = at(1, i);
    const bw = at(2, i);
    const bh = at(3, i);

    const x1 = Math.max(0, (cx - bw / 2 - frame.padX) / frame.scale);
    const y1 = Math.max(0, (cy - bh / 2 - frame.padY) / frame.scale);
    const x2 = Math.min(origW, (cx + bw / 2 - frame.padX) / frame.scale);
    const y2 = Math.min(origH, (cy + bh / 2 - frame.padY) / frame.scale);
    if (x2 <= x1 || y2 <= y1) continue;

    candidates.push({
      modelId: model.id,
      modelTitle: model.title || model.id,
      classId: bestCls,
      label: labels[bestCls] || labels[0],
      score: bestScore,
      x1,
      y1,
      x2,
      y2,
    });
  }

  return { boxes: nms(candidates, iouThresh), inferenceMs };
}

export async function runDetection(model, sourceEl, options = {}) {
  const threshold = options.threshold ?? 0.25;
  const iouThreshold = options.iouThreshold ?? 0.45;
  const origW = sourceEl.videoWidth || sourceEl.naturalWidth || sourceEl.width;
  const origH = sourceEl.videoHeight || sourceEl.naturalHeight || sourceEl.height;
  const { boxes } = await detectElement(model, sourceEl, origW, origH, iouThreshold);
  return boxes.filter((box) => box.score >= threshold);
}

export function filterAndCount(boxes, threshold) {
  const visible = boxes.filter((b) => b.score >= threshold);
  const counts = {};
  for (const b of visible) {
    counts[b.label] = (counts[b.label] || 0) + 1;
  }
  return { visible, counts, total: visible.length };
}

export function drawAnnotated(canvas, sourceEl, origW, origH, boxes) {
  canvas.width = origW;
  canvas.height = origH;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(sourceEl, 0, 0, origW, origH);

  const lineW = Math.max(2, Math.round(Math.min(origW, origH) / 220));
  const fontSize = Math.max(13, Math.round(Math.min(origW, origH) / 36));
  ctx.font = `600 ${fontSize}px system-ui, -apple-system, sans-serif`;

  for (const b of boxes) {
    const color = CLASS_COLORS[String(b.label || "").toLowerCase()] || "#10b981";
    const text = `${b.label} ${(b.score * 100).toFixed(1)}%`;
    const pad = 5;
    const tw = ctx.measureText(text).width + pad * 2;
    const th = fontSize + pad * 2;
    const ty = Math.max(0, b.y1 - th);

    ctx.strokeStyle = color;
    ctx.lineWidth = lineW;
    ctx.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);

    ctx.fillStyle = color;
    ctx.fillRect(b.x1, ty, tw, th);

    ctx.fillStyle = "#ffffff";
    ctx.fillText(text, b.x1 + pad, ty + fontSize);
  }
}