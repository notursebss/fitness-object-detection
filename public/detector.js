const sessions = new Map();

export async function getSession(model) {
  if (!window.ort) {
    throw new Error("ONNX Runtime Web (ort) did not load. Check /vendor/ort.wasm.min.js.");
  }
  if (!sessions.has(model.id)) {
    window.ort.env.wasm.wasmPaths = "/vendor/";
    window.ort.env.wasm.numThreads = 1;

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

function prepareLetterbox(source, origW, origH, size = 320) {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "#727272";
  ctx.fillRect(0, 0, size, size);

  const srcW = source.videoWidth || source.naturalWidth || source.width || origW;
  const srcH = source.videoHeight || source.naturalHeight || source.height || origH;
  const scale = Math.min(size / srcW, size / srcH);
  const drawW = Math.round(srcW * scale);
  const drawH = Math.round(srcH * scale);
  const padX = Math.floor((size - drawW) / 2);
  const padY = Math.floor((size - drawH) / 2);

  ctx.drawImage(source, padX, padY, drawW, drawH);

  const imageData = ctx.getImageData(0, 0, size, size).data;
  const planeSize = size * size;
  const tensorData = new Float32Array(3 * planeSize);

  for (let i = 0; i < planeSize; i++) {
    const p = i * 4;
    tensorData[i] = imageData[p] / 255;
    tensorData[planeSize + i] = imageData[p + 1] / 255;
    tensorData[2 * planeSize + i] = imageData[p + 2] / 255;
  }

  return {
    tensor: new window.ort.Tensor("float32", tensorData, [1, 3, size, size]),
    scale,
    padX,
    padY,
    offsetX: padX,
    offsetY: padY,
    srcW,
    srcH,
  };
}

export function letterboxImage(source, size = 320) {
  const srcW = source.videoWidth || source.naturalWidth || source.width;
  const srcH = source.videoHeight || source.naturalHeight || source.height;
  return prepareLetterbox(source, srcW, srcH, size);
}

function iou(a, b) {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  return inter / (areaA + areaB - inter + 1e-6);
}

function nms(boxes, iouThreshold = 0.45) {
  const sorted = [...boxes].sort((a, b) => b.score - a.score);
  const kept = [];
  for (const box of sorted) {
    if (kept.every((k) => k.label !== box.label || iou(k, box) < iouThreshold)) {
      kept.push(box);
    }
  }
  return kept;
}

export async function detectElement(model, sourceEl, origW, origH, iouThresh = 0.45) {
  const size = model.size || 320;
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
  const labels = Array.isArray(model.labels) && model.labels.length ? model.labels : [model.title || model.id];

  const at = (ch, idx) =>
    transposed ? data[idx * channels + ch] : data[ch * numBoxes + idx];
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

export async function runDetection(model, source, options = {}) {
  const threshold = options.threshold ?? 0.25;
  const iouThreshold = options.iouThreshold ?? 0.45;
  const srcW = source.videoWidth || source.naturalWidth || source.width;
  const srcH = source.videoHeight || source.naturalHeight || source.height;
  const { boxes } = await detectElement(model, source, srcW, srcH, iouThreshold);
  return boxes.filter((box) => box.score >= threshold);
}