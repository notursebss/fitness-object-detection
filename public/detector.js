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

export function letterboxImage(source, size = 320) {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "#727272";
  ctx.fillRect(0, 0, size, size);

  const srcW = source.videoWidth || source.naturalWidth || source.width;
  const srcH = source.videoHeight || source.naturalHeight || source.height;
  const scale = Math.min(size / srcW, size / srcH);
  const drawW = Math.round(srcW * scale);
  const drawH = Math.round(srcH * scale);
  const offsetX = Math.floor((size - drawW) / 2);
  const offsetY = Math.floor((size - drawH) / 2);

  ctx.drawImage(source, offsetX, offsetY, drawW, drawH);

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
    offsetX,
    offsetY,
    srcW,
    srcH,
  };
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

function nonMaxSuppression(boxes, iouThreshold = 0.45) {
  const sorted = [...boxes].sort((a, b) => b.score - a.score);
  const kept = [];
  for (const box of sorted) {
    if (kept.every((k) => k.label !== box.label || iou(k, box) < iouThreshold)) {
      kept.push(box);
    }
  }
  return kept;
}

export async function runDetection(model, source, options = {}) {
  const threshold = options.threshold ?? 0.25;
  const size = model.size || 320;
  const session = await getSession(model);
  const { tensor, scale, offsetX, offsetY, srcW, srcH } = letterboxImage(source, size);

  const inputName = session.inputNames[0];
  const outputs = await session.run({ [inputName]: tensor });
  const outputTensor = outputs[session.outputNames[0]];
  const data = outputTensor.data;
  const [, channels, numBoxes] = outputTensor.dims;
  const labels = Array.isArray(model.labels) && model.labels.length ? model.labels : [model.title || model.id];

  const candidates = [];
  for (let i = 0; i < numBoxes; i++) {
    let bestScore = 0;
    let bestClass = 0;
    for (let c = 4; c < channels; c++) {
      const score = data[c * numBoxes + i];
      if (score > bestScore) {
        bestScore = score;
        bestClass = c - 4;
      }
    }
    if (bestScore < threshold) continue;

    const cx = data[0 * numBoxes + i];
    const cy = data[1 * numBoxes + i];
    const w = data[2 * numBoxes + i];
    const h = data[3 * numBoxes + i];

    const x1 = Math.max(0, Math.min(srcW, ((cx - w / 2) - offsetX) / scale));
    const y1 = Math.max(0, Math.min(srcH, ((cy - h / 2) - offsetY) / scale));
    const x2 = Math.max(0, Math.min(srcW, ((cx + w / 2) - offsetX) / scale));
    const y2 = Math.max(0, Math.min(srcH, ((cy + h / 2) - offsetY) / scale));

    candidates.push({
      modelId: model.id,
      modelTitle: model.title || model.id,
      label: labels[bestClass] || labels[0],
      score: bestScore,
      x1,
      y1,
      x2,
      y2,
    });
  }

  return nonMaxSuppression(candidates);
}