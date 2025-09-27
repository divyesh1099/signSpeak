// SignSpeak — MVP using MediaPipe Hand Landmarker + TF.js KNN
// Debug-hardened: robust save/load, dataset checks, NaN guards, logs.

import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3";

const video = document.getElementById("webcam");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d");
const labelInput = document.getElementById("labelInput");
const addSampleBtn = document.getElementById("addSampleBtn");
const clearLabelBtn = document.getElementById("clearLabelBtn");
const capture1 = document.getElementById("capture1");
const capture10 = document.getElementById("capture10");
const capture50 = document.getElementById("capture50");
const saveModelBtn = document.getElementById("saveModelBtn");
const loadModelBtn = document.getElementById("loadModelBtn");
const modelFile = document.getElementById("modelFile");
const predLabelEl = document.getElementById("predLabel");
const predProbsEl = document.getElementById("predProbs");
const smoothWindowEl = document.getElementById("smoothWindow");
const appendModeBtn = document.getElementById("appendModeBtn");
const wordModeBtn = document.getElementById("wordModeBtn");
const stableMsEl = document.getElementById("stableMs");
const backspaceBtn = document.getElementById("backspaceBtn");
const spaceBtn = document.getElementById("spaceBtn");
const clearTextBtn = document.getElementById("clearTextBtn");
const transcriptEl = document.getElementById("transcript");

let handLandmarker;
let classifier = knnClassifier.create();
let predHistory = [];
let mode = "append";
let lastStable = { label: null, since: 0 };

function log(...args) { console.log("[SignSpeak]", ...args); }

// === MediaPipe init ===
async function initLandmarker() {
  const filesetResolver = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
  );
  handLandmarker = await HandLandmarker.createFromOptions(filesetResolver, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    },
    numHands: 2,
    runningMode: "VIDEO",
  });
  log("HandLandmarker ready");
}

async function initWebcam() {
  const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
  video.srcObject = stream;
  await new Promise((res) => (video.onloadedmetadata = res));
  overlay.width = video.videoWidth;
  overlay.height = video.videoHeight;
  log("Webcam ready", video.videoWidth, "x", video.videoHeight);
}

// === Embedding ===
function ensureFinite(n) { return Number.isFinite(n) ? n : 0; }

function embedLandmarks(landmarks) {
  // 15 features per hand: 10 pairwise fingertip distances + 4 PIP angles + 1 orientation
  // Two hands → 30-dim vector; pad with zeros if a hand is missing.
  const vec = [];
  for (const hand of landmarks) {
    if (!hand) continue;
    const base = hand[0]; // wrist
    const pts = hand.map(p => ({ x: p.x - base.x, y: p.y - base.y, z: (p.z || 0) - (base.z || 0) }));
    const scale = Math.hypot(pts[5].x, pts[5].y) || 1e-6;
    const s = 1.0 / scale;

    const tipIdx = [4, 8, 12, 16, 20];
    for (let i = 0; i < tipIdx.length; i++) {
      for (let j = i + 1; j < tipIdx.length; j++) {
        const a = pts[tipIdx[i]], b = pts[tipIdx[j]];
        vec.push(ensureFinite(Math.hypot((a.x - b.x) * s, (a.y - b.y) * s)));
      }
    }
    const pipIdx = [6, 10, 14, 18];
    for (const k of pipIdx) {
      const a = pts[k - 1], b = pts[k], c = pts[k + 1];
      const v1 = { x: a.x - b.x, y: a.y - b.y };
      const v2 = { x: c.x - b.x, y: c.y - b.y };
      const dot = v1.x * v2.x + v1.y * v2.y;
      const m1 = Math.hypot(v1.x, v1.y), m2 = Math.hypot(v2.x, v2.y);
      const ang = (m1 * m2 === 0) ? 0 : Math.acos(Math.min(1, Math.max(-1, dot / (m1 * m2))));
      vec.push(ensureFinite(ang / Math.PI));
    }
    const crossZ = (a, b) => a.x * b.y - a.y * b.x;
    const v1 = pts[5], v2 = pts[17];
    vec.push(ensureFinite(Math.sign(crossZ(v1, v2))));
  }
  while (vec.length < 30) vec.push(0);
  return vec;
}

// === Drawing ===
function drawLandmarks(landmarks) {
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  ctx.lineWidth = 2;
  ctx.strokeStyle = "#22d3ee";
  ctx.fillStyle = "#22d3ee";
  for (const hand of landmarks) {
    if (!hand) continue;
    for (const p of hand) {
      ctx.beginPath();
      ctx.arc(p.x * overlay.width, p.y * overlay.height, 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

// === Helpers ===
function datasetSize() {
  const ds = classifier.getClassifierDataset();
  return Object.keys(ds).length;
}
function classCounts() {
  try { return classifier.getClassExampleCount(); }
  catch {
    const ds = classifier.getClassifierDataset();
    const out = {};
    for (const k of Object.keys(ds)) out[k] = ds[k].shape ? ds[k].shape[0] : 0;
    return out;
  }
}

// === Classification ===
async function classify(vec) {
  if (datasetSize() === 0) return null;
  const input = tf.tensor(vec).reshape([1, vec.length]);
  try {
    const res = await classifier.predictClass(input, Math.min(5, datasetSize()));
    return res; // {label, confidences}
  } finally {
    input.dispose();
  }
}

function updateProbs(confidences) {
  predProbsEl.innerHTML = "";
  if (!confidences) return;
  const entries = Object.entries(confidences).sort((a, b) => b[1] - a[1]).slice(0, 10);
  for (const [label, p] of entries) {
    const row = document.createElement("div");
    row.className = "prob-row";
    const name = document.createElement("div"); name.textContent = label;
    const bar = document.createElement("div"); bar.className = "prob-bar";
    const barIn = document.createElement("i"); barIn.style.width = `${(p * 100).toFixed(1)}%`;
    const val = document.createElement("div"); val.textContent = (p * 100).toFixed(1) + "%";
    bar.appendChild(barIn);
    row.appendChild(name); row.appendChild(bar); row.appendChild(val);
    predProbsEl.appendChild(row);
  }
}

function smooth(label) {
  const N = Math.max(1, Math.min(60, parseInt(smoothWindowEl.value || "8", 10)));
  predHistory.push(label);
  if (predHistory.length > N) predHistory.shift();
  const counts = {};
  for (const l of predHistory) counts[l] = (counts[l] || 0) + 1;
  let best = null, bestC = 0;
  for (const [k, v] of Object.entries(counts)) { if (v > bestC) { best = k; bestC = v; } }
  return best;
}

function updateTranslator(stableLabel, now) {
  const stableFor = now - (lastStable.label === stableLabel ? lastStable.since : now);
  if (lastStable.label !== stableLabel) {
    lastStable = { label: stableLabel, since: now };
    return;
  }
  const msNeeded = Math.max(100, parseInt(stableMsEl.value || "600", 10));
  if (stableFor >= msNeeded && stableLabel && stableLabel !== "—") {
    if (mode === "append") {
      transcriptEl.value += stableLabel;
    } else {
      transcriptEl.value += (transcriptEl.value.endsWith(" ") || transcriptEl.value.length === 0 ? "" : " ") + stableLabel + " ";
    }
    lastStable = { label: null, since: now };
  }
}

// === UI ===
addSampleBtn.onclick = async () => {
  const lab = (labelInput.value || "").trim().toUpperCase();
  if (!lab) return alert("Enter a label (e.g., A, B, HELLO).");
  const lm = await getCurrentLandmarks();
  if (!lm) return alert("No hand detected.");
  const vec = embedLandmarks(lm);
  const t = tf.tensor(vec).reshape([vec.length]);
  classifier.addExample(t, lab);
  t.dispose();
  log("Added sample to", lab, "Counts:", classCounts());
};

clearLabelBtn.onclick = () => {
  const lab = (labelInput.value || "").trim().toUpperCase();
  if (!lab) return;
  if (datasetSize() === 0) return;
  try { classifier.clearClass(lab); }
  finally { log("Cleared label", lab, "Counts:", classCounts()); }
};

capture1.onclick = () => bulkCapture(1);
capture10.onclick = () => bulkCapture(10);
capture50.onclick = () => bulkCapture(50);

async function bulkCapture(n) {
  const lab = (labelInput.value || "").trim().toUpperCase();
  if (!lab) return alert("Enter a label first.");
  let captured = 0, tries = 0;
  while (captured < n && tries < n * 20) {
    const lm = await getCurrentLandmarks();
    if (lm) {
      const vec = embedLandmarks(lm);
      const t = tf.tensor(vec).reshape([vec.length]);
      classifier.addExample(t, lab);
      t.dispose();
      captured++;
    }
    tries++;
    await new Promise(r => setTimeout(r, 80));
  }
  log(`Bulk captured ${captured}/${n} for ${lab}. Counts:`, classCounts());
}

saveModelBtn.onclick = async () => {
  const ds = classifier.getClassifierDataset();
  const labels = Object.keys(ds);
  if (labels.length === 0) {
    alert("No samples to save yet.");
    log("Save aborted: empty dataset");
    return;
  }
  const payload = {};
  for (const lab of labels) {
    const t = ds[lab];
    payload[lab] = { shape: t.shape, data: Array.from(t.dataSync()) };
  }
  const blob = new Blob([JSON.stringify(payload)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "signspeak_knn.json";
  a.click();
  log("Saved dataset with labels:", labels);
};

loadModelBtn.onclick = async () => {
  const file = modelFile.files[0];
  if (!file) return alert("Choose a JSON file first.");
  const text = await file.text();
  const json = JSON.parse(text);

  // Accept both old and new schemas
  let tensors = {};
  if (json.data && json.shapes) {
    // Old schema
    for (const k of Object.keys(json.data)) {
      tensors[k] = tf.tensor(json.data[k], json.shapes[k]);
    }
  } else {
    // New per-label {shape,data}
    for (const [lab, obj] of Object.entries(json)) {
      tensors[lab] = tf.tensor(obj.data, obj.shape);
    }
  }
  classifier.setClassifierDataset(tensors);
  log("Loaded dataset. Counts:", classCounts());
};

appendModeBtn.onclick = () => { mode = "append"; appendModeBtn.classList.add("active"); wordModeBtn.classList.remove("active"); };
wordModeBtn.onclick = () => { mode = "word"; wordModeBtn.classList.add("active"); appendModeBtn.classList.remove("active"); };
backspaceBtn.onclick = () => { transcriptEl.value = transcriptEl.value.slice(0, -1); };
spaceBtn.onclick = () => { transcriptEl.value += " "; };
clearTextBtn.onclick = () => { transcriptEl.value = ""; };

async function getCurrentLandmarks() {
  if (!handLandmarker) return null;
  const res = await handLandmarker.detectForVideo(video, performance.now());
  if (!res || !res.landmarks || res.landmarks.length === 0) return null;
  drawLandmarks(res.landmarks);
  return res.landmarks;
}

// === Main loop ===
async function loop() {
  const lm = await getCurrentLandmarks();
  if (lm) {
    const vec = embedLandmarks(lm);
    const pred = await classify(vec);
    if (pred && pred.label != null) {
      const label = smooth(pred.label || "—");
      predLabelEl.textContent = label || "—";
      updateProbs(pred.confidences);
      updateTranslator(label, performance.now());
    } else {
      predLabelEl.textContent = "—";
      updateProbs(null);
    }
  } else {
    predLabelEl.textContent = "—";
    updateProbs(null);
  }
  requestAnimationFrame(loop);
}

(async function main() {
  await initWebcam();
  await initLandmarker();
  log("Ready. Tip: open DevTools → Console to see training counts and debug logs.");
  loop();
})();
