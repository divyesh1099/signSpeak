// SignSpeak — minimal MVP using MediaPipe Hand Landmarker + TF.js KNN in the browser
// No server; privacy-friendly. Collect your own samples and classify in real-time.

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
let lastPred = null;
let predHistory = []; // for smoothing
let running = true;
// For translator
let mode = "append"; // "append" letters vs "word"
let lastStable = { label: null, since: 0 };

// --- MediaPipe init ---
async function initLandmarker() {
  const filesetResolver = await FilesetResolver.forVisionTasks(
    // Loads Wasm assets from CDN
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
}

async function initWebcam() {
  const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
  video.srcObject = stream;
  await new Promise((res) => (video.onloadedmetadata = res));
  overlay.width = video.videoWidth;
  overlay.height = video.videoHeight;
}

// --- Feature engineering ---
// Turn landmarks into a rotation/scale-invariant embedding
function embedLandmarks(landmarks) {
  // landmarks: array of hands (each 21 points with x,y,z)
  // Strategy: for each hand, translate so wrist (0) is origin; scale by palm size; then use a subset of pairwise distances
  const vec = [];
  for (const hand of landmarks) {
    if (!hand) continue;
    const base = hand[0]; // wrist
    const pts = hand.map(p => ({ x: p.x - base.x, y: p.y - base.y, z: (p.z || 0) - (base.z || 0) }));
    // scale by distance wrist->index_mcp (5) as a proxy
    const scale = Math.hypot(pts[5].x, pts[5].y) || 1e-6;
    const s = 1.0 / scale;
    // Normalize & push selective features (pairwise distances of fingertips + angles at PIP joints)
    const tipIdx = [4, 8, 12, 16, 20];
    for (let i = 0; i < tipIdx.length; i++) {
      for (let j = i + 1; j < tipIdx.length; j++) {
        const a = pts[tipIdx[i]], b = pts[tipIdx[j]];
        vec.push(Math.hypot((a.x - b.x) * s, (a.y - b.y) * s));
      }
    }
    const pipIdx = [6, 10, 14, 18]; // PIP joints for index..pinky
    for (const k of pipIdx) {
      const a = pts[k - 1], b = pts[k], c = pts[k + 1];
      const ang = angle(a, b, c);
      vec.push(ang / Math.PI); // normalize to [0,1]
    }
    // Handedness heuristic: sign of (index_mcp x pinky_mcp) z for rough orientation
    const v1 = pts[5], v2 = pts[17];
    vec.push(Math.sign(crossZ(v1, v2)));
  }
  // Pad to fixed length for 2 hands (if one hand missing)
  const targetLen = 2 * ((5 * 4) / 2 + 4 + 1); // tips pairwise (10) + 4 angles + 1 orient = 15 per hand -> 30 for two hands
  while (vec.length < targetLen) vec.push(0);
  return vec;
}

function angle(a, b, c) {
  const v1 = { x: a.x - b.x, y: a.y - b.y };
  const v2 = { x: c.x - b.x, y: c.y - b.y };
  const dot = v1.x * v2.x + v1.y * v2.y;
  const m1 = Math.hypot(v1.x, v1.y), m2 = Math.hypot(v2.x, v2.y);
  if (m1 * m2 === 0) return 0;
  let ang = Math.acos(Math.min(1, Math.max(-1, dot / (m1 * m2))));
  return ang;
}

function crossZ(a, b) { return a.x * b.y - a.y * b.x; }

// --- Drawing ---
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

// --- Classification ---
async function classify(vec) {
  const numClasses = Object.keys(classifier.classDatasetMatrices).length;
  if (numClasses === 0) return null;
  const logits = tf.tensor(vec).reshape([1, vec.length]);
  const res = await classifier.predictClass(logits, Math.min(5, numClasses));
  logits.dispose();
  return res; // {label, confidences: {label: prob}}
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
  // mode of last N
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
      // Emit whole token once
      transcriptEl.value += (transcriptEl.value.endsWith(" ") || transcriptEl.value.length === 0 ? "" : " ") + stableLabel + " ";
    }
    // reset to avoid rapid repeats
    lastStable = { label: null, since: now };
  }
}

// --- UI handlers ---
addSampleBtn.onclick = async () => {
  const lab = (labelInput.value || "").trim().toUpperCase();
  if (!lab) return alert("Enter a label (e.g., A, B, HELLO).");
  const lm = await getCurrentLandmarks();
  if (!lm) return alert("No hand detected.");
  const vec = embedLandmarks(lm);
  classifier.addExample(tf.tensor(vec), lab);
};

clearLabelBtn.onclick = () => {
  const lab = (labelInput.value || "").trim().toUpperCase();
  if (!lab) return;
  if (classifier.classDatasetMatrices[lab]) {
    classifier.clearClass(lab);
  }
};

capture1.onclick = () => bulkCapture(1);
capture10.onclick = () => bulkCapture(10);
capture50.onclick = () => bulkCapture(50);

async function bulkCapture(n) {
  const lab = (labelInput.value || "").trim().toUpperCase();
  if (!lab) return alert("Enter a label first.");
  let captured = 0;
  while (captured < n) {
    const lm = await getCurrentLandmarks();
    if (lm) {
      const vec = embedLandmarks(lm);
      classifier.addExample(tf.tensor(vec), lab);
      captured++;
    }
    await new Promise(r => setTimeout(r, 80));
  }
}

saveModelBtn.onclick = async () => {
  const dataset = await classifier.getClassifierDataset();
  const obj = {};
  Object.keys(dataset).forEach(k => {
    obj[k] = Array.from(dataset[k].dataSync());
  });
  const shapes = {};
  Object.keys(dataset).forEach(k => shapes[k] = dataset[k].shape);
  const payload = { data: obj, shapes };
  const blob = new Blob([JSON.stringify(payload)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "signspeak_knn.json";
  a.click();
};

loadModelBtn.onclick = async () => {
  const file = modelFile.files[0];
  if (!file) return alert("Choose a JSON file first.");
  const text = await file.text();
  const payload = JSON.parse(text);
  const tensors = {};
  Object.keys(payload.data).forEach(k => {
    tensors[k] = tf.tensor(payload.data[k], payload.shapes[k]);
  });
  classifier.setClassifierDataset(tensors);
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

// --- Main loop ---
async function loop() {
  if (!running) return;
  const lm = await getCurrentLandmarks();
  if (lm) {
    const vec = embedLandmarks(lm);
    const res = await classify(vec);
    if (res) {
      const label = smooth(res.label || "—");
      predLabelEl.textContent = label || "—";
      updateProbs(res.confidences);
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
  loop();
})();
