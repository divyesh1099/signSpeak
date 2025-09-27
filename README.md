# SignSpeak — Live Sign → Text (Browser Only MVP)

A deployable, privacy-friendly web app that uses **MediaPipe Hand Landmarker** and **TensorFlow.js KNN** to translate **your taught signs** into letters/words **in real time**.

https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/web_js

## Features
- Runs 100% in the browser (no server).
- Record samples per label (e.g., `A`, `B`, `HELLO`) and classify live.
- Two translator modes: **letter-append** (for finger-spelling) and **word** (emit whole tokens when stable).
- Save/Load your KNN dataset to reuse later.

## Quick Start (Local)
Just open `index.html` in a modern browser (Chrome/Edge/Arc with WebAssembly enabled). Or serve locally:

```bash
python3 -m http.server -d . 8080
# open http://localhost:8080
```

## Deployment
- **Netlify**: Drag-and-drop the `signspeak` folder.
- **Vercel**: New → Project → "Other" → set output directory to the project root. (No build step required)
- **GitHub Pages**: Push this folder and enable Pages for the repo.

## How to use
1. Allow webcam access.
2. Type a label (e.g., `A`) and click **Add Sample** repeatedly, or use **x10/x50** to capture bursts.
3. Repeat at various rotations and distances (aim for 30–100 samples/class).
4. Switch to **letter mode** to finger-spell words; press **Space** between words; **Stable ms** controls debounce.

## Known limitations
- This MVP recognizes **static poses** best (alphabet/digits). Dynamic signs (e.g., `HELLO`) can work if you pose briefly.
- For full **word-level** recognition from motion, add a backend with a temporal model (TCN/LSTM/Transformer) fed with keypoint sequences.
  - Suggested: extract landmarks in-browser, **POST** sequences (not raw video) to an API using **ONNX Runtime** for inference.

## References
- MediaPipe Hands/Hand Landmarker (JS): https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/web_js
- Holistic Landmarker (pose + hands): https://ai.google.dev/edge/mediapipe/solutions/vision/holistic_landmarker
- TensorFlow.js KNN Classifier: https://www.npmjs.com/package/@tensorflow-models/knn-classifier
- WLASL dataset (word-level ASL): https://dxli94.github.io/WLASL/
- ONNX Runtime Web (WebGPU): https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html

## License
MIT for app code. Datasets you use may have their own licenses — check before training/sharing.

- ❤️Moti