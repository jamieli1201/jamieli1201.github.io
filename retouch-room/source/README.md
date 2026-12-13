# Retouch Room — Source & Verification Guide

## Zero-Build Static ES2022 Architecture

Retouch Room uses clean, unbundled browser ES Modules (`js/`) and relative `./` paths (`base: ./` semantics) so the entire application deploys directly to any static host or GitHub Pages subpath (`https://jamieli1201.github.io/retouch-room/`) with zero server build step.

### Directory Map
- `index.html` — Main darkroom studio application
- `about.html` — Project summary, honest status table, privacy guarantees
- `styles/tokens.css` — All design tokens (colors, typography, spacing, radii) for dark & light themes
- `styles/app.css` — Layout and responsive styles referencing only `tokens.css` variables
- `js/engine/` — Linear BT.2020 color math (`color.js`), Optimal-Transport Oklab Look matcher & `.cube` LUTs (`lut.js`), ICC v2.4 builder (`icc.js`), TIFF/ARW/DNG parser (`rawParser.js`), LibRaw loader (`rawLoader.js`), JPEG/PNG/16-bit TIFF encoders (`encoders.js`), Smart Auto-Balance & scopes (`analyzer.js`), WebGPU/WebGL2/CPU renderers (`renderer.js`, `cpuPipeline.js`), IndexedDB autosave (`storage.js`), deterministic procedural samples (`samples.js`)
- `js/masks/segmentation.js` — ONNX Runtime Web loader (MODNet local, Depth-Anything-V2 & ORMBG cached on demand), multi-cue CV fallbacks, fast O(N) Guided Filter, Gradient/Luminance masks, brush stroke editor
- `js/workers/exportWorker.js` — 67 MP 512x512 tiled export Web Worker with halo padding & cancellation
- `vendor/` — Vendored `onnxruntime-web@1.20.1`, `libraw-wasm-nothread@1.6.0-nothread.1`, and `Xenova/modnet` uint8 weights with license files
- `source/tests/` — Automated unit tests, synthetic ground-truth IQ tests, 67 MP benchmark, and headless Chromium UX audit script

## Running Tests & Headless Audits

Requires Python 3 and Google Chrome (no Node/npm needed):

```sh
python3 source/tests/run_all_tests.py
```
