import { defaultAdjustments } from './engine/cpuPipeline.js';
import { analyzeImageAndSuggestAuto } from './engine/analyzer.js';
import { generateSampleScene, SAMPLE_PRESETS } from './engine/samples.js';
import { PreviewRenderer } from './engine/renderer.js';
import { loadPhotoFile, attemptLibRawDecode } from './engine/rawLoader.js';
import { formatShutter } from './engine/rawParser.js';
import {
  BUILTIN_LOOKS,
  extractColorSamples,
  computeLookMatchParams,
  buildCubeLut,
  measureLookDeltaE,
} from './engine/lut.js';
import {
  SegmentationEngine,
  buildParametricMask,
  paintMaskStroke,
  REMOTE_MODELS,
} from './masks/segmentation.js';
import { saveAutosaveSession, loadAutosaveSession, clearAutosaveSession } from './engine/storage.js';
import { drawAnnotatedScopes } from './ui/scopes.js';

// --- Control Definitions (Plain-language primary, Technical on hover) ---
const PRIMARY_CONTROLS = [
  { key: 'exposure', label: 'Overall brightness', tech: 'Exposure (EV in linear space)', min: -2.5, max: 2.5, step: 0.05, fmt: (v) => (v > 0 ? `+${v.toFixed(2)} EV` : `${v.toFixed(2)} EV`) },
  { key: 'shadows', label: 'Brighten shadows', tech: 'Shadows (lift or deepen dark tones)', min: -100, max: 100, step: 1, fmt: (v) => `${v > 0 ? '+' : ''}${Math.round(v)}%` },
  { key: 'highlights', label: 'Save bright areas', tech: 'Highlights (recover bright sky & cloud detail)', min: -100, max: 100, step: 1, fmt: (v) => `${v > 0 ? '+' : ''}${Math.round(v)}%` },
  { key: 'warmth', label: 'Warm or cool', tech: 'Color Temperature (warm amber ↔ cool blue)', min: -100, max: 100, step: 1, fmt: (v) => `${v > 0 ? '+' : ''}${Math.round(v)}` },
  { key: 'vibrance', label: 'Color richness', tech: 'Vibrance (boost muted colors without oversaturating)', min: -100, max: 100, step: 1, fmt: (v) => `${v > 0 ? '+' : ''}${Math.round(v)}%` },
  { key: 'clarity', label: 'Crisp detail', tech: 'Clarity (local midtone micro-contrast)', min: -100, max: 100, step: 1, fmt: (v) => `${v > 0 ? '+' : ''}${Math.round(v)}%` },
];

const MORE_TONE_CONTROLS = [
  { key: 'contrast', label: 'Midtone punch', tech: 'Contrast (S-curve around 18% grey)', min: -100, max: 100, step: 1, fmt: (v) => `${v > 0 ? '+' : ''}${Math.round(v)}%` },
  { key: 'tint', label: 'Green or magenta tint', tech: 'Tint (green ↔ magenta white-balance axis)', min: -100, max: 100, step: 1, fmt: (v) => `${v > 0 ? '+' : ''}${Math.round(v)}` },
  { key: 'saturation', label: 'All colors intensity', tech: 'Saturation (uniform chroma scaling)', min: -100, max: 100, step: 1, fmt: (v) => `${v > 0 ? '+' : ''}${Math.round(v)}%` },
  { key: 'whites', label: 'Brightest whites', tech: 'Whites (upper tonal ceiling)', min: -100, max: 100, step: 1, fmt: (v) => `${v > 0 ? '+' : ''}${Math.round(v)}%` },
  { key: 'blacks', label: 'Deepest blacks', tech: 'Blacks (toe shadow floor)', min: -100, max: 100, step: 1, fmt: (v) => `${v > 0 ? '+' : ''}${Math.round(v)}%` },
  { key: 'splitWarmth', label: 'Warm sky / cool shadows', tech: 'Split Toning (warm highlights, cool shadows)', min: -100, max: 100, step: 1, fmt: (v) => `${v > 0 ? '+' : ''}${Math.round(v)}` },
];

const MORE_DETAIL_CONTROLS = [
  { key: 'noiseReduce', label: 'Smooth high-ISO grain', tech: 'Bilateral Noise Reduction (edge-preserving)', min: 0, max: 100, step: 1, fmt: (v) => `${Math.round(v)}%` },
  { key: 'deband', label: 'Smooth sky gradients', tech: 'Debanding Dither (prevents 8-bit sky banding)', min: 0, max: 100, step: 1, fmt: (v) => `${Math.round(v)}%` },
  { key: 'sharpen', label: 'Edge crispness', tech: 'Unsharp Detail Sharpening', min: 0, max: 100, step: 1, fmt: (v) => `${Math.round(v)}%` },
];

const LOOK_CONTROLS = [
  { key: 'lookStrength', label: '3. Look Strength', tech: 'Blend intensity of selected preset or matched look', min: 0, max: 100, step: 1, fmt: (v) => `${Math.round(v)}%` },
  { key: 'lookContrast', label: '4. Contrast Punch', tech: 'Film-style S-curve contrast in Oklab L', min: -50, max: 50, step: 1, fmt: (v) => `${v > 0 ? '+' : ''}${Math.round(v)}` },
  { key: 'lookSplit', label: '5. Warm / Cool Split', tech: 'Warm highlights and cool shadows cinema balance', min: -50, max: 50, step: 1, fmt: (v) => `${v > 0 ? '+' : ''}${Math.round(v)}` },
];

const MASK_LABELS = {
  subject: 'Subject',
  sky: 'Sky',
  foreground: 'Foreground',
  ground: 'Ground',
  gradient: 'Gradient',
  luminance: 'Brightness',
};

const TOUR_STEPS = [
  {
    title: 'Smart Start & Instant Compare',
    desc: 'Retouch Room balanced your shadows and bright sky automatically. Press and hold Compare (or hold Space) anytime to see the original.',
  },
  {
    title: 'Select Subject, Sky, or Ground in One Click',
    desc: 'Click Sky or Subject above the sliders to edit just that region—no careful brushing needed. You can always refine it with the Brush.',
  },
  {
    title: 'Shape Light & Save Full-Resolution',
    desc: 'Adjust the friendly sliders, switch to Look & LUT for Resolve .cube LUTs, or click Export to save with embedded color profile and GPS stripped.',
  },
];

// --- DOM References ---
const $ = (id) => document.getElementById(id);
const els = {
  workspace: $('workspace'),
  stage: $('stage'),
  welcomeView: $('welcome-view'),
  canvasWrap: $('canvas-wrap'),
  canvasBox: $('canvas-box'),
  canvas: $('preview-canvas'),
  video: $('clip-video'),
  stageBar: $('stage-bar'),
  inspector: $('inspector'),
  fileInput: $('file-input'),
  refInput: $('ref-input'),
  videoInput: $('video-input'),
  qualityPill: $('quality-pill'),
  qualityPillText: $('quality-pill-text'),
  modeRetouch: $('mode-retouch'),
  modeLook: $('mode-look'),
  btnOpen: $('btn-open'),
  btnUndo: $('btn-undo'),
  btnRedo: $('btn-redo'),
  btnExport: $('btn-export'),
  btnTheme: $('btn-theme'),
  welcomeOpen: $('welcome-open-btn'),
  welcomeSample: $('welcome-sample-btn'),
  restoreBanner: $('restore-banner'),
  restoreDesc: $('restore-desc'),
  btnRestoreYes: $('btn-restore-yes'),
  btnRestoreNo: $('btn-restore-no'),
  btnZoom: $('btn-zoom'),
  btnCompare: $('btn-compare'),
  btnSplit: $('btn-split'),
  btnMaskOverlay: $('btn-mask-overlay'),
  btnScopesToggle: $('btn-scopes-toggle'),
  splitLine: $('split-line'),
  splitBadgeLeft: $('split-badge-left'),
  splitBadgeRight: $('split-badge-right'),
  brushCursor: $('brush-cursor'),
  scopesTray: $('scopes-tray'),
  wfCanvas: $('wf-canvas'),
  vsCanvas: $('vs-canvas'),
  scopeSummary: $('scope-summary'),
  rawNotice: $('raw-notice'),
  rawNoticeText: $('raw-notice-text'),
  btnRawHelp: $('btn-raw-help'),
  btnRawCancel: $('btn-raw-cancel'),
  smartBanner: $('smart-banner'),
  smartBannerText: $('smart-banner-text'),
  btnUndoAuto: $('btn-undo-auto'),
  panelRetouch: $('panel-retouch'),
  panelLook: $('panel-look'),
  maskGrid: $('mask-grid'),
  brushBar: $('brush-bar'),
  btnBrushAdd: $('btn-brush-add'),
  btnBrushErase: $('btn-brush-erase'),
  btnMaskInvert: $('btn-mask-invert'),
  btnMaskRemove: $('btn-mask-remove'),
  btnAuto: $('btn-auto'),
  primaryControls: $('retouch-primary-controls'),
  moreTone: $('retouch-more-tone'),
  moreDetail: $('retouch-more-detail'),
  brushSizeSlider: $('brush-size-slider'),
  brushSizeVal: $('brush-size-val'),
  lumRangeBox: $('lum-range-box'),
  lumMinSlider: $('lum-min-slider'),
  lumMaxSlider: $('lum-max-slider'),
  lumMinVal: $('lum-min-val'),
  lumMaxVal: $('lum-max-val'),
  gradModeBox: $('grad-mode-box'),
  btnGradRadial: $('btn-grad-radial'),
  aiModelsList: $('ai-models-list'),
  aiDlProgress: $('ai-dl-progress'),
  aiDlLabel: $('ai-dl-label'),
  aiDlFill: $('ai-dl-fill'),
  btnAiCancel: $('btn-ai-cancel'),
  historyList: $('history-list'),
  exifGrid: $('exif-grid'),
  lookCameraProfile: $('look-camera-profile'),
  lookPreset: $('look-preset'),
  btnMatchRef: $('btn-match-ref'),
  lookMatchBadge: $('look-match-badge'),
  lookSliders: $('look-sliders'),
  btnExportLut33: $('btn-export-lut-33'),
  btnExportLut65: $('btn-export-lut-65'),
  btnLoadVideo: $('btn-load-video'),
  btnPlayVideo: $('btn-play-video'),
  videoNotice: $('video-notice'),
  lookOutSpace: $('look-out-space'),
  lutVerifyMetrics: $('lut-verify-metrics'),
  tourCard: $('tour-card'),
  tourStepLabel: $('tour-step-label'),
  tourTitle: $('tour-title'),
  tourDesc: $('tour-desc'),
  btnTourSkip: $('btn-tour-skip'),
  btnTourNext: $('btn-tour-next'),
  exportModal: $('export-modal'),
  exportDimsInfo: $('export-dims-info'),
  expFormat: $('exp-format'),
  expSpace: $('exp-space'),
  expQualityRow: $('exp-quality-row'),
  expQuality: $('exp-quality'),
  expQualityVal: $('exp-quality-val'),
  expStripGps: $('exp-strip-gps'),
  expProgressBox: $('exp-progress-box'),
  expProgressText: $('exp-progress-text'),
  expProgressFill: $('exp-progress-fill'),
  btnExportCancel: $('btn-export-cancel'),
  btnExportGo: $('btn-export-go'),
  rawHelpModal: $('raw-help-modal'),
  rawHelpBody: $('raw-help-body'),
  btnRawHelpClose: $('btn-raw-help-close'),
};

// --- Application State ---
const state = {
  loaded: false,
  mode: 'retouch', // 'retouch' | 'look'
  samplePreset: 'tibet-valley',
  sourceKind: 'sample', // 'sample' | 'image' | 'video'
  fileName: 'Tibet_Alpine_Sample.jpg',
  imageKey: 'sample-tibet-valley',
  qualityLevel: 'sample', // 'sample' | 'full-8bit' | 'preview' | 'full-raw'
  qualityMessage: '',
  fullW: 0,
  fullH: 0,
  proxyW: 0,
  proxyH: 0,
  proxyRgba: null,
  fullBlob: null,
  rawBytes: null,
  linear16Buffer: null,
  linear16Colors: 3,
  meta: {},

  // Non-destructive edits
  globalAdj: defaultAdjustments(),
  layers: [], // up to 6 { id, kind, label, enabled, invert, maskBytes, maskWidth, maskHeight, engineUsed, params, adjustments }
  activeTarget: 'global', // 'global' | layer id
  autoPreSnapshot: null,
  smartReason: '',

  // Look Lab state
  cameraProfile: 'standard',
  lookPresetId: 'none',
  customMatch: null,
  customMatchName: '',
  lookStrength: 85,
  lookContrast: 0,
  lookSplit: 0,
  lookOutSpace: 'srgb',
  lutTable: null,
  lutSize: 33,

  // Viewport / UI state
  compareHold: false,
  peekControlKey: null,
  splitActive: false,
  splitPos: 0.5,
  zoom100: false,
  showMaskOverlay: false,
  flashMaskUntil: 0,
  brushMode: null, // null | 'add' | 'erase'
  brushSizePct: 6,
  showScopes: false,
  offlineReady: false,

  // History
  history: [],
  historyIdx: -1,
};

const renderer = new PreviewRenderer(els.canvas);
const segEngine = new SegmentationEngine();
let exportWorker = null;
let rawAbort = null;
let aiAbort = null;
let autosaveTimer = null;
let videoRaf = 0;
let tourStep = 0;

// --- Initialization ---
async function init() {
  initTheme();
  await renderer.init();
  detectOptionalExportFormats();
  buildControlsUI();
  populateLookPresets();
  refreshAiModelsPanel();
  registerServiceWorker();
  await checkAutosave();
  bindEvents();
  updateTopStatusPill();
}

function initTheme() {
  const saved = localStorage.getItem('rr_theme') || 'dark';
  document.documentElement.setAttribute('data-theme', saved);
  els.btnTheme.textContent = saved === 'dark' ? 'Light mode' : 'Dark mode';
}

function detectOptionalExportFormats() {
  const probe = document.createElement('canvas');
  probe.width = 2; probe.height = 2;
  if (probe.toDataURL('image/webp').startsWith('data:image/webp')) {
    const opt = document.createElement('option');
    opt.value = 'webp';
    opt.textContent = 'WebP (8-bit compact web)';
    els.expFormat.appendChild(opt);
  }
  if (probe.toDataURL('image/avif').startsWith('data:image/avif')) {
    const opt = document.createElement('option');
    opt.value = 'avif';
    opt.textContent = 'AVIF (Modern compact web)';
    els.expFormat.appendChild(opt);
  }
}

async function registerServiceWorker() {
  if (!('serviceWorker' in navigator)) return;
  try {
    const reg = await navigator.serviceWorker.register('./sw.js', { scope: './' });
    if (reg.active) {
      state.offlineReady = true;
      updateTopStatusPill();
    }
    reg.addEventListener('updatefound', () => {
      const sw = reg.installing;
      sw?.addEventListener('statechange', () => {
        if (sw.state === 'activated') {
          state.offlineReady = true;
          updateTopStatusPill();
        }
      });
    });
  } catch {
    // SW may be restricted on file:// or private mode
  }
}

function updateTopStatusPill() {
  const offlineSuffix = state.offlineReady ? ' · Offline Ready' : '';
  if (!state.loaded) {
    els.qualityPill.dataset.tone = state.offlineReady ? 'good' : '';
    els.qualityPillText.textContent = state.offlineReady ? 'Offline Ready · 100% Local' : '100% Local Processing';
    return;
  }
  if (state.qualityLevel === 'preview') {
    els.qualityPill.dataset.tone = 'warn';
    els.qualityPillText.textContent = `Preview Quality (${state.fullW}×${state.fullH})`;
  } else if (state.qualityLevel === 'full-raw') {
    els.qualityPill.dataset.tone = 'good';
    els.qualityPillText.textContent = `Full 16-bit RAW (${state.fullW}×${state.fullH})`;
  } else if (state.qualityLevel === 'sample') {
    els.qualityPill.dataset.tone = state.offlineReady ? 'good' : '';
    els.qualityPillText.textContent = `Synthetic Sample (${state.fullW}×${state.fullH})${offlineSuffix}`;
  } else {
    els.qualityPill.dataset.tone = state.offlineReady ? 'good' : '';
    els.qualityPillText.textContent = `Full Image (${state.fullW}×${state.fullH})${offlineSuffix}`;
  }
}

// --- Dynamic Control Builders ---
const sliderRegistry = new Map();

function createSliderRow(spec, container, onChange, onCommit) {
  const row = document.createElement('div');
  row.className = 'ctrl-row';
  row.title = spec.tech;

  const head = document.createElement('div');
  head.className = 'ctrl-head';

  const label = document.createElement('label');
  label.className = 'ctrl-label';
  label.textContent = spec.label;
  label.htmlFor = `sl-${spec.key}`;
  label.title = spec.tech;

  const right = document.createElement('div');
  right.className = 'ctrl-right';

  const valEl = document.createElement('span');
  valEl.className = 'ctrl-val';
  valEl.textContent = spec.fmt(0);

  // Per-control live before/after peek on hover or hold
  const peekBtn = document.createElement('button');
  peekBtn.type = 'button';
  peekBtn.className = 'ctrl-mini-btn';
  peekBtn.textContent = 'Peek';
  peekBtn.title = `Hover or hold to compare without "${spec.label}"`;
  const startPeek = () => { state.peekControlKey = spec.key; renderNow(); };
  const endPeek = () => { if (state.peekControlKey === spec.key) { state.peekControlKey = null; renderNow(); } };
  peekBtn.addEventListener('pointerenter', startPeek);
  peekBtn.addEventListener('pointerleave', endPeek);
  peekBtn.addEventListener('pointerdown', startPeek);
  peekBtn.addEventListener('pointerup', endPeek);
  peekBtn.addEventListener('pointercancel', endPeek);

  const resetBtn = document.createElement('button');
  resetBtn.type = 'button';
  resetBtn.className = 'ctrl-mini-btn';
  resetBtn.textContent = 'Reset';
  resetBtn.title = `Reset ${spec.label} to default`;
  resetBtn.addEventListener('click', () => {
    const defVal = spec.key === 'lookStrength' ? 85 : 0;
    onChange(spec.key, defVal);
    onCommit(`Reset ${spec.label}`);
  });

  right.append(valEl, peekBtn, resetBtn);
  head.append(label, right);

  const input = document.createElement('input');
  input.type = 'range';
  input.id = `sl-${spec.key}`;
  input.className = 'studio-slider';
  input.min = spec.min;
  input.max = spec.max;
  input.step = spec.step;
  input.value = spec.key === 'lookStrength' ? 85 : 0;
  input.setAttribute('aria-label', spec.label);
  input.title = spec.tech;

  let dirty = false;
  input.addEventListener('input', () => {
    dirty = true;
    onChange(spec.key, Number(input.value));
  });
  input.addEventListener('change', () => {
    if (dirty) {
      dirty = false;
      onCommit(`${spec.label} ${spec.fmt(Number(input.value))}`);
    }
  });

  row.append(head, input);
  container.appendChild(row);
  sliderRegistry.set(spec.key, { input, valEl, spec });
}

function buildControlsUI() {
  const onRetouchChange = (key, val) => {
    const adj = getActiveAdjustments();
    adj[key] = val;
    syncSlidersFromState();
    renderNow();
  };
  const onRetouchCommit = (label) => {
    const prefix = state.activeTarget === 'global' ? '' : `${getActiveLayer()?.label}: `;
    pushHistory(prefix + label);
  };

  for (const spec of PRIMARY_CONTROLS) createSliderRow(spec, els.primaryControls, onRetouchChange, onRetouchCommit);
  for (const spec of MORE_TONE_CONTROLS) createSliderRow(spec, els.moreTone, onRetouchChange, onRetouchCommit);
  for (const spec of MORE_DETAIL_CONTROLS) createSliderRow(spec, els.moreDetail, onRetouchChange, onRetouchCommit);

  const onLookChange = (key, val) => {
    state[key] = val;
    syncSlidersFromState();
    rebuildLookLutAndRender();
  };
  const onLookCommit = (label) => {
    pushHistory(`Look: ${label}`);
  };
  for (const spec of LOOK_CONTROLS) createSliderRow(spec, els.lookSliders, onLookChange, onLookCommit);
}

function populateLookPresets() {
  els.lookPreset.innerHTML = '';
  for (const look of BUILTIN_LOOKS) {
    const opt = document.createElement('option');
    opt.value = look.id;
    opt.textContent = look.name;
    els.lookPreset.appendChild(opt);
  }
  const customOpt = document.createElement('option');
  customOpt.value = 'custom';
  customOpt.textContent = 'Matched Reference Photo';
  customOpt.hidden = true;
  els.lookPreset.appendChild(customOpt);
}

async function refreshAiModelsPanel() {
  els.aiModelsList.innerHTML = '';
  for (const [id, info] of Object.entries(REMOTE_MODELS)) {
    const cached = await segEngine.isModelCached(id);
    const card = document.createElement('div');
    card.style.cssText = 'display:flex;justify-content:space-between;align-items:center;gap:8px;padding:8px;border:1px solid var(--hairline);border-radius:var(--radius-sm);background:var(--surface);';
    const left = document.createElement('div');
    left.innerHTML = `<strong>${info.name}</strong><div style="color:var(--ink-2);font-size:var(--text-sm);">${info.sizeLabel} · ${info.license} · ${info.purpose}</div>`;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'btn btn-sm';
    btn.textContent = cached ? 'Ready ✓' : 'Download';
    btn.disabled = cached;
    btn.addEventListener('click', () => downloadRemoteModel(id));
    card.append(left, btn);
    els.aiModelsList.appendChild(card);
  }
}

async function downloadRemoteModel(id) {
  const info = REMOTE_MODELS[id];
  if (!info) return;
  aiAbort = new AbortController();
  els.aiDlProgress.hidden = false;
  els.aiDlLabel.textContent = `Downloading ${info.name}...`;
  els.aiDlFill.style.width = '4%';
  try {
    await segEngine.ensureModelBytes(id, (ev) => {
      els.aiDlFill.style.width = `${ev.pct}%`;
      els.aiDlLabel.textContent = `Downloading ${info.name}: ${ev.pct}%`;
    }, aiAbort.signal);
    els.aiDlProgress.hidden = true;
    await refreshAiModelsPanel();
  } catch (err) {
    els.aiDlProgress.hidden = true;
    if (err.name !== 'AbortError') {
      showRawNotice(`Could not download ${info.name}: ${err.message}. Built-in offline masks still work normally.`, 'warn');
    }
  } finally {
    aiAbort = null;
  }
}

// --- Active Layer Helpers ---
function getActiveLayer() {
  if (state.activeTarget === 'global') return null;
  return state.layers.find((l) => l.id === state.activeTarget) || null;
}

function getActiveAdjustments() {
  return getActiveLayer()?.adjustments || state.globalAdj;
}

function hasNonZeroEdits(adj) {
  return Object.values(adj).some((v) => Math.abs(v) > 1e-4);
}

function syncSlidersFromState() {
  const adj = getActiveAdjustments();
  for (const spec of [...PRIMARY_CONTROLS, ...MORE_TONE_CONTROLS, ...MORE_DETAIL_CONTROLS]) {
    const reg = sliderRegistry.get(spec.key);
    if (!reg) continue;
    const val = adj[spec.key] || 0;
    reg.input.value = val;
    reg.valEl.textContent = spec.fmt(val);
  }
  for (const spec of LOOK_CONTROLS) {
    const reg = sliderRegistry.get(spec.key);
    if (!reg) continue;
    const val = state[spec.key] ?? 0;
    reg.input.value = val;
    reg.valEl.textContent = spec.fmt(val);
  }

  // Update mask chip states
  const chips = els.maskGrid.querySelectorAll('.mask-chip');
  chips.forEach((chip) => {
    const t = chip.dataset.target;
    const m = chip.dataset.mask;
    if (t === 'global') {
      chip.setAttribute('aria-pressed', state.activeTarget === 'global' ? 'true' : 'false');
      chip.classList.toggle('has-edits', hasNonZeroEdits(state.globalAdj));
    } else if (m) {
      const layer = state.layers.find((l) => l.kind === m);
      chip.setAttribute('aria-pressed', layer && state.activeTarget === layer.id ? 'true' : 'false');
      chip.classList.toggle('has-edits', Boolean(layer && hasNonZeroEdits(layer.adjustments)));
    }
  });

  const activeLayer = getActiveLayer();
  els.brushBar.hidden = !activeLayer;
  els.btnMaskOverlay.hidden = !activeLayer;
  els.lumRangeBox.hidden = activeLayer?.kind !== 'luminance';
  els.gradModeBox.hidden = activeLayer?.kind !== 'gradient';
  if (activeLayer) {
    els.btnMaskInvert.setAttribute('aria-pressed', activeLayer.invert ? 'true' : 'false');
    if (activeLayer.kind === 'luminance' && activeLayer.params) {
      els.lumMinSlider.value = Math.round(activeLayer.params.minL * 100);
      els.lumMaxSlider.value = Math.round(activeLayer.params.maxL * 100);
      els.lumMinVal.textContent = `${els.lumMinSlider.value}%`;
      els.lumMaxVal.textContent = `${els.lumMaxSlider.value}%`;
    }
  } else {
    state.brushMode = null;
    updateBrushUi();
  }
}

// --- Rendering ---
function buildRenderState() {
  const cloneWithPeek = (adj, applyPeek) => {
    if (!applyPeek || !state.peekControlKey) return adj;
    return { ...adj, [state.peekControlKey]: 0 };
  };

  const activeLayer = getActiveLayer();
  const isGlobalTarget = !activeLayer;
  const globalAdj = cloneWithPeek(state.globalAdj, isGlobalTarget);
  const layers = state.layers.map((l) => ({
    ...l,
    adjustments: cloneWithPeek(l.adjustments, activeLayer && l.id === activeLayer.id),
  }));

  const overlayActive = state.showMaskOverlay || performance.now() < state.flashMaskUntil;
  const overlayLayerIdx = overlayActive && activeLayer ? state.layers.findIndex((l) => l.id === activeLayer.id) : -1;

  const isLookMode = state.mode === 'look';
  const hasLut = isLookMode && Boolean(state.lutTable);

  return {
    globalAdj,
    layers,
    lutTable: state.lutTable,
    lutSize: state.lutSize,
    lutStrength: hasLut ? (state.lookStrength / 100) : 0,
    hasLut,
    outputSpace: isLookMode ? state.lookOutSpace : (matchMedia('(color-gamut: p3)').matches ? 'p3' : 'srgb'),
    compareMode: state.compareHold ? 'original' : (state.splitActive ? 'split' : 'none'),
    splitPos: state.splitPos,
    overlayLayerIdx,
    cameraProfile: isLookMode ? state.cameraProfile : 'standard',
    noiseReduce: globalAdj.noiseReduce || 0,
    deband: globalAdj.deband || 0,
  };
}

function renderNow() {
  if (!state.loaded) return;
  const rs = buildRenderState();
  renderer.render(rs);

  // Scopes update in Look mode when visible
  if (state.mode === 'look' && state.showScopes && !els.scopesTray.hidden) {
    const px = renderer.readPreviewRgba();
    if (px) drawAnnotatedScopes(px.data, px.width, px.height, els.wfCanvas, els.vsCanvas, els.scopeSummary);
  }
}

// --- Undo / Redo History & Autosave ---
function serializeSnapshot(label) {
  return {
    label,
    globalAdj: { ...state.globalAdj },
    layers: state.layers.map((l) => ({
      ...l,
      adjustments: { ...l.adjustments },
      params: l.params ? { ...l.params } : undefined,
      maskBytes: l.maskBytes ? new Uint8Array(l.maskBytes) : null,
    })),
    activeTarget: state.activeTarget,
    mode: state.mode,
    cameraProfile: state.cameraProfile,
    lookPresetId: state.lookPresetId,
    lookStrength: state.lookStrength,
    lookContrast: state.lookContrast,
    lookSplit: state.lookSplit,
    customMatch: state.customMatch ? JSON.parse(JSON.stringify(state.customMatch)) : null,
    customMatchName: state.customMatchName,
  };
}

function restoreSnapshot(snap) {
  state.globalAdj = { ...snap.globalAdj };
  state.layers = snap.layers.map((l) => ({
    ...l,
    adjustments: { ...l.adjustments },
    params: l.params ? { ...l.params } : undefined,
    maskBytes: l.maskBytes ? new Uint8Array(l.maskBytes) : null,
  }));
  state.activeTarget = snap.activeTarget;
  state.cameraProfile = snap.cameraProfile;
  state.lookPresetId = snap.lookPresetId;
  state.lookStrength = snap.lookStrength;
  state.lookContrast = snap.lookContrast;
  state.lookSplit = snap.lookSplit;
  state.customMatch = snap.customMatch;
  state.customMatchName = snap.customMatchName;

  if (state.layers.length > 0 && state.layers[0].maskBytes) {
    renderer.uploadMasks(state.layers, state.layers[0].maskWidth, state.layers[0].maskHeight);
  } else {
    renderer.uploadMasks([], 2, 2);
  }
  syncSlidersFromState();
  rebuildLookLutAndRender();
}

function pushHistory(label) {
  const snap = serializeSnapshot(label);
  state.history = state.history.slice(0, state.historyIdx + 1);
  state.history.push(snap);
  if (state.history.length > 60) state.history.shift();
  state.historyIdx = state.history.length - 1;
  updateHistoryUI();
  scheduleAutosave();
}

function undo() {
  if (state.historyIdx <= 0) return;
  state.historyIdx--;
  restoreSnapshot(state.history[state.historyIdx]);
  updateHistoryUI();
  scheduleAutosave();
}

function redo() {
  if (state.historyIdx >= state.history.length - 1) return;
  state.historyIdx++;
  restoreSnapshot(state.history[state.historyIdx]);
  updateHistoryUI();
  scheduleAutosave();
}

function updateHistoryUI() {
  els.btnUndo.disabled = state.historyIdx <= 0;
  els.btnRedo.disabled = state.historyIdx >= state.history.length - 1;
  els.historyList.innerHTML = '';
  for (let i = state.history.length - 1; i >= 0; i--) {
    const h = state.history[i];
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `history-item${i === state.historyIdx ? ' is-current' : ''}`;
    btn.textContent = `${i + 1}. ${h.label}`;
    btn.addEventListener('click', () => {
      state.historyIdx = i;
      restoreSnapshot(state.history[i]);
      updateHistoryUI();
    });
    els.historyList.appendChild(btn);
  }
}

function scheduleAutosave() {
  if (!state.loaded || state.sourceKind === 'video') return;
  clearTimeout(autosaveTimer);
  autosaveTimer = setTimeout(() => {
    const snap = serializeSnapshot('Autosaved');
    saveAutosaveSession({
      savedAt: Date.now(),
      fileName: state.fileName,
      sourceKind: state.sourceKind,
      samplePreset: state.samplePreset,
      imageKey: state.imageKey,
      qualityLevel: state.qualityLevel,
      fullW: state.fullW,
      fullH: state.fullH,
      proxyW: state.proxyW,
      proxyH: state.proxyH,
      proxyRgba: state.sourceKind === 'sample' ? null : new Uint8ClampedArray(state.proxyRgba),
      meta: state.meta,
      smartReason: state.smartReason,
      snapshot: snap,
    });
  }, 700);
}

async function checkAutosave() {
  const saved = await loadAutosaveSession();
  if (!saved || !saved.snapshot) return;
  const ageMin = Math.max(1, Math.round((Date.now() - saved.savedAt) / 60000));
  els.restoreDesc.textContent = `${saved.fileName} · saved ${ageMin < 60 ? `${ageMin} min ago` : 'recently'}`;
  els.restoreBanner.hidden = false;

  els.btnRestoreYes.onclick = async () => {
    els.restoreBanner.hidden = true;
    if (saved.sourceKind === 'sample') {
      const s = generateSampleScene(saved.samplePreset || 'tibet-valley', 1536, 1024);
      enterLoadedState({
        sourceKind: 'sample',
        samplePreset: saved.samplePreset || 'tibet-valley',
        fileName: saved.fileName,
        imageKey: saved.imageKey,
        qualityLevel: 'sample',
        fullW: s.width,
        fullH: s.height,
        proxyW: s.width,
        proxyH: s.height,
        proxyRgba: s.rgba,
        meta: saved.meta || {},
        skipAuto: true,
      });
    } else if (saved.proxyRgba) {
      enterLoadedState({
        sourceKind: 'image',
        fileName: saved.fileName,
        imageKey: saved.imageKey,
        qualityLevel: 'preview',
        fullW: saved.proxyW,
        fullH: saved.proxyH,
        proxyW: saved.proxyW,
        proxyH: saved.proxyH,
        proxyRgba: saved.proxyRgba,
        meta: saved.meta || {},
        skipAuto: true,
      });
      showRawNotice('Restored preview edit from local storage. Re-open the original file if you want full-resolution 67 MP export.', 'info');
    }
    restoreSnapshot(saved.snapshot);
    state.smartReason = saved.smartReason || '';
    if (state.smartReason) {
      els.smartBannerText.textContent = state.smartReason;
      els.smartBanner.hidden = false;
    }
    pushHistory('Restored session');
  };

  els.btnRestoreNo.onclick = async () => {
    els.restoreBanner.hidden = true;
    await clearAutosaveSession();
  };
}

// --- Entering Loaded Workspace ---
function enterLoadedState(opts) {
  stopVideoLoop();
  if (rawAbort) { rawAbort.abort(); rawAbort = null; }

  state.loaded = true;
  state.sourceKind = opts.sourceKind;
  state.samplePreset = opts.samplePreset || state.samplePreset;
  state.fileName = opts.fileName;
  state.imageKey = opts.imageKey;
  state.qualityLevel = opts.qualityLevel;
  state.fullW = opts.fullW;
  state.fullH = opts.fullH;
  state.proxyW = opts.proxyW;
  state.proxyH = opts.proxyH;
  state.proxyRgba = opts.proxyRgba;
  state.fullBlob = opts.fullBlob || null;
  state.rawBytes = opts.rawBytes || null;
  state.linear16Buffer = opts.linear16Buffer || null;
  state.linear16Colors = opts.linear16Colors || 3;
  state.meta = opts.meta || {};
  state.layers = [];
  state.activeTarget = 'global';
  state.globalAdj = defaultAdjustments();
  state.history = [];
  state.historyIdx = -1;
  state.compareHold = false;
  state.splitActive = false;
  state.showMaskOverlay = false;
  els.btnSplit.setAttribute('aria-pressed', 'false');
  els.splitLine.hidden = true;
  els.splitBadgeLeft.hidden = true;
  els.splitBadgeRight.hidden = true;
  els.rawNotice.hidden = true;
  els.videoNotice.hidden = true;
  els.btnPlayVideo.hidden = true;

  els.workspace.classList.remove('is-empty');
  els.welcomeView.hidden = true;
  els.canvasWrap.hidden = false;
  els.stageBar.hidden = false;
  els.inspector.hidden = false;
  els.btnExport.disabled = false;

  if (opts.sourceKind !== 'video') {
    renderer.uploadImageRgba(opts.proxyRgba, opts.proxyW, opts.proxyH);
    renderer.uploadMasks([], 2, 2);
  }

  updateTopStatusPill();
  renderExifPanel();

  if (!opts.skipAuto) {
    applySmartAutoBalance(false);
    state.history = [serializeSnapshot('Original'), serializeSnapshot('Smart Start')];
    state.historyIdx = 1;
    updateHistoryUI();
    scheduleAutosave();
  } else {
    syncSlidersFromState();
    renderNow();
  }

  // First-run walkthrough on sample
  if (opts.sourceKind === 'sample' && !localStorage.getItem('rr_tour_done')) {
    startTour();
  }
}

function applySmartAutoBalance(pushUndo = true) {
  if (!state.proxyRgba) return;
  state.autoPreSnapshot = serializeSnapshot('Before Auto');
  const { adjustments, explanation } = analyzeImageAndSuggestAuto(state.proxyRgba, state.proxyW, state.proxyH);
  state.globalAdj = { ...defaultAdjustments(), ...adjustments };
  state.smartReason = explanation;
  els.smartBannerText.textContent = explanation;
  els.smartBanner.hidden = false;
  syncSlidersFromState();
  renderNow();
  if (pushUndo) pushHistory('Auto Balance');
}

function renderExifPanel() {
  const m = state.meta || {};
  const rows = [
    ['File', state.fileName],
    ['Dimensions', `${state.fullW} × ${state.fullH}`],
    ['Camera', [m.make, m.model].filter(Boolean).join(' ') || (state.sourceKind === 'sample' ? 'Procedural Sample' : 'Unknown')],
    ['Lens', m.lens || '—'],
    ['Settings', [m.focalLengthMm ? `${m.focalLengthMm}mm` : '', m.fNumber ? `f/${m.fNumber}` : '', formatShutter(m.exposureTime), m.iso ? `ISO ${m.iso}` : ''].filter(Boolean).join(' · ') || '—'],
    ['Location GPS', m.hasGps ? 'Present in file (stripped on export by default)' : 'None detected'],
    ['GPU Renderer', renderer.backend.toUpperCase()],
  ];
  els.exifGrid.innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
}

function showRawNotice(text, tone = 'info', showCancel = false) {
  els.rawNotice.hidden = false;
  els.rawNotice.classList.toggle('is-warn', tone === 'warn');
  els.rawNoticeText.textContent = text;
  els.btnRawCancel.hidden = !showCancel;
}

// --- Opening Files (Photos, Sony ARW, DNG, Video Clips) ---
async function handleOpenFile(file) {
  if (!file) return;
  if (file.type.startsWith('video/') || /\.(mp4|mov|webm|m4v)$/i.test(file.name)) {
    switchMode('look');
    loadVideoClipFile(file);
    return;
  }

  try {
    const res = await loadPhotoFile(file);
    // Standard image already decoded
    if (res.fullBlob && !res.initial) {
      enterLoadedState({
        sourceKind: 'image',
        fileName: res.fileName,
        imageKey: `${res.fileName}-${file.size}-${file.lastModified}`,
        qualityLevel: res.qualityLevel,
        fullW: res.fullW,
        fullH: res.fullH,
        proxyW: res.proxyW,
        proxyH: res.proxyH,
        proxyRgba: res.proxyRgba,
        fullBlob: res.fullBlob,
        rawBytes: res.rawBytes,
        meta: res.meta,
      });
      return;
    }

    // RAW file (.ARW / .DNG / etc.)
    const hasPreview = Boolean(res.initial);
    if (hasPreview) {
      enterLoadedState({
        sourceKind: 'image',
        fileName: res.fileName,
        imageKey: `${res.fileName}-${file.size}-${file.lastModified}`,
        qualityLevel: 'preview',
        fullW: res.initial.fullW,
        fullH: res.initial.fullH,
        proxyW: res.initial.proxyW,
        proxyH: res.initial.proxyH,
        proxyRgba: res.initial.proxyRgba,
        fullBlob: res.initial.fullBlob,
        rawBytes: res.rawBytes,
        meta: res.meta,
      });
      showRawNotice('Using built-in JPEG preview right now. Checking if full 16-bit RAW decode is supported in your browser...', 'info', true);
    } else {
      showRawNotice('Decoding RAW sensor file with LibRaw WebAssembly...', 'info', true);
    }

    // Attempt full 16-bit LibRaw decode non-blocking in LibRaw's Worker
    rawAbort = new AbortController();
    try {
      const decoded = await attemptLibRawDecode(res.rawBytes, { signal: rawAbort.signal });
      if (state.loaded && state.fileName === res.fileName) {
        // Seamlessly upgrade existing non-destructive edit session to full 16-bit RAW!
        state.qualityLevel = 'full-raw';
        state.fullW = decoded.fullW;
        state.fullH = decoded.fullH;
        state.proxyW = decoded.proxyW;
        state.proxyH = decoded.proxyH;
        state.proxyRgba = decoded.proxyRgba;
        state.linear16Buffer = decoded.linear16Buffer;
        state.linear16Colors = decoded.colors;
        state.fullBlob = null;
        renderer.uploadImageRgba(decoded.proxyRgba, decoded.proxyW, decoded.proxyH);
        updateTopStatusPill();
        renderExifPanel();
        renderNow();
        showRawNotice(`Full 16-bit RAW decoded cleanly (${decoded.fullW}×${decoded.fullH}). All edits preserved.`, 'info', false);
      } else if (!hasPreview) {
        enterLoadedState({
          sourceKind: 'image',
          fileName: res.fileName,
          imageKey: `${res.fileName}-${file.size}-${file.lastModified}`,
          qualityLevel: 'full-raw',
          fullW: decoded.fullW,
          fullH: decoded.fullH,
          proxyW: decoded.proxyW,
          proxyH: decoded.proxyH,
          proxyRgba: decoded.proxyRgba,
          linear16Buffer: decoded.linear16Buffer,
          linear16Colors: decoded.colors,
          rawBytes: res.rawBytes,
          meta: res.meta,
        });
      }
    } catch (err) {
      if (err.message === 'Cancelled') return;
      const modelLabel = res.meta?.model || res.ext.toUpperCase();
      if (hasPreview) {
        showRawNotice(
          `This ${modelLabel} RAW can't be fully decoded in this browser. I'm using its built-in preview (${res.initial.fullW}×${res.initial.fullH}). For full 16-bit quality, convert to DNG with Adobe DNG Converter.`,
          'warn',
          false
        );
      } else {
        alert(`Could not decode this ${modelLabel} RAW file (${err.message}). Convert it to DNG using Adobe DNG Converter or open a JPEG/PNG/TIFF.`);
      }
    } finally {
      rawAbort = null;
    }
  } catch (err) {
    alert(err?.message || 'Could not open this file.');
  }
}

function loadSample(presetId) {
  const id = presetId || state.samplePreset || 'tibet-valley';
  state.samplePreset = id;
  const s = generateSampleScene(id, 1536, 1024);
  const preset = SAMPLE_PRESETS.find((p) => p.id === id);
  enterLoadedState({
    sourceKind: 'sample',
    samplePreset: id,
    fileName: `${preset?.name || 'Sample'}.png`,
    imageKey: `sample-${id}`,
    qualityLevel: 'sample',
    fullW: s.width,
    fullH: s.height,
    proxyW: s.width,
    proxyH: s.height,
    proxyRgba: s.rgba,
    meta: { make: 'Procedural', model: 'Synthetic Ground-Truth Scene', focalLengthMm: 35, fNumber: 8, exposureTime: 1 / 250, iso: 100 },
  });
}

// --- Selective Masks & Brush ---
async function selectOrCreateMask(kind) {
  if (!state.loaded) return;
  const existing = state.layers.find((l) => l.kind === kind);
  if (existing) {
    state.activeTarget = existing.id;
    state.flashMaskUntil = performance.now() + 750;
    syncSlidersFromState();
    renderNow();
    setTimeout(renderNow, 780);
    return;
  }

  if (state.layers.length >= 6) {
    alert('Up to 6 selective mask layers can be active on one photo. Remove an unused mask first.');
    return;
  }

  const res = await segEngine.computeMask(kind, state.imageKey, state.proxyRgba, state.proxyW, state.proxyH);
  const layer = {
    id: `${kind}-${Date.now()}`,
    kind,
    label: MASK_LABELS[kind] || kind,
    enabled: true,
    invert: false,
    maskBytes: res.maskBytes,
    maskWidth: res.maskWidth,
    maskHeight: res.maskHeight,
    engineUsed: res.engineUsed,
    params: kind === 'luminance' ? { minL: 0.55, maxL: 1.0, softness: 0.16 } : (kind === 'gradient' ? { x0: 0.5, y0: 0.02, x1: 0.5, y1: 0.58, radial: false } : {}),
    adjustments: defaultAdjustments(),
  };

  state.layers.push(layer);
  state.activeTarget = layer.id;
  state.flashMaskUntil = performance.now() + 800;
  renderer.uploadMasks(state.layers, res.maskWidth, res.maskHeight);
  syncSlidersFromState();
  renderNow();
  setTimeout(renderNow, 830);
  pushHistory(`Select ${layer.label}`);
}

function updateBrushUi() {
  els.btnBrushAdd.setAttribute('aria-pressed', state.brushMode === 'add' ? 'true' : 'false');
  els.btnBrushErase.setAttribute('aria-pressed', state.brushMode === 'erase' ? 'true' : 'false');
  els.canvas.style.cursor = state.brushMode ? 'crosshair' : 'default';
  if (!state.brushMode) els.brushCursor.hidden = true;
}

function handleBrushPointer(ev) {
  const layer = getActiveLayer();
  if (!layer || !state.brushMode) return;
  const rect = els.canvas.getBoundingClientRect();
  const u = (ev.clientX - rect.left) / rect.width;
  const v = (ev.clientY - rect.top) / rect.height;
  if (u < 0 || u > 1 || v < 0 || v > 1) return;

  els.brushCursor.hidden = false;
  const pxDia = (state.brushSizePct / 100) * rect.width * 2;
  els.brushCursor.style.width = `${pxDia}px`;
  els.brushCursor.style.height = `${pxDia}px`;
  els.brushCursor.style.left = `${ev.clientX - rect.left}px`;
  els.brushCursor.style.top = `${ev.clientY - rect.top}px`;

  if (ev.buttons === 1 || ev.type === 'pointerdown') {
    paintMaskStroke(layer.maskBytes, layer.maskWidth, layer.maskHeight, u, v, state.brushSizePct / 100, state.brushMode, 0.72, 0.55);
    renderer.uploadMasks(state.layers, layer.maskWidth, layer.maskHeight);
    state.flashMaskUntil = performance.now() + 450;
    renderNow();
  }
}

// --- Look & LUT Mode + Live Video ---
function switchMode(targetMode) {
  state.mode = targetMode;
  els.modeRetouch.setAttribute('aria-selected', targetMode === 'retouch' ? 'true' : 'false');
  els.modeLook.setAttribute('aria-selected', targetMode === 'look' ? 'true' : 'false');
  els.panelRetouch.hidden = targetMode !== 'retouch';
  els.panelLook.hidden = targetMode !== 'look';
  els.btnScopesToggle.hidden = targetMode !== 'look';
  if (targetMode !== 'look') {
    els.scopesTray.hidden = true;
    els.stage.classList.remove('has-scopes');
    els.btnScopesToggle.setAttribute('aria-pressed', 'false');
  } else if (state.showScopes) {
    els.scopesTray.hidden = false;
    els.stage.classList.add('has-scopes');
  }
  rebuildLookLutAndRender();
}

function getCurrentLookOptions() {
  const preset = BUILTIN_LOOKS.find((l) => l.id === state.lookPresetId) || BUILTIN_LOOKS[0];
  const match = state.lookPresetId === 'custom' ? state.customMatch : preset.match;
  return {
    cameraProfile: state.cameraProfile,
    match,
    matchStrength: (state.lookStrength / 100),
    contrast: (preset.contrast || 0) + state.lookContrast,
    splitWarmth: (preset.splitWarmth || 0) + state.lookSplit,
    vibrance: preset.vibrance || 0,
    shadowLift: preset.shadowLift || 0,
    highlightKnee: preset.highlightKnee ?? null,
    outputSpace: state.lookOutSpace,
  };
}

function rebuildLookLutAndRender() {
  if (state.mode === 'look') {
    const opts = getCurrentLookOptions();
    const { table, size } = buildCubeLut({ size: 33, title: 'Retouch Room Preview', ...opts });
    state.lutTable = table;
    state.lutSize = size;
    renderer.uploadLut(table, size);
    updateLutVerifyMetrics(opts, table, size);
  }
  renderNow();
}

function updateLutVerifyMetrics(opts, table, size) {
  if (!state.proxyRgba) return;
  const srcSamples = extractColorSamples(state.proxyRgba, state.proxyW, state.proxyH, false, 256);
  const tgtSamples = state.customMatch?.refSamples || srcSamples;
  const m = measureLookDeltaE(srcSamples, tgtSamples, table, size, opts);
  const parts = [`LUT 33³ round-trip fidelity: mean ΔE₂₀₀₀ = ${m.meanLutRoundtripDeltaE.toFixed(2)} (max ${m.maxLutRoundtripDeltaE.toFixed(2)})`];
  if (state.customMatch) {
    parts.unshift(`Reference match: color distance ΔE₂₀₀₀ ${m.meanDeltaEBefore.toFixed(1)} → ${m.meanDeltaEAfter.toFixed(1)} (lower = closer; stays high when the two scenes differ a lot)`);
  }
  if (state.cameraProfile === 'scinetone') {
    parts.push('Note: Sony S-Cinetone curve is marked [VERIFY] (proprietary curve approximation).');
  }
  els.lutVerifyMetrics.textContent = parts.join(' · ');
}

async function handleMatchReferencePhoto(file) {
  if (!file || !state.proxyRgba) return;
  try {
    const bmp = await createImageBitmap(file);
    const c = document.createElement('canvas');
    c.width = 160; c.height = 160;
    c.getContext('2d').drawImage(bmp, 0, 0, 160, 160);
    const refData = c.getContext('2d').getImageData(0, 0, 160, 160).data;
    bmp.close();

    const srcSamples = extractColorSamples(state.proxyRgba, state.proxyW, state.proxyH, false, 1500);
    const refSamples = extractColorSamples(refData, 160, 160, false, 1500);
    const match = computeLookMatchParams(srcSamples, refSamples);
    match.refSamples = refSamples.slice(0, 256);
    state.customMatch = match;
    state.customMatchName = file.name;
    state.lookPresetId = 'custom';
    els.lookPreset.querySelector('option[value="custom"]').hidden = false;
    els.lookPreset.value = 'custom';
    els.lookMatchBadge.textContent = `Matched to "${file.name}"`;
    els.lookMatchBadge.hidden = false;
    rebuildLookLutAndRender();
    pushHistory(`Match reference (${file.name})`);
  } catch (err) {
    alert(`Could not read reference image: ${err.message}`);
  }
}

function loadVideoClipFile(file) {
  stopVideoLoop();
  const url = URL.createObjectURL(file);
  els.video.src = url;
  els.video.onloadeddata = () => {
    state.loaded = true;
    state.sourceKind = 'video';
    state.fileName = file.name;
    state.fullW = els.video.videoWidth;
    state.fullH = els.video.videoHeight;
    els.workspace.classList.remove('is-empty');
    els.welcomeView.hidden = true;
    els.canvasWrap.hidden = false;
    els.stageBar.hidden = false;
    els.inspector.hidden = false;
    els.btnPlayVideo.hidden = false;
    els.btnExport.disabled = true;
    els.videoNotice.hidden = true;
    els.video.play().catch(() => {});
    const tick = () => {
      if (state.sourceKind !== 'video') return;
      if (!els.video.paused && !els.video.ended) {
        renderer.uploadVideoFrame(els.video);
        renderNow();
      }
      videoRaf = requestAnimationFrame(tick);
    };
    renderer.uploadVideoFrame(els.video);
    rebuildLookLutAndRender();
    videoRaf = requestAnimationFrame(tick);
  };
  els.video.onerror = () => {
    els.videoNotice.hidden = false;
    els.videoNotice.textContent = `Browser cannot decode "${file.name}" directly (common for 10-bit 4:2:2 Sony XAVC S/HS clips). Export an 8-bit H.264 proxy or drop a still frame from Resolve to build your .cube LUT.`;
  };
}

function stopVideoLoop() {
  if (videoRaf) cancelAnimationFrame(videoRaf);
  videoRaf = 0;
  if (els.video.src) {
    try { els.video.pause(); URL.revokeObjectURL(els.video.src); } catch {}
    els.video.removeAttribute('src');
  }
}

function exportCubeLut(size) {
  const opts = getCurrentLookOptions();
  const { cubeText } = buildCubeLut({ size, title: `RetouchRoom_${state.lookPresetId}_${size}`, ...opts });
  const blob = new Blob([cubeText], { type: 'text/plain;charset=utf-8' });
  triggerDownload(blob, `retouch-room-look-${size}pt.cube`);
}

// --- Full-Resolution Tiled Export (supports 67 MP!) ---
async function startFullResExport() {
  if (!state.loaded || state.sourceKind === 'video') return;
  const format = els.expFormat.value;
  const outputSpace = els.expSpace.value;
  const quality = Number(els.expQuality.value) / 100;
  const stripGps = els.expStripGps.checked;

  els.expProgressBox.hidden = false;
  els.btnExportGo.disabled = true;
  els.expProgressFill.style.width = '2%';
  els.expProgressText.textContent = 'Preparing tiled export worker...';

  if (exportWorker) exportWorker.terminate();
  exportWorker = new Worker('./js/workers/exportWorker.js', { type: 'module' });

  exportWorker.onmessage = (ev) => {
    const m = ev.data;
    if (m.type === 'progress') {
      els.expProgressFill.style.width = `${m.pct}%`;
      els.expProgressText.textContent = m.detail || `Exporting ${m.pct}%`;
    } else if (m.type === 'done') {
      els.expProgressFill.style.width = '100%';
      els.expProgressText.textContent = `Done in ${(m.elapsedMs / 1000).toFixed(1)}s!`;
      const extMap = { jpeg: 'jpg', png: 'png', webp: 'webp', avif: 'avif', tiff16: 'tif' };
      const baseName = state.fileName.replace(/\.[^.]+$/, '');
      triggerDownload(m.blob, `${baseName}-retouched.${extMap[format] || 'jpg'}`);
      setTimeout(() => {
        els.exportModal.hidden = true;
        els.expProgressBox.hidden = true;
        els.btnExportGo.disabled = false;
      }, 450);
    } else if (m.type === 'cancelled') {
      els.expProgressBox.hidden = true;
      els.btnExportGo.disabled = false;
    } else if (m.type === 'error') {
      els.expProgressBox.hidden = true;
      els.btnExportGo.disabled = false;
      alert(`Export error: ${m.error}`);
    }
  };

  // Determine source payload for worker
  const rs = buildRenderState();
  const payload = {
    type: 'export',
    width: state.fullW,
    height: state.fullH,
    globalAdj: rs.globalAdj,
    layers: state.layers.map((l) => ({
      enabled: l.enabled,
      invert: l.invert,
      maskWidth: l.maskWidth,
      maskHeight: l.maskHeight,
      maskBytes: l.maskBytes,
      adjustments: l.adjustments,
    })),
    lookLut: rs.hasLut ? { table: rs.lutTable, size: rs.lutSize, strength: rs.lutStrength, cameraProfile: rs.cameraProfile } : null,
    format,
    quality,
    outputSpace,
    stripGps,
    meta: state.meta,
    rawFileBytes: state.rawBytes,
  };

  if (state.linear16Buffer) {
    payload.sourceKind = 'linear16';
    payload.rawBuffer = state.linear16Buffer;
    payload.channels = state.linear16Colors;
    exportWorker.postMessage(payload);
  } else if (state.fullBlob) {
    const bmp = await createImageBitmap(state.fullBlob, { imageOrientation: 'from-image' });
    payload.sourceKind = 'bitmap';
    payload.bitmap = bmp;
    exportWorker.postMessage(payload, [bmp]);
  } else {
    payload.sourceKind = 'rgba8';
    payload.rawBuffer = state.proxyRgba;
    exportWorker.postMessage(payload);
  }
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

// --- 3-Step First-Run Walkthrough ---
function startTour() {
  tourStep = 0;
  renderTourStep();
  els.tourCard.hidden = false;
}

function renderTourStep() {
  const s = TOUR_STEPS[tourStep];
  els.tourStepLabel.textContent = `Step ${tourStep + 1} of ${TOUR_STEPS.length}`;
  els.tourTitle.textContent = s.title;
  els.tourDesc.textContent = s.desc;
  els.btnTourNext.textContent = tourStep === TOUR_STEPS.length - 1 ? 'Done' : 'Next';
}

function closeTour() {
  localStorage.setItem('rr_tour_done', '1');
  els.tourCard.hidden = true;
}

// --- Events Binding ---
function bindEvents() {
  const openPicker = () => els.fileInput.click();
  els.btnOpen.addEventListener('click', openPicker);
  els.welcomeOpen.addEventListener('click', openPicker);
  els.fileInput.addEventListener('change', (e) => {
    if (e.target.files?.[0]) handleOpenFile(e.target.files[0]);
    e.target.value = '';
  });

  els.welcomeSample.addEventListener('click', () => loadSample(state.samplePreset));
  document.querySelectorAll('.sample-chip').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.samplePreset = btn.dataset.sample;
      document.querySelectorAll('.sample-chip').forEach((b) => b.setAttribute('aria-pressed', b === btn ? 'true' : 'false'));
    });
  });

  // Drag & Drop anywhere on stage
  ['dragenter', 'dragover'].forEach((evt) => {
    els.stage.addEventListener(evt, (e) => {
      e.preventDefault();
      els.stage.classList.add('is-dragover');
    });
  });
  ['dragleave', 'drop'].forEach((evt) => {
    els.stage.addEventListener(evt, (e) => {
      e.preventDefault();
      els.stage.classList.remove('is-dragover');
    });
  });
  els.stage.addEventListener('drop', (e) => {
    const f = e.dataTransfer?.files?.[0];
    if (f) handleOpenFile(f);
  });

  // Theme & Mode Switcher
  els.btnTheme.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme') || 'dark';
    const next = cur === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem('rr_theme', next);
    els.btnTheme.textContent = next === 'dark' ? 'Light mode' : 'Dark mode';
  });
  els.modeRetouch.addEventListener('click', () => switchMode('retouch'));
  els.modeLook.addEventListener('click', () => switchMode('look'));

  // Undo / Redo / Auto
  els.btnUndo.addEventListener('click', undo);
  els.btnRedo.addEventListener('click', redo);
  els.btnAuto.addEventListener('click', () => applySmartAutoBalance(true));
  els.btnUndoAuto.addEventListener('click', () => {
    if (state.autoPreSnapshot) {
      restoreSnapshot(state.autoPreSnapshot);
      els.smartBanner.hidden = true;
      pushHistory('Undo Auto');
    }
  });

  // Mask selection chips
  els.maskGrid.addEventListener('click', (e) => {
    const btn = e.target.closest('.mask-chip');
    if (!btn) return;
    if (btn.dataset.target === 'global') {
      state.activeTarget = 'global';
      state.brushMode = null;
      updateBrushUi();
      syncSlidersFromState();
      renderNow();
    } else if (btn.dataset.mask) {
      selectOrCreateMask(btn.dataset.mask);
    }
  });

  // Brush & Mask actions
  els.btnBrushAdd.addEventListener('click', () => {
    state.brushMode = state.brushMode === 'add' ? null : 'add';
    updateBrushUi();
  });
  els.btnBrushErase.addEventListener('click', () => {
    state.brushMode = state.brushMode === 'erase' ? null : 'erase';
    updateBrushUi();
  });
  els.btnMaskInvert.addEventListener('click', () => {
    const layer = getActiveLayer();
    if (!layer) return;
    layer.invert = !layer.invert;
    syncSlidersFromState();
    renderNow();
    pushHistory(`Invert ${layer.label}`);
  });
  els.btnMaskRemove.addEventListener('click', () => {
    const layer = getActiveLayer();
    if (!layer) return;
    const name = layer.label;
    state.layers = state.layers.filter((l) => l.id !== layer.id);
    state.activeTarget = 'global';
    renderer.uploadMasks(state.layers, state.layers[0]?.maskWidth || 2, state.layers[0]?.maskHeight || 2);
    syncSlidersFromState();
    renderNow();
    pushHistory(`Remove ${name} mask`);
  });

  els.brushSizeSlider.addEventListener('input', () => {
    state.brushSizePct = Number(els.brushSizeSlider.value);
    els.brushSizeVal.textContent = `${state.brushSizePct}%`;
  });

  const updateLumMask = () => {
    const layer = getActiveLayer();
    if (!layer || layer.kind !== 'luminance') return;
    const minL = Math.min(Number(els.lumMinSlider.value), Number(els.lumMaxSlider.value) - 5) / 100;
    const maxL = Math.max(Number(els.lumMaxSlider.value), minL * 100 + 5) / 100;
    layer.params = { minL, maxL, softness: 0.16 };
    layer.maskBytes = buildParametricMask('luminance', layer.params, state.proxyRgba, state.proxyW, state.proxyH, layer.maskWidth, layer.maskHeight);
    renderer.uploadMasks(state.layers, layer.maskWidth, layer.maskHeight);
    syncSlidersFromState();
    renderNow();
  };
  els.lumMinSlider.addEventListener('input', updateLumMask);
  els.lumMaxSlider.addEventListener('input', updateLumMask);

  els.btnGradRadial.addEventListener('click', () => {
    const layer = getActiveLayer();
    if (!layer || layer.kind !== 'gradient') return;
    layer.params.radial = !layer.params.radial;
    layer.params = layer.params.radial
      ? { x0: 0.5, y0: 0.5, x1: 0.85, y1: 0.5, radial: true }
      : { x0: 0.5, y0: 0.02, x1: 0.5, y1: 0.58, radial: false };
    layer.maskBytes = buildParametricMask('gradient', layer.params, state.proxyRgba, state.proxyW, state.proxyH, layer.maskWidth, layer.maskHeight);
    renderer.uploadMasks(state.layers, layer.maskWidth, layer.maskHeight);
    renderNow();
    pushHistory('Switch gradient shape');
  });

  // Canvas Brush & Split Interactions
  els.canvas.addEventListener('pointerdown', (e) => {
    if (state.brushMode) {
      els.canvas.setPointerCapture(e.pointerId);
      handleBrushPointer(e);
    }
  });
  els.canvas.addEventListener('pointermove', handleBrushPointer);
  els.canvas.addEventListener('pointerup', (e) => {
    if (state.brushMode) {
      pushHistory('Refine mask brush');
      try { els.canvas.releasePointerCapture(e.pointerId); } catch {}
    }
  });
  els.canvas.addEventListener('pointerleave', () => { els.brushCursor.hidden = true; });

  // Stage toolbar
  els.btnZoom.addEventListener('click', () => {
    state.zoom100 = !state.zoom100;
    els.canvasBox.classList.toggle('zoom-100', state.zoom100);
    els.btnZoom.textContent = state.zoom100 ? 'Zoom: 100%' : 'Zoom: Fit';
  });
  const setCompare = (active) => { state.compareHold = active; renderNow(); };
  els.btnCompare.addEventListener('pointerdown', () => setCompare(true));
  els.btnCompare.addEventListener('pointerup', () => setCompare(false));
  els.btnCompare.addEventListener('pointerleave', () => setCompare(false));
  els.btnCompare.addEventListener('pointercancel', () => setCompare(false));

  els.btnSplit.addEventListener('click', () => {
    state.splitActive = !state.splitActive;
    els.btnSplit.setAttribute('aria-pressed', state.splitActive ? 'true' : 'false');
    els.splitLine.hidden = !state.splitActive;
    els.splitBadgeLeft.hidden = !state.splitActive;
    els.splitBadgeRight.hidden = !state.splitActive;
    els.splitLine.style.left = `${state.splitPos * 100}%`;
    renderNow();
  });

  let draggingSplit = false;
  els.splitLine.addEventListener('pointerdown', (e) => {
    draggingSplit = true;
    els.splitLine.setPointerCapture(e.pointerId);
  });
  window.addEventListener('pointermove', (e) => {
    if (!draggingSplit) return;
    const rect = els.canvasBox.getBoundingClientRect();
    state.splitPos = Math.max(0.05, Math.min(0.95, (e.clientX - rect.left) / rect.width));
    els.splitLine.style.left = `${state.splitPos * 100}%`;
    renderNow();
  });
  window.addEventListener('pointerup', () => { draggingSplit = false; });

  els.btnMaskOverlay.addEventListener('click', () => {
    state.showMaskOverlay = !state.showMaskOverlay;
    els.btnMaskOverlay.setAttribute('aria-pressed', state.showMaskOverlay ? 'true' : 'false');
    renderNow();
  });

  els.btnScopesToggle.addEventListener('click', () => {
    state.showScopes = !state.showScopes;
    els.btnScopesToggle.setAttribute('aria-pressed', state.showScopes ? 'true' : 'false');
    els.scopesTray.hidden = !state.showScopes;
    els.stage.classList.toggle('has-scopes', state.showScopes);
    renderNow();
  });

  // Look Lab controls
  els.lookCameraProfile.addEventListener('change', () => {
    state.cameraProfile = els.lookCameraProfile.value;
    rebuildLookLutAndRender();
    pushHistory(`Profile: ${state.cameraProfile}`);
  });
  els.lookPreset.addEventListener('change', () => {
    state.lookPresetId = els.lookPreset.value;
    if (state.lookPresetId !== 'custom') els.lookMatchBadge.hidden = true;
    rebuildLookLutAndRender();
    pushHistory(`Look preset: ${state.lookPresetId}`);
  });
  els.lookOutSpace.addEventListener('change', () => {
    state.lookOutSpace = els.lookOutSpace.value;
    rebuildLookLutAndRender();
  });
  els.btnMatchRef.addEventListener('click', () => els.refInput.click());
  els.refInput.addEventListener('change', (e) => {
    if (e.target.files?.[0]) handleMatchReferencePhoto(e.target.files[0]);
    e.target.value = '';
  });
  els.btnLoadVideo.addEventListener('click', () => els.videoInput.click());
  els.videoInput.addEventListener('change', (e) => {
    if (e.target.files?.[0]) loadVideoClipFile(e.target.files[0]);
    e.target.value = '';
  });
  els.btnPlayVideo.addEventListener('click', () => {
    if (els.video.paused) els.video.play();
    else els.video.pause();
  });
  els.btnExportLut33.addEventListener('click', () => exportCubeLut(33));
  els.btnExportLut65.addEventListener('click', () => exportCubeLut(65));

  // AI download cancel
  els.btnAiCancel.addEventListener('click', () => { aiAbort?.abort(); });
  els.btnRawCancel.addEventListener('click', () => {
    rawAbort?.abort();
    els.rawNotice.hidden = true;
  });

  // Export modal
  els.btnExport.addEventListener('click', () => {
    els.exportDimsInfo.textContent = `Full output resolution: ${state.fullW} × ${state.fullH} px (${((state.fullW * state.fullH) / 1e6).toFixed(1)} MP)`;
    els.expSpace.value = matchMedia('(color-gamut: p3)').matches ? 'p3' : 'srgb';
    els.exportModal.hidden = false;
  });
  els.expFormat.addEventListener('change', () => {
    const f = els.expFormat.value;
    els.expQualityRow.hidden = (f === 'png' || f === 'tiff16');
  });
  els.expQuality.addEventListener('input', () => {
    els.expQualityVal.textContent = `${els.expQuality.value}%`;
  });
  els.btnExportCancel.addEventListener('click', () => {
    if (exportWorker) {
      exportWorker.postMessage({ type: 'cancel' });
      exportWorker.terminate();
      exportWorker = null;
    }
    els.exportModal.hidden = true;
    els.expProgressBox.hidden = true;
    els.btnExportGo.disabled = false;
  });
  els.btnExportGo.addEventListener('click', startFullResExport);

  // Quality & ARW DNG Help Modal
  const openRawHelp = () => {
    els.rawHelpBody.innerHTML = `
      <p><strong>Current state:</strong> ${els.qualityPillText.textContent}</p>
      <p><strong>Why Sony ARW may show Preview Quality:</strong> Newer cameras like the Sony a7R VI (<code>ILCE-7RM6</code>) use sensor compression that browser WebAssembly decoders may not support yet. Retouch Room immediately reads the embedded JPEG preview and EXIF directly from the TIFF container so you never wait.</p>
      <p><strong>Get Full 16-bit Quality in under a minute:</strong></p>
      <ol style="margin:0;padding-left:20px;">
        <li>Open the free <strong>Adobe DNG Converter</strong> on your Mac or PC.</li>
        <li>Select your ARW folder (leave Lossless or Uncompressed enabled) and click Convert.</li>
        <li>Drop the resulting <code>.dng</code> file here for full 16-bit linear decoding.</li>
      </ol>`;
    els.rawHelpModal.hidden = false;
  };
  els.qualityPill.addEventListener('click', openRawHelp);
  els.btnRawHelp.addEventListener('click', openRawHelp);
  els.btnRawHelpClose.addEventListener('click', () => { els.rawHelpModal.hidden = true; });

  // Walkthrough buttons
  els.btnTourSkip.addEventListener('click', closeTour);
  els.btnTourNext.addEventListener('click', () => {
    if (tourStep < TOUR_STEPS.length - 1) {
      tourStep++;
      renderTourStep();
    } else {
      closeTour();
    }
  });

  // Discoverable keyboard shortcuts (optional, never required)
  window.addEventListener('keydown', (e) => {
    const tag = e.target?.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
    if (e.code === 'Space' && state.loaded && !state.compareHold) {
      e.preventDefault();
      state.compareHold = true;
      renderNow();
    } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      if (e.shiftKey) redo();
      else undo();
    } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'y') {
      e.preventDefault();
      redo();
    } else if (e.key === '1' && state.loaded) {
      switchMode('retouch');
    } else if (e.key === '2' && state.loaded) {
      switchMode('look');
    }
  });
  window.addEventListener('keyup', (e) => {
    if (e.code === 'Space' && state.compareHold) {
      state.compareHold = false;
      renderNow();
    }
  });
}

init();
