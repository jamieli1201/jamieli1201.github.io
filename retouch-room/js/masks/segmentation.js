/**
 * Selective Masking Engine:
 * - Locally vendored ONNX Runtime Web + MODNet (Apache-2.0) for instant offline subject matting
 * - Optional Hugging Face models (Depth-Anything-V2-Small & ORMBG, Apache-2.0) with progress & Cache API
 * - High-accuracy Multi-Cue Computer Vision Fallbacks + O(N) Fast Guided Image Filter
 * - Interactive Gradient, Brightness Range (Luminosity), and Brush Refinement
 */
import { srgbToLinear, linearSrgbToOklab } from '../engine/color.js';

export const REMOTE_MODELS = {
  depth: {
    id: 'depth',
    name: 'Depth Anything V2 Small (Q4F16)',
    purpose: 'Upgrades Sky, Foreground & Ground masks using monocular depth estimation',
    sizeLabel: '19.1 MB',
    license: 'Apache-2.0',
    url: 'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_q4f16.onnx',
    verified: true,
  },
  ormbg: {
    id: 'ormbg',
    name: 'ORMBG General Subject (Uint8)',
    purpose: 'Upgrades Subject mask for non-portrait objects, monuments, animals & peaks',
    sizeLabel: '44.3 MB',
    license: 'Apache-2.0',
    url: 'https://huggingface.co/onnx-community/ormbg-ONNX/resolve/main/onnx/model_uint8.onnx',
    verified: true,
  },
};

export const LOCAL_MODELS = {
  modnet: {
    id: 'modnet',
    name: 'MODNet Portrait Subject (Uint8)',
    purpose: 'Vendored locally for instant offline portrait & figure matting',
    sizeLabel: '6.6 MB',
    license: 'Apache-2.0',
    url: './vendor/models/modnet_uint8.onnx',
    verified: true,
  },
};

const MODEL_CACHE_NAME = 'retouch-room-models-v1';

// --- Fast O(N) Box Filter & Guided Filter (He, Sun, Tang 2013) ---
function boxFilter(src, w, h, r) {
  const dst = new Float32Array(w * h);
  const tmp = new Float32Array(w * h);
  // Horizontal pass
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = 0;
    const win0 = Math.min(w - 1, r);
    for (let x = 0; x <= win0; x++) sum += src[row + x];
    for (let x = 0; x < w; x++) {
      const left = Math.max(0, x - r);
      const right = Math.min(w - 1, x + r);
      tmp[row + x] = sum / (right - left + 1);
      const nextAdd = x + r + 1;
      const oldSub = x - r;
      if (nextAdd < w) sum += src[row + nextAdd];
      if (oldSub >= 0) sum -= src[row + oldSub];
    }
  }
  // Vertical pass
  for (let x = 0; x < w; x++) {
    let sum = 0;
    const win0 = Math.min(h - 1, r);
    for (let y = 0; y <= win0; y++) sum += tmp[y * w + x];
    for (let y = 0; y < h; y++) {
      const top = Math.max(0, y - r);
      const bot = Math.min(h - 1, y + r);
      dst[y * w + x] = sum / (bot - top + 1);
      const nextAdd = y + r + 1;
      const oldSub = y - r;
      if (nextAdd < h) sum += tmp[nextAdd * w + x];
      if (oldSub >= 0) sum -= tmp[oldSub * w + x];
    }
  }
  return dst;
}

/**
 * Edge-preserving Guided Filter: aligns coarse probability map p [0..1] to RGB guide rgba.
 */
export function fastGuidedFilter(guideRgba, w, h, p, radius = 6, eps = 0.008) {
  const n = w * h;
  const I = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const k = i * 4;
    I[i] = (0.299 * guideRgba[k] + 0.587 * guideRgba[k + 1] + 0.114 * guideRgba[k + 2]) / 255;
  }
  const meanI = boxFilter(I, w, h, radius);
  const meanP = boxFilter(p, w, h, radius);
  const II = new Float32Array(n);
  const IP = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    II[i] = I[i] * I[i];
    IP[i] = I[i] * p[i];
  }
  const corrI = boxFilter(II, w, h, radius);
  const corrIP = boxFilter(IP, w, h, radius);

  const a = new Float32Array(n);
  const b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const varI = Math.max(0, corrI[i] - meanI[i] * meanI[i]);
    const covIP = corrIP[i] - meanI[i] * meanP[i];
    a[i] = covIP / (varI + eps);
    b[i] = meanP[i] - a[i] * meanI[i];
  }
  const meanA = boxFilter(a, w, h, radius);
  const meanB = boxFilter(b, w, h, radius);
  const q = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    q[i] = Math.max(0, Math.min(1, meanA[i] * I[i] + meanB[i]));
  }
  return q;
}

function downsampleRgba(rgba, srcW, srcH, dstW, dstH) {
  const out = new Uint8ClampedArray(dstW * dstH * 4);
  for (let y = 0; y < dstH; y++) {
    const sy = Math.min(srcH - 1, Math.floor(((y + 0.5) / dstH) * srcH));
    for (let x = 0; x < dstW; x++) {
      const sx = Math.min(srcW - 1, Math.floor(((x + 0.5) / dstW) * srcW));
      const si = (sy * srcW + sx) * 4;
      const di = (y * dstW + x) * 4;
      out[di] = rgba[si]; out[di + 1] = rgba[si + 1]; out[di + 2] = rgba[si + 2]; out[di + 3] = 255;
    }
  }
  return out;
}

function bilinearFloat(src, sw, sh, dw, dh) {
  const out = new Float32Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    const fy = (y / Math.max(1, dh - 1)) * (sh - 1);
    const y0 = Math.floor(fy), y1 = Math.min(sh - 1, y0 + 1), dy = fy - y0;
    for (let x = 0; x < dw; x++) {
      const fx = (x / Math.max(1, dw - 1)) * (sw - 1);
      const x0 = Math.floor(fx), x1 = Math.min(sw - 1, x0 + 1), dx = fx - x0;
      const v00 = src[y0 * sw + x0], v10 = src[y0 * sw + x1];
      const v01 = src[y1 * sw + x0], v11 = src[y1 * sw + x1];
      out[y * dw + x] = (v00 * (1 - dx) + v10 * dx) * (1 - dy) + (v01 * (1 - dx) + v11 * dx) * dy;
    }
  }
  return out;
}

function floatToMaskBytes(arr, power = 1.0) {
  const out = new Uint8Array(arr.length);
  for (let i = 0; i < arr.length; i++) {
    let v = Math.max(0, Math.min(1, arr[i]));
    if (power !== 1.0) v = Math.pow(v, power);
    out[i] = Math.round(v * 255);
  }
  return out;
}

/**
 * Multi-cue Sky segmentation using top-border cost propagation + smoothness + chromaticity.
 */
function solveSkyFallback(guide, w, h, depthMap = null) {
  const n = w * h;
  const edge = new Float32Array(n);
  const luma = new Float32Array(n);
  const skyLike = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const k = i * 4;
    const r = guide[k] / 255, g = guide[k + 1] / 255, b = guide[k + 2] / 255;
    luma[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    // Blue/cyan sky, sunset amber/violet sky, or bright neutral overcast sky
    const blueSky = Math.max(0, Math.min(1, (b - r * 0.72) * 3.2 + 0.25));
    const brightCloud = Math.max(0, Math.min(1, (luma[i] - 0.55) * 2.4)) * (1 - Math.min(1, Math.max(Math.abs(r - g), Math.abs(g - b)) * 3.5));
    const duskGlow = Math.max(0, Math.min(1, (r - b * 0.65) * 1.4)) * (1 - Math.min(1, Math.abs(g - r * 0.65) * 3));
    const nightSky = Math.max(0, Math.min(1, (0.28 - luma[i]) * 3.5)) * (b >= r * 0.9 ? 0.7 : 0.35);
    skyLike[i] = Math.max(blueSky, brightCloud, duskGlow * 0.7, nightSky);
  }

  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const gx = luma[i + 1] - luma[i - 1];
      const gy = luma[i + w] - luma[i - w];
      edge[i] = Math.hypot(gx, gy);
    }
  }

  // Top-down minimum barrier propagation (multi-pass relaxation from top border y=0)
  const cost = new Float32Array(n).fill(1e6);
  for (let x = 0; x < w; x++) {
    cost[x] = Math.max(0, 0.35 - skyLike[x]) * 0.6 + Math.max(0, edge[x] - 0.04) * 4.0;
  }
  const stepCost = (to, from) => {
    const colDiff = (
      Math.abs(guide[to * 4] - guide[from * 4]) +
      Math.abs(guide[to * 4 + 1] - guide[from * 4 + 1]) +
      Math.abs(guide[to * 4 + 2] - guide[from * 4 + 2])
    ) / (3 * 255);
    const vFrac = Math.floor(to / w) / h;
    const depthPen = depthMap ? Math.max(0, depthMap[to] - 0.34) * 3.5 : 0;
    const edgeBarrier = Math.max(0, edge[to] - 0.042) * 14.0;
    const colBarrier = Math.max(0, colDiff - 0.04) * 10.0;
    const colorPenalty = Math.max(0, 0.34 - skyLike[to]) * 0.95;
    const lowerPen = Math.max(0, vFrac - 0.62) * 1.4;
    return 0.0015 + edgeBarrier + colBarrier + colorPenalty + lowerPen + depthPen;
  };

  for (let pass = 0; pass < 4; pass++) {
    for (let y = 1; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        let best = cost[i];
        const up = cost[i - w] + stepCost(i, i - w);
        if (up < best) best = up;
        if (x > 0) {
          const left = cost[i - 1] + stepCost(i, i - 1);
          if (left < best) best = left;
        }
        cost[i] = best;
      }
      for (let x = w - 2; x >= 0; x--) {
        const i = y * w + x;
        const right = cost[i + 1] + stepCost(i, i + 1);
        if (right < cost[i]) cost[i] = right;
      }
    }
    // Upward relaxation pass clears pockets behind peaks
    for (let y = h - 2; y >= 0; y--) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        const dn = cost[i + w] + stepCost(i, i + w);
        if (dn < cost[i]) cost[i] = dn;
      }
    }
  }

  const rawProb = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let p = Math.exp(-Math.pow(cost[i] / 0.65, 2.4));
    if (depthMap) {
      const farScore = Math.max(0, Math.min(1, (0.36 - depthMap[i]) / 0.22));
      p = p * 0.65 + farScore * p * 0.35;
    }
    rawProb[i] = p;
  }
  return fastGuidedFilter(guide, w, h, rawProb, 2, 0.0012);
}

/**
 * Multi-cue Foreground / Near-Plane solver.
 */
function solveForegroundFallback(guide, w, h, skyProb, depthMap = null) {
  const n = w * h;
  const raw = new Float32Array(n);
  if (depthMap) {
    // Adaptive 68th percentile of depth -> closest near-plane objects
    const sorted = Float32Array.from(depthMap).sort();
    const thresh = sorted[Math.floor(sorted.length * 0.66)] || 0.5;
    for (let i = 0; i < n; i++) {
      const yNorm = Math.floor(i / w) / h;
      const d = 1 / (1 + Math.exp(-(depthMap[i] - thresh) * 14));
      raw[i] = Math.max(0, d * (1 - skyProb[i]) * (0.4 + 0.6 * Math.min(1, yNorm * 1.25)));
    }
    return fastGuidedFilter(guide, w, h, raw, 6, 0.008);
  }

  // Non-ML fallback: combine high-frequency focus energy + lower-frame spatial prior + non-sky
  const luma = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const k = i * 4;
    luma[i] = (0.299 * guide[k] + 0.587 * guide[k + 1] + 0.114 * guide[k + 2]) / 255;
  }
  const detail = new Float32Array(n);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const lap = Math.abs(4 * luma[i] - luma[i - 1] - luma[i + 1] - luma[i - w] - luma[i + w]);
      detail[i] = Math.min(1, lap * 8);
    }
  }
  const smoothDetail = boxFilter(detail, w, h, 8);
  for (let y = 0; y < h; y++) {
    const v = y / h;
    const spatial = Math.max(0, Math.min(1, (v - 0.42) / 0.45));
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const nonSky = Math.max(0, 1 - skyProb[i] * 1.4);
      raw[i] = Math.max(0, Math.min(1, (spatial * 0.72 + smoothDetail[i] * 0.38) * nonSky));
    }
  }
  return fastGuidedFilter(guide, w, h, raw, 7, 0.009);
}

/**
 * Multi-cue Ground plane solver (bottom-seeded terrain continuity excluding sky & central subject).
 */
function solveGroundFallback(guide, w, h, skyProb, subjProb, depthMap = null) {
  const n = w * h;
  // Estimate typical bottom-row ground Oklab signature
  let sumL = 0, sumA = 0, sumB = 0, cnt = 0;
  const startY = Math.floor(h * 0.86);
  const labL = new Float32Array(n), labA = new Float32Array(n), labB = new Float32Array(n);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const k = i * 4;
      const [L, a, b] = linearSrgbToOklab(srgbToLinear(guide[k] / 255), srgbToLinear(guide[k + 1] / 255), srgbToLinear(guide[k + 2] / 255));
      labL[i] = L; labA[i] = a; labB[i] = b;
      if (y >= startY && x > w * 0.25 && x < w * 0.75 && subjProb[i] < 0.35) {
        sumL += L; sumA += a; sumB += b; cnt++;
      }
    }
  }
  const refL = cnt ? sumL / cnt : 0.4, refA = cnt ? sumA / cnt : 0, refB = cnt ? sumB / cnt : 0;

  const raw = new Float32Array(n);
  for (let y = 0; y < h; y++) {
    const v = y / h;
    const vertPrior = Math.max(0, Math.min(1, (v - 0.56) / 0.22));
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const dCol = Math.hypot((labL[i] - refL) * 0.85, (labA[i] - refA) * 2.8, (labB[i] - refB) * 2.8);
      const colSim = Math.exp(-dCol * dCol * 2.2);
      const dBoost = depthMap ? (0.65 + 0.35 * Math.min(1, depthMap[i] * 1.4)) : 1.0;
      const nonSkyNonSubj = Math.max(0, 1 - skyProb[i] * 1.3) * Math.max(0.1, 1 - subjProb[i] * 0.88);
      raw[i] = Math.max(0, Math.min(1, vertPrior * (0.48 + 0.52 * colSim) * dBoost * nonSkyNonSubj));
    }
  }
  return fastGuidedFilter(guide, w, h, raw, 6, 0.008);
}

/**
 * Multi-cue Salient Subject Fallback (Lab border-contrast + spatial focus + optional Depth).
 * Works cleanly for travelers, monuments, peaks, animals even without ORMBG downloaded.
 */
function solveSubjectFallback(guide, w, h, skyProb, modnetProb = null, depthMap = null) {
  const n = w * h;
  const labL = new Float32Array(n), labA = new Float32Array(n), labB = new Float32Array(n);
  let borderL = 0, borderA = 0, borderB = 0, bCnt = 0;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const k = i * 4;
      const [L, a, b] = linearSrgbToOklab(srgbToLinear(guide[k] / 255), srgbToLinear(guide[k + 1] / 255), srgbToLinear(guide[k + 2] / 255));
      labL[i] = L; labA[i] = a; labB[i] = b;
      const onEdge = x < w * 0.1 || x > w * 0.9 || y < h * 0.1 || y > h * 0.9;
      if (onEdge) { borderL += L; borderA += a; borderB += b; bCnt++; }
    }
  }
  const mL = borderL / Math.max(1, bCnt);
  const mA = borderA / Math.max(1, bCnt);
  const mB = borderB / Math.max(1, bCnt);

  // Also sample lower-band median color to distinguish subject standing on ground/rocks
  let gL = 0, gA = 0, gB = 0, gCnt = 0;
  for (let y = Math.floor(h * 0.72); y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (x > w * 0.35 && x < w * 0.65) continue;
      const i = y * w + x;
      gL += labL[i]; gA += labA[i]; gB += labB[i]; gCnt++;
    }
  }
  gL /= Math.max(1, gCnt); gA /= Math.max(1, gCnt); gB /= Math.max(1, gCnt);

  const sal = new Float32Array(n);
  let maxSal = 1e-5;
  for (let y = 0; y < h; y++) {
    const dy = (y / h - 0.56) / 0.38;
    for (let x = 0; x < w; x++) {
      const dx = (x / w - 0.5) / 0.36;
      const i = y * w + x;
      const centerW = Math.exp(-0.5 * (dx * dx + dy * dy));
      const dEdge = Math.hypot((labL[i] - mL) * 0.7, (labA[i] - mA) * 3.5, (labB[i] - mB) * 3.5);
      const dGnd = Math.hypot((labL[i] - gL) * 0.7, (labA[i] - gA) * 3.2, (labB[i] - gB) * 3.2);
      const chroma = Math.hypot(labA[i], labB[i]);
      const dBoost = depthMap ? (0.55 + 0.9 * depthMap[i]) : 1.0;
      const score = Math.min(dEdge, dGnd * 1.15) * (0.45 + 0.55 * centerW) * (1 + chroma * 3.5) * dBoost * (1 - skyProb[i] * 0.95);
      sal[i] = score;
      if (score > maxSal) maxSal = score;
    }
  }

  // Normalize & threshold softly
  const raw = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const sNorm = sal[i] / maxSal;
    const salProb = 1 / (1 + Math.exp(-(sNorm - 0.34) * 10));
    if (modnetProb) {
      // Check if MODNet found a coherent portrait foreground (>2.5% pixels confident)
      raw[i] = Math.max(modnetProb[i], salProb * 0.92);
    } else {
      raw[i] = salProb;
    }
  }
  return fastGuidedFilter(guide, w, h, raw, 5, 0.006);
}

/**
 * Generate analytical Gradient or Brightness Range mask at mask dimensions (mW x mH).
 */
export function buildParametricMask(type, params, proxyRgba, proxyW, proxyH, mW = 384, mH = 256) {
  const out = new Uint8Array(mW * mH);
  if (type === 'gradient') {
    const { x0 = 0.5, y0 = 0.05, x1 = 0.5, y1 = 0.65, radial = false } = params || {};
    const vx = x1 - x0, vy = y1 - y0;
    const lenSq = Math.max(1e-5, vx * vx + vy * vy);
    const rad = Math.sqrt(lenSq);
    for (let y = 0; y < mH; y++) {
      const ny = y / Math.max(1, mH - 1);
      for (let x = 0; x < mW; x++) {
        const nx = x / Math.max(1, mW - 1);
        let t;
        if (radial) {
          const d = Math.hypot(nx - x0, ny - y0) / Math.max(0.02, rad);
          t = Math.max(0, Math.min(1, 1 - d));
        } else {
          const proj = ((nx - x0) * vx + (ny - y0) * vy) / lenSq;
          t = Math.max(0, Math.min(1, 1 - proj));
        }
        const smooth = t * t * (3 - 2 * t);
        out[y * mW + x] = Math.round(smooth * 255);
      }
    }
    return out;
  }

  if (type === 'luminance') {
    const { minL = 0.55, maxL = 1.0, softness = 0.15 } = params || {};
    const sm = Math.max(0.02, softness);
    const small = downsampleRgba(proxyRgba, proxyW, proxyH, mW, mH);
    const p = new Float32Array(mW * mH);
    for (let i = 0; i < mW * mH; i++) {
      const k = i * 4;
      const r = srgbToLinear(small[k] / 255);
      const g = srgbToLinear(small[k + 1] / 255);
      const b = srgbToLinear(small[k + 2] / 255);
      // Perceptual sqrt luminance matches user intuition of "brightness"
      const L = Math.pow(Math.max(0, 0.2126 * r + 0.7152 * g + 0.0722 * b), 1 / 2.2);
      const up = 1 / (1 + Math.exp(-(L - minL) / (sm * 0.35)));
      const dn = 1 / (1 + Math.exp(-(maxL - L) / (sm * 0.35)));
      p[i] = up * dn;
    }
    const refined = fastGuidedFilter(small, mW, mH, p, 4, 0.005);
    return floatToMaskBytes(refined);
  }

  return out;
}

/**
 * Paint a soft-edge circular brush dab onto an existing Uint8Array mask buffer.
 */
export function paintMaskStroke(maskBytes, mW, mH, u, v, radiusNorm = 0.06, mode = 'add', opacity = 0.85, softness = 0.55) {
  const cx = u * (mW - 1);
  const cy = v * (mH - 1);
  const rad = Math.max(2, radiusNorm * Math.max(mW, mH));
  const xMin = Math.max(0, Math.floor(cx - rad));
  const xMax = Math.min(mW - 1, Math.ceil(cx + rad));
  const yMin = Math.max(0, Math.floor(cy - rad));
  const yMax = Math.min(mH - 1, Math.ceil(cy + rad));
  const inner = 1 - Math.max(0.05, Math.min(0.95, softness));

  for (let y = yMin; y <= yMax; y++) {
    for (let x = xMin; x <= xMax; x++) {
      const d = Math.hypot(x - cx, y - cy) / rad;
      if (d >= 1) continue;
      const t = d <= inner ? 1 : (1 - d) / (1 - inner);
      const falloff = t * t * (3 - 2 * t) * opacity;
      const idx = y * mW + x;
      const cur = maskBytes[idx] / 255;
      const next = mode === 'erase' ? cur * (1 - falloff) : cur + (1 - cur) * falloff;
      maskBytes[idx] = Math.round(Math.max(0, Math.min(1, next)) * 255);
    }
  }
}

/**
 * Stateful ML + Fallback Segmentation Manager.
 */
export class SegmentationEngine {
  constructor() {
    this.ort = null;
    this.sessions = new Map(); // id -> InferenceSession
    this.cachedDepth = null;   // { key, w, h, data }
    this.cachedModnet = null;  // { key, w, h, data }
    this.cachedOrmbg = null;   // { key, w, h, data }
    this.execProvider = 'wasm';
  }

  async ensureOrt() {
    if (this.ort) return this.ort;
    const ort = await import('../../vendor/ort/ort.webgpu.min.mjs');
    ort.env.wasm.wasmPaths = new URL('../../vendor/ort/', import.meta.url).href;
    ort.env.wasm.numThreads = 1; // COOP/COEP-free compatibility on GitHub Pages
    ort.env.wasm.simd = true;
    this.ort = ort;
    // Detect WebGPU adapter availability cleanly
    if (navigator.gpu) {
      const ad = await navigator.gpu.requestAdapter().catch(() => null);
      if (ad) this.execProvider = 'webgpu';
    }
    return ort;
  }

  async isModelCached(id) {
    if (LOCAL_MODELS[id]) return true;
    if (!('caches' in self)) return false;
    const cache = await caches.open(MODEL_CACHE_NAME);
    const meta = REMOTE_MODELS[id];
    if (!meta) return false;
    return Boolean(await cache.match(meta.url));
  }

  /**
   * Fetch & cache a model with real byte-level progress and AbortSignal support.
   */
  async ensureModelBytes(id, onProgress = null, signal = null) {
    if (LOCAL_MODELS[id]) {
      const res = await fetch(LOCAL_MODELS[id].url, { signal });
      if (!res.ok) throw new Error(`Failed loading local model ${id}`);
      return new Uint8Array(await res.arrayBuffer());
    }
    const meta = REMOTE_MODELS[id];
    if (!meta) throw new Error(`Unknown model ${id}`);

    const cache = 'caches' in self ? await caches.open(MODEL_CACHE_NAME) : null;
    if (cache) {
      const hit = await cache.match(meta.url);
      if (hit) {
        onProgress?.({ id, pct: 100, cached: true });
        return new Uint8Array(await hit.arrayBuffer());
      }
    }

    const resp = await fetch(meta.url, { signal });
    if (!resp.ok) throw new Error(`Download failed (${resp.status}) for ${meta.name}`);
    const total = Number(resp.headers.get('content-length')) || 0;
    const reader = resp.body.getReader();
    const chunks = [];
    let received = 0;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      if (total > 0) {
        onProgress?.({ id, pct: Math.min(99, Math.round((received / total) * 100)), received, total });
      } else {
        onProgress?.({ id, pct: 50, received, total: 0 });
      }
    }

    const full = new Uint8Array(received);
    let off = 0;
    for (const c of chunks) { full.set(c, off); off += c.byteLength; }

    if (cache) {
      await cache.put(meta.url, new Response(full, { headers: { 'Content-Type': 'application/octet-stream' } }));
    }
    onProgress?.({ id, pct: 100, received, total: received });
    return full;
  }

  async _getSession(id, onProgress = null, signal = null) {
    if (this.sessions.has(id)) return this.sessions.get(id);
    const ort = await this.ensureOrt();
    const bytes = await this.ensureModelBytes(id, onProgress, signal);
    const eps = this.execProvider === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'];
    let sess;
    try {
      sess = await ort.InferenceSession.create(bytes, { executionProviders: eps });
    } catch {
      sess = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
    }
    this.sessions.set(id, sess);
    return sess;
  }

  _imageToNchwTensor(rgba, w, h, targetW, targetH, mean = [0.5, 0.5, 0.5], std = [0.5, 0.5, 0.5]) {
    const small = downsampleRgba(rgba, w, h, targetW, targetH);
    const data = new Float32Array(3 * targetW * targetH);
    const plane = targetW * targetH;
    for (let i = 0; i < plane; i++) {
      const k = i * 4;
      data[i] = (small[k] / 255 - mean[0]) / std[0];
      data[plane + i] = (small[k + 1] / 255 - mean[1]) / std[1];
      data[plane * 2 + i] = (small[k + 2] / 255 - mean[2]) / std[2];
    }
    return new this.ort.Tensor('float32', data, [1, 3, targetH, targetW]);
  }

  async runModnet(imageKey, rgba, w, h, onProgress = null) {
    if (this.cachedModnet?.key === imageKey) return this.cachedModnet;
    try {
      const sess = await this._getSession('modnet', onProgress);
      const sz = 512;
      const tensor = this._imageToNchwTensor(rgba, w, h, sz, sz, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
      const out = await sess.run({ [sess.inputNames[0]]: tensor });
      const raw = out[sess.outputNames[0]].data;
      const res = { key: imageKey, w: sz, h: sz, data: Float32Array.from(raw) };
      this.cachedModnet = res;
      return res;
    } catch {
      return null;
    }
  }

  async runDepth(imageKey, rgba, w, h, onProgress = null, signal = null) {
    if (this.cachedDepth?.key === imageKey) return this.cachedDepth;
    const sess = await this._getSession('depth', onProgress, signal);
    const sz = 518;
    const tensor = this._imageToNchwTensor(rgba, w, h, sz, sz, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
    const out = await sess.run({ [sess.inputNames[0]]: tensor });
    const raw = out[sess.outputNames[0]].data;
    let mn = Infinity, mx = -Infinity;
    for (let i = 0; i < raw.length; i++) {
      if (raw[i] < mn) mn = raw[i];
      if (raw[i] > mx) mx = raw[i];
    }
    const norm = new Float32Array(raw.length);
    const rng = Math.max(1e-6, mx - mn);
    for (let i = 0; i < raw.length; i++) norm[i] = (raw[i] - mn) / rng;
    const res = { key: imageKey, w: sz, h: sz, data: norm };
    this.cachedDepth = res;
    return res;
  }

  async runOrmbg(imageKey, rgba, w, h, onProgress = null, signal = null) {
    if (this.cachedOrmbg?.key === imageKey) return this.cachedOrmbg;
    const sess = await this._getSession('ormbg', onProgress, signal);
    const sz = 1024;
    const tensor = this._imageToNchwTensor(rgba, w, h, sz, sz, [0, 0, 0], [1, 1, 1]);
    const out = await sess.run({ [sess.inputNames[0]]: tensor });
    const raw = out[sess.outputNames[0]].data;
    const norm = new Float32Array(sz * sz);
    for (let i = 0; i < norm.length; i++) norm[i] = Math.max(0, Math.min(1, raw[i]));
    const res = { key: imageKey, w: sz, h: sz, data: norm };
    this.cachedOrmbg = res;
    return res;
  }

  /**
   * Compute a selective mask at mask resolution (384x256 default aspect-preserved).
   * Returns { maskBytes, maskWidth, maskHeight, engineUsed }.
   */
  async computeMask(kind, imageKey, proxyRgba, proxyW, proxyH, { useRemoteMl = false, onProgress = null, signal = null } = {}) {
    const mW = 384;
    const mH = Math.max(192, Math.round((proxyH / proxyW) * mW));
    const guide = downsampleRgba(proxyRgba, proxyW, proxyH, mW, mH);

    // Parametric masks are instant & analytical
    if (kind === 'gradient' || kind === 'luminance') {
      return {
        maskBytes: buildParametricMask(kind, kind === 'gradient' ? { x0: 0.5, y0: 0.02, x1: 0.5, y1: 0.58 } : { minL: 0.55, maxL: 1.0, softness: 0.16 }, proxyRgba, proxyW, proxyH, mW, mH),
        maskWidth: mW,
        maskHeight: mH,
        engineUsed: 'analytical',
      };
    }

    // Use cached depth if already downloaded (or download if explicitly requested)
    let depthGrid = null;
    let usedDepth = false;
    if (this.cachedDepth?.key === imageKey) {
      depthGrid = bilinearFloat(this.cachedDepth.data, this.cachedDepth.w, this.cachedDepth.h, mW, mH);
      usedDepth = true;
    } else if (kind !== 'subject' && (this.sessions.has('depth') || useRemoteMl || await this.isModelCached('depth'))) {
      try {
        const d = await this.runDepth(imageKey, proxyRgba, proxyW, proxyH, onProgress, signal);
        depthGrid = bilinearFloat(d.data, d.w, d.h, mW, mH);
        usedDepth = true;
      } catch {
        // Fallback gracefully if offline or aborted
      }
    }

    if (kind === 'sky') {
      const sky = solveSkyFallback(guide, mW, mH, depthGrid);
      return {
        maskBytes: floatToMaskBytes(sky),
        maskWidth: mW,
        maskHeight: mH,
        engineUsed: usedDepth ? 'ML Depth-Anything-V2 + Horizon Guided Filter' : 'Horizon Connectivity + Guided Filter',
      };
    }

    if (kind === 'subject') {
      if (this.sessions.has('ormbg') || useRemoteMl || await this.isModelCached('ormbg')) {
        try {
          const orm = await this.runOrmbg(imageKey, proxyRgba, proxyW, proxyH, onProgress, signal);
          const down = bilinearFloat(orm.data, orm.w, orm.h, mW, mH);
          const ref = fastGuidedFilter(guide, mW, mH, down, 4, 0.005);
          return {
            maskBytes: floatToMaskBytes(ref),
            maskWidth: mW,
            maskHeight: mH,
            engineUsed: 'ML ORMBG + Guided Filter',
          };
        } catch {
          // fallback below
        }
      }

      // Run vendored MODNet locally (works 100% offline!) + Salient Object Fallback
      const sky = solveSkyFallback(guide, mW, mH, depthGrid);
      const mod = await this.runModnet(imageKey, proxyRgba, proxyW, proxyH, onProgress);
      let modGrid = null;
      let modConfident = false;
      if (mod) {
        modGrid = bilinearFloat(mod.data, mod.w, mod.h, mW, mH);
        let hits = 0;
        for (let i = 0; i < modGrid.length; i++) if (modGrid[i] > 0.65) hits++;
        // Check that MODNet produced a localized matte rather than blank or full-frame noise
        const frac = hits / modGrid.length;
        modConfident = frac > 0.015 && frac < 0.72;
      }
      const subj = solveSubjectFallback(guide, mW, mH, sky, modConfident ? modGrid : null, depthGrid);
      return {
        maskBytes: floatToMaskBytes(subj),
        maskWidth: mW,
        maskHeight: mH,
        engineUsed: modConfident ? 'ML MODNet + Saliency Guided Filter' : 'Lab Saliency + Guided Filter',
      };
    }

    if (kind === 'foreground') {
      const sky = solveSkyFallback(guide, mW, mH, depthGrid);
      const fg = solveForegroundFallback(guide, mW, mH, sky, depthGrid);
      return {
        maskBytes: floatToMaskBytes(fg),
        maskWidth: mW,
        maskHeight: mH,
        engineUsed: usedDepth ? 'ML Depth-Anything-V2 Near-Plane' : 'Spatial Focus + Guided Filter',
      };
    }

    if (kind === 'ground') {
      const sky = solveSkyFallback(guide, mW, mH, depthGrid);
      const subj = solveSubjectFallback(guide, mW, mH, sky, null, depthGrid);
      const gnd = solveGroundFallback(guide, mW, mH, sky, subj, depthGrid);
      return {
        maskBytes: floatToMaskBytes(gnd),
        maskWidth: mW,
        maskHeight: mH,
        engineUsed: usedDepth ? 'ML Depth-Anything-V2 + Terrain Solver' : 'Bottom-Plane Terrain + Guided Filter',
      };
    }

    throw new Error(`Unknown mask kind: ${kind}`);
  }
}
