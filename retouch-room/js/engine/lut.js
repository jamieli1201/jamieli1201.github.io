/**
 * Look Lab 3D LUT generator, Optimal-Transport Oklab color matcher,
 * and DaVinci Resolve .cube exporter/parser.
 */
import {
  srgbToLinear,
  linearToSrgb,
  slog3ToLinear,
  scinetoneToLinearApprox,
  mat3MulVec,
  REC2020_FROM_SRGB,
  REC2020_FROM_SGAMUT3_CINE,
  SRGB_FROM_REC2020,
  P3_FROM_REC2020,
  linearRec2020ToOklab,
  oklabToLinearRec2020,
  linearSrgbToOklab,
  linearSrgbToLab,
  deltaE2000,
  softHighlightRolloff,
  gamutCompress,
} from './color.js';

export const BUILTIN_LOOKS = [
  {
    id: 'none',
    name: 'Natural (Neutral)',
    description: 'Clean Rec.709 / P3 balanced baseline.',
    contrast: 0,
    splitWarmth: 0,
    vibrance: 0,
    shadowLift: 0,
    highlightKnee: null, // auto: no roll-off for display-referred input (identity), shoulder for log input
    match: null,
  },
  {
    id: 'tibet-alpine',
    name: 'Tibet Crisp Alpine',
    description: 'Deep cobalt skies, clean neutral snow, crisp warm stone.',
    contrast: 18,
    splitWarmth: 16,
    vibrance: 16,
    shadowLift: 6,
    highlightKnee: 0.78,
    match: {
      lCurveIn: [0, 0.25, 0.52, 0.78, 1.0],
      lCurveOut: [0.02, 0.27, 0.54, 0.80, 0.99],
      abMeanSrc: [0, 0],
      abMeanRef: [0.004, 0.003],
      abMat: [1.06, 0.02, -0.02, 1.08],
    },
  },
  {
    id: 'film-warm',
    name: 'Warm Documentary 2383',
    description: 'Classic cinema print contrast with warm highlights and deep cool shadows.',
    contrast: 24,
    splitWarmth: 28,
    vibrance: 10,
    shadowLift: 4,
    highlightKnee: 0.84,
    match: {
      lCurveIn: [0, 0.2, 0.5, 0.8, 1.0],
      lCurveOut: [0.015, 0.19, 0.51, 0.82, 0.97],
      abMeanSrc: [0, 0],
      abMeanRef: [0.006, 0.012],
      abMat: [1.04, 0.04, -0.02, 1.05],
    },
  },
  {
    id: 'night-clean',
    name: 'Night Sky Clean',
    description: 'Neutralizes warm skyglow while keeping milky-way star color rich.',
    contrast: 14,
    splitWarmth: -22,
    vibrance: 20,
    shadowLift: 8,
    highlightKnee: 0.7,
    match: {
      lCurveIn: [0, 0.2, 0.5, 0.85, 1.0],
      lCurveOut: [0.01, 0.23, 0.52, 0.86, 0.99],
      abMeanSrc: [0, 0],
      abMeanRef: [-0.004, -0.014],
      abMat: [1.05, 0, 0, 1.10],
    },
  },
];

/**
 * Sample up to maxSamples evenly across an RGBA Uint8ClampedArray or Float32Array.
 */
export function extractColorSamples(rgba, width, height, isLinearFloat = false, maxSamples = 2048) {
  const total = width * height;
  const step = Math.max(1, Math.floor(total / maxSamples));
  const out = [];
  for (let i = 0; i < total; i += step) {
    const p = i * 4;
    let r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
    if (!isLinearFloat) {
      r = srgbToLinear(r / 255);
      g = srgbToLinear(g / 255);
      b = srgbToLinear(b / 255);
    }
    out.push([r, g, b]);
  }
  return out;
}

/**
 * Compute smooth Oklab Optimal Transport color match between source and reference RGB samples.
 * Returns { lCurveIn, lCurveOut, abMeanSrc, abMeanRef, abMat }.
 */
export function computeLookMatchParams(srcSamplesLinearSrgb, refSamplesLinearSrgb) {
  const toOk = (samples) => samples.map(([r, g, b]) => linearSrgbToOklab(r, g, b));
  const sOk = toOk(srcSamplesLinearSrgb);
  const rOk = toOk(refSamplesLinearSrgb);

  // 1. Monotonic quantile curve for Oklab L (13 quantiles + endpoints)
  const sL = sOk.map((x) => x[0]).sort((a, b) => a - b);
  const rL = rOk.map((x) => x[0]).sort((a, b) => a - b);
  const qLevels = [0.01, 0.03, 0.08, 0.15, 0.25, 0.38, 0.50, 0.62, 0.75, 0.85, 0.92, 0.97, 0.99];
  const qAt = (arr, q) => arr[Math.min(arr.length - 1, Math.max(0, Math.floor(q * (arr.length - 1))))];
  const lCurveIn = [0];
  const lCurveOut = [0];
  for (const q of qLevels) {
    const xi = Math.max(lCurveIn[lCurveIn.length - 1] + 1e-4, Math.min(0.999, qAt(sL, q)));
    const yo = Math.max(lCurveOut[lCurveOut.length - 1] + 1e-4, Math.min(0.999, qAt(rL, q)));
    lCurveIn.push(xi);
    lCurveOut.push(yo);
  }
  lCurveIn.push(1.0);
  lCurveOut.push(1.0);

  // 2. 2D Optimal Transport (Monge-Kantorovich Gaussian map) on (a, b)
  const stats2D = (pts) => {
    let ma = 0, mb = 0;
    for (const [, a, b] of pts) { ma += a; mb += b; }
    ma /= pts.length; mb /= pts.length;
    let c00 = 0, c01 = 0, c11 = 0;
    for (const [, a, b] of pts) {
      const da = a - ma, db = b - mb;
      c00 += da * da; c01 += da * db; c11 += db * db;
    }
    const n = Math.max(1, pts.length);
    // Regularize relative to Oklab chroma scale so collinear color clusters never shear
    const reg = 6e-4;
    return { mean: [ma, mb], cov: [c00 / n + reg, (c01 / n) * 0.5, c11 / n + reg] };
  };

  const sStat = stats2D(sOk);
  const rStat = stats2D(rOk);

  // Closed-form symmetric 2x2 sqrt & inverse sqrt via eigendecomposition
  const symPower = ([a, b, d], power) => {
    const tr = a + d;
    const diff = a - d;
    const disc = Math.sqrt(diff * diff + 4 * b * b);
    const l1 = Math.max(1e-6, 0.5 * (tr + disc));
    const l2 = Math.max(1e-6, 0.5 * (tr - disc));
    let u1x, u1y;
    if (Math.abs(b) > 1e-10) {
      u1x = l1 - d; u1y = b;
    } else if (a >= d) {
      u1x = 1; u1y = 0;
    } else {
      u1x = 0; u1y = 1;
    }
    const norm = Math.hypot(u1x, u1y) || 1;
    u1x /= norm; u1y /= norm;
    const u2x = -u1y, u2y = u1x;
    const p1 = Math.pow(l1, power), p2 = Math.pow(l2, power);
    return [
      p1 * u1x * u1x + p2 * u2x * u2x,
      p1 * u1x * u1y + p2 * u2x * u2y,
      p1 * u1x * u1y + p2 * u2x * u2y,
      p1 * u1y * u1y + p2 * u2y * u2y,
    ];
  };
  const mul2 = (A, B) => [
    A[0] * B[0] + A[1] * B[2],
    A[0] * B[1] + A[1] * B[3],
    A[2] * B[0] + A[3] * B[2],
    A[2] * B[1] + A[3] * B[3],
  ];

  // 2. Quantile-Partitioned 3-Zone (Shadows / Midtones / Highlights) 2D Optimal Transport on (a, b)
  const computeZoneOT = (sPts, rPts) => {
    const sStat = stats2D(sPts);
    const rStat = stats2D(rPts);
    const sHalf = symPower(sStat.cov, 0.5);
    const sInvHalf = symPower(sStat.cov, -0.5);
    const CrFull = [rStat.cov[0], rStat.cov[1], rStat.cov[1], rStat.cov[2]];
    const M = mul2(mul2(sHalf, CrFull), sHalf);
    const Mhalf = symPower([M[0], 0.5 * (M[1] + M[2]), M[3]], 0.5);
    const T = mul2(mul2(sInvHalf, Mhalf), sInvHalf);
    const clampDiag = (v) => Math.max(0.65, Math.min(1.5, v));
    const clampOff = (v) => Math.max(-0.35, Math.min(0.35, v));
    return {
      abMeanSrc: sStat.mean,
      abMeanRef: rStat.mean,
      abMat: [clampDiag(T[0]), clampOff(T[1]), clampOff(T[2]), clampDiag(T[3])],
    };
  };

  const globalOT = computeZoneOT(sOk, rOk);
  const sSorted = [...sOk].sort((u, v) => u[0] - v[0]);
  const rSorted = [...rOk].sort((u, v) => u[0] - v[0]);
  const sliceQ = (arr, q0, q1) => arr.slice(Math.floor(q0 * arr.length), Math.max(1, Math.ceil(q1 * arr.length)));
  const zQuantiles = [[0, 0.42], [0.28, 0.72], [0.58, 1.0]];
  const zones = zQuantiles.map(([q0, q1]) => {
    const sz = sliceQ(sSorted, q0, q1);
    const rz = sliceQ(rSorted, q0, q1);
    return (sz.length >= 20 && rz.length >= 20) ? computeZoneOT(sz, rz) : globalOT;
  });

  const zoneEdges = [qAt(sL, 0.25), qAt(sL, 0.45), qAt(sL, 0.55), qAt(sL, 0.75)];
  return {
    lCurveIn,
    lCurveOut,
    ...globalOT,
    zones,
    zoneEdges,
  };
}

function evalPiecewiseMonotone(x, xs, ys) {
  if (x <= xs[0]) return ys[0];
  const last = xs.length - 1;
  if (x >= xs[last]) return ys[last];
  for (let i = 0; i < last; i++) {
    if (x <= xs[i + 1]) {
      const t = (x - xs[i]) / Math.max(1e-6, xs[i + 1] - xs[i]);
      // Smoothstep-blended linear segment preserves strict monotonicity
      const s = t * t * (3 - 2 * t) * 0.35 + t * 0.65;
      return ys[i] + s * (ys[i + 1] - ys[i]);
    }
  }
  return ys[last];
}

/**
 * Evaluate the complete Look Lab transform for a single normalized RGB code in [0, 1]^3.
 */
export function evaluateLookSample(rIn, gIn, bIn, options) {
  const {
    cameraProfile = 'standard', // 'standard' | 'slog3' | 'scinetone'
    match = null,
    matchStrength = 0.85,
    contrast = 0,
    splitWarmth = 0,
    vibrance = 0,
    shadowLift = 0,
    highlightKnee = null,
    outputSpace = 'srgb', // 'srgb' | 'p3'
  } = options || {};
  const effectiveKnee = highlightKnee !== null ? highlightKnee : (cameraProfile === 'standard' ? 0 : 0.7);

  // 1. Decode camera profile into Linear Rec.2020
  let lr, lg, lb;
  if (cameraProfile === 'slog3') {
    const xr = slog3ToLinear(rIn);
    const xg = slog3ToLinear(gIn);
    const xb = slog3ToLinear(bIn);
    // Nominal 18% grey in S-Log3 aligns cleanly to display linear ~0.18 with +0.15 EV gentle lift
    [lr, lg, lb] = mat3MulVec(REC2020_FROM_SGAMUT3_CINE, xr * 1.15, xg * 1.15, xb * 1.15);
  } else if (cameraProfile === 'scinetone') {
    const xr = scinetoneToLinearApprox(rIn);
    const xg = scinetoneToLinearApprox(gIn);
    const xb = scinetoneToLinearApprox(bIn);
    [lr, lg, lb] = mat3MulVec(REC2020_FROM_SRGB, xr, xg, xb);
  } else {
    [lr, lg, lb] = mat3MulVec(REC2020_FROM_SRGB, srgbToLinear(rIn), srgbToLinear(gIn), srgbToLinear(bIn));
  }

  lr = Math.max(0, lr);
  lg = Math.max(0, lg);
  lb = Math.max(0, lb);

  // 2. Apply Optimal Transport Look Match in Oklab (if active)
  let [L, a, b] = linearRec2020ToOklab(lr, lg, lb);
  if (match && matchStrength > 0) {
    const Lref = evalPiecewiseMonotone(Math.max(0, Math.min(1, L)), match.lCurveIn, match.lCurveOut);
    let aRef, bRef;
    if (match.zones && match.zones.length === 3) {
      const [e0, e1, e2, e3] = match.zoneEdges || [0.25, 0.48, 0.55, 0.78];
      const ss = (a0, a1, x) => {
        const t = Math.max(0, Math.min(1, (x - a0) / Math.max(1e-4, a1 - a0)));
        return t * t * (3 - 2 * t);
      };
      const w0 = 1 - ss(e0, e1, L);
      const w2 = ss(e2, e3, L);
      const w1 = Math.max(0, 1 - w0 - w2);
      const ws = [w0, w1, w2];
      const wSum = Math.max(1e-6, w0 + w1 + w2);
      aRef = 0; bRef = 0;
      for (let zi = 0; zi < 3; zi++) {
        const z = match.zones[zi];
        const da = a - z.abMeanSrc[0];
        const db = b - z.abMeanSrc[1];
        aRef += (ws[zi] / wSum) * (z.abMeanRef[0] + z.abMat[0] * da + z.abMat[1] * db);
        bRef += (ws[zi] / wSum) * (z.abMeanRef[1] + z.abMat[2] * da + z.abMat[3] * db);
      }
    } else {
      const da = a - match.abMeanSrc[0];
      const db = b - match.abMeanSrc[1];
      aRef = match.abMeanRef[0] + match.abMat[0] * da + match.abMat[1] * db;
      bRef = match.abMeanRef[1] + match.abMat[2] * da + match.abMat[3] * db;
    }
    L = L + matchStrength * (Lref - L);
    a = a + matchStrength * (aRef - a);
    b = b + matchStrength * (bRef - b);
  }

  // 3. Creative grading controls (Contrast, Shadow Lift, Split Warmth, Vibrance)
  if (shadowLift !== 0) {
    const lift = (shadowLift / 100) * 0.08;
    L = Math.max(0, Math.min(1.2, L + lift * Math.pow(1 - Math.min(1, L), 2.2)));
  }
  if (contrast !== 0) {
    const c = 1 + contrast / 110;
    const pivot = 0.52;
    L = Math.max(0, pivot + (L - pivot) * c);
  }
  if (splitWarmth !== 0) {
    const sw = (splitWarmth / 100) * 0.028;
    const hiW = Math.max(0, Math.min(1, (L - 0.35) / 0.5));
    const loW = Math.max(0, Math.min(1, (0.55 - L) / 0.55));
    // Warm highlights (+b/+a), cool shadows (-b)
    a += sw * (0.45 * hiW - 0.15 * loW);
    b += sw * (1.0 * hiW - 0.85 * loW);
  }
  if (vibrance !== 0) {
    const chroma = Math.hypot(a, b);
    const satBoost = 1 + (vibrance / 100) * 0.55 * (1 - Math.min(1, chroma * 3.5));
    a *= satBoost;
    b *= satBoost;
  }

  [lr, lg, lb] = oklabToLinearRec2020(Math.max(0, L), a, b);

  // 4. Filmic Highlight Roll-off + Gamut Mapping
  [lr, lg, lb] = softHighlightRolloff(lr, lg, lb, effectiveKnee);
  const outMat = outputSpace === 'p3' ? P3_FROM_REC2020 : SRGB_FROM_REC2020;
  let [or, og, ob] = mat3MulVec(outMat, lr, lg, lb);
  [or, og, ob] = gamutCompress(or, og, ob);

  return [
    Math.max(0, Math.min(1, linearToSrgb(or))),
    Math.max(0, Math.min(1, linearToSrgb(og))),
    Math.max(0, Math.min(1, linearToSrgb(ob))),
  ];
}

/**
 * Build a DaVinci Resolve / Adobe .cube 3D LUT string and Float32 texture buffer.
 * Lattice order: B slowest, G middle, R fastest (Resolve standard).
 */
export function buildCubeLut({ size = 33, title = 'Retouch Room Look', ...lookOptions }) {
  const n = size;
  const table = new Float32Array(n * n * n * 4);
  const lines = [
    `TITLE "${String(title).replace(/"/g, "'")}"`,
    `# Generated locally by Retouch Room (R-fastest, G-middle, B-slowest)`,
    `LUT_3D_SIZE ${n}`,
    `DOMAIN_MIN 0.000000 0.000000 0.000000`,
    `DOMAIN_MAX 1.000000 1.000000 1.000000`,
  ];

  let idx = 0;
  for (let b = 0; b < n; b++) {
    const fb = b / (n - 1);
    for (let g = 0; g < n; g++) {
      const fg = g / (n - 1);
      for (let r = 0; r < n; r++) {
        const fr = r / (n - 1);
        const [ro, go, bo] = evaluateLookSample(fr, fg, fb, lookOptions);
        table[idx * 4 + 0] = ro;
        table[idx * 4 + 1] = go;
        table[idx * 4 + 2] = bo;
        table[idx * 4 + 3] = 1.0;
        idx++;
        lines.push(`${ro.toFixed(6)} ${go.toFixed(6)} ${bo.toFixed(6)}`);
      }
    }
  }
  return { size: n, table, cubeText: lines.join('\n') + '\n' };
}

/**
 * Exact trilinear 3D LUT sampler for CPU verification & fallback rendering.
 */
export function sampleCubeLutTrilinear(table, size, r, g, b) {
  const maxI = size - 1;
  const x = Math.max(0, Math.min(1, r)) * maxI;
  const y = Math.max(0, Math.min(1, g)) * maxI;
  const z = Math.max(0, Math.min(1, b)) * maxI;
  const x0 = Math.floor(x), x1 = Math.min(maxI, x0 + 1), dx = x - x0;
  const y0 = Math.floor(y), y1 = Math.min(maxI, y0 + 1), dy = y - y0;
  const z0 = Math.floor(z), z1 = Math.min(maxI, z0 + 1), dz = z - z0;

  const at = (ix, iy, iz, c) => table[((iz * size + iy) * size + ix) * 4 + c];
  const out = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const c00 = at(x0, y0, z0, c) * (1 - dx) + at(x1, y0, z0, c) * dx;
    const c10 = at(x0, y1, z0, c) * (1 - dx) + at(x1, y1, z0, c) * dx;
    const c01 = at(x0, y0, z1, c) * (1 - dx) + at(x1, y0, z1, c) * dx;
    const c11 = at(x0, y1, z1, c) * (1 - dx) + at(x1, y1, z1, c) * dx;
    const c0 = c00 * (1 - dy) + c10 * dy;
    const c1 = c01 * (1 - dy) + c11 * dy;
    out[c] = c0 * (1 - dz) + c1 * dz;
  }
  return out;
}

/**
 * Measure mean/max CIEDE2000 color difference between two RGB sample lists + LUT fidelity.
 */
export function measureLookDeltaE(srcSamples, targetSamples, lutTable, lutSize, lookOptions) {
  const n = Math.min(srcSamples.length, targetSamples.length, 512);
  let sumRefBefore = 0;
  let sumRefAfter = 0;
  let sumLutErr = 0;
  let maxLutErr = 0;

  for (let i = 0; i < n; i++) {
    const [sr, sg, sb] = srcSamples[i];
    const [tr, tg, tb] = targetSamples[i];
    const sEnc = [linearToSrgb(sr), linearToSrgb(sg), linearToSrgb(sb)];
    const [er, eg, eb] = evaluateLookSample(sEnc[0], sEnc[1], sEnc[2], lookOptions);
    const [lr, lg, lb] = sampleCubeLutTrilinear(lutTable, lutSize, sEnc[0], sEnc[1], sEnc[2]);

    const labSrc = linearSrgbToLab(sr, sg, sb);
    const labTgt = linearSrgbToLab(tr, tg, tb);
    const labEval = linearSrgbToLab(srgbToLinear(er), srgbToLinear(eg), srgbToLinear(eb));
    const labLut = linearSrgbToLab(srgbToLinear(lr), srgbToLinear(lg), srgbToLinear(lb));

    sumRefBefore += deltaE2000(labSrc, labTgt);
    sumRefAfter += deltaE2000(labEval, labTgt);
    const lutDe = deltaE2000(labEval, labLut);
    sumLutErr += lutDe;
    if (lutDe > maxLutErr) maxLutErr = lutDe;
  }

  return {
    meanDeltaEBefore: sumRefBefore / n,
    meanDeltaEAfter: sumRefAfter / n,
    meanLutRoundtripDeltaE: sumLutErr / n,
    maxLutRoundtripDeltaE: maxLutErr,
  };
}

/**
 * Parse an Adobe/Resolve .cube 3D LUT text file.
 */
export function parseCubeLut(cubeText) {
  let size = 0;
  let title = 'Imported Look';
  let domainMin = [0, 0, 0];
  let domainMax = [1, 1, 1];
  const entries = [];

  for (const rawLine of cubeText.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    if (line.startsWith('TITLE')) {
      title = line.replace(/^TITLE\s+/, '').replace(/^"|"$/g, '');
      continue;
    }
    if (line.startsWith('LUT_3D_SIZE')) {
      size = parseInt(line.split(/\s+/)[1], 10);
      continue;
    }
    if (line.startsWith('DOMAIN_MIN')) {
      domainMin = line.split(/\s+/).slice(1, 4).map(Number);
      continue;
    }
    if (line.startsWith('DOMAIN_MAX')) {
      domainMax = line.split(/\s+/).slice(1, 4).map(Number);
      continue;
    }
    if (/^[A-Z_]+/.test(line)) continue;
    const nums = line.split(/\s+/).map(Number);
    if (nums.length >= 3 && nums.slice(0, 3).every(Number.isFinite)) {
      entries.push(nums[0], nums[1], nums[2], 1.0);
    }
  }
  if (!size || entries.length !== size * size * size * 4) {
    throw new Error(`Invalid .cube 3D LUT (expected ${size * size * size} RGB entries, found ${entries.length / 4})`);
  }
  return { title, size, domainMin, domainMax, table: new Float32Array(entries) };
}
