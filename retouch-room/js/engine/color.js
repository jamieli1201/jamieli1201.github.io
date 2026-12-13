/**
 * Linear wide-gamut color science & camera transforms for Retouch Room / Look Lab.
 * Internal working space: Linear ITU-R BT.2020 (D65).
 * Documented formulas are cited; unverified proprietary curves are explicitly marked VERIFY.
 */

// --- 3x3 matrix helpers ---
export function mat3MulVec(m, r, g, b) {
  return [
    m[0] * r + m[1] * g + m[2] * b,
    m[3] * r + m[4] * g + m[5] * b,
    m[6] * r + m[7] * g + m[8] * b,
  ];
}

export function mat3Mul(a, b) {
  const out = new Float64Array(9);
  for (let row = 0; row < 3; row++) {
    for (let col = 0; col < 3; col++) {
      out[row * 3 + col] =
        a[row * 3 + 0] * b[0 * 3 + col] +
        a[row * 3 + 1] * b[1 * 3 + col] +
        a[row * 3 + 2] * b[2 * 3 + col];
    }
  }
  return out;
}

export function mat3Inv(m) {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-15) throw new Error('Singular color matrix');
  const invDet = 1 / det;
  return new Float64Array([A * invDet, D * invDet, G * invDet, B * invDet, E * invDet, H * invDet, C * invDet, F * invDet, I * invDet]);
}

/**
 * Derive exact RGB->XYZ (D65) 3x3 matrix from CIE xy chromaticities.
 */
export function rgbToXyzMatrix(rx, ry, gx, gy, bx, by, wx = 0.3127, wy = 0.3290) {
  const Xr = rx / ry, Yr = 1, Zr = (1 - rx - ry) / ry;
  const Xg = gx / gy, Yg = 1, Zg = (1 - gx - gy) / gy;
  const Xb = bx / by, Yb = 1, Zb = (1 - bx - by) / by;
  const Xw = wx / wy, Yw = 1, Zw = (1 - wx - wy) / wy;
  const P = new Float64Array([Xr, Xg, Xb, Yr, Yg, Yb, Zr, Zg, Zb]);
  const Pinv = mat3Inv(P);
  const [Sr, Sg, Sb] = mat3MulVec(Pinv, Xw, Yw, Zw);
  return new Float64Array([
    Sr * Xr, Sg * Xg, Sb * Xb,
    Sr * Yr, Sg * Yg, Sb * Yb,
    Sr * Zr, Sg * Zg, Sb * Zb,
  ]);
}

// --- Exact Primaries (CIE 1931 xy, D65) ---
export const XYZ_FROM_SRGB = rgbToXyzMatrix(0.64, 0.33, 0.30, 0.60, 0.15, 0.06);
export const SRGB_FROM_XYZ = mat3Inv(XYZ_FROM_SRGB);

export const XYZ_FROM_P3 = rgbToXyzMatrix(0.680, 0.320, 0.265, 0.690, 0.150, 0.060);
export const P3_FROM_XYZ = mat3Inv(XYZ_FROM_P3);

export const XYZ_FROM_REC2020 = rgbToXyzMatrix(0.708, 0.292, 0.170, 0.797, 0.131, 0.046);
export const REC2020_FROM_XYZ = mat3Inv(XYZ_FROM_REC2020);

// Sony S-Gamut3.Cine primaries (Sony Technical Summary for S-Gamut3.Cine/S-Log3)
export const XYZ_FROM_SGAMUT3_CINE = rgbToXyzMatrix(0.766, 0.275, 0.225, 0.800, 0.089, -0.087);

// Composite Space Transforms
export const REC2020_FROM_SRGB = mat3Mul(REC2020_FROM_XYZ, XYZ_FROM_SRGB);
export const SRGB_FROM_REC2020 = mat3Mul(SRGB_FROM_XYZ, XYZ_FROM_REC2020);
export const REC2020_FROM_P3 = mat3Mul(REC2020_FROM_XYZ, XYZ_FROM_P3);
export const P3_FROM_REC2020 = mat3Mul(P3_FROM_XYZ, XYZ_FROM_REC2020);
export const REC2020_FROM_SGAMUT3_CINE = mat3Mul(REC2020_FROM_XYZ, XYZ_FROM_SGAMUT3_CINE);
export const SRGB_FROM_SGAMUT3_CINE = mat3Mul(SRGB_FROM_XYZ, XYZ_FROM_SGAMUT3_CINE);

// --- Transfer Functions (EOTF / OETF) ---

// IEC 61966-2-1 sRGB (also used by Apple/CSS Display P3)
export function srgbToLinear(c) {
  const s = c < 0 ? -1 : 1;
  const a = Math.abs(c);
  return a <= 0.04045 ? c / 12.92 : s * Math.pow((a + 0.055) / 1.055, 2.4);
}

export function linearToSrgb(c) {
  const s = c < 0 ? -1 : 1;
  const a = Math.abs(c);
  return a <= 0.0031308 ? c * 12.92 : s * (1.055 * Math.pow(a, 1 / 2.4) - 0.055);
}

/**
 * Sony S-Log3 OETF (scene linear reflection x -> normalized 10-bit signal y in [0, 1]).
 * Source: Sony "Technical Summary for S-Gamut3.Cine/S-Log3 and S-Gamut3/S-Log3".
 */
export function linearToSlog3(x) {
  if (x >= 0.01125) {
    return (420 + Math.log10((x + 0.01) / (0.18 + 0.01)) * 261.5) / 1023;
  }
  return (x * (171.2102946929 - 95) / 0.01125 + 95) / 1023;
}

/**
 * Sony S-Log3 Inverse OETF (normalized 10-bit signal y in [0, 1] -> scene linear x).
 * Algebraic inverse of linearToSlog3. Note: nominal 18% grey maps around y = 420/1023 (~0.41056).
 */
export function slog3ToLinear(y) {
  const cut = 171.2102946929 / 1023;
  if (y >= cut) {
    return Math.pow(10, (y * 1023 - 420) / 261.5) * (0.18 + 0.01) - 0.01;
  }
  return (y * 1023 - 95) * 0.01125 / (171.2102946929 - 95);
}

/**
 * [VERIFY] Approximate Sony S-Cinetone inverse tone curve to scene-linear.
 * Sony does not publish a closed-form algebraic specification for S-Cinetone;
 * this models its Rec.709-anchored S-curve with softened highlight shoulder.
 * Tagged VERIFY across UI and docs.
 */
export function scinetoneToLinearApprox(y) {
  const c = Math.max(0, Math.min(1, y));
  // Undo subtle midtone contrast & highlight knee roll-off before standard Rec.709/2.4 decode
  const knee = c > 0.72 ? 0.72 + (c - 0.72) * (1 + 0.85 * Math.pow((c - 0.72) / 0.28, 1.4)) : c;
  return srgbToLinear(Math.min(1.35, knee));
}

// --- Oklab Perceptual Color Space (Bjorn Ottosson 2020) ---
const OKLAB_M1 = new Float64Array([
  0.4122214708, 0.5363325363, 0.0514459929,
  0.2119034982, 0.6806995451, 0.1073969566,
  0.0883024619, 0.2817188376, 0.6299787005,
]);
const OKLAB_M2 = new Float64Array([
  0.2104542553,  0.7936177850, -0.0040720468,
  1.9779984951, -2.4285922050,  0.4505937099,
  0.0259040371,  0.7827717662, -0.8086757660,
]);
const OKLAB_M2_INV = mat3Inv(OKLAB_M2);
const OKLAB_M1_INV = mat3Inv(OKLAB_M1);

export function linearSrgbToOklab(r, g, b) {
  const [l, m, s] = mat3MulVec(OKLAB_M1, Math.max(0, r), Math.max(0, g), Math.max(0, b));
  const l_ = Math.cbrt(l);
  const m_ = Math.cbrt(m);
  const s_ = Math.cbrt(s);
  return mat3MulVec(OKLAB_M2, l_, m_, s_);
}

export function oklabToLinearSrgb(L, a, b) {
  const [l_, m_, s_] = mat3MulVec(OKLAB_M2_INV, L, a, b);
  return mat3MulVec(OKLAB_M1_INV, l_ * l_ * l_, m_ * m_ * m_, s_ * s_ * s_);
}

export function linearRec2020ToOklab(r, g, b) {
  const [sr, sg, sb] = mat3MulVec(SRGB_FROM_REC2020, r, g, b);
  return linearSrgbToOklab(sr, sg, sb);
}

export function oklabToLinearRec2020(L, a, b) {
  const [sr, sg, sb] = oklabToLinearSrgb(L, a, b);
  return mat3MulVec(REC2020_FROM_SRGB, sr, sg, sb);
}

// --- CIE Lab & CIEDE2000 for Exact Color Metric Testing ---
const D65_X = 0.95047, D65_Y = 1.00000, D65_Z = 1.08883;
function labF(t) {
  return t > 216 / 24389 ? Math.cbrt(t) : (841 / 108) * t + 4 / 29;
}

export function linearSrgbToLab(r, g, b) {
  const [X, Y, Z] = mat3MulVec(XYZ_FROM_SRGB, r, g, b);
  const fx = labF(X / D65_X);
  const fy = labF(Y / D65_Y);
  const fz = labF(Z / D65_Z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

/**
 * Exact CIEDE2000 perceptual color difference (Sharma, Wu, Dalal 2005).
 */
export function deltaE2000(lab1, lab2) {
  const [L1, a1, b1] = lab1;
  const [L2, a2, b2] = lab2;
  const deg2rad = Math.PI / 180;
  const rad2deg = 180 / Math.PI;
  const C1 = Math.hypot(a1, b1);
  const C2 = Math.hypot(a2, b2);
  const Cbar = 0.5 * (C1 + C2);
  const Cbar7 = Math.pow(Cbar, 7);
  const G = 0.5 * (1 - Math.sqrt(Cbar7 / (Cbar7 + Math.pow(25, 7))));
  const a1p = (1 + G) * a1;
  const a2p = (1 + G) * a2;
  const C1p = Math.hypot(a1p, b1);
  const C2p = Math.hypot(a2p, b2);

  const hp = (ap, bp) => {
    if (ap === 0 && bp === 0) return 0;
    const h = Math.atan2(bp, ap) * rad2deg;
    return h >= 0 ? h : h + 360;
  };
  const h1p = hp(a1p, b1);
  const h2p = hp(a2p, b2);

  const dLp = L2 - L1;
  const dCp = C2p - C1p;
  let dhp = 0;
  if (C1p * C2p !== 0) {
    const diff = h2p - h1p;
    if (Math.abs(diff) <= 180) dhp = diff;
    else if (diff > 180) dhp = diff - 360;
    else dhp = diff + 360;
  }
  const dHp = 2 * Math.sqrt(C1p * C2p) * Math.sin(0.5 * dhp * deg2rad);

  const Lbarp = 0.5 * (L1 + L2);
  const Cbarp = 0.5 * (C1p + C2p);
  let hbarp = h1p + h2p;
  if (C1p * C2p !== 0) {
    if (Math.abs(h1p - h2p) <= 180) hbarp = 0.5 * (h1p + h2p);
    else if (h1p + h2p < 360) hbarp = 0.5 * (h1p + h2p + 360);
    else hbarp = 0.5 * (h1p + h2p - 360);
  }
  const T =
    1 -
    0.17 * Math.cos((hbarp - 30) * deg2rad) +
    0.24 * Math.cos(2 * hbarp * deg2rad) +
    0.32 * Math.cos((3 * hbarp + 6) * deg2rad) -
    0.20 * Math.cos((4 * hbarp - 63) * deg2rad);
  const dTheta = 30 * Math.exp(-Math.pow((hbarp - 275) / 25, 2));
  const Cbarp7 = Math.pow(Cbarp, 7);
  const Rc = 2 * Math.sqrt(Cbarp7 / (Cbarp7 + Math.pow(25, 7)));
  const Lbarp50Sq = Math.pow(Lbarp - 50, 2);
  const Sl = 1 + (0.015 * Lbarp50Sq) / Math.sqrt(20 + Lbarp50Sq);
  const Sc = 1 + 0.045 * Cbarp;
  const Sh = 1 + 0.015 * Cbarp * T;
  const Rt = -Math.sin(2 * dTheta * deg2rad) * Rc;

  return Math.sqrt(
    Math.pow(dLp / Sl, 2) +
    Math.pow(dCp / Sc, 2) +
    Math.pow(dHp / Sh, 2) +
    Rt * (dCp / Sc) * (dHp / Sh)
  );
}

/**
 * Compute smooth Linear Rec.2020 WB multipliers from warm/cool [-100..100] & tint [-100..100].
 */
export function wbGainsFromSliders(warmth, tint) {
  const w = warmth / 100;
  const t = tint / 100;
  const r = Math.exp(0.26 * w + 0.08 * t);
  const g = Math.exp(-0.14 * t);
  const b = Math.exp(-0.28 * w + 0.08 * t);
  const norm = 1 / (0.2627 * r + 0.6780 * g + 0.0593 * b);
  return [r * norm, g * norm, b * norm];
}

/**
 * Filmic smooth highlight roll-off in Linear Rec.2020.
 * Preserves linear slope up to shoulderStart, then smoothly asymptotes toward 1.0
 * using luminance-weighted scaling so bright skies and snow preserve hue.
 */
export function softHighlightRolloff(r, g, b, rolloffStrength = 0.75) {
  const lum = Math.max(1e-6, 0.2627 * r + 0.6780 * g + 0.0593 * b);
  const peak = Math.max(r, g, b, lum);
  const shoulder = 0.72 - 0.14 * rolloffStrength;
  if (peak <= shoulder || rolloffStrength <= 0) return [Math.max(0, r), Math.max(0, g), Math.max(0, b)];
  const excess = peak - shoulder;
  const head = 1 - shoulder;
  const compressed = shoulder + head * (excess / (excess + head * (1 + 0.45 * rolloffStrength)));
  const scale = compressed / peak;
  return [Math.max(0, r * scale), Math.max(0, g * scale), Math.max(0, b * scale)];
}

/**
 * Soft-clip out-of-gamut linear RGB toward neutral luminance (BT.2020 -> P3/sRGB gamut mapping).
 */
export function gamutCompress(r, g, b) {
  const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  const minC = Math.min(r, g, b);
  let rr = r, gg = g, bb = b;
  if (minC < 0 && lum > minC) {
    const t = lum / (lum - minC + 1e-6);
    rr = lum + (rr - lum) * t;
    gg = lum + (gg - lum) * t;
    bb = lum + (bb - lum) * t;
  }
  const maxC = Math.max(rr, gg, bb);
  if (maxC > 1 && maxC > lum) {
    const t = (1 - lum) / (maxC - lum + 1e-6);
    if (lum < 1) {
      rr = lum + (rr - lum) * t;
      gg = lum + (gg - lum) * t;
      bb = lum + (bb - lum) * t;
    } else {
      rr = gg = bb = 1;
    }
  }
  return [Math.max(0, Math.min(1, rr)), Math.max(0, Math.min(1, gg)), Math.max(0, Math.min(1, bb))];
}
