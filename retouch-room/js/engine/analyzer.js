/**
 * Fast image analyzer: Smart Auto-Balance (with plain-English explanation)
 * and real-time annotated Scopes (Waveform + CbCr Vectorscope).
 */
import { srgbToLinear, linearSrgbToOklab } from './color.js';

/**
 * Analyze an RGBA image (8-bit Uint8ClampedArray) and recommend a tasteful, bounded
 * Smart Start adjustment plus a single clear plain-language explanation sentence.
 */
export function analyzeImageAndSuggestAuto(rgba, width, height) {
  const total = width * height;
  const step = Math.max(1, Math.floor(total / 4096));
  const lums = [];
  let sumA = 0, sumB = 0, midCount = 0;
  let brightCount = 0, darkCount = 0, count = 0;
  let satSum = 0;

  for (let i = 0; i < total; i += step) {
    const p = i * 4;
    const r = srgbToLinear(rgba[p] / 255);
    const g = srgbToLinear(rgba[p + 1] / 255);
    const b = srgbToLinear(rgba[p + 2] / 255);
    const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    lums.push(y);
    if (y > 0.78) brightCount++;
    if (y < 0.06) darkCount++;

    const [L, a, ob] = linearSrgbToOklab(r, g, b);
    const chroma = Math.hypot(a, ob);
    satSum += chroma;
    // Near-neutral pixels help estimate color cast cleanly
    if (L > 0.22 && L < 0.85 && chroma < 0.085) {
      sumA += a;
      sumB += ob;
      midCount++;
    }
    count++;
  }

  lums.sort((u, v) => u - v);
  const q = (f) => lums[Math.min(lums.length - 1, Math.max(0, Math.floor(f * (lums.length - 1))))] || 0;
  const p10 = q(0.10);
  const p50 = q(0.50);
  const p95 = q(0.95);
  const darkFrac = darkCount / Math.max(1, count);
  const brightFrac = brightCount / Math.max(1, count);
  const meanChroma = satSum / Math.max(1, count);

  let exposure = 0;
  let shadows = 0;
  let highlights = 0;
  let warmth = 0;
  let vibrance = 0;
  let clarity = 0;
  const reasons = [];

  // 1. Overall exposure centering toward comfortable ~0.18-0.24 median when visibly under/over
  if (p50 < 0.13 && p95 < 0.72) {
    exposure = Math.min(0.65, Math.round(((0.16 - p50) * 3.8) * 20) / 20);
    if (exposure > 0.1) reasons.push(`brightened exposure +${exposure.toFixed(1)} EV`);
  } else if (p50 > 0.42 && p95 > 0.90) {
    exposure = Math.max(-0.55, Math.round(((0.34 - p50) * 2.2) * 20) / 20);
    if (exposure < -0.1) reasons.push(`pulled exposure ${exposure.toFixed(1)} EV`);
  }

  // 2. Shadow lift if dark foreground or low P10
  if (darkFrac > 0.18 || p10 < 0.025) {
    shadows = Math.min(48, Math.round(18 + darkFrac * 55));
    reasons.push(`lifted shadows +${shadows}% because the foreground was dark`);
  }

  // 3. Highlight protection if bright sky/clouds approach clipping
  if (brightFrac > 0.08 || p95 > 0.78) {
    highlights = Math.max(-45, -Math.round(14 + brightFrac * 65));
    reasons.push(`softened bright areas ${highlights}% to protect sky detail`);
  }

  // 4. Subtle white balance neutralization only on clear neutral casts
  if (midCount > 24) {
    const avgB = sumB / midCount;
    if (Math.abs(avgB) > 0.012) {
      warmth = Math.max(-22, Math.min(22, Math.round(-avgB * 650)));
      if (Math.abs(warmth) >= 6) {
        reasons.push(warmth > 0 ? `warmed cool cast +${warmth}` : `cooled yellow cast ${warmth}`);
      } else {
        warmth = 0;
      }
    }
  }

  // 5. Gentle vibrance & crispness when scene is flat
  if (meanChroma < 0.085) {
    vibrance = 14;
  }
  if (p95 - p10 < 0.55) {
    clarity = 12;
  }

  const adjustments = {
    exposure,
    shadows,
    highlights,
    warmth,
    vibrance,
    clarity,
    contrast: 6,
    tint: 0,
    saturation: 0,
    whites: 0,
    blacks: 0,
    splitWarmth: 0,
    noiseReduce: 0,
    deband: 0,
    sharpen: 8,
  };

  let explanation = 'Balanced midtones and subtle clarity applied as a starting point.';
  if (reasons.length > 0) {
    const first = reasons[0].charAt(0).toUpperCase() + reasons[0].slice(1);
    explanation = reasons.length > 1
      ? `Smart Start ${first.charAt(0).toLowerCase() + first.slice(1)} and ${reasons[1]}.`
      : `Smart Start ${first.charAt(0).toLowerCase() + first.slice(1)}.`;
  }

  return { adjustments, explanation };
}

/**
 * Compute Waveform (256 horizontal bins x 128 vertical IRE bins) and
 * CbCr Vectorscope (160x160 grid) from RGBA preview buffer.
 */
export function computeScopes(rgba, width, height) {
  const wfW = 320, wfH = 150;
  const waveform = new Float32Array(wfW * wfH);
  const vsSz = 180;
  const vectorscope = new Float32Array(vsSz * vsSz);

  let clippedPixels = 0;
  let crushedPixels = 0;
  let totalSampled = 0;

  const xStep = Math.max(1, Math.floor(width / 320));
  const yStep = Math.max(1, Math.floor(height / 180));

  for (let y = 0; y < height; y += yStep) {
    const row = y * width;
    for (let x = 0; x < width; x += xStep) {
      const p = (row + x) * 4;
      const r = rgba[p] / 255;
      const g = rgba[p + 1] / 255;
      const b = rgba[p + 2] / 255;
      totalSampled++;
      if (r >= 0.992 || g >= 0.992 || b >= 0.992) clippedPixels++;
      if (r <= 0.008 && g <= 0.008 && b <= 0.008) crushedPixels++;

      // Rec.709 Luma for Waveform
      const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      const col = Math.min(wfW - 1, Math.floor((x / width) * wfW));
      const rowBin = Math.max(0, Math.min(wfH - 1, Math.floor((1 - luma) * (wfH - 1))));
      waveform[rowBin * wfW + col] += 1;

      // Rec.709 Cb, Cr in [-0.5, 0.5]
      const cb = -0.1146 * r - 0.3854 * g + 0.5 * b;
      const cr = 0.5 * r - 0.4542 * g - 0.0458 * b;
      const vx = Math.max(0, Math.min(vsSz - 1, Math.round((0.5 + cb) * (vsSz - 1))));
      const vy = Math.max(0, Math.min(vsSz - 1, Math.round((0.5 - cr) * (vsSz - 1))));
      vectorscope[vy * vsSz + vx] += 1;
    }
  }

  return {
    wfW, wfH, waveform,
    vsSz, vectorscope,
    clipPct: (clippedPixels / Math.max(1, totalSampled)) * 100,
    crushPct: (crushedPixels / Math.max(1, totalSampled)) * 100,
  };
}
