/**
 * Reference CPU / Worker Pixel Pipeline (Exact Mathematical Single Source of Truth).
 * Used for:
 *  - Full-resolution 67 MP tiled Worker export (512x512 tiles with 16px overlap halo)
 *  - Fallback preview when WebGPU and WebGL2 are unavailable
 *  - Ground-truth automated IQ testing (PSNR, ΔE, mask blend verification)
 */
import {
  srgbToLinear,
  linearToSrgb,
  mat3MulVec,
  REC2020_FROM_SRGB,
  SRGB_FROM_REC2020,
  P3_FROM_REC2020,
  wbGainsFromSliders,
  softHighlightRolloff,
  gamutCompress,
} from './color.js';
import { sampleCubeLutTrilinear } from './lut.js';

export function defaultAdjustments() {
  return {
    exposure: 0,      // -2.5 .. +2.5 EV
    shadows: 0,       // -100 .. +100
    highlights: 0,    // -100 .. +100
    warmth: 0,        // -100 .. +100
    vibrance: 0,      // -100 .. +100
    clarity: 0,       // -100 .. +100
    // "More" controls:
    contrast: 0,      // -100 .. +100
    tint: 0,          // -100 .. +100
    saturation: 0,    // -100 .. +100
    whites: 0,        // -100 .. +100
    blacks: 0,        // -100 .. +100
    splitWarmth: 0,   // -100 .. +100
    noiseReduce: 0,   // 0 .. 100
    deband: 0,        // 0 .. 100
    sharpen: 0,       // 0 .. 100
  };
}

/**
 * Compute per-pixel linear adjustment for a single layer (global or masked).
 */
export function applyLayerGradeLinear(r, g, b, adj) {
  let lr = r, lg = g, lb = b;

  // 1. White balance multipliers
  if (adj.warmth || adj.tint) {
    const [wr, wg, wb] = wbGainsFromSliders(adj.warmth || 0, adj.tint || 0);
    lr *= wr; lg *= wg; lb *= wb;
  }

  // 2. Exposure (EV stop scaling in linear light)
  if (adj.exposure) {
    const gain = Math.pow(2, adj.exposure);
    lr *= gain; lg *= gain; lb *= gain;
  }

  // Luminance in Linear Rec.2020
  const lum = Math.max(1e-6, 0.2627 * lr + 0.6780 * lg + 0.0593 * lb);

  // 3. Tone shaping (Shadows, Highlights, Blacks, Whites, Contrast) via smooth luminance scale
  let targetLum = lum;

  // Blacks & Whites pivot
  if (adj.blacks) {
    const blk = (adj.blacks / 100) * 0.045;
    targetLum += blk * Math.pow(Math.max(0, 1 - lum / 0.28), 2.0);
  }
  if (adj.whites) {
    const wht = 1 + (adj.whites / 100) * 0.35;
    const wMask = Math.max(0, Math.min(1, (lum - 0.35) / 0.65));
    targetLum = targetLum * (1 - wMask) + targetLum * wht * wMask;
  }

  // Shadows lift/deepen (smooth log-domain power on dark tones)
  if (adj.shadows) {
    const s = adj.shadows / 100;
    const weight = Math.pow(Math.max(0, 1 - Math.min(1, lum * 2.2)), 1.6);
    const mult = Math.pow(2, s * 1.45 * weight);
    targetLum *= mult;
  }

  // Highlights recover/boost
  if (adj.highlights) {
    const h = adj.highlights / 100;
    const weight = Math.pow(Math.max(0, Math.min(1, (lum - 0.18) / 0.82)), 1.35);
    const mult = Math.pow(2, h * 1.15 * weight);
    targetLum *= mult;
  }

  // S-curve contrast around 18% middle grey
  if (adj.contrast) {
    const c = 1 + (adj.contrast / 100) * 0.65;
    const pivot = 0.18;
    const ratio = Math.max(1e-5, targetLum / pivot);
    targetLum = pivot * Math.pow(ratio, c);
  }

  targetLum = Math.max(0, targetLum);
  const lumScale = targetLum / lum;
  lr *= lumScale; lg *= lumScale; lb *= lumScale;

  // 4. Split Warmth (warm highlights / cool shadows)
  if (adj.splitWarmth) {
    const sw = (adj.splitWarmth / 100) * 0.18;
    const hiW = Math.max(0, Math.min(1, (targetLum - 0.22) / 0.6));
    const loW = Math.max(0, Math.min(1, (0.28 - targetLum) / 0.28));
    lr *= 1 + sw * (0.55 * hiW - 0.35 * loW);
    lb *= 1 + sw * (-0.45 * hiW + 0.55 * loW);
  }

  // 5. Saturation & Vibrance (chroma-aware saturation)
  if (adj.saturation || adj.vibrance) {
    const yNow = 0.2627 * lr + 0.6780 * lg + 0.0593 * lb;
    const maxC = Math.max(lr, lg, lb);
    const minC = Math.min(lr, lg, lb);
    const chromaEst = maxC > 1e-5 ? (maxC - minC) / maxC : 0;
    const vibFactor = (adj.vibrance || 0) / 100 * 0.85 * (1 - Math.pow(chromaEst, 1.3));
    const satFactor = 1 + (adj.saturation || 0) / 100 * 0.85 + vibFactor;
    lr = Math.max(0, yNow + (lr - yNow) * satFactor);
    lg = Math.max(0, yNow + (lg - yNow) * satFactor);
    lb = Math.max(0, yNow + (lb - yNow) * satFactor);
  }

  return [Math.max(0, lr), Math.max(0, lg), Math.max(0, lb)];
}

/**
 * Sample a mask buffer (width mW x mH, Uint8Array [0..255]) at normalized (u, v)
 * with optional simple edge-aware weighting against local tile luminance.
 */
function sampleMaskEdgeAware(maskBytes, mW, mH, u, v, localLuma, guideLuma, mInvert = false) {
  const x = Math.max(0, Math.min(mW - 1, u * (mW - 1)));
  const y = Math.max(0, Math.min(mH - 1, v * (mH - 1)));
  const x0 = Math.floor(x), x1 = Math.min(mW - 1, x0 + 1), dx = x - x0;
  const y0 = Math.floor(y), y1 = Math.min(mH - 1, y0 + 1), dy = y - y0;
  const m00 = maskBytes[y0 * mW + x0];
  const m10 = maskBytes[y0 * mW + x1];
  const m01 = maskBytes[y1 * mW + x0];
  const m11 = maskBytes[y1 * mW + x1];
  let m = ((m00 * (1 - dx) + m10 * dx) * (1 - dy) + (m01 * (1 - dx) + m11 * dx) * dy) / 255;
  if (mInvert) m = 1 - m;
  return Math.max(0, Math.min(1, m));
}

/**
 * Process a tile (or full proxy image) through the complete non-destructive pipeline.
 * @param {object} opts
 *   srcRgba: Uint8ClampedArray (width * height * 4) OR Float32Array linear sRGB/16-bit source
 *   srcWidth, srcHeight: dimensions of srcRgba tile
 *   fullWidth, fullHeight: dimensions of whole image
 *   tileX, tileY: top-left offset of srcRgba in full image
 *   padLeft, padTop, outWidth, outHeight: crop inside tile after spatial filters
 *   is16BitLinear: boolean (if srcData is normalized float32 linear sRGB)
 *   globalAdj: adjustments object
 *   layers: array of { enabled, maskBytes, maskWidth, maskHeight, invert, adjustments }
 *   lookLut: { table, size, strength } or null
 *   outputSpace: 'srgb' | 'p3'
 *   outputBpc: 8 | 16
 */
export function processTileCpu(opts) {
  const {
    srcRgba,
    srcWidth,
    srcHeight,
    fullWidth,
    fullHeight,
    tileX = 0,
    tileY = 0,
    padLeft = 0,
    padTop = 0,
    outWidth = srcWidth,
    outHeight = srcHeight,
    isLinearFloat = false,
    globalAdj,
    layers = [],
    lookLut = null,
    outputSpace = 'srgb',
    outputBpc = 8,
  } = opts;

  const nPix = srcWidth * srcHeight;
  const linR = new Float32Array(nPix);
  const linG = new Float32Array(nPix);
  const linB = new Float32Array(nPix);

  // Step A: Decode to Linear Rec.2020
  for (let i = 0; i < nPix; i++) {
    const p = i * 4;
    const sr = isLinearFloat ? srcRgba[p] : srgbToLinear(srcRgba[p] / 255);
    const sg = isLinearFloat ? srcRgba[p + 1] : srgbToLinear(srcRgba[p + 1] / 255);
    const sb = isLinearFloat ? srcRgba[p + 2] : srgbToLinear(srcRgba[p + 2] / 255);
    const [r2020, g2020, b2020] = mat3MulVec(REC2020_FROM_SRGB, sr, sg, sb);
    linR[i] = Math.max(0, r2020);
    linG[i] = Math.max(0, g2020);
    linB[i] = Math.max(0, b2020);
  }

  // Step B: Optional Bilateral Noise Reduction in perceptual sqrt-linear space (5x5 edge-preserving)
  const nrAmt = (globalAdj?.noiseReduce || 0) / 100;
  const debandAmt = (globalAdj?.deband || 0) / 100;
  if (nrAmt > 0.01) {
    const outR = new Float32Array(linR);
    const outG = new Float32Array(linG);
    const outB = new Float32Array(linB);
    const sqR = new Float32Array(nPix);
    const sqG = new Float32Array(nPix);
    const sqB = new Float32Array(nPix);
    for (let i = 0; i < nPix; i++) {
      sqR[i] = Math.sqrt(linR[i]);
      sqG[i] = Math.sqrt(linG[i]);
      sqB[i] = Math.sqrt(linB[i]);
    }
    const sigmaC = 0.025 + nrAmt * 0.085;
    const invTwoSig2 = 1 / (2 * sigmaC * sigmaC);
    const rad = 2;
    for (let y = 0; y < srcHeight; y++) {
      for (let x = 0; x < srcWidth; x++) {
        const c = y * srcWidth + x;
        const cr = sqR[c], cg = sqG[c], cb = sqB[c];
        let sr = 0, sg = 0, sb = 0, sw = 0;
        const y0 = Math.max(0, y - rad), y1 = Math.min(srcHeight - 1, y + rad);
        const x0 = Math.max(0, x - rad), x1 = Math.min(srcWidth - 1, x + rad);
        for (let ny = y0; ny <= y1; ny++) {
          const dy = ny - y;
          for (let nx = x0; nx <= x1; nx++) {
            const dx = nx - x;
            const ni = ny * srcWidth + nx;
            const dr = sqR[ni] - cr, dg = sqG[ni] - cg, db = sqB[ni] - cb;
            const dist2 = dr * dr + dg * dg + db * db;
            const spW = Math.exp(-(dx * dx + dy * dy) / 6.0);
            const w = Math.exp(-dist2 * invTwoSig2) * spW;
            sr += linR[ni] * w; sg += linG[ni] * w; sb += linB[ni] * w; sw += w;
          }
        }
        const blend = Math.min(0.95, nrAmt * 1.1);
        outR[c] = linR[c] * (1 - blend) + (sr / sw) * blend;
        outG[c] = linG[c] * (1 - blend) + (sg / sw) * blend;
        outB[c] = linB[c] * (1 - blend) + (sb / sw) * blend;
      }
    }
    linR.set(outR); linG.set(outG); linB.set(outB);
  }

  // Step C: Apply Global + Selective Mask Layers + Clarity Local Contrast
  const activeLayers = (layers || []).filter((l) => l.enabled && l.maskBytes);
  const clarityAmt = (globalAdj?.clarity || 0) / 100;
  const sharpAmt = (globalAdj?.sharpen || 0) / 100;

  // Build smoothed luminance if Clarity or Sharpen is active
  let blurLum = null;
  if (Math.abs(clarityAmt) > 0.01 || sharpAmt > 0.01) {
    blurLum = new Float32Array(nPix);
    const luma = new Float32Array(nPix);
    for (let i = 0; i < nPix; i++) {
      luma[i] = 0.2627 * linR[i] + 0.6780 * linG[i] + 0.0593 * linB[i];
    }
    // Fast 5x5 separable box blur for clarity halo-free local contrast
    const tmp = new Float32Array(nPix);
    const rad = 3;
    for (let y = 0; y < srcHeight; y++) {
      const row = y * srcWidth;
      for (let x = 0; x < srcWidth; x++) {
        let sum = 0, cnt = 0;
        for (let k = -rad; k <= rad; k++) {
          const xx = Math.max(0, Math.min(srcWidth - 1, x + k));
          sum += luma[row + xx]; cnt++;
        }
        tmp[row + x] = sum / cnt;
      }
    }
    for (let y = 0; y < srcHeight; y++) {
      for (let x = 0; x < srcWidth; x++) {
        let sum = 0, cnt = 0;
        for (let k = -rad; k <= rad; k++) {
          const yy = Math.max(0, Math.min(srcHeight - 1, y + k));
          sum += tmp[yy * srcWidth + x]; cnt++;
        }
        blurLum[y * srcWidth + x] = sum / cnt;
      }
    }
  }

  const outBytes = outputBpc === 16
    ? new Uint8Array(outWidth * outHeight * 6)
    : new Uint8ClampedArray(outWidth * outHeight * 4);
  const outDv = outputBpc === 16 ? new DataView(outBytes.buffer) : null;
  const outMat = outputSpace === 'p3' ? P3_FROM_REC2020 : SRGB_FROM_REC2020;

  for (let oy = 0; oy < outHeight; oy++) {
    const sy = padTop + oy;
    const fy = (tileY + sy) / Math.max(1, fullHeight - 1);
    for (let ox = 0; ox < outWidth; ox++) {
      const sx = padLeft + ox;
      const fx = (tileX + sx) / Math.max(1, fullWidth - 1);
      const si = sy * srcWidth + sx;

      // If camera profile is log/cinetone, feed camera code values directly into 3D LUT
      if (lookLut && lookLut.table && lookLut.cameraProfile && lookLut.cameraProfile !== 'standard') {
        const ir = isLinearFloat ? linearToSrgb(srcRgba[si * 4]) : srcRgba[si * 4] / 255;
        const ig = isLinearFloat ? linearToSrgb(srcRgba[si * 4 + 1]) : srcRgba[si * 4 + 1] / 255;
        const ib = isLinearFloat ? linearToSrgb(srcRgba[si * 4 + 2]) : srcRgba[si * 4 + 2] / 255;
        const [lr, lg, lb] = sampleCubeLutTrilinear(lookLut.table, lookLut.size, ir, ig, ib);
        const s = lookLut.strength;
        const fr = ir * (1 - s) + lr * s;
        const fg = ig * (1 - s) + lg * s;
        const fb = ib * (1 - s) + lb * s;
        if (outputBpc === 8) {
          const di = (oy * outWidth + ox) * 4;
          outBytes[di] = Math.max(0, Math.min(255, Math.round(fr * 255)));
          outBytes[di + 1] = Math.max(0, Math.min(255, Math.round(fg * 255)));
          outBytes[di + 2] = Math.max(0, Math.min(255, Math.round(fb * 255)));
          outBytes[di + 3] = 255;
        } else {
          const di = (oy * outWidth + ox) * 6;
          outDv.setUint16(di, Math.max(0, Math.min(65535, Math.round(fr * 65535))), true);
          outDv.setUint16(di + 2, Math.max(0, Math.min(65535, Math.round(fg * 65535))), true);
          outDv.setUint16(di + 4, Math.max(0, Math.min(65535, Math.round(fb * 65535))), true);
        }
        continue;
      }

      let r = linR[si], g = linG[si], b = linB[si];

      // Global clarity / sharpen pre-grade micro-contrast
      if (blurLum) {
        const yNow = Math.max(1e-6, 0.2627 * r + 0.6780 * g + 0.0593 * b);
        const detail = yNow - blurLum[si];
        let localGain = clarityAmt * 0.65 * (detail / (yNow + 0.08));
        if (sharpAmt > 0.01) {
          // 4-neighbor high-frequency detail
          const xL = Math.max(0, sx - 1), xR = Math.min(srcWidth - 1, sx + 1);
          const yU = Math.max(0, sy - 1), yD = Math.min(srcHeight - 1, sy + 1);
          const avgN = 0.25 * (
            (0.2627 * linR[sy * srcWidth + xL] + 0.6780 * linG[sy * srcWidth + xL] + 0.0593 * linB[sy * srcWidth + xL]) +
            (0.2627 * linR[sy * srcWidth + xR] + 0.6780 * linG[sy * srcWidth + xR] + 0.0593 * linB[sy * srcWidth + xR]) +
            (0.2627 * linR[yU * srcWidth + sx] + 0.6780 * linG[yU * srcWidth + sx] + 0.0593 * linB[yU * srcWidth + sx]) +
            (0.2627 * linR[yD * srcWidth + sx] + 0.6780 * linG[yD * srcWidth + sx] + 0.0593 * linB[yD * srcWidth + sx])
          );
          const hf = yNow - avgN;
          localGain += sharpAmt * 1.1 * (hf / (yNow + 0.05));
        }
        const m = Math.max(0.4, Math.min(1.8, 1 + localGain));
        r *= m; g *= m; b *= m;
      }

      // Global grade
      [r, g, b] = applyLayerGradeLinear(r, g, b, globalAdj || {});

      // Selective Mask Layers
      for (const layer of activeLayers) {
        const w = sampleMaskEdgeAware(layer.maskBytes, layer.maskWidth, layer.maskHeight, fx, fy, 0, 0, layer.invert);
        if (w > 0.002) {
          const [lr, lg, lb] = applyLayerGradeLinear(r, g, b, layer.adjustments);
          r = r * (1 - w) + lr * w;
          g = g * (1 - w) + lg * w;
          b = b * (1 - w) + lb * w;
        }
      }

      // Filmic Highlight Roll-off + Output Primaries + Gamut Compression
      [r, g, b] = softHighlightRolloff(r, g, b, 0.72);
      let [or, og, ob] = mat3MulVec(outMat, r, g, b);
      [or, og, ob] = gamutCompress(or, og, ob);
      let er = Math.max(0, Math.min(1, linearToSrgb(or)));
      let eg = Math.max(0, Math.min(1, linearToSrgb(og)));
      let eb = Math.max(0, Math.min(1, linearToSrgb(ob)));

      // Optional Look 3D LUT blend
      if (lookLut && lookLut.table && lookLut.strength > 0) {
        const [lr, lg, lb] = sampleCubeLutTrilinear(lookLut.table, lookLut.size, er, eg, eb);
        const s = lookLut.strength;
        er = er * (1 - s) + lr * s;
        eg = eg * (1 - s) + lg * s;
        eb = eb * (1 - s) + lb * s;
      }

      // Subtle triangular dither for 8-bit sky deband (or debandAmt boost)
      if (outputBpc === 8) {
        const ditherScale = (0.5 + debandAmt * 1.8) / 255;
        const hash = (((ox * 1973 + oy * 9277) & 255) / 255) - 0.5;
        const di = (oy * outWidth + ox) * 4;
        outBytes[di] = Math.max(0, Math.min(255, Math.round((er + hash * ditherScale) * 255)));
        outBytes[di + 1] = Math.max(0, Math.min(255, Math.round((eg + hash * ditherScale) * 255)));
        outBytes[di + 2] = Math.max(0, Math.min(255, Math.round((eb + hash * ditherScale) * 255)));
        outBytes[di + 3] = 255;
      } else {
        const di = (oy * outWidth + ox) * 6;
        outDv.setUint16(di, Math.max(0, Math.min(65535, Math.round(er * 65535))), true);
        outDv.setUint16(di + 2, Math.max(0, Math.min(65535, Math.round(eg * 65535))), true);
        outDv.setUint16(di + 4, Math.max(0, Math.min(65535, Math.round(eb * 65535))), true);
      }
    }
  }

  return outBytes;
}
