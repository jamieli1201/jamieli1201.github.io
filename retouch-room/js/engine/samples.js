/**
 * Deterministic procedural photographic sample scenes + synthetic ground-truth generator.
 * Note: Clearly labeled as synthetic/procedural scenes (never presented as real camera photos).
 * Produces realistic tonal distribution (deep foreground shadows, bright sky clouds,
 * clear subject, and natural ground plane) so Smart Auto-Balance and all masks shine.
 */

function hash2d(ix, iy) {
  let n = (ix * 374761393 + iy * 668265263) ^ 0x5bf03635;
  n = (n ^ (n >> 13)) * 1274126177;
  return ((n ^ (n >> 16)) >>> 0) / 4294967296;
}

function valueNoise(x, y) {
  const ix = Math.floor(x), iy = Math.floor(y);
  const fx = x - ix, fy = y - iy;
  const u = fx * fx * (3 - 2 * fx);
  const v = fy * fy * (3 - 2 * fy);
  const a = hash2d(ix, iy);
  const b = hash2d(ix + 1, iy);
  const c = hash2d(ix, iy + 1);
  const d = hash2d(ix + 1, iy + 1);
  return (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v;
}

function fbm(x, y, octaves = 4) {
  let sum = 0, amp = 0.5, freq = 1;
  for (let i = 0; i < octaves; i++) {
    sum += amp * valueNoise(x * freq, y * freq);
    freq *= 2.02;
    amp *= 0.5;
  }
  return sum;
}

export const SAMPLE_PRESETS = [
  {
    id: 'tibet-valley',
    name: 'Tibet Alpine Morning (Synthetic)',
    subtitle: 'High-altitude sky, snow ridge, red-cloak traveler & stony trail',
  },
  {
    id: 'monastery-dusk',
    name: 'Monastery Dusk (Synthetic)',
    subtitle: 'Twilight gradient sky, warm prayer-wheel subject & slate courtyard',
  },
];

/**
 * Render a deterministic procedural sample scene (default 1536x1024 for instant <40ms boot)
 * AND optionally return ground-truth sky/subject/foreground/ground labels for testing.
 */
export function generateSampleScene(presetId = 'tibet-valley', width = 1536, height = 1024, includeLabels = false) {
  const rgba = new Uint8ClampedArray(width * height * 4);
  const labels = includeLabels ? new Uint8Array(width * height) : null; // 0:bg, 1:sky, 2:subject, 3:ground, 4:foreground_rock
  const isDusk = presetId === 'monastery-dusk';

  const invW = 1 / width;
  const invH = 1 / height;

  // Precompute 1D ridge heights across x for blazing fast generation
  const mountainY = new Float32Array(width);
  const hillY = new Float32Array(width);
  const groundY = new Float32Array(width);
  for (let x = 0; x < width; x++) {
    const u = x * invW;
    const ridgeNoise = fbm(u * 5.2 + (isDusk ? 4.1 : 0.7), 1.3, 5);
    const peakShape = Math.sin(u * Math.PI * 1.15 - 0.1) * 0.08 + Math.sin(u * Math.PI * 3.1) * 0.04;
    mountainY[x] = (isDusk ? 0.38 : 0.42) - peakShape - (ridgeNoise - 0.5) * 0.19;
    hillY[x] = 0.56 + 0.04 * Math.sin(u * 4.5) + (fbm(u * 7.0, 4.2, 3) - 0.5) * 0.05;
    groundY[x] = 0.65 + 0.03 * Math.cos(u * 3.2) + (fbm(u * 6.0, 9.1, 3) - 0.5) * 0.035;
  }

  // Subject geometry: traveler/monk silhouette + crimson/ochre robe + pack or stupa/chorten
  const subjCx = isDusk ? 0.48 : 0.54;
  const subjBaseY = 0.84;

  for (let y = 0; y < height; y++) {
    const v = y * invH;
    const rowOff = y * width;

    for (let x = 0; x < width; x++) {
      const u = x * invW;
      const idx = (rowOff + x) * 4;
      let r, g, b;
      let lbl = 0;

      const mY = mountainY[x];
      const hY = hillY[x];
      const gY = groundY[x];

      // 1. Sky
      if (v < mY) {
        lbl = 1;
        const t = Math.max(0, Math.min(1, v / Math.max(0.01, mY)));
        const cloud = Math.max(0, fbm(u * 4.5 + 1.2, v * 7.5 + 0.5, 4) - 0.46) * 2.2;
        if (isDusk) {
          // Deep indigo zenith to warm amber horizon
          r = (28 + 190 * Math.pow(t, 1.8) + cloud * 55);
          g = (44 + 108 * Math.pow(t, 1.6) + cloud * 38);
          b = (96 + 44 * Math.pow(t, 0.9) + cloud * 24);
        } else {
          // Crisp high-altitude cobalt blue sky + bright sunlit cirrus clouds (intentionally bright highlights)
          r = 52 + 95 * Math.pow(t, 1.5) + cloud * 135;
          g = 110 + 82 * Math.pow(t, 1.3) + cloud * 125;
          b = 198 + 42 * Math.pow(t, 0.9) + cloud * 72;
        }
      } else if (v < hY) {
        // 2. Distant snow-dusted Tibetan peaks
        lbl = 0;
        const n = fbm(u * 18, v * 18, 4);
        const slope = (v - mY) / Math.max(0.02, hY - mY);
        const snow = n > 0.46 - (1 - slope) * 0.14 ? 1 : 0;
        const sunSide = Math.sin(u * 28 + n * 5) > -0.15;
        if (isDusk) {
          r = snow ? (sunSide ? 168 : 88) : (sunSide ? 90 : 54);
          g = snow ? (sunSide ? 140 : 94) : (sunSide ? 78 : 58);
          b = snow ? (sunSide ? 132 : 122) : (sunSide ? 84 : 78);
        } else {
          r = snow ? (sunSide ? 236 : 158) : (sunSide ? 114 : 76);
          g = snow ? (sunSide ? 240 : 178) : (sunSide ? 118 : 86);
          b = snow ? (sunSide ? 246 : 208) : (sunSide ? 128 : 104);
        }
      } else if (v < gY) {
        // 3. Midground glacial lake & scree slope
        lbl = 0;
        const wave = Math.sin(v * 260 + u * 20) * 0.5 + 0.5;
        if (isDusk) {
          r = 52 + wave * 28; g = 58 + wave * 22; b = 72 + wave * 20;
        } else {
          r = 46 + wave * 18; g = 98 + wave * 24; b = 128 + wave * 28;
        }
      } else {
        // 4. Foreground alpine ground / stone trail (intentionally ~1 EV dark shadow so Smart Auto lifts it!)
        lbl = 3;
        const tex = fbm(u * 26, v * 36, 4);
        const pathFactor = Math.exp(-Math.pow((u - 0.52) / (0.14 + (v - 0.65) * 0.35), 2));
        if (isDusk) {
          r = (48 + tex * 34) * (1 - 0.2 * pathFactor) + pathFactor * 16;
          g = (44 + tex * 30) * (1 - 0.2 * pathFactor) + pathFactor * 12;
          b = (42 + tex * 26) * (1 - 0.2 * pathFactor) + pathFactor * 8;
        } else {
          const grassR = 44 + tex * 32;
          const grassG = 66 + tex * 40;
          const grassB = 34 + tex * 22;
          const stoneR = 72 + tex * 36;
          const stoneG = 68 + tex * 32;
          const stoneB = 62 + tex * 28;
          r = grassR * (1 - pathFactor) + stoneR * pathFactor;
          g = grassG * (1 - pathFactor) + stoneG * pathFactor;
          b = grassB * (1 - pathFactor) + stoneB * pathFactor;
        }
      }

      // 5. Foreground boulder cluster on bottom-left & bottom-right
      const rockL = Math.hypot((u - 0.14) / 0.19, (v - 0.90) / 0.17);
      const rockR = Math.hypot((u - 0.87) / 0.17, (v - 0.89) / 0.16);
      const rockN = fbm(u * 14, v * 14, 3) * 0.24;
      if (rockL + rockN < 0.95 || rockR + rockN < 0.95) {
        lbl = 4;
        const grain = fbm(u * 38, v * 38, 3);
        r = 56 + grain * 42;
        g = 58 + grain * 40;
        b = 62 + grain * 40;
      }

      // 6. Central Subject: Traveler in warm crimson/ochre jacket + backpack standing on trail
      const dx = u - subjCx;
      const headD = Math.hypot(dx / 0.024, (v - (subjBaseY - 0.31)) / 0.036);
      const torsoW = 0.048 + 0.012 * Math.sin((v - 0.56) * 20);
      const inTorso = v >= subjBaseY - 0.27 && v <= subjBaseY - 0.12 && Math.abs(dx) < torsoW;
      const inPack = v >= subjBaseY - 0.26 && v <= subjBaseY - 0.14 && dx > 0.025 && dx < 0.068;
      const inLegL = v > subjBaseY - 0.12 && v <= subjBaseY && Math.abs(dx + 0.018) < 0.018;
      const inLegR = v > subjBaseY - 0.12 && v <= subjBaseY && Math.abs(dx - 0.019) < 0.018;

      if (headD < 1.0) {
        lbl = 2;
        const rim = Math.max(0, 1 - headD) * 0.5;
        // Warm skin + dark knit beanie
        if (v < subjBaseY - 0.318) {
          r = 42 + rim * 20; g = 46 + rim * 20; b = 54 + rim * 22;
        } else {
          r = 192 + rim * 26; g = 142 + rim * 18; b = 114 + rim * 12;
        }
      } else if (inPack) {
        lbl = 2;
        const shade = 0.75 + 0.25 * (1 - (dx - 0.025) / 0.045);
        r = 186 * shade; g = 128 * shade; b = 46 * shade;
      } else if (inTorso) {
        lbl = 2;
        const fold = fbm(u * 40, v * 40, 2) * 22;
        const rimLight = dx < -0.02 ? 28 : 0;
        r = 172 + fold + rimLight;
        g = 46 + fold * 0.5 + rimLight * 0.6;
        b = 42 + fold * 0.4 + rimLight * 0.3;
      } else if (inLegL || inLegR) {
        lbl = 2;
        r = 48; g = 54; b = 66;
      }

      rgba[idx] = Math.max(0, Math.min(255, Math.round(r)));
      rgba[idx + 1] = Math.max(0, Math.min(255, Math.round(g)));
      rgba[idx + 2] = Math.max(0, Math.min(255, Math.round(b)));
      rgba[idx + 3] = 255;
      if (labels) labels[rowOff + x] = lbl;
    }
  }

  return { width, height, rgba, labels };
}
