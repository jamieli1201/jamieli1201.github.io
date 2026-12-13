/**
 * Real-Time GPU Pipeline: WebGPU primary with automatic WebGL2 fallback and CPU fallback.
 * Renders Linear Rec.2020 grade + up to 6 selective mask layers + 3D Look LUT +
 * filmic highlight roll-off + mask rubylith overlay + split before/after in < 16 ms.
 */
import {
  REC2020_FROM_SRGB,
  SRGB_FROM_REC2020,
  P3_FROM_REC2020,
  wbGainsFromSliders,
} from './color.js';
import { processTileCpu } from './cpuPipeline.js';
import { sampleCubeLutTrilinear } from './lut.js';

const MAX_LAYERS = 6;
const UNIFORM_FLOATS = 120; // 30 vec4<f32> = 480 bytes

function packLayerVec4(adj = {}, enabled = false, invert = false) {
  const [wr, wg, wb] = wbGainsFromSliders(adj.warmth || 0, adj.tint || 0);
  return [
    // v0: [exposureGain, shadows, highlights, contrast]
    Math.pow(2, adj.exposure || 0),
    (adj.shadows || 0) / 100,
    (adj.highlights || 0) / 100,
    (adj.contrast || 0) / 100,
    // v1: [wr, wg, wb, vibrance]
    wr, wg, wb, (adj.vibrance || 0) / 100,
    // v2: [saturation, blacks, whites, splitWarmth]
    (adj.saturation || 0) / 100,
    (adj.blacks || 0) / 100,
    (adj.whites || 0) / 100,
    (adj.splitWarmth || 0) / 100,
    // v3: [enabled, invert, clarity, sharpen]
    enabled ? 1 : 0,
    invert ? 1 : 0,
    (adj.clarity || 0) / 100,
    (adj.sharpen || 0) / 100,
  ];
}

function packUniforms(state) {
  const buf = new Float32Array(UNIFORM_FLOATS);
  const {
    width = 1,
    height = 1,
    globalAdj = {},
    layers = [],
    lutStrength = 0,
    hasLut = false,
    outputSpace = 'srgb',
    compareMode = 'none', // 'none' | 'original' | 'split'
    splitPos = 0.5,
    overlayLayerIdx = -1,
    cameraProfile = 'standard', // 'standard' | 'slog3' | 'scinetone'
    noiseReduce = 0,
    deband = 0,
  } = state;

  // [0..15]: global layer (4 vec4)
  buf.set(packLayerVec4(globalAdj, true, false), 0);

  // [16..111]: 6 mask layers x 16 floats (24 vec4)
  for (let i = 0; i < MAX_LAYERS; i++) {
    const l = layers[i];
    const packed = l && l.enabled && l.maskBytes
      ? packLayerVec4(l.adjustments, true, Boolean(l.invert))
      : packLayerVec4({}, false, false);
    buf.set(packed, 16 + i * 16);
  }

  // [112..115]: meta0 = [invW, invH, lutStrength, hasLut ? 1 : 0]
  buf[112] = 1 / Math.max(1, width);
  buf[113] = 1 / Math.max(1, height);
  buf[114] = hasLut ? lutStrength : 0;
  buf[115] = hasLut ? 1 : 0;

  // [116..119]: meta1 = [compareCode (0=none,1=orig,2=split), splitPos, overlayLayerIdx, outP3]
  buf[116] = compareMode === 'original' ? 1 : compareMode === 'split' ? 2 : 0;
  buf[117] = splitPos;
  buf[118] = overlayLayerIdx;
  const profCode = cameraProfile === 'slog3' ? 1 : cameraProfile === 'scinetone' ? 2 : 0;
  // Encode outputP3 (bit 0) + profile (1/2 * 4) + nr/deband flags
  buf[119] = (outputSpace === 'p3' ? 1 : 0) + profCode * 10 + Math.round((noiseReduce || 0) * 1) * 0.001;

  return buf;
}

// --- Shared Math Snippet for GLSL 300 es ---
const GLSL_VERT = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  vUv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
  gl_Position = vec4(pos, 0.0, 1.0);
}`;

const GLSL_FRAG = `#version 300 es
precision highp float;
precision highp sampler3D;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uImage;
uniform sampler2D uMask0; // masks 0,1,2,3
uniform sampler2D uMask1; // masks 4,5
uniform sampler3D uLut;
uniform vec4 uU[30]; // 120 floats

const mat3 M_REC2020_FROM_SRGB = mat3(
  ${REC2020_FROM_SRGB[0].toFixed(7)}, ${REC2020_FROM_SRGB[3].toFixed(7)}, ${REC2020_FROM_SRGB[6].toFixed(7)},
  ${REC2020_FROM_SRGB[1].toFixed(7)}, ${REC2020_FROM_SRGB[4].toFixed(7)}, ${REC2020_FROM_SRGB[7].toFixed(7)},
  ${REC2020_FROM_SRGB[2].toFixed(7)}, ${REC2020_FROM_SRGB[5].toFixed(7)}, ${REC2020_FROM_SRGB[8].toFixed(7)}
);
const mat3 M_SRGB_FROM_REC2020 = mat3(
  ${SRGB_FROM_REC2020[0].toFixed(7)}, ${SRGB_FROM_REC2020[3].toFixed(7)}, ${SRGB_FROM_REC2020[6].toFixed(7)},
  ${SRGB_FROM_REC2020[1].toFixed(7)}, ${SRGB_FROM_REC2020[4].toFixed(7)}, ${SRGB_FROM_REC2020[7].toFixed(7)},
  ${SRGB_FROM_REC2020[2].toFixed(7)}, ${SRGB_FROM_REC2020[5].toFixed(7)}, ${SRGB_FROM_REC2020[8].toFixed(7)}
);
const mat3 M_P3_FROM_REC2020 = mat3(
  ${P3_FROM_REC2020[0].toFixed(7)}, ${P3_FROM_REC2020[3].toFixed(7)}, ${P3_FROM_REC2020[6].toFixed(7)},
  ${P3_FROM_REC2020[1].toFixed(7)}, ${P3_FROM_REC2020[4].toFixed(7)}, ${P3_FROM_REC2020[7].toFixed(7)},
  ${P3_FROM_REC2020[2].toFixed(7)}, ${P3_FROM_REC2020[5].toFixed(7)}, ${P3_FROM_REC2020[8].toFixed(7)}
);

float srgbToLin(float c) {
  return (c <= 0.04045) ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}
vec3 srgbToLin3(vec3 c) { return vec3(srgbToLin(c.r), srgbToLin(c.g), srgbToLin(c.b)); }
float linToSrgb(float c) {
  float a = max(0.0, c);
  return (a <= 0.0031308) ? (a * 12.92) : (1.055 * pow(a, 1.0 / 2.4) - 0.055);
}
vec3 linToSrgb3(vec3 c) { return vec3(linToSrgb(c.r), linToSrgb(c.g), linToSrgb(c.b)); }

vec3 applyLayer(vec3 col, vec4 v0, vec4 v1, vec4 v2, vec4 v3) {
  vec3 c = max(vec3(0.0), col * v1.rgb * v0.x);
  float lum = max(1e-5, dot(c, vec3(0.2627, 0.6780, 0.0593)));
  float tLum = lum;
  if (abs(v2.y) > 0.001) {
    tLum += (v2.y * 0.045) * pow(max(0.0, 1.0 - lum / 0.28), 2.0);
  }
  if (abs(v2.z) > 0.001) {
    float wm = clamp((lum - 0.35) / 0.65, 0.0, 1.0);
    tLum = mix(tLum, tLum * (1.0 + v2.z * 0.35), wm);
  }
  if (abs(v0.y) > 0.001) {
    float w = pow(max(0.0, 1.0 - min(1.0, lum * 2.2)), 1.6);
    tLum *= pow(2.0, v0.y * 1.45 * w);
  }
  if (abs(v0.z) > 0.001) {
    float w = pow(clamp((lum - 0.18) / 0.82, 0.0, 1.0), 1.35);
    tLum *= pow(2.0, v0.z * 1.15 * w);
  }
  if (abs(v0.w) > 0.001) {
    float pw = 1.0 + v0.w * 0.65;
    tLum = 0.18 * pow(max(1e-5, tLum / 0.18), pw);
  }
  tLum = max(0.0, tLum);
  c *= (tLum / lum);

  if (abs(v2.w) > 0.001) {
    float sw = v2.w * 0.18;
    float hiW = clamp((tLum - 0.22) / 0.6, 0.0, 1.0);
    float loW = clamp((0.28 - tLum) / 0.28, 0.0, 1.0);
    c.r *= 1.0 + sw * (0.55 * hiW - 0.35 * loW);
    c.b *= 1.0 + sw * (-0.45 * hiW + 0.55 * loW);
  }
  if (abs(v2.x) > 0.001 || abs(v1.w) > 0.001) {
    float yNow = dot(c, vec3(0.2627, 0.6780, 0.0593));
    float maxC = max(c.r, max(c.g, c.b));
    float minC = min(c.r, min(c.g, c.b));
    float ch = maxC > 1e-5 ? (maxC - minC) / maxC : 0.0;
    float vib = v1.w * 0.85 * (1.0 - pow(ch, 1.3));
    float sat = 1.0 + v2.x * 0.85 + vib;
    c = max(vec3(0.0), vec3(yNow) + (c - vec3(yNow)) * sat);
  }
  return max(vec3(0.0), c);
}

vec3 rolloff(vec3 c, float strength) {
  float lum = max(1e-5, dot(c, vec3(0.2627, 0.6780, 0.0593)));
  float peak = max(lum, max(c.r, max(c.g, c.b)));
  float sh = 0.72 - 0.14 * strength;
  if (peak <= sh) return max(vec3(0.0), c);
  float ex = peak - sh;
  float head = 1.0 - sh;
  float comp = sh + head * (ex / (ex + head * (1.0 + 0.45 * strength)));
  return max(vec3(0.0), c * (comp / peak));
}

vec3 gamutComp(vec3 c) {
  float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
  float mn = min(c.r, min(c.g, c.b));
  if (mn < 0.0 && lum > mn) {
    c = mix(vec3(lum), c, lum / (lum - mn + 1e-5));
  }
  float mx = max(c.r, max(c.g, c.b));
  if (mx > 1.0 && mx > lum) {
    c = lum < 1.0 ? mix(vec3(lum), c, (1.0 - lum) / (mx - lum + 1e-5)) : vec3(1.0);
  }
  return clamp(c, 0.0, 1.0);
}

float lumaOf(vec2 uv) {
  vec3 s = srgbToLin3(texture(uImage, uv).rgb);
  return dot(s, vec3(0.2126, 0.7152, 0.0722));
}

void main() {
  vec4 rawPx = texture(uImage, vUv);
  vec2 meta0 = uU[28].xy;
  float lutStr = uU[28].z;
  float hasLut = uU[28].w;
  float cmpMode = uU[29].x;
  float splitPos = uU[29].y;
  int overlayIdx = int(floor(uU[29].z + 0.5));
  bool outP3 = mod(floor(uU[29].w), 2.0) > 0.5;
  float profCode = floor(uU[29].w / 10.0);

  // Before / After check
  if (cmpMode > 0.5 && cmpMode < 1.5) {
    fragColor = vec4(rawPx.rgb, 1.0);
    return;
  }
  if (cmpMode > 1.5 && vUv.x < splitPos) {
    fragColor = vec4(rawPx.rgb, 1.0);
    return;
  }

  // Camera log profiles (S-Log3 / S-Cinetone) feed raw camera code values directly into the 3D LUT
  if (profCode > 0.5 && hasLut > 0.5) {
    vec3 lutOut = texture(uLut, clamp(rawPx.rgb, 0.0, 1.0)).rgb;
    fragColor = vec4(clamp(mix(rawPx.rgb, lutOut, lutStr), 0.0, 1.0), 1.0);
    return;
  }

  vec3 lin = max(vec3(0.0), M_REC2020_FROM_SRGB * srgbToLin3(rawPx.rgb));

  // Global Clarity & Sharpen in local neighborhood
  float clarity = uU[3].z;
  float sharpen = uU[3].w;
  if (abs(clarity) > 0.01 || sharpen > 0.01) {
    vec2 px = meta0;
    float yc = max(1e-5, dot(lin, vec3(0.2627, 0.6780, 0.0593)));
    float avg3 = 0.25 * (
      lumaOf(vUv + vec2(px.x * 2.5, 0.0)) + lumaOf(vUv - vec2(px.x * 2.5, 0.0)) +
      lumaOf(vUv + vec2(0.0, px.y * 2.5)) + lumaOf(vUv - vec2(0.0, px.y * 2.5))
    );
    float hf = 0.25 * (
      lumaOf(vUv + vec2(px.x, 0.0)) + lumaOf(vUv - vec2(px.x, 0.0)) +
      lumaOf(vUv + vec2(0.0, px.y)) + lumaOf(vUv - vec2(0.0, px.y))
    );
    float gain = clarity * 0.62 * ((yc - avg3) / (yc + 0.08)) + sharpen * 1.05 * ((yc - hf) / (yc + 0.05));
    lin *= clamp(1.0 + gain, 0.4, 1.8);
  }

  // Global grade
  lin = applyLayer(lin, uU[0], uU[1], uU[2], uU[3]);

  // Selective mask layers
  vec4 m0 = texture(uMask0, vUv);
  vec4 m1 = texture(uMask1, vUv);
  float masks[6];
  masks[0] = m0.r; masks[1] = m0.g; masks[2] = m0.b; masks[3] = m0.a;
  masks[4] = m1.r; masks[5] = m1.g;

  float activeOverlay = 0.0;
  for (int i = 0; i < 6; i++) {
    int base = 4 + i * 4;
    if (uU[base + 3].x > 0.5) {
      float w = masks[i];
      if (uU[base + 3].y > 0.5) w = 1.0 - w;
      if (w > 0.002) {
        vec3 lcol = applyLayer(lin, uU[base], uU[base + 1], uU[base + 2], uU[base + 3]);
        lin = mix(lin, lcol, w);
      }
      if (overlayIdx == i) activeOverlay = w;
    }
  }

  lin = rolloff(lin, 0.72);
  vec3 outRgb = outP3 ? (M_P3_FROM_REC2020 * lin) : (M_SRGB_FROM_REC2020 * lin);
  outRgb = linToSrgb3(gamutComp(outRgb));

  if (hasLut > 0.5 && lutStr > 0.001) {
    vec3 lutCol = texture(uLut, clamp(outRgb, 0.0, 1.0)).rgb;
    outRgb = mix(outRgb, lutCol, lutStr);
  }

  if (overlayIdx >= 0) {
    vec3 tint = vec3(0.89, 0.63, 0.30);
    outRgb = mix(outRgb, tint, activeOverlay * 0.48);
  }

  fragColor = vec4(clamp(outRgb, 0.0, 1.0), 1.0);
}`;

// --- WGSL Shader for WebGPU ---
const WGSL_SRC = `
struct Uniforms {
  u: array<vec4<f32>, 30>,
};
@group(0) @binding(0) var<uniform> params: Uniforms;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var imgTex: texture_2d<f32>;
@group(0) @binding(3) var maskTex0: texture_2d<f32>;
@group(0) @binding(4) var maskTex1: texture_2d<f32>;
@group(0) @binding(5) var lutTex: texture_3d<f32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vsMain(@builtin(vertex_index) vid: u32) -> VsOut {
  var p = vec2<f32>(-1.0, -1.0);
  if (vid == 1u) { p = vec2<f32>(3.0, -1.0); }
  else if (vid == 2u) { p = vec2<f32>(-1.0, 3.0); }
  var out: VsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

fn srgbToLin(c: f32) -> f32 {
  return select(pow((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045);
}
fn srgbToLin3(c: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(srgbToLin(c.r), srgbToLin(c.g), srgbToLin(c.b));
}
fn linToSrgb(c: f32) -> f32 {
  let a = max(0.0, c);
  return select(1.055 * pow(a, 1.0 / 2.4) - 0.055, a * 12.92, a <= 0.0031308);
}
fn linToSrgb3(c: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(linToSrgb(c.r), linToSrgb(c.g), linToSrgb(c.b));
}

fn applyLayer(col: vec3<f32>, v0: vec4<f32>, v1: vec4<f32>, v2: vec4<f32>, v3: vec4<f32>) -> vec3<f32> {
  var c = max(vec3<f32>(0.0), col * v1.rgb * v0.x);
  let lum = max(1e-5, dot(c, vec3<f32>(0.2627, 0.6780, 0.0593)));
  var tLum = lum;
  if (abs(v2.y) > 0.001) {
    tLum += (v2.y * 0.045) * pow(max(0.0, 1.0 - lum / 0.28), 2.0);
  }
  if (abs(v2.z) > 0.001) {
    let wm = clamp((lum - 0.35) / 0.65, 0.0, 1.0);
    tLum = mix(tLum, tLum * (1.0 + v2.z * 0.35), wm);
  }
  if (abs(v0.y) > 0.001) {
    let w = pow(max(0.0, 1.0 - min(1.0, lum * 2.2)), 1.6);
    tLum *= pow(2.0, v0.y * 1.45 * w);
  }
  if (abs(v0.z) > 0.001) {
    let w = pow(clamp((lum - 0.18) / 0.82, 0.0, 1.0), 1.35);
    tLum *= pow(2.0, v0.z * 1.15 * w);
  }
  if (abs(v0.w) > 0.001) {
    tLum = 0.18 * pow(max(1e-5, tLum / 0.18), 1.0 + v0.w * 0.65);
  }
  tLum = max(0.0, tLum);
  c *= (tLum / lum);
  if (abs(v2.w) > 0.001) {
    let sw = v2.w * 0.18;
    let hiW = clamp((tLum - 0.22) / 0.6, 0.0, 1.0);
    let loW = clamp((0.28 - tLum) / 0.28, 0.0, 1.0);
    c.r *= 1.0 + sw * (0.55 * hiW - 0.35 * loW);
    c.b *= 1.0 + sw * (-0.45 * hiW + 0.55 * loW);
  }
  if (abs(v2.x) > 0.001 || abs(v1.w) > 0.001) {
    let yNow = dot(c, vec3<f32>(0.2627, 0.6780, 0.0593));
    let maxC = max(c.r, max(c.g, c.b));
    let minC = min(c.r, min(c.g, c.b));
    let ch = select(0.0, (maxC - minC) / maxC, maxC > 1e-5);
    let sat = 1.0 + v2.x * 0.85 + v1.w * 0.85 * (1.0 - pow(ch, 1.3));
    c = max(vec3<f32>(0.0), vec3<f32>(yNow) + (c - vec3<f32>(yNow)) * sat);
  }
  return max(vec3<f32>(0.0), c);
}

fn rolloff(c: vec3<f32>, strength: f32) -> vec3<f32> {
  let lum = max(1e-5, dot(c, vec3<f32>(0.2627, 0.6780, 0.0593)));
  let peak = max(lum, max(c.r, max(c.g, c.b)));
  let sh = 0.72 - 0.14 * strength;
  if (peak <= sh) { return max(vec3<f32>(0.0), c); }
  let ex = peak - sh;
  let head = 1.0 - sh;
  let comp = sh + head * (ex / (ex + head * (1.0 + 0.45 * strength)));
  return max(vec3<f32>(0.0), c * (comp / peak));
}

fn gamutComp(cIn: vec3<f32>) -> vec3<f32> {
  var c = cIn;
  let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
  let mn = min(c.r, min(c.g, c.b));
  if (mn < 0.0 && lum > mn) { c = mix(vec3<f32>(lum), c, lum / (lum - mn + 1e-5)); }
  let mx = max(c.r, max(c.g, c.b));
  if (mx > 1.0 && mx > lum) {
    if (lum < 1.0) { c = mix(vec3<f32>(lum), c, (1.0 - lum) / (mx - lum + 1e-5)); }
    else { c = vec3<f32>(1.0); }
  }
  return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fsMain(in: VsOut) -> @location(0) vec4<f32> {
  let M_REC2020_FROM_SRGB = mat3x3<f32>(
    vec3<f32>(${REC2020_FROM_SRGB[0].toFixed(7)}, ${REC2020_FROM_SRGB[3].toFixed(7)}, ${REC2020_FROM_SRGB[6].toFixed(7)}),
    vec3<f32>(${REC2020_FROM_SRGB[1].toFixed(7)}, ${REC2020_FROM_SRGB[4].toFixed(7)}, ${REC2020_FROM_SRGB[7].toFixed(7)}),
    vec3<f32>(${REC2020_FROM_SRGB[2].toFixed(7)}, ${REC2020_FROM_SRGB[5].toFixed(7)}, ${REC2020_FROM_SRGB[8].toFixed(7)})
  );
  let M_SRGB_FROM_REC2020 = mat3x3<f32>(
    vec3<f32>(${SRGB_FROM_REC2020[0].toFixed(7)}, ${SRGB_FROM_REC2020[3].toFixed(7)}, ${SRGB_FROM_REC2020[6].toFixed(7)}),
    vec3<f32>(${SRGB_FROM_REC2020[1].toFixed(7)}, ${SRGB_FROM_REC2020[4].toFixed(7)}, ${SRGB_FROM_REC2020[7].toFixed(7)}),
    vec3<f32>(${SRGB_FROM_REC2020[2].toFixed(7)}, ${SRGB_FROM_REC2020[5].toFixed(7)}, ${SRGB_FROM_REC2020[8].toFixed(7)})
  );
  let M_P3_FROM_REC2020 = mat3x3<f32>(
    vec3<f32>(${P3_FROM_REC2020[0].toFixed(7)}, ${P3_FROM_REC2020[3].toFixed(7)}, ${P3_FROM_REC2020[6].toFixed(7)}),
    vec3<f32>(${P3_FROM_REC2020[1].toFixed(7)}, ${P3_FROM_REC2020[4].toFixed(7)}, ${P3_FROM_REC2020[7].toFixed(7)}),
    vec3<f32>(${P3_FROM_REC2020[2].toFixed(7)}, ${P3_FROM_REC2020[5].toFixed(7)}, ${P3_FROM_REC2020[8].toFixed(7)})
  );

  let rawPx = textureSampleLevel(imgTex, samp, in.uv, 0.0);
  let meta0 = params.u[28];
  let meta1 = params.u[29];
  let cmpMode = meta1.x;
  let splitPos = meta1.y;
  let overlayIdx = i32(floor(meta1.z + 0.5));
  let outP3 = (floor(meta1.w) % 2.0) > 0.5;
  let profCode = floor(meta1.w / 10.0);

  if ((cmpMode > 0.5 && cmpMode < 1.5) || (cmpMode > 1.5 && in.uv.x < splitPos)) {
    return vec4<f32>(rawPx.rgb, 1.0);
  }

  if (profCode > 0.5 && meta0.w > 0.5) {
    let lutOut = textureSampleLevel(lutTex, samp, clamp(rawPx.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).rgb;
    return vec4<f32>(clamp(mix(rawPx.rgb, lutOut, meta0.z), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  }

  var lin = max(vec3<f32>(0.0), M_REC2020_FROM_SRGB * srgbToLin3(rawPx.rgb));
  let clarity = params.u[3].z;
  let sharpen = params.u[3].w;
  if (abs(clarity) > 0.01 || sharpen > 0.01) {
    let px = meta0.xy;
    let yc = max(1e-5, dot(lin, vec3<f32>(0.2627, 0.6780, 0.0593)));
    let lumaW = vec3<f32>(0.2126, 0.7152, 0.0722);
    let avg3 = 0.25 * (
      dot(srgbToLin3(textureSampleLevel(imgTex, samp, in.uv + vec2<f32>(px.x * 2.5, 0.0), 0.0).rgb), lumaW) +
      dot(srgbToLin3(textureSampleLevel(imgTex, samp, in.uv - vec2<f32>(px.x * 2.5, 0.0), 0.0).rgb), lumaW) +
      dot(srgbToLin3(textureSampleLevel(imgTex, samp, in.uv + vec2<f32>(0.0, px.y * 2.5), 0.0).rgb), lumaW) +
      dot(srgbToLin3(textureSampleLevel(imgTex, samp, in.uv - vec2<f32>(0.0, px.y * 2.5), 0.0).rgb), lumaW)
    );
    let hf = 0.25 * (
      dot(srgbToLin3(textureSampleLevel(imgTex, samp, in.uv + vec2<f32>(px.x, 0.0), 0.0).rgb), lumaW) +
      dot(srgbToLin3(textureSampleLevel(imgTex, samp, in.uv - vec2<f32>(px.x, 0.0), 0.0).rgb), lumaW) +
      dot(srgbToLin3(textureSampleLevel(imgTex, samp, in.uv + vec2<f32>(0.0, px.y), 0.0).rgb), lumaW) +
      dot(srgbToLin3(textureSampleLevel(imgTex, samp, in.uv - vec2<f32>(0.0, px.y), 0.0).rgb), lumaW)
    );
    let gain = clarity * 0.62 * ((yc - avg3) / (yc + 0.08)) + sharpen * 1.05 * ((yc - hf) / (yc + 0.05));
    lin *= clamp(1.0 + gain, 0.4, 1.8);
  }

  lin = applyLayer(lin, params.u[0], params.u[1], params.u[2], params.u[3]);

  let m0 = textureSampleLevel(maskTex0, samp, in.uv, 0.0);
  let m1 = textureSampleLevel(maskTex1, samp, in.uv, 0.0);
  var masks = array<f32, 6>(m0.r, m0.g, m0.b, m0.a, m1.r, m1.g);
  var activeOverlay = 0.0;
  for (var i = 0; i < 6; i++) {
    let b = 4 + i * 4;
    if (params.u[b + 3].x > 0.5) {
      var w = masks[i];
      if (params.u[b + 3].y > 0.5) { w = 1.0 - w; }
      if (w > 0.002) {
        let lcol = applyLayer(lin, params.u[b], params.u[b + 1], params.u[b + 2], params.u[b + 3]);
        lin = mix(lin, lcol, w);
      }
      if (overlayIdx == i) { activeOverlay = w; }
    }
  }

  lin = rolloff(lin, 0.72);
  var outRgb = select(M_SRGB_FROM_REC2020 * lin, M_P3_FROM_REC2020 * lin, outP3);
  outRgb = linToSrgb3(gamutComp(outRgb));

  if (meta0.w > 0.5 && meta0.z > 0.001) {
    let lutCol = textureSampleLevel(lutTex, samp, clamp(outRgb, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).rgb;
    outRgb = mix(outRgb, lutCol, meta0.z);
  }
  if (overlayIdx >= 0) {
    outRgb = mix(outRgb, vec3<f32>(0.89, 0.63, 0.30), activeOverlay * 0.48);
  }
  return vec4<f32>(clamp(outRgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

export class PreviewRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.backend = 'cpu'; // 'webgpu' | 'webgl2' | 'cpu'
    this.width = 0;
    this.height = 0;
    this.maskW = 0;
    this.maskH = 0;
    this.lutSize = 2;
    this._sourceRgba = null;
    this._lastState = null;
  }

  async init() {
    if (await this._initWebGPU()) {
      this.backend = 'webgpu';
      return this.backend;
    }
    if (this._initWebGL2()) {
      this.backend = 'webgl2';
      return this.backend;
    }
    this.backend = 'cpu';
    this.ctx2d = this.canvas.getContext('2d');
    return this.backend;
  }

  async _initWebGPU() {
    if (!navigator.gpu) return false;
    let device = null;
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) return false;
      device = await adapter.requestDevice();
      device.addEventListener?.('uncapturederror', (e) => console.warn('WebGPU error:', e.error?.message || e));
      const format = navigator.gpu.getPreferredCanvasFormat();

      // Compile and validate everything first. If anything is rejected (a shader problem on this browser or GPU),
      // return false before the canvas is claimed, so the WebGL2 path can still use it.
      device.pushErrorScope('validation');
      const module = device.createShaderModule({ code: WGSL_SRC });
      const pipeline = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module, entryPoint: 'vsMain' },
        fragment: { module, entryPoint: 'fsMain', targets: [{ format }] },
        primitive: { topology: 'triangle-list' },
      });
      const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
      const uniformBuf = device.createBuffer({ size: UNIFORM_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const validationError = await device.popErrorScope();
      if (validationError) {
        console.warn('WebGPU shader/pipeline rejected, using WebGL2 instead:', validationError.message);
        device.destroy?.();
        return false;
      }

      const context = this.canvas.getContext('webgpu');
      if (!context) { device.destroy?.(); return false; }
      context.configure({ device, format, alphaMode: 'opaque' });

      this.gpu = { device, context, format, pipeline, sampler, uniformBuf, imgTex: null, maskTex0: null, maskTex1: null, lutTex: null, bindGroup: null };
      this._uploadGpuMasks([], 4, 4);
      this._uploadGpuLut(null, 2);
      return true;
    } catch (err) {
      console.warn('WebGPU unavailable, using WebGL2 instead:', err?.message || err);
      try { device?.destroy?.(); } catch { /* ignore */ }
      return false;
    }
  }

  _initWebGL2() {
    try {
      const gl = this.canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
      if (!gl) return false;
      const compile = (type, src) => {
        const sh = gl.createShader(type);
        gl.shaderSource(sh, src);
        gl.compileShader(sh);
        if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
          throw new Error(gl.getShaderInfoLog(sh) || 'GLSL compile failed');
        }
        return sh;
      };
      const prog = gl.createProgram();
      gl.attachShader(prog, compile(gl.VERTEX_SHADER, GLSL_VERT));
      gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, GLSL_FRAG));
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error('GLSL link failed');

      const makeTex2D = () => {
        const t = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        return t;
      };
      const imgTex = makeTex2D();
      const maskTex0 = makeTex2D();
      const maskTex1 = makeTex2D();
      const lutTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_3D, lutTex);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);

      // Default dummy 4x4 masks & 2x2x2 identity LUT
      gl.bindTexture(gl.TEXTURE_2D, maskTex0);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 2, 2, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(16));
      gl.bindTexture(gl.TEXTURE_2D, maskTex1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 2, 2, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(16));

      this.glState = {
        gl, prog, vao: gl.createVertexArray(),
        imgTex, maskTex0, maskTex1, lutTex,
        uLoc: gl.getUniformLocation(prog, 'uU'),
        uImage: gl.getUniformLocation(prog, 'uImage'),
        uMask0: gl.getUniformLocation(prog, 'uMask0'),
        uMask1: gl.getUniformLocation(prog, 'uMask1'),
        uLut: gl.getUniformLocation(prog, 'uLut'),
      };
      this._uploadGlLut(null, 2);
      return true;
    } catch {
      return false;
    }
  }

  uploadImageRgba(rgba, width, height) {
    this.width = width;
    this.height = height;
    this._sourceRgba = rgba;
    this.canvas.width = width;
    this.canvas.height = height;

    if (this.backend === 'webgpu') {
      const { device } = this.gpu;
      if (this.gpu.imgTex) this.gpu.imgTex.destroy();
      this.gpu.imgTex = device.createTexture({
        size: [width, height, 1],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      });
      device.queue.writeTexture({ texture: this.gpu.imgTex }, rgba, { bytesPerRow: width * 4 }, [width, height, 1]);
      this._rebuildBindGroup();
    } else if (this.backend === 'webgl2') {
      const { gl, imgTex } = this.glState;
      gl.bindTexture(gl.TEXTURE_2D, imgTex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
    }
  }

  uploadVideoFrame(videoEl) {
    const w = videoEl.videoWidth;
    const h = videoEl.videoHeight;
    if (!w || !h) return;
    if (this.width !== w || this.height !== h) {
      this.width = w;
      this.height = h;
      this.canvas.width = w;
      this.canvas.height = h;
      if (this.backend === 'webgpu') {
        if (this.gpu.imgTex) this.gpu.imgTex.destroy();
        this.gpu.imgTex = this.gpu.device.createTexture({
          size: [w, h, 1],
          format: 'rgba8unorm',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
        });
        this._rebuildBindGroup();
      }
    }
    if (this.backend === 'webgpu') {
      this.gpu.device.queue.copyExternalImageToTexture({ source: videoEl }, { texture: this.gpu.imgTex }, [w, h]);
    } else if (this.backend === 'webgl2') {
      const { gl, imgTex } = this.glState;
      gl.bindTexture(gl.TEXTURE_2D, imgTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, videoEl);
    } else if (this.ctx2d) {
      this.ctx2d.drawImage(videoEl, 0, 0, w, h);
    }
  }

  uploadMasks(layers, maskW, maskH) {
    const w = Math.max(2, maskW || 2);
    const h = Math.max(2, maskH || 2);
    this.maskW = w;
    this.maskH = h;
    if (this.backend === 'webgpu') {
      this._uploadGpuMasks(layers, w, h);
    } else if (this.backend === 'webgl2') {
      const pack0 = new Uint8Array(w * h * 4);
      const pack1 = new Uint8Array(w * h * 4);
      for (let i = 0; i < w * h; i++) {
        if (layers[0]?.maskBytes) pack0[i * 4 + 0] = layers[0].maskBytes[i] || 0;
        if (layers[1]?.maskBytes) pack0[i * 4 + 1] = layers[1].maskBytes[i] || 0;
        if (layers[2]?.maskBytes) pack0[i * 4 + 2] = layers[2].maskBytes[i] || 0;
        if (layers[3]?.maskBytes) pack0[i * 4 + 3] = layers[3].maskBytes[i] || 0;
        if (layers[4]?.maskBytes) pack1[i * 4 + 0] = layers[4].maskBytes[i] || 0;
        if (layers[5]?.maskBytes) pack1[i * 4 + 1] = layers[5].maskBytes[i] || 0;
      }
      const { gl, maskTex0, maskTex1 } = this.glState;
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.bindTexture(gl.TEXTURE_2D, maskTex0);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, pack0);
      gl.bindTexture(gl.TEXTURE_2D, maskTex1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, pack1);
    }
  }

  _uploadGpuMasks(layers, w, h) {
    const { device } = this.gpu;
    const pack0 = new Uint8Array(w * h * 4);
    const pack1 = new Uint8Array(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      if (layers[0]?.maskBytes) pack0[i * 4 + 0] = layers[0].maskBytes[i] || 0;
      if (layers[1]?.maskBytes) pack0[i * 4 + 1] = layers[1].maskBytes[i] || 0;
      if (layers[2]?.maskBytes) pack0[i * 4 + 2] = layers[2].maskBytes[i] || 0;
      if (layers[3]?.maskBytes) pack0[i * 4 + 3] = layers[3].maskBytes[i] || 0;
      if (layers[4]?.maskBytes) pack1[i * 4 + 0] = layers[4].maskBytes[i] || 0;
      if (layers[5]?.maskBytes) pack1[i * 4 + 1] = layers[5].maskBytes[i] || 0;
    }
    if (!this.gpu.maskTex0 || this.gpu.maskTex0.width !== w || this.gpu.maskTex0.height !== h) {
      this.gpu.maskTex0?.destroy();
      this.gpu.maskTex1?.destroy();
      this.gpu.maskTex0 = device.createTexture({ size: [w, h, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      this.gpu.maskTex1 = device.createTexture({ size: [w, h, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      this._rebuildBindGroup();
    }
    device.queue.writeTexture({ texture: this.gpu.maskTex0 }, pack0, { bytesPerRow: w * 4 }, [w, h, 1]);
    device.queue.writeTexture({ texture: this.gpu.maskTex1 }, pack1, { bytesPerRow: w * 4 }, [w, h, 1]);
  }

  uploadLut(tableFloat, size) {
    if (this.backend === 'webgpu') this._uploadGpuLut(tableFloat, size);
    else if (this.backend === 'webgl2') this._uploadGlLut(tableFloat, size);
  }

  _toRgba8Lut(tableFloat, size) {
    const n = size || 2;
    const u8 = new Uint8Array(n * n * n * 4);
    if (!tableFloat) {
      for (let b = 0; b < n; b++) for (let g = 0; g < n; g++) for (let r = 0; r < n; r++) {
        const i = ((b * n + g) * n + r) * 4;
        u8[i] = Math.round((r / (n - 1)) * 255);
        u8[i + 1] = Math.round((g / (n - 1)) * 255);
        u8[i + 2] = Math.round((b / (n - 1)) * 255);
        u8[i + 3] = 255;
      }
    } else {
      for (let i = 0; i < tableFloat.length; i++) u8[i] = Math.max(0, Math.min(255, Math.round(tableFloat[i] * 255)));
    }
    return { n, u8 };
  }

  _uploadGpuLut(tableFloat, size) {
    const { n, u8 } = this._toRgba8Lut(tableFloat, size);
    const { device } = this.gpu;
    if (!this.gpu.lutTex || this.gpu.lutTex.width !== n) {
      this.gpu.lutTex?.destroy();
      this.gpu.lutTex = device.createTexture({ dimension: '3d', size: [n, n, n], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      this._rebuildBindGroup();
    }
    device.queue.writeTexture({ texture: this.gpu.lutTex }, u8, { bytesPerRow: n * 4, rowsPerImage: n }, [n, n, n]);
  }

  _uploadGlLut(tableFloat, size) {
    const { n, u8 } = this._toRgba8Lut(tableFloat, size);
    const { gl, lutTex } = this.glState;
    gl.bindTexture(gl.TEXTURE_3D, lutTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA, n, n, n, 0, gl.RGBA, gl.UNSIGNED_BYTE, u8);
  }

  _rebuildBindGroup() {
    const g = this.gpu;
    if (!g || !g.imgTex || !g.maskTex0 || !g.maskTex1 || !g.lutTex) return;
    g.bindGroup = g.device.createBindGroup({
      layout: g.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: g.uniformBuf } },
        { binding: 1, resource: g.sampler },
        { binding: 2, resource: g.imgTex.createView() },
        { binding: 3, resource: g.maskTex0.createView() },
        { binding: 4, resource: g.maskTex1.createView() },
        { binding: 5, resource: g.lutTex.createView() },
      ],
    });
  }

  render(state) {
    if (!this.width || !this.height) return;
    this._lastState = state;
    const uniforms = packUniforms({ ...state, width: this.width, height: this.height });

    if (this.backend === 'webgpu' && this.gpu.bindGroup) {
      const g = this.gpu;
      g.device.queue.writeBuffer(g.uniformBuf, 0, uniforms);
      const enc = g.device.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [{
          view: g.context.getCurrentTexture().createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0.04, g: 0.05, b: 0.06, a: 1 },
        }],
      });
      pass.setPipeline(g.pipeline);
      pass.setBindGroup(0, g.bindGroup);
      pass.draw(3);
      pass.end();
      g.device.queue.submit([enc.finish()]);
      return;
    }

    if (this.backend === 'webgl2') {
      const { gl, prog, vao, imgTex, maskTex0, maskTex1, lutTex, uLoc, uImage, uMask0, uMask1, uLut } = this.glState;
      gl.viewport(0, 0, this.width, this.height);
      gl.useProgram(prog);
      gl.bindVertexArray(vao);
      gl.uniform4fv(uLoc, uniforms);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, imgTex); gl.uniform1i(uImage, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, maskTex0); gl.uniform1i(uMask0, 1);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, maskTex1); gl.uniform1i(uMask1, 2);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_3D, lutTex); gl.uniform1i(uLut, 3);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      return;
    }

    if (this.ctx2d && this._sourceRgba) {
      if (state.compareMode === 'original') {
        this.ctx2d.putImageData(new ImageData(new Uint8ClampedArray(this._sourceRgba), this.width, this.height), 0, 0);
        return;
      }
      let processed;
      if (state.cameraProfile !== 'standard' && state.hasLut && state.lutTable) {
        processed = new Uint8ClampedArray(this.width * this.height * 4);
        const s = state.lutStrength;
        for (let i = 0; i < this.width * this.height; i++) {
          const p = i * 4;
          const r = this._sourceRgba[p] / 255, g = this._sourceRgba[p + 1] / 255, b = this._sourceRgba[p + 2] / 255;
          const [lr, lg, lb] = sampleCubeLutTrilinear(state.lutTable, state.lutSize, r, g, b);
          processed[p] = Math.round((r * (1 - s) + lr * s) * 255);
          processed[p + 1] = Math.round((g * (1 - s) + lg * s) * 255);
          processed[p + 2] = Math.round((b * (1 - s) + lb * s) * 255);
          processed[p + 3] = 255;
        }
      } else {
        processed = processTileCpu({
          srcRgba: this._sourceRgba,
          srcWidth: this.width,
          srcHeight: this.height,
          fullWidth: this.width,
          fullHeight: this.height,
          globalAdj: state.globalAdj,
          layers: state.layers,
          lookLut: state.hasLut ? { table: state.lutTable, size: state.lutSize, strength: state.lutStrength } : null,
          outputSpace: state.outputSpace,
          outputBpc: 8,
        });
      }
      if (state.overlayLayerIdx >= 0 && state.layers[state.overlayLayerIdx]?.maskBytes) {
        const l = state.layers[state.overlayLayerIdx];
        for (let y = 0; y < this.height; y++) {
          const my = Math.min(l.maskHeight - 1, Math.floor((y / this.height) * l.maskHeight));
          for (let x = 0; x < this.width; x++) {
            const mx = Math.min(l.maskWidth - 1, Math.floor((x / this.width) * l.maskWidth));
            let w = (l.maskBytes[my * l.maskWidth + mx] || 0) / 255;
            if (l.invert) w = 1 - w;
            const i = (y * this.width + x) * 4;
            const t = w * 0.48;
            processed[i] = Math.round(processed[i] * (1 - t) + 226 * t);
            processed[i + 1] = Math.round(processed[i + 1] * (1 - t) + 160 * t);
            processed[i + 2] = Math.round(processed[i + 2] * (1 - t) + 76 * t);
          }
        }
      }
      this.ctx2d.putImageData(new ImageData(processed, this.width, this.height), 0, 0);
    }
  }

  /**
   * Read back rendered preview pixels for live Waveform & Vectorscope scopes.
   */
  readPreviewRgba() {
    if (!this.width || !this.height) return null;
    if (this.backend === 'webgl2') {
      const { gl } = this.glState;
      const out = new Uint8ClampedArray(this.width * this.height * 4);
      gl.readPixels(0, 0, this.width, this.height, gl.RGBA, gl.UNSIGNED_BYTE, out);
      // WebGL readPixels is bottom-up; scopes only care about x col & color distribution, flip y quickly
      const rowBytes = this.width * 4;
      const tmp = new Uint8Array(rowBytes);
      for (let y = 0; y < (this.height >> 1); y++) {
        const top = y * rowBytes;
        const bot = (this.height - 1 - y) * rowBytes;
        tmp.set(out.subarray(top, top + rowBytes));
        out.copyWithin(top, bot, bot + rowBytes);
        out.set(tmp, bot);
      }
      return { data: out, width: this.width, height: this.height };
    }
    if (this.ctx2d) {
      return { data: this.ctx2d.getImageData(0, 0, this.width, this.height).data, width: this.width, height: this.height };
    }
    // WebGPU fast downsampled CPU mirror for instant scope readback
    if (this._sourceRgba && this._lastState) {
      const sw = Math.min(256, this.width);
      const sh = Math.max(1, Math.round((this.height / this.width) * sw));
      const small = new Uint8ClampedArray(sw * sh * 4);
      for (let y = 0; y < sh; y++) {
        const sy = Math.min(this.height - 1, Math.floor((y / sh) * this.height));
        for (let x = 0; x < sw; x++) {
          const sx = Math.min(this.width - 1, Math.floor((x / sw) * this.width));
          const si = (sy * this.width + sx) * 4;
          const di = (y * sw + x) * 4;
          small[di] = this._sourceRgba[si]; small[di + 1] = this._sourceRgba[si + 1]; small[di + 2] = this._sourceRgba[si + 2]; small[di + 3] = 255;
        }
      }
      if (this._lastState.cameraProfile !== 'standard' && this._lastState.hasLut && this._lastState.lutTable) {
        const s = this._lastState.lutStrength;
        for (let i = 0; i < sw * sh; i++) {
          const p = i * 4;
          const r = small[p] / 255, g = small[p + 1] / 255, b = small[p + 2] / 255;
          const [lr, lg, lb] = sampleCubeLutTrilinear(this._lastState.lutTable, this._lastState.lutSize, r, g, b);
          small[p] = Math.round((r * (1 - s) + lr * s) * 255);
          small[p + 1] = Math.round((g * (1 - s) + lg * s) * 255);
          small[p + 2] = Math.round((b * (1 - s) + lb * s) * 255);
        }
        return { data: small, width: sw, height: sh };
      }
      const data = processTileCpu({
        srcRgba: small,
        srcWidth: sw,
        srcHeight: sh,
        fullWidth: sw,
        fullHeight: sh,
        globalAdj: this._lastState.globalAdj,
        layers: this._lastState.layers,
        lookLut: this._lastState.hasLut
          ? { table: this._lastState.lutTable, size: this._lastState.lutSize, strength: this._lastState.lutStrength }
          : null,
        outputSpace: this._lastState.outputSpace,
        outputBpc: 8,
      });
      return { data, width: sw, height: sh };
    }
    return null;
  }
}
