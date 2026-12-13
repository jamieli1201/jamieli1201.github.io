/**
 * Minimal, spec-compliant ICC v2.4 RGB Matrix-TRC Profile generator
 * for sRGB IEC61966-2.1 and Display P3 (D65 adapted to ICC D50 PCS via Bradford CAT).
 */
import { XYZ_FROM_SRGB, XYZ_FROM_P3, mat3Mul, mat3Inv, mat3MulVec, srgbToLinear } from './color.js';

const BRADFORD = new Float64Array([
   0.8951,  0.2664, -0.1614,
  -0.7502,  1.7135,  0.0367,
   0.0389, -0.0685,  1.0296,
]);
const BRADFORD_INV = mat3Inv(BRADFORD);

// D65 source white -> ICC D50 PCS white
const W_D65 = [0.95047, 1.00000, 1.08883];
const W_D50 = [0.96420, 1.00000, 0.82490];

function bradfordD65ToD50Matrix() {
  const [rS, gS, bS] = mat3MulVec(BRADFORD, ...W_D65);
  const [rD, gD, bD] = mat3MulVec(BRADFORD, ...W_D50);
  const diag = new Float64Array([
    rD / rS, 0, 0,
    0, gD / gS, 0,
    0, 0, bD / bS,
  ]);
  return mat3Mul(BRADFORD_INV, mat3Mul(diag, BRADFORD));
}

const ADAPT_D65_D50 = bradfordD65ToD50Matrix();

function writeU32BE(arr, off, val) {
  arr[off] = (val >>> 24) & 0xff;
  arr[off + 1] = (val >>> 16) & 0xff;
  arr[off + 2] = (val >>> 8) & 0xff;
  arr[off + 3] = val & 0xff;
}

function writeU16BE(arr, off, val) {
  arr[off] = (val >>> 8) & 0xff;
  arr[off + 1] = val & 0xff;
}

function writeS15Fixed16(arr, off, num) {
  const fixed = Math.round(num * 65536);
  writeU32BE(arr, off, fixed >>> 0);
}

function asciiBytes(str) {
  const out = new Uint8Array(str.length);
  for (let i = 0; i < str.length; i++) out[i] = str.charCodeAt(i) & 0x7f;
  return out;
}

function makeTextTag(str) {
  const txt = asciiBytes(str + '\0');
  const out = new Uint8Array(8 + txt.length);
  out.set(asciiBytes('text'), 0);
  out.set(txt, 8);
  return out;
}

function makeDescTag(str) {
  // ICC v2 'desc' type: 'desc' + 4 zero + len(incl NUL) + ascii + NUL + 67 zero bytes for unicode/script
  const asc = asciiBytes(str + '\0');
  const out = new Uint8Array(12 + asc.length + 67);
  out.set(asciiBytes('desc'), 0);
  writeU32BE(out, 8, asc.length);
  out.set(asc, 12);
  return out;
}

function makeXyzTag(X, Y, Z) {
  const out = new Uint8Array(20);
  out.set(asciiBytes('XYZ '), 0);
  writeS15Fixed16(out, 8, X);
  writeS15Fixed16(out, 12, Y);
  writeS15Fixed16(out, 16, Z);
  return out;
}

function makeSrgbCurvTag(entries = 256) {
  // 'curv' type with 256 u16 entries encoding exact IEC 61966-2-1 sRGB EOTF
  const out = new Uint8Array(12 + entries * 2);
  out.set(asciiBytes('curv'), 0);
  writeU32BE(out, 8, entries);
  for (let i = 0; i < entries; i++) {
    const v = Math.max(0, Math.min(1, srgbToLinear(i / (entries - 1))));
    writeU16BE(out, 12 + i * 2, Math.round(v * 65535));
  }
  return out;
}

function makeSf32Tag(mat9) {
  const out = new Uint8Array(8 + 36);
  out.set(asciiBytes('sf32'), 0);
  for (let i = 0; i < 9; i++) writeS15Fixed16(out, 8 + i * 4, mat9[i]);
  return out;
}

const _profileCache = new Map();

/**
 * Build a complete ICC v2.4 profile Uint8Array for 'srgb' or 'p3'.
 */
export function getIccProfile(space = 'srgb') {
  const key = space === 'p3' ? 'p3' : 'srgb';
  if (_profileCache.has(key)) return _profileCache.get(key);

  const srcXyz = key === 'p3' ? XYZ_FROM_P3 : XYZ_FROM_SRGB;
  const adapted = mat3Mul(ADAPT_D65_D50, srcXyz);
  const label = key === 'p3' ? 'Display P3 (Retouch Room)' : 'sRGB IEC61966-2.1 (Retouch Room)';

  const trc = makeSrgbCurvTag(256);
  const tags = [
    ['desc', makeDescTag(label)],
    ['cprt', makeTextTag('Public Domain / Retouch Room Generated Profile')],
    ['wtpt', makeXyzTag(W_D50[0], W_D50[1], W_D50[2])],
    ['bkpt', makeXyzTag(0, 0, 0)],
    ['rXYZ', makeXyzTag(adapted[0], adapted[3], adapted[6])],
    ['gXYZ', makeXyzTag(adapted[1], adapted[4], adapted[7])],
    ['bXYZ', makeXyzTag(adapted[2], adapted[5], adapted[8])],
    ['rTRC', trc],
    ['gTRC', trc],
    ['bTRC', trc],
    ['chad', makeSf32Tag(ADAPT_D65_D50)],
  ];

  const headerSize = 128;
  const tableSize = 4 + tags.length * 12;
  let cursor = headerSize + tableSize;
  const tagRecords = [];

  for (const [sig, data] of tags) {
    const padLen = (4 - (data.length % 4)) % 4;
    tagRecords.push({ sig, data, offset: cursor, size: data.length, padLen });
    cursor += data.length + padLen;
  }

  const profile = new Uint8Array(cursor);
  // 128-byte ICC header
  writeU32BE(profile, 0, cursor);
  profile.set(asciiBytes('none'), 4); // Preferred CMM
  writeU32BE(profile, 8, 0x02400000); // Version 2.4.0
  profile.set(asciiBytes('mntr'), 12); // Display device
  profile.set(asciiBytes('RGB '), 16); // Color space
  profile.set(asciiBytes('XYZ '), 20); // PCS
  // Date: 2026-01-01
  writeU16BE(profile, 24, 2026);
  writeU16BE(profile, 26, 1);
  writeU16BE(profile, 28, 1);
  profile.set(asciiBytes('acsp'), 36); // Magic
  profile.set(asciiBytes('APPL'), 40); // Primary platform
  writeU32BE(profile, 64, 0); // Rendering intent: Perceptual
  // PCS illuminant D50
  writeS15Fixed16(profile, 68, W_D50[0]);
  writeS15Fixed16(profile, 72, W_D50[1]);
  writeS15Fixed16(profile, 76, W_D50[2]);
  profile.set(asciiBytes('RTCH'), 80); // Creator

  // Tag count & table
  writeU32BE(profile, headerSize, tagRecords.length);
  for (let i = 0; i < tagRecords.length; i++) {
    const rec = tagRecords[i];
    const row = headerSize + 4 + i * 12;
    profile.set(asciiBytes(rec.sig), row);
    writeU32BE(profile, row + 4, rec.offset);
    writeU32BE(profile, row + 8, rec.size);
    profile.set(rec.data, rec.offset);
  }

  _profileCache.set(key, profile);
  return profile;
}
