/**
 * Zero-dependency TIFF / EXIF / Sony ARW / DNG binary parser and EXIF sanitizer.
 * Works for ANY Sony camera (including ILCE-7RM6 / a7R VI) by parsing the standard
 * TIFF IFD tree and locating the largest embedded JPEG preview + EXIF metadata,
 * and builds clean sanitized EXIF blocks (stripping GPS by default on export).
 */

const TYPE_SIZES = {
  1: 1, // BYTE
  2: 1, // ASCII
  3: 2, // SHORT
  4: 4, // LONG
  5: 8, // RATIONAL
  6: 1, // SBYTE
  7: 1, // UNDEFINED
  8: 2, // SSHORT
  9: 4, // SLONG
  10: 8, // SRATIONAL
  11: 4, // FLOAT
  12: 8, // DOUBLE
};

function readU16(view, off, le) {
  return view.getUint16(off, le);
}
function readU32(view, off, le) {
  return view.getUint32(off, le);
}
function readI32(view, off, le) {
  return view.getInt32(off, le);
}

function readAscii(bytes, off, len) {
  let end = Math.min(bytes.length, off + len);
  while (end > off && bytes[end - 1] === 0) end--;
  let s = '';
  for (let i = off; i < end; i++) {
    const c = bytes[i];
    if (c === 0) break;
    s += String.fromCharCode(c);
  }
  return s.trim();
}

function parseIfd(bytes, view, tiffBase, ifdRelOff, le) {
  const abs = tiffBase + ifdRelOff;
  if (abs < 0 || abs + 2 > bytes.length) return { entries: [], nextOffset: 0 };
  const count = readU16(view, abs, le);
  const entries = [];
  for (let i = 0; i < count; i++) {
    const eOff = abs + 2 + i * 12;
    if (eOff + 12 > bytes.length) break;
    const tag = readU16(view, eOff, le);
    const type = readU16(view, eOff + 2, le);
    const cnt = readU32(view, eOff + 4, le);
    const unit = TYPE_SIZES[type] || 1;
    const byteLen = cnt * unit;
    const valOffset = byteLen <= 4 ? eOff + 8 : tiffBase + readU32(view, eOff + 8, le);
    entries.push({ tag, type, count: cnt, byteLen, valOffset, raw4: readU32(view, eOff + 8, le) });
  }
  const nextPos = abs + 2 + count * 12;
  const nextOffset = nextPos + 4 <= bytes.length ? readU32(view, nextPos, le) : 0;
  return { entries, nextOffset };
}

function readTagValue(bytes, view, entry, le) {
  const { type, count, valOffset, byteLen } = entry;
  if (valOffset < 0 || valOffset + byteLen > bytes.length) return null;
  if (type === 2) return readAscii(bytes, valOffset, count);
  if (type === 3) {
    if (count === 1) return readU16(view, valOffset, le);
    const out = [];
    for (let i = 0; i < count; i++) out.push(readU16(view, valOffset + i * 2, le));
    return out;
  }
  if (type === 4) {
    if (count === 1) return readU32(view, valOffset, le);
    const out = [];
    for (let i = 0; i < count; i++) out.push(readU32(view, valOffset + i * 4, le));
    return out;
  }
  if (type === 5) {
    const readRat = (o) => {
      const n = readU32(view, o, le);
      const d = readU32(view, o + 4, le);
      return d ? [n, d, n / d] : [n, 1, n];
    };
    if (count === 1) return readRat(valOffset);
    const out = [];
    for (let i = 0; i < count; i++) out.push(readRat(valOffset + i * 8));
    return out;
  }
  if (type === 10) {
    const readSRat = (o) => {
      const n = readI32(view, o, le);
      const d = readI32(view, o + 4, le);
      return d ? [n, d, n / d] : [n, 1, n];
    };
    if (count === 1) return readSRat(valOffset);
    const out = [];
    for (let i = 0; i < count; i++) out.push(readSRat(valOffset + i * 8));
    return out;
  }
  return null;
}

/**
 * Read JPEG SOF dimensions (width, height) from a JPEG Uint8Array.
 */
function probeJpegDims(bytes, start, len) {
  const end = Math.min(bytes.length, start + len);
  if (start + 4 > end || bytes[start] !== 0xff || bytes[start + 1] !== 0xd8) return null;
  let pos = start + 2;
  while (pos + 4 < end) {
    if (bytes[pos] !== 0xff) { pos++; continue; }
    while (pos < end && bytes[pos] === 0xff) pos++;
    if (pos >= end) break;
    const marker = bytes[pos++];
    if (marker === 0xd9 || marker === 0xda) break; // EOI or SOS
    if (marker === 0x00 || (marker >= 0xd0 && marker <= 0xd7)) continue;
    if (pos + 2 > end) break;
    const segLen = (bytes[pos] << 8) | bytes[pos + 1];
    if (marker === 0xc0 || marker === 0xc1 || marker === 0xc2) {
      if (pos + 7 <= end) {
        const h = (bytes[pos + 3] << 8) | bytes[pos + 4];
        const w = (bytes[pos + 5] << 8) | bytes[pos + 6];
        return { width: w, height: h };
      }
    }
    pos += Math.max(2, segLen);
  }
  return { width: 0, height: 0 };
}

/**
 * Find TIFF base offset inside JPEG APP1 (if input is JPEG) or 0 (if TIFF/ARW/DNG).
 */
export function locateTiffHeader(bytes) {
  if (bytes.length < 12) return null;
  // Direct TIFF / ARW / DNG
  if ((bytes[0] === 0x49 && bytes[1] === 0x49 && bytes[2] === 0x2a && bytes[3] === 0x00) ||
      (bytes[0] === 0x4d && bytes[1] === 0x4d && bytes[2] === 0x00 && bytes[3] === 0x2a)) {
    return { tiffBase: 0, le: bytes[0] === 0x49, isJpeg: false };
  }
  // JPEG container: scan APP1 Exif\0\0
  if (bytes[0] === 0xff && bytes[1] === 0xd8) {
    let pos = 2;
    while (pos + 4 < bytes.length && pos < 256 * 1024) {
      if (bytes[pos] !== 0xff) break;
      const marker = bytes[pos + 1];
      if (marker === 0xda || marker === 0xd9) break;
      const segLen = (bytes[pos + 2] << 8) | bytes[pos + 3];
      if (marker === 0xe1 && pos + 10 < bytes.length) {
        if (bytes[pos + 4] === 0x45 && bytes[pos + 5] === 0x78 &&
            bytes[pos + 6] === 0x69 && bytes[pos + 7] === 0x66 &&
            bytes[pos + 8] === 0x00 && bytes[pos + 9] === 0x00) {
          const base = pos + 10;
          const le = bytes[base] === 0x49;
          return { tiffBase: base, le, isJpeg: true };
        }
      }
      pos += 2 + Math.max(2, segLen);
    }
  }
  return null;
}

/**
 * Parse EXIF metadata + extract largest embedded JPEG preview (if present) from ARW/DNG/TIFF/JPEG bytes.
 */
export function parseImageMetadataAndPreview(bytes) {
  const header = locateTiffHeader(bytes);
  const meta = {
    make: '',
    model: '',
    lens: '',
    focalLengthMm: null,
    fNumber: null,
    exposureTime: null,
    iso: null,
    dateTime: '',
    orientation: 1,
    hasGps: false,
    isRawContainer: false,
    isDng: false,
    width: 0,
    height: 0,
    previewJpeg: null,
    previewWidth: 0,
    previewHeight: 0,
  };
  if (!header) return meta;

  const { tiffBase, le, isJpeg } = header;
  meta.isRawContainer = !isJpeg;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const firstIfd = readU32(view, tiffBase + 4, le);

  const jpegCandidates = [];
  const visitedIfds = new Set();

  const inspectIfd = (relOff, kind = 'main') => {
    if (!relOff || visitedIfds.has(relOff) || visitedIfds.size > 24) return;
    visitedIfds.add(relOff);
    const { entries, nextOffset } = parseIfd(bytes, view, tiffBase, relOff, le);
    const byTag = new Map(entries.map((e) => [e.tag, e]));

    // Metadata extraction
    const str = (t) => {
      const e = byTag.get(t);
      if (!e) return '';
      const v = readTagValue(bytes, view, e, le);
      return typeof v === 'string' ? v : '';
    };
    const num = (t) => {
      const e = byTag.get(t);
      if (!e) return null;
      const v = readTagValue(bytes, view, e, le);
      if (typeof v === 'number') return v;
      if (Array.isArray(v) && typeof v[2] === 'number') return v[2];
      return null;
    };

    if (kind === 'main' || kind === 'sub') {
      if (!meta.make) meta.make = str(271);
      if (!meta.model) meta.model = str(272);
      if (!meta.dateTime) meta.dateTime = str(306);
      const orient = num(274);
      if (orient && meta.orientation === 1) meta.orientation = orient;
      if (byTag.has(50706)) meta.isDng = true;
      const w = num(256), h = num(257);
      if (w && h && !byTag.has(50706) && w > meta.width) {
        // Keep raw sensor/main dimensions if present
        meta.width = w; meta.height = h;
      }
      // SubIFD pointers (330)
      if (byTag.has(330)) {
        const subOffs = readTagValue(bytes, view, byTag.get(330), le);
        const list = Array.isArray(subOffs) ? subOffs : (typeof subOffs === 'number' ? [subOffs] : []);
        for (const so of list) inspectIfd(so, 'sub');
      }
      // ExifIFD pointer (34665)
      if (byTag.has(34665)) {
        const exifOff = num(34665);
        if (exifOff) inspectIfd(exifOff, 'exif');
      }
      // GPSIFD pointer (34853)
      if (byTag.has(34853)) {
        meta.hasGps = true;
      }
      // Embedded JPEG via 513/514 (JPEGInterchangeFormat) or 273/279 with Compression 6/7
      const jOff = num(513), jLen = num(514);
      if (jOff && jLen && tiffBase + jOff + jLen <= bytes.length) {
        jpegCandidates.push({ start: tiffBase + jOff, len: jLen });
      }
      const comp = num(259);
      if ((comp === 6 || comp === 7) && byTag.has(273) && byTag.has(279)) {
        const sOff = num(273), sLen = num(279);
        if (typeof sOff === 'number' && typeof sLen === 'number' && tiffBase + sOff + sLen <= bytes.length) {
          jpegCandidates.push({ start: tiffBase + sOff, len: sLen });
        }
      }
    }

    if (kind === 'exif') {
      const dto = str(36867) || str(36868);
      if (dto) meta.dateTime = dto;
      const lens = str(42036);
      if (lens) meta.lens = lens;
      const fl = num(37386);
      if (fl) meta.focalLengthMm = Math.round(fl * 10) / 10;
      const fn = num(33437);
      if (fn) meta.fNumber = Math.round(fn * 10) / 10;
      const exp = readTagValue(bytes, view, byTag.get(33434) || {}, le);
      if (Array.isArray(exp) && exp.length >= 3) {
        meta.exposureTime = exp[2];
      }
      const iso = readTagValue(bytes, view, byTag.get(34855) || {}, le);
      if (typeof iso === 'number') meta.iso = iso;
      else if (Array.isArray(iso) && iso.length) meta.iso = iso[0];
    }

    if (nextOffset) inspectIfd(nextOffset, 'ifd1');
  };

  inspectIfd(firstIfd, 'main');

  // Sony ARW files also sometimes store a full-res or large preview JPEG in StripOffsets / MakerNote
  // or immediately after IFDs; if no large JPEG was found in IFDs, scan bounded header regions.
  if (!isJpeg && jpegCandidates.length === 0) {
    for (let i = 0; i < bytes.length - 128; i++) {
      if (bytes[i] === 0xff && bytes[i + 1] === 0xd8 && bytes[i + 2] === 0xff) {
        // Find matching EOI
        let end = i + 4;
        while (end < bytes.length - 1) {
          if (bytes[end] === 0xff && bytes[end + 1] === 0xd9) {
            end += 2;
            break;
          }
          end++;
        }
        if (end - i > 8192) {
          jpegCandidates.push({ start: i, len: end - i });
          i = end;
        }
      }
    }
  }

  // Choose highest-pixel-area valid JPEG preview
  let bestArea = -1;
  for (const cand of jpegCandidates) {
    const dims = probeJpegDims(bytes, cand.start, cand.len);
    if (!dims) continue;
    const area = (dims.width || 1) * (dims.height || 1) + cand.len * 0.001;
    if (area > bestArea) {
      bestArea = area;
      meta.previewJpeg = bytes.slice(cand.start, cand.start + cand.len);
      meta.previewWidth = dims.width;
      meta.previewHeight = dims.height;
    }
  }

  return meta;
}

/**
 * Format exposure time cleanly (e.g., 1/250 s, 0.5 s, 15 s).
 */
export function formatShutter(sec) {
  if (!sec || !Number.isFinite(sec)) return '';
  if (sec >= 0.7) return `${Math.round(sec * 10) / 10}s`;
  const denom = Math.round(1 / sec);
  return `1/${denom}s`;
}

/**
 * Build a clean standard TIFF/EXIF payload (little-endian) from extracted metadata.
 * When stripGps is true (default), GPS tags are completely omitted from output bytes.
 */
export function buildSanitizedTiffExif(meta, { width = 0, height = 0, stripGps = true, rawBytes = null } = {}) {
  // If user explicitly chose to keep GPS AND source was JPEG with original EXIF, we could preserve raw APP1;
  // otherwise build a crisp, clean, standard TIFF EXIF structure with camera/lens/exposure tags and NO GPS.
  if (!stripGps && rawBytes) {
    const loc = locateTiffHeader(rawBytes);
    if (loc && loc.isJpeg) {
      // Extract original APP1 TIFF bytes directly
      const pos = loc.tiffBase - 6;
      if (pos >= 4) {
        const segLen = (rawBytes[pos - 2] << 8) | rawBytes[pos - 1];
        return rawBytes.slice(loc.tiffBase, loc.tiffBase + segLen - 8);
      }
    }
  }

  const encoder = new TextEncoder();
  const extraChunks = [];
  let extraOffset = 0;

  const allocExtra = (u8) => {
    const off = extraOffset;
    extraChunks.push(u8);
    extraOffset += u8.length + (u8.length % 2);
    if (u8.length % 2) extraChunks.push(new Uint8Array([0]));
    return off;
  };

  // Build ExifIFD entries
  const exifEntries = [];
  if (meta?.exposureTime) {
    const n = meta.exposureTime >= 1 ? Math.round(meta.exposureTime * 1000) : 1000;
    const d = meta.exposureTime >= 1 ? 1000 : Math.max(1, Math.round(1000 / meta.exposureTime));
    const buf = new Uint8Array(8);
    new DataView(buf.buffer).setUint32(0, n, true);
    new DataView(buf.buffer).setUint32(4, d, true);
    exifEntries.push({ tag: 33434, type: 5, count: 1, extra: allocExtra(buf) });
  }
  if (meta?.fNumber) {
    const buf = new Uint8Array(8);
    new DataView(buf.buffer).setUint32(0, Math.round(meta.fNumber * 10), true);
    new DataView(buf.buffer).setUint32(4, 10, true);
    exifEntries.push({ tag: 33437, type: 5, count: 1, extra: allocExtra(buf) });
  }
  if (meta?.iso) {
    exifEntries.push({ tag: 34855, type: 3, count: 1, inlineVal: Math.min(65535, Math.round(meta.iso)) });
  }
  if (meta?.dateTime) {
    const b = encoder.encode(meta.dateTime.slice(0, 19) + '\0');
    exifEntries.push({ tag: 36867, type: 2, count: b.length, extra: b.length <= 4 ? null : allocExtra(b), inlineBytes: b });
  }
  if (meta?.focalLengthMm) {
    const buf = new Uint8Array(8);
    new DataView(buf.buffer).setUint32(0, Math.round(meta.focalLengthMm * 10), true);
    new DataView(buf.buffer).setUint32(4, 10, true);
    exifEntries.push({ tag: 37386, type: 5, count: 1, extra: allocExtra(buf) });
  }
  if (meta?.lens) {
    const b = encoder.encode(meta.lens.slice(0, 64) + '\0');
    exifEntries.push({ tag: 42036, type: 2, count: b.length, extra: b.length <= 4 ? null : allocExtra(b), inlineBytes: b });
  }
  exifEntries.sort((a, b) => a.tag - b.tag);

  // Build IFD0 entries
  const ifd0Entries = [];
  if (width) ifd0Entries.push({ tag: 256, type: 4, count: 1, inlineVal: width });
  if (height) ifd0Entries.push({ tag: 257, type: 4, count: 1, inlineVal: height });
  if (meta?.make) {
    const b = encoder.encode(meta.make.slice(0, 48) + '\0');
    ifd0Entries.push({ tag: 271, type: 2, count: b.length, extra: b.length <= 4 ? null : allocExtra(b), inlineBytes: b });
  }
  if (meta?.model) {
    const b = encoder.encode(meta.model.slice(0, 48) + '\0');
    ifd0Entries.push({ tag: 272, type: 2, count: b.length, extra: b.length <= 4 ? null : allocExtra(b), inlineBytes: b });
  }
  ifd0Entries.push({ tag: 274, type: 3, count: 1, inlineVal: 1 }); // Upright after export
  const sw = encoder.encode('Retouch Room (local)\0');
  ifd0Entries.push({ tag: 305, type: 2, count: sw.length, extra: allocExtra(sw) });
  if (meta?.dateTime) {
    const b = encoder.encode(meta.dateTime.slice(0, 19) + '\0');
    ifd0Entries.push({ tag: 306, type: 2, count: b.length, extra: allocExtra(b) });
  }

  const ifd0HasExif = exifEntries.length > 0;
  const ifd0Size = 2 + (ifd0Entries.length + (ifd0HasExif ? 1 : 0)) * 12 + 4;
  const exifIfdOffset = 8 + ifd0Size;
  const exifIfdSize = ifd0HasExif ? (2 + exifEntries.length * 12 + 4) : 0;
  const dataBase = exifIfdOffset + exifIfdSize;

  if (ifd0HasExif) {
    ifd0Entries.push({ tag: 34665, type: 4, count: 1, inlineVal: exifIfdOffset });
  }
  ifd0Entries.sort((a, b) => a.tag - b.tag);

  const totalLen = dataBase + extraOffset;
  const out = new Uint8Array(totalLen);
  const view = new DataView(out.buffer);
  out[0] = 0x49; out[1] = 0x49; // II little-endian
  view.setUint16(2, 42, true);
  view.setUint32(4, 8, true);

  const writeIfd = (off, list) => {
    view.setUint16(off, list.length, true);
    for (let i = 0; i < list.length; i++) {
      const e = list[i];
      const p = off + 2 + i * 12;
      view.setUint16(p, e.tag, true);
      view.setUint16(p + 2, e.type, true);
      view.setUint32(p + 4, e.count, true);
      if (e.extra !== undefined && e.extra !== null) {
        view.setUint32(p + 8, dataBase + e.extra, true);
      } else if (e.inlineBytes) {
        for (let k = 0; k < Math.min(4, e.inlineBytes.length); k++) out[p + 8 + k] = e.inlineBytes[k];
      } else {
        view.setUint32(p + 8, e.inlineVal >>> 0, true);
      }
    }
    view.setUint32(off + 2 + list.length * 12, 0, true);
  };

  writeIfd(8, ifd0Entries);
  if (ifd0HasExif) writeIfd(exifIfdOffset, exifEntries);

  let writePos = dataBase;
  for (const chunk of extraChunks) {
    out.set(chunk, writePos);
    writePos += chunk.length;
  }
  return out;
}
