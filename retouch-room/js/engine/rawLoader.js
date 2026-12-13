/**
 * Unified Image, RAW (ARW / DNG), and EXIF Loader:
 * - Standard images (JPEG, PNG, WebP, TIFF, HEIF where browser supports): instant decode + EXIF read
 * - Sony ARW / Camera RAW: parses TIFF/IFD structure immediately for EXIF + embedded JPEG preview
 *   (< 50 ms), clearly flags "Preview Quality", and runs optional non-blocking LibRaw WASM decode
 *   (no nested workers) to upgrade to "Full 16-bit RAW" when supported, or explains Adobe DNG Converter fix.
 */
import LibRaw from '../../vendor/libraw/index.js';
import { parseImageMetadataAndPreview } from './rawParser.js';
import { linearToSrgb } from './color.js';

const RAW_EXTS = new Set(['arw', 'dng', 'cr2', 'cr3', 'nef', 'nrw', 'raf', 'orf', 'rw2', 'pef', 'srw']);

export function getFileExt(name = '') {
  const m = String(name).toLowerCase().match(/\.([a-z0-9]+)$/);
  return m ? m[1] : '';
}

export function isRawFilename(name = '') {
  return RAW_EXTS.has(getFileExt(name));
}

function makePreviewProxyFromRgba(rgba, fullW, fullH, maxEdge = 1800) {
  const scale = Math.min(1, maxEdge / Math.max(fullW, fullH));
  const pw = Math.max(1, Math.round(fullW * scale));
  const ph = Math.max(1, Math.round(fullH * scale));
  if (scale >= 0.999) return { width: fullW, height: fullH, rgba };

  const c1 = document.createElement('canvas');
  c1.width = fullW; c1.height = fullH;
  c1.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(rgba), fullW, fullH), 0, 0);

  const c2 = document.createElement('canvas');
  c2.width = pw; c2.height = ph;
  const ctx2 = c2.getContext('2d');
  ctx2.imageSmoothingEnabled = true;
  ctx2.imageSmoothingQuality = 'high';
  ctx2.drawImage(c1, 0, 0, pw, ph);
  return { width: pw, height: ph, rgba: ctx2.getImageData(0, 0, pw, ph).data };
}

async function decodeBlobToRgbaAndProxy(blob, maxProxyEdge = 1800) {
  let bmp;
  try {
    bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' });
  } catch {
    // Fallback for browsers lacking imageOrientation option or HEIC/IMG decode quirk
    const url = URL.createObjectURL(blob);
    try {
      const img = await new Promise((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error('This browser could not decode this image format.'));
        el.src = url;
      });
      bmp = await createImageBitmap(img);
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  const fullW = bmp.width;
  const fullH = bmp.height;
  const scale = Math.min(1, maxProxyEdge / Math.max(fullW, fullH));
  const pw = Math.max(1, Math.round(fullW * scale));
  const ph = Math.max(1, Math.round(fullH * scale));

  const c = document.createElement('canvas');
  c.width = pw; c.height = ph;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bmp, 0, 0, pw, ph);
  const proxyRgba = ctx.getImageData(0, 0, pw, ph).data;
  bmp.close();

  return { fullW, fullH, proxyW: pw, proxyH: ph, proxyRgba };
}

/**
 * Load any supported file (JPEG/PNG/WebP/HEIF/TIFF/ARW/DNG) and return immediate preview + EXIF,
 * plus optional background LibRaw 16-bit upgrade handle.
 */
export async function loadPhotoFile(file) {
  const ext = getFileExt(file.name);
  const buf = new Uint8Array(await file.arrayBuffer());
  const meta = parseImageMetadataAndPreview(buf);

  // 1. Standard image formats (JPEG, PNG, WebP, HEIF, standard TIFF)
  if (!isRawFilename(file.name)) {
    const blob = new Blob([buf], { type: file.type || 'image/jpeg' });
    let decoded;
    try {
      decoded = await decodeBlobToRgbaAndProxy(blob);
    } catch (err) {
      if (ext === 'heic' || ext === 'heif') {
        throw new Error('HEIC/HEIF decoding is supported in Safari on macOS, but not in this Chromium/Firefox build. Export as JPEG or TIFF from Apple Photos or use Safari.');
      }
      throw err;
    }
    return {
      fileName: file.name,
      ext,
      qualityLevel: 'full-8bit', // 'full-8bit' | 'preview' | 'full-raw'
      qualityLabel: `Full ${decoded.fullW}×${decoded.fullH} (${ext.toUpperCase()})`,
      meta,
      rawBytes: buf,
      fullBlob: blob,
      fullW: decoded.fullW,
      fullH: decoded.fullH,
      proxyW: decoded.proxyW,
      proxyH: decoded.proxyH,
      proxyRgba: decoded.proxyRgba,
      linear16Buffer: null,
      rawUpgradePromise: null,
    };
  }

  // 2. Camera RAW (.ARW / .DNG / etc.): extract embedded JPEG preview immediately!
  let initial = null;
  if (meta.previewJpeg && meta.previewJpeg.length > 0) {
    const prevBlob = new Blob([meta.previewJpeg], { type: 'image/jpeg' });
    const decoded = await decodeBlobToRgbaAndProxy(prevBlob);
    initial = {
      fileName: file.name,
      ext,
      qualityLevel: 'preview',
      qualityLabel: `Preview Quality (${decoded.fullW}×${decoded.fullH} embedded JPEG)`,
      meta,
      rawBytes: buf,
      fullBlob: prevBlob,
      fullW: decoded.fullW,
      fullH: decoded.fullH,
      proxyW: decoded.proxyW,
      proxyH: decoded.proxyH,
      proxyRgba: decoded.proxyRgba,
      linear16Buffer: null,
    };
  }

  return {
    initial,
    rawBytes: buf,
    meta,
    ext,
    fileName: file.name,
  };
}

/**
 * Attempt full 16-bit RAW decode via LibRaw WASM in its own Web Worker.
 * Rejects cleanly with a helpful plain-language error if unsupported (e.g. brand-new a7R VI ARW compression).
 */
export async function attemptLibRawDecode(rawBytes, { signal = null } = {}) {
  const raw = new LibRaw();
  const cleanup = () => { try { raw.dispose(); } catch {} };
  if (signal) {
    if (signal.aborted) { cleanup(); throw new Error('Cancelled'); }
    signal.addEventListener('abort', cleanup, { once: true });
  }

  try {
    await raw.open(rawBytes, {
      halfSize: false,
      useCameraWb: true,
      outputBps: 16,
      outputColor: 1, // sRGB primaries
      gamm: [1, 1],   // Scene-linear output for our wide-gamut pipeline
      noAutoBright: false,
    });
    const img = await raw.imageData();
    if (!img || !img.data || !img.width || !img.height) {
      throw new Error('LibRaw returned no image data.');
    }

    const w = img.width;
    const h = img.height;
    const colors = img.colors || 3;
    let u16;
    if (img.data instanceof Uint16Array) {
      u16 = img.data;
    } else {
      const u8 = new Uint8Array(img.data);
      u16 = new Uint16Array(u8.buffer, u8.byteOffset, Math.floor(u8.byteLength / 2));
    }

    // Build sRGB-encoded 8-bit proxy for instant WebGPU/WebGL2 interactive display
    const fullRgba = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      const si = i * colors;
      const di = i * 4;
      fullRgba[di] = Math.max(0, Math.min(255, Math.round(linearToSrgb(u16[si] / 65535) * 255)));
      fullRgba[di + 1] = Math.max(0, Math.min(255, Math.round(linearToSrgb(u16[si + 1] / 65535) * 255)));
      fullRgba[di + 2] = Math.max(0, Math.min(255, Math.round(linearToSrgb(u16[si + 2] / 65535) * 255)));
      fullRgba[di + 3] = 255;
    }
    const proxy = makePreviewProxyFromRgba(fullRgba, w, h, 1800);

    return {
      fullW: w,
      fullH: h,
      colors,
      linear16Buffer: u16,
      proxyW: proxy.width,
      proxyH: proxy.height,
      proxyRgba: proxy.rgba,
    };
  } finally {
    if (signal) signal.removeEventListener('abort', cleanup);
    cleanup();
  }
}
