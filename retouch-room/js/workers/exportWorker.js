/**
 * 67 MP Tiled Export Web Worker
 * Processes huge photos (up to 67+ MP, e.g., 9504x6336 or 10000x6700) in 512x512 tiles
 * with 16 px overlap halo so clarity/sharpen/denoise filters remain seamless and peak
 * working memory stays safely within a 4 GB browser tab.
 */
import { processTileCpu } from '../engine/cpuPipeline.js';
import { getIccProfile } from '../engine/icc.js';
import { buildSanitizedTiffExif } from '../engine/rawParser.js';
import { injectJpegMetadata, injectPngMetadata, encodeTiff16FromStrips } from '../engine/encoders.js';

let cancelled = false;

self.onmessage = async (ev) => {
  const msg = ev.data;
  if (msg.type === 'cancel') {
    cancelled = true;
    return;
  }
  if (msg.type !== 'export') return;

  cancelled = false;
  const tStart = performance.now();

  try {
    const {
      sourceKind, // 'bitmap' | 'rgba8' | 'linear16'
      bitmap,
      rawBuffer,
      width,
      height,
      globalAdj,
      layers,
      lookLut,
      format = 'jpeg', // 'jpeg' | 'png' | 'webp' | 'avif' | 'tiff16'
      quality = 0.92,
      outputSpace = 'srgb',
      stripGps = true,
      meta = null,
      rawFileBytes = null,
    } = msg;

    const tileSize = 512;
    const halo = (Math.abs(globalAdj?.clarity || 0) > 1 || (globalAdj?.sharpen || 0) > 1 || (globalAdj?.noiseReduce || 0) > 1) ? 16 : 0;
    const cols = Math.ceil(width / tileSize);
    const rows = Math.ceil(height / tileSize);
    const totalTiles = cols * rows;

    let tileCanvas = null;
    let tileCtx = null;
    if (sourceKind === 'bitmap') {
      tileCanvas = new OffscreenCanvas(tileSize + halo * 2, tileSize + halo * 2);
      tileCtx = tileCanvas.getContext('2d', { willReadFrequently: true });
    }

    const isTiff16 = format === 'tiff16';
    let outCanvas = null;
    let outCtx = null;
    const tiffStrips = [];

    if (!isTiff16) {
      outCanvas = new OffscreenCanvas(width, height);
      outCtx = outCanvas.getContext('2d');
    }

    let tileIdx = 0;
    for (let ty = 0; ty < rows; ty++) {
      const outY = ty * tileSize;
      const outH = Math.min(tileSize, height - outY);
      const padTop = Math.min(halo, outY);
      const padBot = Math.min(halo, height - (outY + outH));
      const srcY = outY - padTop;
      const srcH = outH + padTop + padBot;

      let stripU8 = isTiff16 ? new Uint8Array(outH * width * 6) : null;

      for (let tx = 0; tx < cols; tx++) {
        if (cancelled) {
          if (bitmap?.close) bitmap.close();
          self.postMessage({ type: 'cancelled' });
          return;
        }

        const outX = tx * tileSize;
        const outW = Math.min(tileSize, width - outX);
        const padLeft = Math.min(halo, outX);
        const padRight = Math.min(halo, width - (outX + outW));
        const srcX = outX - padLeft;
        const srcW = outW + padLeft + padRight;

        let tileInput;
        let isLinearFloat = false;
        if (sourceKind === 'bitmap') {
          tileCtx.clearRect(0, 0, srcW, srcH);
          tileCtx.drawImage(bitmap, srcX, srcY, srcW, srcH, 0, 0, srcW, srcH);
          tileInput = tileCtx.getImageData(0, 0, srcW, srcH).data;
        } else if (sourceKind === 'linear16') {
          // rawBuffer is Uint16Array RGB (3 channels) or RGBA (4 channels)
          isLinearFloat = true;
          const chans = msg.channels || 3;
          tileInput = new Float32Array(srcW * srcH * 4);
          for (let yy = 0; yy < srcH; yy++) {
            const gy = srcY + yy;
            for (let xx = 0; xx < srcW; xx++) {
              const gx = srcX + xx;
              const si = (gy * width + gx) * chans;
              const di = (yy * srcW + xx) * 4;
              tileInput[di] = rawBuffer[si] / 65535;
              tileInput[di + 1] = rawBuffer[si + 1] / 65535;
              tileInput[di + 2] = rawBuffer[si + 2] / 65535;
              tileInput[di + 3] = 1;
            }
          }
        } else {
          // rgba8 slice
          tileInput = new Uint8ClampedArray(srcW * srcH * 4);
          const rowBytes = srcW * 4;
          for (let yy = 0; yy < srcH; yy++) {
            const start = ((srcY + yy) * width + srcX) * 4;
            tileInput.set(rawBuffer.subarray(start, start + rowBytes), yy * rowBytes);
          }
        }

        const outTile = processTileCpu({
          srcRgba: tileInput,
          srcWidth: srcW,
          srcHeight: srcH,
          fullWidth: width,
          fullHeight: height,
          tileX: srcX,
          tileY: srcY,
          padLeft,
          padTop,
          outWidth: outW,
          outHeight: outH,
          isLinearFloat,
          globalAdj,
          layers,
          lookLut,
          outputSpace,
          outputBpc: isTiff16 ? 16 : 8,
        });

        if (isTiff16) {
          // Copy tile rows into horizontal TIFF strip
          const tileRowBytes = outW * 6;
          const fullRowBytes = width * 6;
          for (let r = 0; r < outH; r++) {
            const dstOff = r * fullRowBytes + outX * 6;
            stripU8.set(outTile.subarray(r * tileRowBytes, (r + 1) * tileRowBytes), dstOff);
          }
        } else {
          outCtx.putImageData(new ImageData(outTile, outW, outH), outX, outY);
        }

        tileIdx++;
        if (tileIdx % 4 === 0 || tileIdx === totalTiles) {
          self.postMessage({
            type: 'progress',
            pct: Math.round((tileIdx / totalTiles) * 90),
            detail: `Processing tile ${tileIdx} of ${totalTiles} (${width}×${height})`,
          });
        }
      }

      if (isTiff16) tiffStrips.push(stripU8);
    }

    if (bitmap?.close) bitmap.close();

    self.postMessage({ type: 'progress', pct: 94, detail: 'Embedding ICC profile & sanitized EXIF...' });

    const icc = getIccProfile(outputSpace);
    const exifTiff = buildSanitizedTiffExif(meta, { width, height, stripGps, rawBytes: rawFileBytes });
    let finalBlob;

    if (isTiff16) {
      finalBlob = encodeTiff16FromStrips({
        width,
        height,
        rowsPerStrip: tileSize,
        strips: tiffStrips,
        iccBytes: icc,
        meta,
      });
    } else {
      const mimeMap = {
        jpeg: 'image/jpeg',
        png: 'image/png',
        webp: 'image/webp',
        avif: 'image/avif',
      };
      const mime = mimeMap[format] || 'image/jpeg';
      const rawBlob = await outCanvas.convertToBlob({ type: mime, quality });
      if (format === 'jpeg' || format === 'png') {
        const bytes = new Uint8Array(await rawBlob.arrayBuffer());
        const tagged = format === 'jpeg'
          ? injectJpegMetadata(bytes, icc, exifTiff)
          : injectPngMetadata(bytes, icc, exifTiff, outputSpace === 'p3' ? 'Display P3' : 'sRGB IEC61966-2.1');
        finalBlob = new Blob([tagged], { type: mime });
      } else {
        finalBlob = rawBlob;
      }
    }

    const elapsedMs = Math.round(performance.now() - tStart);
    self.postMessage({
      type: 'done',
      blob: finalBlob,
      elapsedMs,
      width,
      height,
      format,
      outputSpace,
      stripGps,
    });
  } catch (err) {
    self.postMessage({ type: 'error', error: err?.message || String(err) });
  }
};
