/**
 * Annotated Scopes Renderer (Waveform + Vectorscope) for Look Lab.
 * Draws clear reference guides and plain-language labels directly on canvas.
 */
import { computeScopes } from '../engine/analyzer.js';

export function drawAnnotatedScopes(rgba, width, height, wfCanvas, vsCanvas, summaryEl) {
  if (!rgba || !wfCanvas || !vsCanvas) return;
  const s = computeScopes(rgba, width, height);

  // 1. Luma Waveform
  const wCtx = wfCanvas.getContext('2d');
  const ww = wfCanvas.width;
  const wh = wfCanvas.height;
  wCtx.fillStyle = '#0B0D10';
  wCtx.fillRect(0, 0, ww, wh);

  // Grid lines (0%, 50%, 100% IRE)
  wCtx.strokeStyle = 'rgba(255,255,255,0.16)';
  wCtx.lineWidth = 1;
  for (const frac of [0.1, 0.5, 0.9]) {
    const y = Math.round(frac * wh) + 0.5;
    wCtx.beginPath();
    wCtx.moveTo(0, y);
    wCtx.lineTo(ww, y);
    wCtx.stroke();
  }

  const wfImg = wCtx.getImageData(0, 0, ww, wh);
  const wd = wfImg.data;
  for (let y = 0; y < s.wfH; y++) {
    const dy = Math.min(wh - 1, Math.round((y / s.wfH) * wh));
    for (let x = 0; x < s.wfW; x++) {
      const val = s.waveform[y * s.wfW + x];
      if (!val) continue;
      const dx = Math.min(ww - 1, Math.round((x / s.wfW) * ww));
      const intensity = Math.min(1, Math.log1p(val) * 0.42);
      const p = (dy * ww + dx) * 4;
      const isClip = y < s.wfH * 0.05;
      wd[p] = Math.min(255, wd[p] + Math.round((isClip ? 245 : 215) * intensity));
      wd[p + 1] = Math.min(255, wd[p + 1] + Math.round((isClip ? 110 : 225) * intensity));
      wd[p + 2] = Math.min(255, wd[p + 2] + Math.round((isClip ? 105 : 238) * intensity));
    }
  }
  wCtx.putImageData(wfImg, 0, 0);

  // Annotations on waveform
  wCtx.font = '12px sans-serif';
  wCtx.fillStyle = '#F2C078';
  wCtx.fillText('100% Clip line', 8, 16);
  wCtx.fillStyle = '#C2C8D4';
  wCtx.fillText('50% Midtones', 8, Math.round(wh * 0.5) - 4);
  wCtx.fillText('0% Shadows', 8, wh - 6);

  // 2. CbCr Vectorscope
  const vCtx = vsCanvas.getContext('2d');
  const vw = vsCanvas.width;
  const vh = vsCanvas.height;
  vCtx.fillStyle = '#0B0D10';
  vCtx.fillRect(0, 0, vw, vh);

  const cx = vw / 2, cy = vh / 2, rad = Math.min(vw, vh) * 0.44;
  vCtx.strokeStyle = 'rgba(255,255,255,0.16)';
  vCtx.beginPath();
  vCtx.arc(cx, cy, rad, 0, Math.PI * 2);
  vCtx.stroke();
  vCtx.beginPath();
  vCtx.moveTo(cx - rad, cy); vCtx.lineTo(cx + rad, cy);
  vCtx.moveTo(cx, cy - rad); vCtx.lineTo(cx, cy + rad);
  vCtx.stroke();

  // Classic Skin-tone line (IQ I-axis ~123 deg in Cb/Cr plane -> upper-left quadrant)
  const skinAngle = (-123 * Math.PI) / 180;
  vCtx.strokeStyle = 'rgba(226, 160, 76, 0.72)';
  vCtx.setLineDash([4, 4]);
  vCtx.beginPath();
  vCtx.moveTo(cx, cy);
  vCtx.lineTo(cx + Math.cos(skinAngle) * rad, cy + Math.sin(skinAngle) * rad);
  vCtx.stroke();
  vCtx.setLineDash([]);

  // Plot vectorscope cloud
  const vsImg = vCtx.getImageData(0, 0, vw, vh);
  const vd = vsImg.data;
  for (let y = 0; y < s.vsSz; y++) {
    const dy = Math.min(vh - 1, Math.round((y / s.vsSz) * vh));
    for (let x = 0; x < s.vsSz; x++) {
      const val = s.vectorscope[y * s.vsSz + x];
      if (!val) continue;
      const dx = Math.min(vw - 1, Math.round((x / s.vsSz) * vw));
      const inten = Math.min(1, Math.log1p(val) * 0.45);
      const p = (dy * vw + dx) * 4;
      vd[p] = Math.min(255, vd[p] + Math.round(140 * inten + (x / s.vsSz) * 85 * inten));
      vd[p + 1] = Math.min(255, vd[p + 1] + Math.round(205 * inten));
      vd[p + 2] = Math.min(255, vd[p + 2] + Math.round(160 * inten + (1 - y / s.vsSz) * 80 * inten));
    }
  }
  vCtx.putImageData(vsImg, 0, 0);

  vCtx.font = '12px sans-serif';
  vCtx.fillStyle = '#F2C078';
  vCtx.fillText('Skin-tone line', 8, 16);
  vCtx.fillStyle = '#C2C8D4';
  vCtx.fillText('R', cx + 10, 18);
  vCtx.fillText('B', cx - rad + 4, cy + rad - 4);

  if (summaryEl) {
    summaryEl.textContent = `Highlight clip: ${s.clipPct.toFixed(1)}% · Shadow crush: ${s.crushPct.toFixed(1)}%`;
  }
}
