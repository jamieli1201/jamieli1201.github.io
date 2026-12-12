"""Per-image technical analysis: shallow-DoF-aware tiled sharpness, shake blur, RAW clipping, noise, horizon tilt, and dust blobs."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np

from lsl.raw_io import DecodedFrame


@dataclass
class DustCandidate:
    x_norm: float
    y_norm: float
    radius_norm: float
    contrast: float


@dataclass
class ImageAnalysis:
    sharpness_peak_tile: float
    sharpness_median_tile: float
    shallow_dof_ratio: float
    sharpest_tile_xy: tuple[float, float]
    shake_score: float
    blur_direction_deg: float | None
    raw_clip_hi_pct: float
    raw_clip_lo_pct: float
    clipping_source: str  # "raw_bayer" or "decoded_linear"
    noise_sigma: float
    horizon_deg: float | None
    horizon_conf: float
    mean_luma: float
    dynamic_range_stops: float
    dust_candidates: list[dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_tile_sharpness(luma_u: np.ndarray, grid_cols: int = 8, grid_rows: int = 6) -> tuple[float, float, float, tuple[float, float]]:
    """Compute contrast-normalized Tenengrad sharpness over an 8x6 tile grid so shallow DoF isn't penalized."""
    h, w = luma_u.shape
    gx = cv2.Sobel(luma_u, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma_u, cv2.CV_32F, 0, 1, ksize=3)
    grad_e = gx * gx + gy * gy

    tile_scores = np.zeros((grid_rows, grid_cols), dtype=np.float32)
    th = max(4, h // grid_rows)
    tw = max(4, w // grid_cols)
    for r in range(grid_rows):
        y0 = r * th
        y1 = h if r == grid_rows - 1 else (r + 1) * th
        for c in range(grid_cols):
            x0 = c * tw
            x1 = w if c == grid_cols - 1 else (c + 1) * tw
            patch_l = luma_u[y0:y1, x0:x1]
            patch_g = grad_e[y0:y1, x0:x1]
            # Gentle bounded contrast normalization so flat regions don't inflate and blur isn't masked
            p5, p95 = np.percentile(patch_l, [5.0, 95.0])
            contrast = 0.35 + 0.65 * float(p95 - p5)
            score = float(np.percentile(patch_g, 90.0)) / (contrast * contrast)
            tile_scores[r, c] = math.sqrt(max(0.0, score))

    peak = float(np.percentile(tile_scores, 92.0))
    med = float(np.median(tile_scores))
    shallow_ratio = peak / max(1e-4, med)
    max_idx = np.unravel_index(int(np.argmax(tile_scores)), tile_scores.shape)
    cy = (max_idx[0] + 0.5) / grid_rows
    cx = (max_idx[1] + 0.5) / grid_cols
    return round(peak, 4), round(med, 4), round(shallow_ratio, 3), (round(float(cx), 3), round(float(cy), 3))


def _compute_shake_blur(luma_u: np.ndarray) -> tuple[float, float | None]:
    """Detect directional camera-shake / motion blur via 2D FFT notch anisotropy & gradient structure tensor."""
    h, w = luma_u.shape
    # Center crop for speed and stable spectral measurement
    ch, cw = min(h, 768), min(w, 768)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    crop = luma_u[y0 : y0 + ch, x0 : x0 + cw]
    gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
    gmag = gx * gx + gy * gy
    thresh = float(np.percentile(gmag, 75.0))
    mask = gmag > max(1e-6, thresh)
    if int(np.sum(mask)) < 64:
        return 0.0, None

    # Evaluate directional gradient balance on high-energy edges
    jxx = float(np.mean(gx[mask] ** 2))
    jyy = float(np.mean(gy[mask] ** 2))
    jxy = float(np.mean(gx[mask] * gy[mask]))
    trace = jxx + jyy
    if trace < 1e-8:
        return 0.0, None
    disc = math.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
    lam1 = 0.5 * (trace + disc)
    lam2 = max(0.0, 0.5 * (trace - disc))
    coherence = (lam1 - lam2) / (lam1 + lam2 + 1e-8)

    # Check high-frequency energy deficit along principal axis (directional blur suppresses perp frequencies)
    win = np.outer(np.hanning(ch), np.hanning(cw)).astype(np.float32)
    f = np.fft.fftshift(np.abs(np.fft.fft2((crop - np.mean(crop)) * win)))
    cy, cx = ch // 2, cw // 2
    yy, xx = np.ogrid[:ch, :cw]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    ring = (rr >= 0.12 * min(ch, cw)) & (rr <= 0.42 * min(ch, cw))
    ang = np.arctan2(yy - cy, xx - cx)
    # 18 angular bins over [0, pi)
    ang_mod = np.mod(ang, np.pi)
    bins = np.zeros(18, dtype=np.float64)
    for b in range(18):
        sel = ring & (ang_mod >= b * math.pi / 18) & (ang_mod < (b + 1) * math.pi / 18)
        bins[b] = float(np.mean(f[sel])) if np.any(sel) else 0.0
    if np.max(bins) <= 1e-8:
        return 0.0, None
    notch_ratio = 1.0 - float(np.min(bins) / (np.max(bins) + 1e-8))
    blur_angle_deg = float((np.argmin(bins) + 0.5) * 10.0)  # perpendicular to surviving high freqs

    # Combine spectral directional notch with edge coherence
    shake = float(np.clip((notch_ratio - 0.25) / 0.55 * 0.7 + coherence * 0.3, 0.0, 1.0))
    return round(shake, 4), round(blur_angle_deg, 1) if shake > 0.25 else None


def _estimate_noise_immerkaer(luma_u: np.ndarray) -> float:
    """Immerkaer (1996) fast 3x3 Laplacian noise std estimator on the quietest 25% smooth blocks."""
    h, w = luma_u.shape
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    resp = np.abs(cv2.filter2D(luma_u, cv2.CV_32F, kernel))
    # Block-wise variance proxy to avoid edges/textures inflating noise
    bs = max(8, min(h, w) // 16)
    gx = cv2.Sobel(luma_u, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma_u, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.abs(gx) + np.abs(gy)
    blocks = []
    for y in range(0, h - bs + 1, bs):
        for x in range(0, w - bs + 1, bs):
            g_med = float(np.median(grad[y : y + bs, x : x + bs]))
            n_val = float(np.mean(resp[y : y + bs, x : x + bs]))
            blocks.append((g_med, n_val))
    if not blocks:
        sigma = float(np.mean(resp)) * math.sqrt(math.pi / 2.0) / 6.0
        return round(sigma, 6)
    blocks.sort(key=lambda t: t[0])
    quiet = [v for _, v in blocks[: max(1, len(blocks) // 4)]]
    sigma = float(np.median(quiet)) * math.sqrt(math.pi / 2.0) / 6.0
    return round(sigma, 6)


def _estimate_horizon_tilt(luma_u: np.ndarray) -> tuple[float | None, float]:
    """Estimate horizon tilt (degrees) and confidence [0, 1] using Hough line angular concentration."""
    u8 = np.clip(luma_u * 255.0, 0, 255).astype(np.uint8)
    edges = cv2.Canny(cv2.GaussianBlur(u8, (5, 5), 1.0), 40, 120)
    min_len = max(24, int(min(u8.shape) * 0.10))
    lines = cv2.HoughLinesP(edges, 1.0, math.pi / 720.0, threshold=40, minLineLength=min_len, maxLineGap=16)
    if lines is None or len(lines) < 2:
        return None, 0.0

    angles = []
    weights = []
    for seg in lines.reshape(-1, 4):
        x1, y1, x2, y2 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < min_len:
            continue
        ang = math.degrees(math.atan2(dy, dx))
        # Wrap to [-90, 90)
        if ang >= 90.0:
            ang -= 180.0
        elif ang < -90.0:
            ang += 180.0
        if abs(ang) <= 18.0:
            angles.append(ang)
            weights.append(length)
        elif abs(abs(ang) - 90.0) <= 12.0:
            # Vertical architecture lines complement tilt by 90 deg at half weight
            v_tilt = ang - 90.0 if ang > 0 else ang + 90.0
            angles.append(v_tilt)
            weights.append(length * 0.4)

    if len(angles) < 2:
        return None, 0.0

    ang_arr = np.asarray(angles, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    rad = np.deg2rad(ang_arr * 2.0)  # axial doubling
    cx = float(np.sum(w_arr * np.cos(rad)) / np.sum(w_arr))
    cy = float(np.sum(w_arr * np.sin(rad)) / np.sum(w_arr))
    resultant = math.hypot(cx, cy)
    mean_ang = 0.5 * math.degrees(math.atan2(cy, cx))

    # Confidence combines angular concentration and total relative edge span
    total_span = float(np.sum(w_arr)) / max(1.0, float(u8.shape[1]))
    conf = float(np.clip(resultant * min(1.0, total_span / 1.5), 0.0, 1.0))
    if conf < 0.25:
        return None, round(conf, 3)
    return round(mean_ang, 2), round(conf, 3)


def _detect_dust_candidates(luma_u: np.ndarray) -> list[dict[str, float]]:
    """Find dark circular blobs inside smooth bright regions (sensor dust candidates)."""
    h, w = luma_u.shape
    # Smooth local background vs fine dark blobs
    g1 = cv2.GaussianBlur(luma_u, (0, 0), 1.5)
    g2 = cv2.GaussianBlur(luma_u, (0, 0), 5.0)
    dog = g2 - g1  # positive where center is darker than neighborhood

    # Require locally bright (>0.25) and low high-freq texture (no busy trees/rocks)
    gx = cv2.Sobel(luma_u, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma_u, cv2.CV_32F, 0, 1, ksize=3)
    tex = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), 9.0)
    smooth_bright = (g2 > 0.25) & (tex < 0.06)

    score = np.where(smooth_bright, dog, 0.0)
    peak_mask = (score > 0.025).astype(np.uint8)
    n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(peak_mask)
    cands: list[dict[str, float]] = []
    diag = math.hypot(h, w)
    for i in range(1, n_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 4 or area > 400:
            continue
        aspect = max(bw, bh) / max(1, min(bw, bh))
        if aspect > 2.2:
            continue
        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        r_px = math.sqrt(area / math.pi)
        c_val = float(score[int(min(h - 1, round(cy))), int(min(w - 1, round(cx)))])
        cands.append({
            "x_norm": round(cx / w, 4),
            "y_norm": round(cy / h, 4),
            "radius_norm": round(r_px / diag, 5),
            "contrast": round(c_val, 4),
        })
    cands.sort(key=lambda d: d["contrast"], reverse=True)
    return cands[:30]


def analyze_image(frame: DecodedFrame) -> ImageAnalysis:
    """Run full per-image technical QA on linear scene-referred frame (and RAW Bayer if present)."""
    lin = np.clip(frame.linear_rgb, 0.0, None)
    # Downscale to max 1024 px long edge for fast consistent spatial analysis
    h0, w0 = lin.shape[:2]
    scale = min(1.0, 1024.0 / max(h0, w0))
    if scale < 1.0:
        nh, nw = max(32, int(round(h0 * scale))), max(32, int(round(w0 * scale)))
        lin_small = cv2.resize(lin, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        lin_small = lin

    luma_lin = 0.2126 * lin_small[..., 0] + 0.7152 * lin_small[..., 1] + 0.0722 * lin_small[..., 2]
    # Perceptual transfer for structural/edge/noise metrics so shadow detail isn't weighted zero
    luma_u = np.power(np.clip(luma_lin / (1.0 + 0.1 * luma_lin), 0.0, 1.0), 1.0 / 2.2).astype(np.float32)

    peak, med, shallow_ratio, sharp_xy = _compute_tile_sharpness(luma_u)
    shake, blur_deg = _compute_shake_blur(luma_u)
    noise_sigma = _estimate_noise_immerkaer(luma_u)
    horizon_deg, horizon_conf = _estimate_horizon_tilt(luma_u)
    dust_cands = _detect_dust_candidates(luma_u)

    # RAW highlight/shadow clipping directly from sensor Bayer when available
    if frame.raw_bayer is not None and frame.white_level is not None and frame.black_level is not None:
        raw = frame.raw_bayer
        span = max(1.0, frame.white_level - frame.black_level)
        hi_thresh = frame.black_level + 0.995 * span
        lo_thresh = frame.black_level + max(3.0, 0.0005 * span)
        clip_hi = float(np.mean(raw >= hi_thresh) * 100.0)
        clip_lo = float(np.mean(raw <= lo_thresh) * 100.0)
        clip_src = "raw_bayer"
    else:
        clip_hi = float(np.mean(np.max(lin_small, axis=-1) >= 0.995) * 100.0)
        clip_lo = float(np.mean(np.min(lin_small, axis=-1) <= 0.0008) * 100.0)
        clip_src = "decoded_linear"

    p05, p99 = np.percentile(luma_lin, [5.0, 99.0])
    dr_stops = float(math.log2(max(float(p99), 1e-5) / max(float(p05), 1e-5)))

    return ImageAnalysis(
        sharpness_peak_tile=peak,
        sharpness_median_tile=med,
        shallow_dof_ratio=shallow_ratio,
        sharpest_tile_xy=sharp_xy,
        shake_score=shake,
        blur_direction_deg=blur_deg,
        raw_clip_hi_pct=round(clip_hi, 4),
        raw_clip_lo_pct=round(clip_lo, 4),
        clipping_source=clip_src,
        noise_sigma=noise_sigma,
        horizon_deg=horizon_deg,
        horizon_conf=horizon_conf,
        mean_luma=round(float(np.mean(luma_lin)), 5),
        dynamic_range_stops=round(max(0.0, dr_stops), 2),
        dust_candidates=dust_cands,
    )


def detect_persistent_dust(
    frame_candidates: list[tuple[str, float | None, list[dict[str, float]]]],
    min_frames: int = 3,
    pos_tol: float = 0.015,
) -> list[dict[str, Any]]:
    """Identify persistent sensor dust spots across many images at identical normalized sensor coordinates."""
    # Prefer stopped-down shots (f/7.1+) when at least min_frames exist; else use all frames
    stopped_down = [item for item in frame_candidates if (item[1] or 0.0) >= 7.1]
    pool = stopped_down if len(stopped_down) >= min_frames else frame_candidates
    if len(pool) < min_frames:
        return []

    clusters: list[dict[str, Any]] = []
    for asset_id, aperture, cands in pool:
        for c in cands:
            placed = False
            for cl in clusters:
                if asset_id in cl["frames"]:
                    continue
                if math.hypot(c["x_norm"] - cl["cx"], c["y_norm"] - cl["cy"]) <= pos_tol:
                    n = len(cl["frames"])
                    cl["cx"] = (cl["cx"] * n + c["x_norm"]) / (n + 1)
                    cl["cy"] = (cl["cy"] * n + c["y_norm"]) / (n + 1)
                    cl["radii"].append(c["radius_norm"])
                    cl["contrasts"].append(c["contrast"])
                    cl["frames"].add(asset_id)
                    placed = True
                    break
            if not placed:
                clusters.append({
                    "cx": c["x_norm"],
                    "cy": c["y_norm"],
                    "radii": [c["radius_norm"]],
                    "contrasts": [c["contrast"]],
                    "frames": {asset_id},
                })

    verified = []
    for cl in clusters:
        n_frames = len(cl["frames"])
        if n_frames >= min_frames:
            verified.append({
                "x_norm": round(cl["cx"], 4),
                "y_norm": round(cl["cy"], 4),
                "radius_norm": round(float(np.median(cl["radii"])), 5),
                "mean_contrast": round(float(np.mean(cl["contrasts"])), 4),
                "frame_count": n_frames,
                "total_checked": len(pool),
                "confidence": round(min(1.0, n_frames / max(min_frames + 2, len(pool) * 0.6)), 3),
                "sample_assets": sorted(cl["frames"])[:10],
            })
    verified.sort(key=lambda d: (d["frame_count"], d["mean_contrast"]), reverse=True)
    return verified
