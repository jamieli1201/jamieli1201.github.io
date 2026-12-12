"""Night-sky astro stacking: dark/hot-pixel correction, triangle-asterism star registration (rotation + distortion), trail rejection, sky/foreground separation, gradient removal, and star trails."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from lsl.hardware import CancelToken, managed_temp_dir
from lsl.merge.common import (
    MemmapStack,
    get_frame,
    load_frames_metadata_or_arrays,
    save_merge_product,
    summarize_input,
)
from lsl.raw_io import DecodedFrame


def _clean_hot_pixels(rgb: np.ndarray, sigma_thresh: float = 6.5) -> tuple[np.ndarray, int]:
    """Detect and replace isolated single/2x2 hot pixels and cosmic-ray spikes."""
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    med = cv2.medianBlur(luma.astype(np.float32), 5)
    resid = luma - med
    mad = float(np.median(np.abs(resid - np.median(resid)))) * 1.4826
    thresh = max(0.03, sigma_thresh * mad)
    # Require spike to stand out from immediate 3x3 neighbor average as well (real stars span >=2px PSF)
    ring_avg = (cv2.boxFilter(luma, -1, (3, 3)) * 9.0 - luma) / 8.0
    hot = (resid > thresh) & ((luma - ring_avg) > thresh * 0.75)
    cnt = int(np.sum(hot))
    if cnt == 0:
        return rgb, 0
    out = rgb.copy()
    for c in range(3):
        med_c = cv2.medianBlur(rgb[..., c].astype(np.float32), 3)
        out[..., c] = np.where(hot, med_c, rgb[..., c])
    return out, cnt


def _detect_stars(luma: np.ndarray, sky_mask: np.ndarray | None = None, max_stars: int = 120) -> np.ndarray:
    """Detect point-like stars with sub-pixel intensity-weighted centroids."""
    bg = cv2.GaussianBlur(luma, (0, 0), 9.0)
    hp = cv2.GaussianBlur(luma - bg, (0, 0), 0.9)
    if sky_mask is not None:
        hp = np.where(sky_mask, hp, 0.0)
    noise = float(np.median(np.abs(hp[hp < np.percentile(hp, 80.0)]))) * 1.4826
    thresh = max(0.008, 4.5 * noise)
    bw = (hp > thresh).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bw)

    h, w = luma.shape
    stars: list[tuple[float, float, float]] = []
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 2 or area > 90:
            continue
        x0 = max(0, int(stats[i, cv2.CC_STAT_LEFT]) - 1)
        y0 = max(0, int(stats[i, cv2.CC_STAT_TOP]) - 1)
        x1 = min(w, x0 + int(stats[i, cv2.CC_STAT_WIDTH]) + 2)
        y1 = min(h, y0 + int(stats[i, cv2.CC_STAT_HEIGHT]) + 2)
        patch = np.clip(hp[y0:y1, x0:x1], 0.0, None)
        flux = float(np.sum(patch))
        if flux <= 0.0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        cx = float(np.sum(xx * patch) / flux)
        cy = float(np.sum(yy * patch) / flux)
        stars.append((cx, cy, flux))

    stars.sort(key=lambda t: t[2], reverse=True)
    if not stars:
        return np.empty((0, 2), dtype=np.float64)
    return np.array([[s[0], s[1]] for s in stars[:max_stars]], dtype=np.float64)


def _triangle_descriptors(pts: np.ndarray, max_pts: int = 45) -> list[tuple[tuple[float, float], tuple[int, int, int]]]:
    """Build rotation/scale-invariant triangle side-ratio hashes over brightest stars."""
    n = min(len(pts), max_pts)
    if n < 4:
        return []
    sub = pts[:n]
    tree = cKDTree(sub)
    tris: list[tuple[tuple[float, float], tuple[int, int, int]]] = []
    seen = set()
    for i in range(n):
        dists, idxs = tree.query(sub[i], k=min(6, n))
        nbrs = [int(k) for k in idxs[1:] if k < n]
        for a in range(len(nbrs)):
            for b in range(a + 1, len(nbrs)):
                tri = tuple(sorted((i, nbrs[a], nbrs[b])))
                if tri in seen:
                    continue
                seen.add(tri)
                p0, p1, p2 = sub[tri[0]], sub[tri[1]], sub[tri[2]]
                sides = sorted([
                    (float(np.linalg.norm(p1 - p2)), tri[0]),
                    (float(np.linalg.norm(p0 - p2)), tri[1]),
                    (float(np.linalg.norm(p0 - p1)), tri[2]),
                ])
                if sides[2][0] < 12.0:
                    continue
                r1 = sides[0][0] / sides[2][0]
                r2 = sides[1][0] / sides[2][0]
                # Order vertices canonically opposite sorted sides
                ordered_idx = (sides[0][1], sides[1][1], sides[2][1])
                tris.append(((r1, r2), ordered_idx))
    return tris


def _match_stars_poly2(
    ref_pts: np.ndarray,
    src_pts: np.ndarray,
    img_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Match stars via triangle asterisms + RANSAC similarity seed + 2nd-order polynomial lens-distortion fit."""
    h, w = img_shape
    if len(ref_pts) < 6 or len(src_pts) < 6:
        # Identity fallback
        cx_id = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        cy_id = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        return cx_id, cy_id, 99.0

    t_ref = _triangle_descriptors(ref_pts)
    t_src = _triangle_descriptors(src_pts)
    if not t_ref or not t_src:
        cx_id = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        cy_id = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        return cx_id, cy_id, 99.0

    src_ratios = np.array([d[0] for d in t_src])
    rtree = cKDTree(src_ratios)

    best_inliers: tuple[np.ndarray, np.ndarray] | None = None
    best_count = 0
    ref_tree = cKDTree(ref_pts)

    for (r1, r2), ref_tri in t_ref:
        cand_idxs = rtree.query_ball_point([r1, r2], r=0.025)
        for ci in cand_idxs[:6]:
            src_tri = t_src[ci][1]
            rp = ref_pts[list(ref_tri)]
            sp = src_pts[list(src_tri)]
            M, _ = cv2.estimateAffinePartial2D(rp, sp, method=cv2.LMEDS)
            if M is None:
                continue
            # Check scale sanity (stars shouldn't zoom 2x)
            sc = math.hypot(M[0, 0], M[0, 1])
            if not (0.90 <= sc <= 1.10):
                continue
            pred_src = (M[:, :2] @ ref_pts.T).T + M[:, 2]
            src_tree = cKDTree(src_pts)
            dists, idxs = src_tree.query(pred_src)
            inl = dists < 4.0
            cnt = int(np.sum(inl))
            if cnt > best_count:
                best_count = cnt
                best_inliers = (ref_pts[inl], src_pts[idxs[inl]])
        if best_count >= min(len(ref_pts) * 0.75, 45):
            break

    if best_inliers is None or best_count < 6:
        cx_id = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        cy_id = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        return cx_id, cy_id, 99.0

    # Normalize coordinates to [-1, 1] for numerically conditioned 2nd-order polynomial fit
    def norm_xy(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (p[:, 0] - w * 0.5) / (w * 0.5), (p[:, 1] - h * 0.5) / (h * 0.5)

    def poly_design(nx: np.ndarray, ny: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones_like(nx), nx, ny, nx * nx, nx * ny, ny * ny])

    rp_in, sp_in = best_inliers
    for _ in range(2):
        nx, ny = norm_xy(rp_in)
        A = poly_design(nx, ny)
        tx, ty = norm_xy(sp_in)
        cx_coef, *_ = np.linalg.lstsq(A, tx, rcond=None)
        cy_coef, *_ = np.linalg.lstsq(A, ty, rcond=None)

        # Re-match all ref_pts under fitted polynomial (handles wide-field radial distortion!)
        all_nx, all_ny = norm_xy(ref_pts)
        all_A = poly_design(all_nx, all_ny)
        px = (all_A @ cx_coef) * (w * 0.5) + w * 0.5
        py = (all_A @ cy_coef) * (h * 0.5) + h * 0.5
        pred_all = np.column_stack([px, py])
        src_tree = cKDTree(src_pts)
        dists, idxs = src_tree.query(pred_all)
        inl = dists < 2.5
        if int(np.sum(inl)) >= 6:
            rp_in = ref_pts[inl]
            sp_in = src_pts[idxs[inl]]

    nx, ny = norm_xy(rp_in)
    A = poly_design(nx, ny)
    tx, ty = norm_xy(sp_in)
    cx_coef, *_ = np.linalg.lstsq(A, tx, rcond=None)
    cy_coef, *_ = np.linalg.lstsq(A, ty, rcond=None)
    pred_x = (A @ cx_coef) * (w * 0.5) + w * 0.5
    pred_y = (A @ cy_coef) * (h * 0.5) + h * 0.5
    rms = float(np.sqrt(np.mean((pred_x - sp_in[:, 0]) ** 2 + (pred_y - sp_in[:, 1]) ** 2)))
    _ = ref_tree
    return cx_coef, cy_coef, round(rms, 4)


def _warp_poly2(rgb: np.ndarray, cx_coef: np.ndarray, cy_coef: np.ndarray) -> np.ndarray:
    """Warp frame using fitted 2nd-order polynomial distortion & rotation map."""
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w * 0.5) / (w * 0.5)
    ny = (yy - h * 0.5) / (h * 0.5)
    nx2 = nx * nx
    ny2 = ny * ny
    nxy = nx * ny

    tx = cx_coef[0] + cx_coef[1] * nx + cx_coef[2] * ny + cx_coef[3] * nx2 + cx_coef[4] * nxy + cx_coef[5] * ny2
    ty = cy_coef[0] + cy_coef[1] * nx + cy_coef[2] * ny + cy_coef[3] * nx2 + cy_coef[4] * nxy + cy_coef[5] * ny2
    mx = (tx * (w * 0.5) + w * 0.5).astype(np.float32)
    my = (ty * (h * 0.5) + h * 0.5).astype(np.float32)
    return cv2.remap(rgb, mx, my, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 0.0))


def _segment_sky_foreground(
    unaligned_stack: np.ndarray,
    aligned_stack: np.ndarray,
    ml_sky_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Classical temporal+spatial sky/foreground segmentation (with optional ML override)."""
    if ml_sky_mask is not None:
        return np.clip(ml_sky_mask.astype(np.float32), 0.0, 1.0)

    n, h, w, _ = unaligned_stack.shape
    if n < 3:
        return np.ones((h, w), dtype=np.float32)

    # Core physical signal:
    # - In SKY pixels, stars drift in sensor coords (so temporal std of unaligned high-pass > aligned)
    #   AND stars stay bright/point-like in aligned median vs streaked in unaligned median.
    # - In FOREGROUND pixels, ground stays sharp & stationary in unaligned frames (low temporal diff)
    #   and blurs/drifts in star-aligned frames!
    stat_med = np.median(unaligned_stack, axis=0)
    align_med = np.median(aligned_stack, axis=0)

    stat_diff = np.mean(np.std(unaligned_stack, axis=0), axis=-1)
    align_diff = np.mean(np.std(aligned_stack, axis=0), axis=-1)

    # Smooth spatial evidence over 25px blocks
    s_stat = cv2.GaussianBlur(stat_diff.astype(np.float32), (0, 0), 14.0)
    s_align = cv2.GaussianBlur(align_diff.astype(np.float32), (0, 0), 14.0)

    # Also evaluate blue/luminance & vertical spatial prior (horizon rises from bottom)
    luma_med = 0.2126 * stat_med[..., 0] + 0.7152 * stat_med[..., 1] + 0.0722 * stat_med[..., 2]
    # Check if there is an actual foreground (significant stationary detail near bottom with align_diff > stat_diff)
    motion_cue = s_stat - s_align  # positive -> sky (stars moved in static), negative -> foreground (ground moved in star-aligned)
    if float(np.percentile(motion_cue, 15.0)) > -0.002 and float(np.mean(s_align)) < 0.015:
        # Pure sky shot (no stationary foreground drift detected)
        return np.ones((h, w), dtype=np.float32)

    # Combine motion cue + weak vertical gradient prior for crisp sky/mountain boundary
    yy = np.linspace(0.5, -0.5, h, dtype=np.float32)[:, None]
    score = motion_cue + 0.004 * yy - 0.02 * np.clip(luma_med - 0.08, 0.0, 1.0)
    raw_sky = (score > 0.0).astype(np.uint8)
    # Clean small islands
    k_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    raw_sky = cv2.morphologyEx(raw_sky, cv2.MORPH_CLOSE, k_morph)
    raw_sky = cv2.morphologyEx(raw_sky, cv2.MORPH_OPEN, k_morph)
    # Feather transition smoothly across horizon
    return cv2.GaussianBlur(raw_sky.astype(np.float32), (0, 0), 3.0)


def _detect_satellite_trail_mask(frame: np.ndarray, pilot_med: np.ndarray, sky_mask: np.ndarray) -> np.ndarray:
    """Detect collinear satellite/airplane streaks in positive residual against pilot median."""
    diff = np.mean(np.clip(frame - pilot_med, 0.0, None), axis=-1)
    diff = np.where(sky_mask > 0.4, diff, 0.0)
    mad = float(np.median(np.abs(diff - np.median(diff)))) * 1.4826
    thresh = max(0.025, 6.0 * mad)
    bw = ((diff > thresh) * 255).astype(np.uint8)
    min_len = max(24, int(min(frame.shape[:2]) * 0.08))
    lines = cv2.HoughLinesP(bw, 1.0, math.pi / 180.0, threshold=20, minLineLength=min_len, maxLineGap=10)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    if lines is not None:
        for seg in lines.reshape(-1, 4):
            x1, y1, x2, y2 = int(seg[0]), int(seg[1]), int(seg[2]), int(seg[3])
            cv2.line(mask, (x1, y1), (x2, y2), 255, thickness=5)
    return mask > 0


def _remove_light_pollution(rgb: np.ndarray, sky_mask: np.ndarray) -> np.ndarray:
    """Fit smooth 2D quadratic skyglow surface on non-star sky cells and subtract gradient cleanly."""
    h, w = rgb.shape[:2]
    rows, cols = 12, 16
    ch = max(4, h // rows)
    cw = max(4, w // cols)
    pts_x, pts_y, pts_rgb = [], [], []
    for r in range(rows):
        y0, y1 = r * ch, min(h, (r + 1) * ch)
        for c in range(cols):
            x0, x1 = c * cw, min(w, (c + 1) * cw)
            m = sky_mask[y0:y1, x0:x1] > 0.7
            if int(np.sum(m)) < 16:
                continue
            patch = rgb[y0:y1, x0:x1][m]
            # 22nd percentile ignores stars while tracking smooth skyglow gradient
            bg_val = np.percentile(patch, 22.0, axis=0)
            pts_x.append(((x0 + x1) * 0.5 - w * 0.5) / (w * 0.5))
            pts_y.append(((y0 + y1) * 0.5 - h * 0.5) / (h * 0.5))
            pts_rgb.append(bg_val)

    if len(pts_x) < 12:
        return rgb

    nx_p = np.array(pts_x)
    ny_p = np.array(pts_y)
    A = np.column_stack([np.ones_like(nx_p), nx_p, ny_p, nx_p * nx_p, nx_p * ny_p, ny_p * ny_p])
    vals = np.array(pts_rgb)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gx = (xx - w * 0.5) / (w * 0.5)
    gy = (yy - h * 0.5) / (h * 0.5)
    gxx, gxy, gyy = gx * gx, gx * gy, gy * gy

    out = rgb.copy()
    for ch_i in range(3):
        opt = least_squares(lambda c: A @ c - vals[:, ch_i], np.zeros(6), loss="soft_l1", f_scale=0.02)
        c = opt.x
        surf = c[0] + c[1] * gx + c[2] * gy + c[3] * gxx + c[4] * gxy + c[5] * gyy
        # Subtract spatially varying gradient above minimum floor so black point isn't crushed
        floor = float(np.percentile(surf[sky_mask > 0.5], 10.0)) if np.any(sky_mask > 0.5) else float(np.min(surf))
        grad = np.maximum(0.0, surf - floor) * sky_mask
        out[..., ch_i] = np.clip(out[..., ch_i] - grad, 0.0, None)
    return out


def _sigma_clipped_stack(stack: np.ndarray, valid_masks: np.ndarray, kappa: float = 2.5) -> np.ndarray:
    """Iterative kappa-sigma clipped mean along axis 0 honoring per-frame trail/border masks."""
    n, h, w, c = stack.shape
    w_mask = valid_masks.copy()
    # Mask zeroed out-of-bounds pixels after registration
    in_bounds = np.any(stack > 0.0, axis=-1)
    w_mask = w_mask & in_bounds

    import warnings as _warnings
    for _ in range(2):
        # Compute masked median cleanly even on out-of-bounds border pixels where all frames are masked
        tmp = np.where(w_mask[..., None], stack, np.nan)
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(tmp, axis=0)
            diff = np.abs(tmp - med[None, ...])
            mad = np.nanmedian(diff, axis=0) * 1.4826
        med = np.nan_to_num(med, nan=0.0)
        sigma = np.maximum(np.nan_to_num(mad, nan=0.005), 0.005)
        keep = np.all(np.abs(stack - med[None, ...]) <= kappa * sigma[None, ...], axis=-1)
        w_mask = w_mask & keep

    w_f = w_mask.astype(np.float32)[..., None]
    w_sum = np.sum(w_f, axis=0)
    mean_out = np.sum(stack * w_f, axis=0) / np.maximum(w_sum, 1.0)
    # Where all frames got clipped (rare), fall back cleanly to raw median
    fallback = np.median(stack, axis=0)
    return np.where(w_sum > 0.5, mean_out, fallback).astype(np.float32)


def stack_night_sky(
    inputs: list[Path | DecodedFrame],
    output_path: Path,
    *,
    dark_frames: list[Path | DecodedFrame] | None = None,
    color_space: str = "sRGB",
    remove_light_pollution: bool = True,
    reject_trails: bool = True,
    separate_foreground: bool = True,
    ml_sky_mask: np.ndarray | None = None,
    sigma_kappa: float = 2.5,
    save_float_tiff: bool = False,
    save_exr: bool = False,
    half_size: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> dict[str, Any]:
    """Stack night-sky frames: dark/hot-pixel fix, poly2 star alignment, trail rejection, foreground mask, and skyglow removal."""
    if len(inputs) < 2:
        raise ValueError("stack_night_sky requires at least 2 light frames")

    t0 = time.perf_counter()
    mem_frames, paths = load_frames_metadata_or_arrays(inputs, half_size=half_size)
    n = len(inputs)

    master_dark: np.ndarray | None = None
    if dark_frames:
        d_mem, d_paths = load_frames_metadata_or_arrays(dark_frames, half_size=half_size)
        d_arrs = [get_frame(d_mem, d_paths, i, half_size=half_size).linear_rgb for i in range(len(dark_frames))]
        master_dark = np.median(np.stack(d_arrs, axis=0), axis=0).astype(np.float32)

    ref_idx = n // 2
    ref_raw = get_frame(mem_frames, paths, ref_idx, half_size=half_size)
    h, w = ref_raw.linear_rgb.shape[:2]

    input_records: list[dict[str, Any]] = [None] * n  # type: ignore[list-item]
    reg_rms_list: list[float] = [0.0] * n
    hot_px_total = 0
    trail_px_total = 0

    with managed_temp_dir("lsl_astro_") as tmp:
        unaligned = MemmapStack(tmp, n, h, w, 3, name="astro_unaligned")
        aligned = MemmapStack(tmp, n, h, w, 3, name="astro_aligned")

        for k in range(n):
            if cancel_token:
                cancel_token.raise_if_cancelled()
            fr = ref_raw if k == ref_idx else get_frame(mem_frames, paths, k, half_size=half_size)
            input_records[k] = summarize_input(fr, paths[k])
            rgb = fr.linear_rgb
            if master_dark is not None and master_dark.shape == rgb.shape:
                rgb = np.maximum(0.0, rgb - master_dark)
            rgb, hot_cnt = _clean_hot_pixels(rgb)
            hot_px_total += hot_cnt
            unaligned.arr[k] = rgb
            if progress_cb:
                progress_cb((k + 1) / n * 35.0, f"Calibrated frame {k + 1}/{n} ({hot_cnt} hot pixels fixed)")
        unaligned.flush()

        # Detect stars on reference frame (prefer upper 75% first if horizon unknown, else full frame)
        ref_rgb = np.asarray(unaligned.arr[ref_idx], dtype=np.float32)
        ref_luma = 0.2126 * ref_rgb[..., 0] + 0.7152 * ref_rgb[..., 1] + 0.0722 * ref_rgb[..., 2]
        ref_stars = _detect_stars(ref_luma)

        for k in range(n):
            if cancel_token:
                cancel_token.raise_if_cancelled()
            if k == ref_idx:
                aligned.arr[k] = ref_rgb
                continue
            src_rgb = np.asarray(unaligned.arr[k], dtype=np.float32)
            src_luma = 0.2126 * src_rgb[..., 0] + 0.7152 * src_rgb[..., 1] + 0.0722 * src_rgb[..., 2]
            src_stars = _detect_stars(src_luma)
            cx_c, cy_c, rms = _match_stars_poly2(ref_stars, src_stars, (h, w))
            reg_rms_list[k] = rms
            aligned.arr[k] = _warp_poly2(src_rgb, cx_c, cy_c)
            if progress_cb:
                progress_cb(35.0 + (k + 1) / n * 35.0, f"Registered stars frame {k + 1}/{n} (RMS={rms:.2f}px)")
        aligned.flush()

        unaligned_arr = np.asarray(unaligned.arr, dtype=np.float32)
        aligned_arr = np.asarray(aligned.arr, dtype=np.float32)

        if separate_foreground:
            sky_mask = _segment_sky_foreground(unaligned_arr, aligned_arr, ml_sky_mask=ml_sky_mask)
        else:
            sky_mask = np.ones((h, w), dtype=np.float32)

        pilot_sky = np.median(aligned_arr, axis=0)
        valid_sky = np.ones((n, h, w), dtype=bool)
        if reject_trails:
            for k in range(n):
                tr = _detect_satellite_trail_mask(aligned_arr[k], pilot_sky, sky_mask)
                trail_px_total += int(np.sum(tr))
                valid_sky[k] = ~tr

        sky_stacked = _sigma_clipped_stack(aligned_arr, valid_sky, kappa=sigma_kappa)
        if remove_light_pollution:
            sky_stacked = _remove_light_pollution(sky_stacked, sky_mask)

        if separate_foreground and float(np.min(sky_mask)) < 0.99:
            fg_valid = np.ones((n, h, w), dtype=bool)
            fg_stacked = _sigma_clipped_stack(unaligned_arr, fg_valid, kappa=sigma_kappa)
            out_img = sky_stacked * sky_mask[..., None] + fg_stacked * (1.0 - sky_mask[..., None])
        else:
            out_img = sky_stacked

        unaligned.close()
        aligned.close()

    # Measure empirical SNR gain in background sky vs single reference frame
    sky_bool = sky_mask > 0.7
    if int(np.sum(sky_bool)) > 100:
        ref_sky_hp = cv2.Laplacian(ref_luma, cv2.CV_32F)
        out_luma = 0.2126 * out_img[..., 0] + 0.7152 * out_img[..., 1] + 0.0722 * out_img[..., 2]
        out_sky_hp = cv2.Laplacian(out_luma, cv2.CV_32F)
        s_in = float(np.median(np.abs(ref_sky_hp[sky_bool]))) + 1e-7
        s_out = float(np.median(np.abs(out_sky_hp[sky_bool]))) + 1e-7
        snr_gain = round(s_in / s_out, 3)
    else:
        snr_gain = 1.0

    elapsed = time.perf_counter() - t0
    valid_rms = [r for i, r in enumerate(reg_rms_list) if i != ref_idx and r < 50.0]
    metrics = {
        "frame_count": n,
        "detected_stars_ref": int(len(ref_stars)),
        "mean_registration_rms_px": round(float(np.mean(valid_rms)) if valid_rms else 0.0, 4),
        "per_frame_rms_px": reg_rms_list,
        "measured_snr_gain": snr_gain,
        "theoretical_sqrt_n": round(math.sqrt(n), 3),
        "hot_pixels_cleaned": hot_px_total,
        "trail_pixels_rejected": trail_px_total,
        "sky_fraction": round(float(np.mean(sky_mask)), 3),
    }
    res = save_merge_product(
        output_path,
        out_img,
        engine="astro_stack",
        color_space=color_space,
        save_float_tiff=save_float_tiff,
        save_exr=save_exr,
        input_records=input_records,
        parameters={
            "used_dark_frame": master_dark is not None,
            "remove_light_pollution": remove_light_pollution,
            "reject_trails": reject_trails,
            "separate_foreground": separate_foreground,
            "sigma_kappa": sigma_kappa,
        },
        metrics=metrics,
        elapsed_s=elapsed,
    )
    if progress_cb:
        progress_cb(100.0, "Astro stack complete")
    return res


def stack_star_trails(
    inputs: list[Path | DecodedFrame],
    output_path: Path,
    *,
    mode: str = "lighten",  # "lighten" or "comet"
    comet_decay: float = 0.86,
    fill_gaps: bool = True,
    color_space: str = "sRGB",
    save_float_tiff: bool = False,
    save_exr: bool = False,
    half_size: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> dict[str, Any]:
    """Create star-trail stack with optional comet-fade weighting and gap-filling across shutter pauses."""
    if len(inputs) < 2:
        raise ValueError("stack_star_trails requires at least 2 frames")
    if mode not in ("lighten", "comet"):
        raise ValueError(f"Unknown star-trail mode '{mode}'. Use 'lighten' or 'comet'.")

    t0 = time.perf_counter()
    mem_frames, paths = load_frames_metadata_or_arrays(inputs, half_size=half_size)
    n = len(inputs)
    first = get_frame(mem_frames, paths, 0, half_size=half_size)
    h, w = first.linear_rgb.shape[:2]
    input_records: list[dict[str, Any]] = []

    acc = np.zeros((h, w, 3), dtype=np.float32)
    prev_clean: np.ndarray | None = None

    for k in range(n):
        if cancel_token:
            cancel_token.raise_if_cancelled()
        fr = first if k == 0 else get_frame(mem_frames, paths, k, half_size=half_size)
        input_records.append(summarize_input(fr, paths[k]))
        cur, _ = _clean_hot_pixels(fr.linear_rgb)

        if mode == "comet":
            acc = np.maximum(acc * comet_decay, cur)
        else:
            acc = np.maximum(acc, cur)

        if fill_gaps and prev_clean is not None:
            # Interpolate 2 sub-steps between consecutive star positions along bright star peaks
            # so brief shutter gaps / passing clouds don't leave dotted dashes
            for alpha in (0.33, 0.67):
                interp = np.maximum(prev_clean * (1.0 - alpha), cur * alpha)
                # Boost narrow gap bridges where bright stars moved slightly
                bridge = 0.5 * (prev_clean + cur)
                bright_star = (np.max(bridge, axis=-1, keepdims=True) > np.percentile(bridge, 92.0))
                fill = np.where(bright_star, bridge * (1.0 if mode == "lighten" else comet_decay ** 0.5), interp)
                acc = np.maximum(acc, fill)

        prev_clean = cur
        if progress_cb:
            progress_cb((k + 1) / n * 90.0, f"Trailed frame {k + 1}/{n}")

    if fill_gaps:
        # Mild 3x3 morphological directional closing on bright star arcs to bridge residual 1-2px gaps
        luma = 0.2126 * acc[..., 0] + 0.7152 * acc[..., 1] + 0.0722 * acc[..., 2]
        bg = cv2.GaussianBlur(luma, (0, 0), 5.0)
        trail_mask = (luma - bg) > 0.03
        closed = cv2.morphologyEx(acc, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        # Apply closing only where trails exist and closed brightens gap pixels
        acc = np.where(trail_mask[..., None] | (np.max(closed - acc, axis=-1, keepdims=True) > 0.015), np.maximum(acc, closed * 0.96), acc)

    elapsed = time.perf_counter() - t0
    res = save_merge_product(
        output_path,
        acc,
        engine="star_trails",
        color_space=color_space,
        save_float_tiff=save_float_tiff,
        save_exr=save_exr,
        input_records=input_records,
        parameters={"mode": mode, "comet_decay": comet_decay, "fill_gaps": fill_gaps},
        metrics={"frame_count": n},
        elapsed_s=elapsed,
    )
    if progress_cb:
        progress_cb(100.0, "Star-trail stack complete")
    return res
