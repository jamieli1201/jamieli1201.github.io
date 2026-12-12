"""Focus stacking engine: focus-breathing scale alignment, pyramid & depth-map fusion, halo suppression, motion lock, and retouch."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from lsl.hardware import CancelToken, choose_tile_size, managed_temp_dir
from lsl.merge.common import (
    MemmapStack,
    build_gaussian_pyramid,
    build_laplacian_pyramid,
    get_frame,
    iter_tiles,
    load_frames_metadata_or_arrays,
    reconstruct_laplacian_pyramid,
    save_merge_product,
    summarize_input,
)
from lsl.raw_io import DecodedFrame


def _luma_for_align(rgb: np.ndarray) -> np.ndarray:
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    return np.power(np.clip(luma, 0.0, 1.0), 1.0 / 2.2).astype(np.float32)


def _estimate_breathing_affine(ref_luma: np.ndarray, src_luma: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Estimate affine alignment compensating for focus-breathing scale change and tiny frame shift."""
    h, w = ref_luma.shape
    scale = min(1.0, 1024.0 / max(h, w))
    if scale < 1.0:
        nh, nw = max(64, int(round(h * scale))), max(64, int(round(w * scale)))
        ref_s = cv2.resize(ref_luma, (nw, nh), interpolation=cv2.INTER_AREA)
        src_s = cv2.resize(src_luma, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        ref_s, src_s = ref_luma, src_luma

    # Coarse phase-correlation seed for shift
    shift, _ = cv2.phaseCorrelate(ref_s, src_s)
    warp = np.array([[1.0, 0.0, -float(shift[0])], [0.0, 1.0, -float(shift[1])]], dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-5)

    try:
        cc, warp = cv2.findTransformECC(
            ref_s, src_s, warp, cv2.MOTION_AFFINE, criteria, inputMask=None, gaussFiltSize=5
        )
    except cv2.error:
        cc = 0.0

    # Scale translation back to full resolution
    m_full = warp.copy()
    m_full[0, 2] /= scale
    m_full[1, 2] /= scale

    # Extract effective radial scale change caused by focus breathing
    breathing_scale = float(np.sqrt(max(1e-6, m_full[0, 0] * m_full[1, 1] - m_full[0, 1] * m_full[1, 0])))
    if abs(breathing_scale - 1.0) > 0.12:
        # Reject wild divergence on nearly featureless shots
        m_full = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        breathing_scale = 1.0
    return m_full, breathing_scale, float(cc)


def _compute_focus_measure(luma: np.ndarray) -> np.ndarray:
    """Multi-scale Modified Laplacian + Tenengrad energy with local Gaussian regularization."""
    lap1 = np.abs(cv2.Laplacian(luma, cv2.CV_32F, ksize=3))
    g_blur = cv2.GaussianBlur(luma, (0, 0), 1.4)
    lap2 = np.abs(cv2.Laplacian(g_blur, cv2.CV_32F, ksize=3))
    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = np.sqrt(gx * gx + gy * gy)
    raw_fm = 0.45 * lap1 + 0.30 * lap2 + 0.25 * tenengrad
    return cv2.GaussianBlur(raw_fm, (0, 0), 3.0)


def _detect_motion_mask(aligned_lumas: np.ndarray, best_idx: np.ndarray, motion_thresh: float = 0.10) -> np.ndarray:
    """Flag pixels where moving elements (wind-blown grass/water) disagree structurally across frames."""
    n, h, w = aligned_lumas.shape
    if n < 3:
        return np.zeros((h, w), dtype=bool)
    # Compare low-frequency (defocus-tolerant) intensity differences across consecutive frames
    lows = np.empty_like(aligned_lumas)
    for k in range(n):
        lows[k] = cv2.GaussianBlur(aligned_lumas[k], (0, 0), 3.5)
    med_low = np.median(lows, axis=0)
    max_dev = np.max(np.abs(lows - med_low[None, :, :]), axis=0)
    mask = max_dev > motion_thresh
    if np.any(mask):
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return mask


def _fuse_tile_pyramid(
    tile_rgb: np.ndarray,
    tile_fm: np.ndarray,
    motion_mask: np.ndarray,
    best_idx: np.ndarray,
    halo_clamp: float,
) -> np.ndarray:
    """Laplacian pyramid focus fusion with consistency check, halo suppression, and motion lock."""
    n, th, tw, _ = tile_rgb.shape
    levels = max(2, min(5, int(np.floor(np.log2(min(th, tw)))) - 2))
    pyramids = [build_laplacian_pyramid(tile_rgb[k], levels) for k in range(n)]

    # Smooth focus probability weights per level
    fm_sum = np.sum(tile_fm, axis=0, keepdims=True) + 1e-6
    sharp_weights = tile_fm / fm_sum  # (N, H, W)
    # Sharpen weights with softmax exponent so only sharpest frames contribute at fine scales
    w_sharp = np.power(np.clip(sharp_weights, 0.0, 1.0), 4.0)
    w_sharp /= np.sum(w_sharp, axis=0, keepdims=True) + 1e-8

    # Where motion occurs, lock strictly to the median-anchored frame to avoid ghost streaks
    if np.any(motion_mask):
        anchor_k = n // 2
        for k in range(n):
            w_sharp[k] = np.where(motion_mask, 1.0 if k == anchor_k else 0.0, w_sharp[k])

    weight_pyrs = [build_gaussian_pyramid(w_sharp[k], levels) for k in range(n)]

    fused_pyr: list[np.ndarray] = []
    for lvl in range(levels):
        lh, lw = pyramids[0][lvl].shape[:2]
        if lvl == levels - 1:
            # Base low-pass band: smooth weighted blend avoids luminance seams
            acc = np.zeros((lh, lw, 3), dtype=np.float32)
            w_tot = np.zeros((lh, lw, 1), dtype=np.float32)
            for k in range(n):
                wk = weight_pyrs[k][lvl][..., None]
                acc += pyramids[k][lvl] * wk
                w_tot += wk
            fused_pyr.append(acc / np.maximum(w_tot, 1e-6))
        else:
            # High-frequency detail bands: blend with sharp focus weights + consistency check
            stacked_band = np.stack([pyramids[k][lvl] for k in range(n)], axis=0)
            w_band = np.stack([weight_pyrs[k][lvl] for k in range(n)], axis=0)[..., None]
            fused_band = np.sum(stacked_band * w_band, axis=0) / np.maximum(np.sum(w_band, axis=0), 1e-6)
            fused_pyr.append(fused_band)

    out = reconstruct_laplacian_pyramid(fused_pyr)
    if halo_clamp >= 0.0:
        src_min = np.min(tile_rgb, axis=0) - halo_clamp
        src_max = np.max(tile_rgb, axis=0) + halo_clamp
        out = np.clip(out, src_min, src_max)
    return np.clip(out, 0.0, None).astype(np.float32)


def _fuse_tile_depth_map(
    tile_rgb: np.ndarray,
    tile_fm: np.ndarray,
    motion_mask: np.ndarray,
    halo_clamp: float,
) -> np.ndarray:
    """Edge-regularized depth-map focus fusion with halo suppression."""
    n, th, tw, _ = tile_rgb.shape
    raw_depth = np.argmax(tile_fm, axis=0).astype(np.float32)
    # Median filter removes isolated noisy depth speckles
    med_depth = cv2.medianBlur(raw_depth.astype(np.uint8), 5).astype(np.float32)
    smooth_depth = cv2.GaussianBlur(med_depth, (0, 0), 3.0)

    k_idx = np.arange(n, dtype=np.float32)[:, None, None]
    sigma_z = 0.75
    weights = np.exp(-0.5 * ((k_idx - smooth_depth[None, :, :]) / sigma_z) ** 2)
    weights /= np.sum(weights, axis=0, keepdims=True) + 1e-8

    if np.any(motion_mask):
        anchor_k = n // 2
        for k in range(n):
            weights[k] = np.where(motion_mask, 1.0 if k == anchor_k else 0.0, weights[k])

    out = np.sum(tile_rgb * weights[..., None], axis=0)
    if halo_clamp >= 0.0:
        src_min = np.min(tile_rgb, axis=0) - halo_clamp
        src_max = np.max(tile_rgb, axis=0) + halo_clamp
        out = np.clip(out, src_min, src_max)
    return np.clip(out, 0.0, None).astype(np.float32)


def _apply_retouch_regions(
    fused: np.ndarray,
    mem_stack: MemmapStack,
    retouch_regions: list[dict[str, Any]],
) -> np.ndarray:
    """Blend user-chosen source frame over retouch brush circles (x, y, radius, frame_index)."""
    if not retouch_regions:
        return fused
    out = fused.copy()
    h, w = out.shape[:2]
    n = mem_stack.shape[0]
    for reg in retouch_regions:
        fi = int(reg.get("frame_index", 0))
        if not (0 <= fi < n):
            continue
        cx = float(reg["x"])
        cy = float(reg["y"])
        rad = max(4.0, float(reg.get("radius", 40.0)))
        feather = float(reg.get("feather", 0.45))
        x0 = max(0, int(cx - rad - 2))
        x1 = min(w, int(cx + rad + 3))
        y0 = max(0, int(cy - rad - 2))
        y1 = min(h, int(cy + rad + 3))
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / rad
        inner = max(0.0, 1.0 - feather)
        alpha = np.clip((1.0 - dist) / max(1e-4, 1.0 - inner), 0.0, 1.0).astype(np.float32)[..., None]
        src_patch = np.asarray(mem_stack.arr[fi, y0:y1, x0:x1], dtype=np.float32)
        out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1.0 - alpha) + src_patch * alpha
    return out


def focus_stack(
    inputs: list[Path | DecodedFrame],
    output_path: Path,
    *,
    mode: str = "pyramid",  # "pyramid" or "depth_map"
    color_space: str = "sRGB",
    align: bool = True,
    halo_clamp: float = 0.015,
    motion_thresh: float = 0.10,
    retouch_regions: list[dict[str, Any]] | None = None,
    save_float_tiff: bool = False,
    save_exr: bool = False,
    half_size: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> dict[str, Any]:
    """Focus-stack a sequence of frames in linear scene-referred data with breathing alignment & halo suppression."""
    if len(inputs) < 2:
        raise ValueError("focus_stack requires at least 2 input frames")
    if mode not in ("pyramid", "depth_map"):
        raise ValueError(f"Unknown focus_stack mode '{mode}'. Choose 'pyramid' or 'depth_map'.")

    t0 = time.perf_counter()
    mem_frames, paths = load_frames_metadata_or_arrays(inputs, half_size=half_size)
    n = len(inputs)
    ref_idx = n // 2
    ref_frame = get_frame(mem_frames, paths, ref_idx, half_size=half_size)
    h, w = ref_frame.linear_rgb.shape[:2]
    ref_luma = _luma_for_align(ref_frame.linear_rgb)
    tile_size = choose_tile_size(h, w, max_tile=1536, min_tile=512)

    input_records: list[dict[str, Any]] = [None] * n  # type: ignore[list-item]
    scales: list[float] = [1.0] * n
    align_cc: list[float] = [1.0] * n

    with managed_temp_dir("lsl_focus_") as tmp:
        stack = MemmapStack(tmp, n, h, w, 3, name="focus_aligned")
        for k in range(n):
            if cancel_token:
                cancel_token.raise_if_cancelled()
            fr = ref_frame if k == ref_idx else get_frame(mem_frames, paths, k, half_size=half_size)
            input_records[k] = summarize_input(fr, paths[k])
            rgb = fr.linear_rgb
            if rgb.shape[:2] != (h, w):
                raise ValueError(f"Frame {k} dimensions {rgb.shape[:2]} do not match reference {(h, w)}")
            if align and k != ref_idx:
                src_luma = _luma_for_align(rgb)
                mat, br_scale, cc = _estimate_breathing_affine(ref_luma, src_luma)
                scales[k] = round(br_scale, 5)
                align_cc[k] = round(cc, 4)
                warped = cv2.warpAffine(rgb, mat, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)
                stack.arr[k] = warped
            else:
                stack.arr[k] = rgb
            if progress_cb:
                progress_cb((k + 1) / n * 45.0, f"Aligned frame {k + 1}/{n} (scale={scales[k]:.4f})")
        stack.flush()

        # Tiled fusion into output array (or memmap for very large images)
        out_img = np.zeros((h, w, 3), dtype=np.float32)
        tiles = list(iter_tiles(h, w, tile_size=tile_size, overlap=64))
        total_tiles = max(1, len(tiles))
        motion_pixels = 0

        for t_idx, (y0, y1, x0, x1, iy0, iy1, ix0, ix1) in enumerate(tiles):
            if cancel_token:
                cancel_token.raise_if_cancelled()
            tile_rgb = np.asarray(stack.arr[:, y0:y1, x0:x1, :], dtype=np.float32)
            th, tw = y1 - y0, x1 - x0
            tile_lumas = np.empty((n, th, tw), dtype=np.float32)
            tile_fm = np.empty((n, th, tw), dtype=np.float32)
            for k in range(n):
                lu = _luma_for_align(tile_rgb[k])
                tile_lumas[k] = lu
                tile_fm[k] = _compute_focus_measure(lu)

            best_idx = np.argmax(tile_fm, axis=0)
            m_mask = _detect_motion_mask(tile_lumas, best_idx, motion_thresh=motion_thresh)
            motion_pixels += int(np.sum(m_mask[(iy0 - y0):(iy1 - y0), (ix0 - x0):(ix1 - x0)]))

            if mode == "pyramid":
                fused_tile = _fuse_tile_pyramid(tile_rgb, tile_fm, m_mask, best_idx, halo_clamp=halo_clamp)
            else:
                fused_tile = _fuse_tile_depth_map(tile_rgb, tile_fm, m_mask, halo_clamp=halo_clamp)

            out_img[iy0:iy1, ix0:ix1] = fused_tile[(iy0 - y0):(iy1 - y0), (ix0 - x0):(ix1 - x0)]
            if progress_cb:
                progress_cb(45.0 + (t_idx + 1) / total_tiles * 50.0, f"Fused tile {t_idx + 1}/{total_tiles} ({mode})")

        if retouch_regions:
            out_img = _apply_retouch_regions(out_img, stack, retouch_regions)

        stack.close()

    elapsed = time.perf_counter() - t0
    metrics = {
        "frame_count": n,
        "mode": mode,
        "breathing_scales": scales,
        "alignment_ecc": align_cc,
        "motion_locked_pct": round(motion_pixels / max(1, h * w) * 100.0, 3),
        "retouch_count": len(retouch_regions or []),
    }
    res = save_merge_product(
        output_path,
        out_img,
        engine="focus_stack",
        color_space=color_space,
        save_float_tiff=save_float_tiff,
        save_exr=save_exr,
        input_records=input_records,
        parameters={
            "mode": mode,
            "align": align,
            "halo_clamp": halo_clamp,
            "motion_thresh": motion_thresh,
            "retouch_regions": retouch_regions or [],
        },
        metrics=metrics,
        elapsed_s=elapsed,
        tile_size=tile_size,
    )
    if progress_cb:
        progress_cb(100.0, "Focus stack complete")
    return res
