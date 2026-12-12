"""Exposure merge: ghost-aware linear HDR merge, Mertens exposure fusion, and local-contrast tone mapping."""

from __future__ import annotations

import math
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


def _grad_proxy(rgb: np.ndarray) -> np.ndarray:
    """Exposure-invariant normalized gradient proxy for aligning vastly different EV brackets."""
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    log_l = np.log1p(np.clip(luma, 0.0, None) * 32.0)
    gx = cv2.Sobel(log_l, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(log_l, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    p95 = float(np.percentile(mag, 95.0)) or 1.0
    return np.clip(mag / p95, 0.0, 2.0).astype(np.float32)


def _align_bracket_homography(ref_grad: np.ndarray, src_grad: np.ndarray) -> np.ndarray:
    h, w = ref_grad.shape
    scale = min(1.0, 1024.0 / max(h, w))
    if scale < 1.0:
        nh, nw = max(64, int(round(h * scale))), max(64, int(round(w * scale)))
        r_s = cv2.resize(ref_grad, (nw, nh), interpolation=cv2.INTER_AREA)
        s_s = cv2.resize(src_grad, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        r_s, s_s = ref_grad, src_grad

    warp = np.eye(2, 3, dtype=np.float32)
    shift, _ = cv2.phaseCorrelate(r_s, s_s)
    warp[0, 2] = -float(shift[0])
    warp[1, 2] = -float(shift[1])
    try:
        _, warp = cv2.findTransformECC(
            r_s, s_s, warp, cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-4),
            None, 5,
        )
    except cv2.error:
        pass
    m_full = warp.copy()
    m_full[0, 2] /= scale
    m_full[1, 2] /= scale
    if abs(m_full[0, 2]) > w * 0.15 or abs(m_full[1, 2]) > h * 0.15:
        return np.eye(2, 3, dtype=np.float32)
    return m_full


def _estimate_relative_exposures(
    stack: MemmapStack,
    frames_meta: list[Any],
    ref_idx: int,
) -> np.ndarray:
    """Compute relative linear exposure scales E_k (anchor ref_idx = 1.0) via EXIF + midtone calibration."""
    n = stack.shape[0]
    scales = np.ones(n, dtype=np.float64)
    # Initial guess from EXIF EV_100 (higher EV_100 = darker capture -> smaller E_k)
    ref_ev = frames_meta[ref_idx].ev_100
    for k in range(n):
        ev = frames_meta[k].ev_100
        if ev is not None and ref_ev is not None:
            scales[k] = 2.0 ** (ref_ev - ev)

    # Empirical refinement on downsampled non-clipped pixels
    ref_sub = np.asarray(stack.arr[ref_idx, ::8, ::8], dtype=np.float64)
    ref_lum = 0.2126 * ref_sub[..., 0] + 0.7152 * ref_sub[..., 1] + 0.0722 * ref_sub[..., 2]
    for k in range(n):
        if k == ref_idx:
            continue
        sub = np.asarray(stack.arr[k, ::8, ::8], dtype=np.float64)
        lum = 0.2126 * sub[..., 0] + 0.7152 * sub[..., 1] + 0.0722 * sub[..., 2]
        valid = (ref_lum > 0.03) & (ref_lum < 0.75) & (lum > 0.03) & (lum < 0.75)
        if int(np.sum(valid)) >= 120:
            ratio = float(np.median(lum[valid] / ref_lum[valid]))
            if 0.02 <= ratio <= 50.0:
                scales[k] = ratio
        elif frames_meta[k].ev_100 is None:
            # Pure pixel median fallback when EXIF is missing
            med_r = float(np.median(ref_lum)) + 1e-4
            med_k = float(np.median(lum)) + 1e-4
            scales[k] = float(np.clip(med_k / med_r, 0.05, 20.0))
    return scales


def _hdr_weight(x: np.ndarray, is_darkest: bool, is_brightest: bool) -> np.ndarray:
    """Smooth hat weighting ignoring clipped highlights and deep noise floor."""
    # Gaussian bell centered at 0.45 in linear/gamma-compressed domain
    xc = np.power(np.clip(x, 0.0, 1.0), 1.0 / 2.2)
    w = np.exp(-5.0 * ((xc - 0.48) / 0.48) ** 2).astype(np.float32)
    if not is_darkest:
        w = np.where(x > 0.96, 0.0, w)
    if not is_brightest:
        w = np.where(x < 0.005, 0.0, w)
    return np.maximum(w, 1e-5 if (is_darkest or is_brightest) else 0.0).astype(np.float32)


def _tone_map_filmic_local(
    hdr_rgb: np.ndarray,
    *,
    exposure_bias: float = 0.0,
    local_contrast: float = 0.25,
    highlight_rolloff: float = 1.0,
) -> np.ndarray:
    """Adaptive log-luminance ACES/Reinhard tone mapping with edge-preserving local contrast control."""
    hdr = np.clip(hdr_rgb, 0.0, None) * (2.0 ** exposure_bias)
    luma = 0.2126 * hdr[..., 0] + 0.7152 * hdr[..., 1] + 0.0722 * hdr[..., 2]

    # Scene key anchoring at median log-luminance
    pos = luma[luma > 1e-5]
    key = float(np.exp(np.mean(np.log(pos)))) if pos.size > 0 else 0.18
    mid_gain = 0.18 / max(1e-4, key)
    scaled_l = luma * mid_gain

    # Local contrast via bilateral separation in log-luminance (halo-free!)
    log_l = np.log1p(scaled_l * 4.0).astype(np.float32)
    if abs(local_contrast) > 1e-3:
        base = cv2.bilateralFilter(log_l, d=9, sigmaColor=0.35, sigmaSpace=12.0)
        detail = log_l - base
        log_boosted = np.clip(base + (1.0 + local_contrast) * detail, 0.0, None)
        boosted_l = np.expm1(log_boosted) / 4.0
    else:
        boosted_l = scaled_l

    # Extended Reinhard highlight rolloff keeping chroma ratio intact
    white_pt = max(1.5, float(np.percentile(boosted_l, 99.6)) * highlight_rolloff)
    mapped_l = (boosted_l * (1.0 + boosted_l / (white_pt * white_pt))) / (1.0 + boosted_l)
    ratio = (mapped_l / np.maximum(luma, 1e-6))[..., None]
    out = hdr * ratio
    # Soft desaturate extreme speculars above 1.0 instead of harsh channel clipping
    out = np.where(out > 1.0, 1.0 - np.exp(-(out - 1.0)) * 0.0, out)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _merge_exposure_fusion_tile(tile_rgb: np.ndarray, ghost_weights: np.ndarray | None = None) -> np.ndarray:
    """Mertens (2007) exposure fusion with contrast, saturation, well-exposedness, and optional ghost weights."""
    n, th, tw, _ = tile_rgb.shape
    weights = np.empty((n, th, tw), dtype=np.float32)
    for k in range(n):
        disp = np.power(np.clip(tile_rgb[k], 0.0, 1.0), 1.0 / 2.2).astype(np.float32)
        gray = 0.2126 * disp[..., 0] + 0.7152 * disp[..., 1] + 0.0722 * disp[..., 2]
        contrast = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3)) + 1e-4
        mean_c = np.mean(disp, axis=-1, keepdims=True)
        sat = np.sqrt(np.mean((disp - mean_c) ** 2, axis=-1)) + 1e-4
        well_exp = np.prod(np.exp(-0.5 * ((disp - 0.5) / 0.20) ** 2), axis=-1) + 1e-4
        w = contrast * sat * well_exp
        if ghost_weights is not None:
            w = w * ghost_weights[k]
        weights[k] = w

    weights /= np.sum(weights, axis=0, keepdims=True) + 1e-8
    levels = max(2, min(5, int(np.floor(np.log2(min(th, tw)))) - 2))
    img_pyrs = [build_laplacian_pyramid(np.power(np.clip(tile_rgb[k], 0.0, 1.0), 1.0 / 2.2), levels) for k in range(n)]
    w_pyrs = [build_gaussian_pyramid(weights[k], levels) for k in range(n)]

    fused_pyr = []
    for lvl in range(levels):
        acc = np.zeros_like(img_pyrs[0][lvl])
        for k in range(n):
            acc += img_pyrs[k][lvl] * w_pyrs[k][lvl][..., None]
        fused_pyr.append(acc)
    fused_srgb = np.clip(reconstruct_laplacian_pyramid(fused_pyr), 0.0, 1.0)
    # Return linear sRGB so pipeline stays consistently linear scene-referred
    return np.power(fused_srgb, 2.2).astype(np.float32)


def merge_hdr(
    inputs: list[Path | DecodedFrame],
    output_path: Path,
    *,
    mode: str = "hdr",  # "hdr" (linear merge + tone-map) or "fusion" (Mertens exposure fusion)
    color_space: str = "sRGB",
    align: bool = True,
    deghost: bool = True,
    deghost_thresh: float = 0.22,
    exposure_bias: float = 0.0,
    local_contrast: float = 0.25,
    save_float_tiff: bool = True,
    save_exr: bool = False,
    half_size: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> dict[str, Any]:
    """Merge exposure bracket to ghost-free linear HDR (32-bit float EXR/TIFF) and tone-mapped 16-bit TIFF."""
    if len(inputs) < 2:
        raise ValueError("merge_hdr requires at least 2 exposure-bracketed frames")
    if mode not in ("hdr", "fusion"):
        raise ValueError(f"Unknown HDR mode '{mode}'. Use 'hdr' or 'fusion'.")

    t0 = time.perf_counter()
    mem_frames, paths = load_frames_metadata_or_arrays(inputs, half_size=half_size)
    n = len(inputs)
    frames_meta = []
    input_records = []

    # Load ref middle frame first
    loaded_first = get_frame(mem_frames, paths, 0, half_size=half_size)
    h, w = loaded_first.linear_rgb.shape[:2]
    ref_idx = n // 2
    ref_frame = loaded_first if ref_idx == 0 else get_frame(mem_frames, paths, ref_idx, half_size=half_size)
    ref_grad = _grad_proxy(ref_frame.linear_rgb)
    tile_size = choose_tile_size(h, w, max_tile=1536, min_tile=512)

    with managed_temp_dir("lsl_hdr_") as tmp:
        stack = MemmapStack(tmp, n, h, w, 3, name="hdr_aligned")
        for k in range(n):
            if cancel_token:
                cancel_token.raise_if_cancelled()
            fr = loaded_first if k == 0 else (ref_frame if k == ref_idx else get_frame(mem_frames, paths, k, half_size=half_size))
            frames_meta.append(fr.metadata)
            input_records.append(summarize_input(fr, paths[k]))
            rgb = fr.linear_rgb
            if rgb.shape[:2] != (h, w):
                raise ValueError(f"Bracket frame {k} shape {rgb.shape[:2]} != {(h, w)}")
            if align and k != ref_idx:
                m = _align_bracket_homography(ref_grad, _grad_proxy(rgb))
                rgb = cv2.warpAffine(rgb, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)
            stack.arr[k] = rgb
            if progress_cb:
                progress_cb((k + 1) / n * 40.0, f"Aligned bracket frame {k + 1}/{n}")
        stack.flush()

        exp_scales = _estimate_relative_exposures(stack, frames_meta, ref_idx)
        order = np.argsort(exp_scales)
        darkest_k, brightest_k = int(order[0]), int(order[-1])

        hdr_linear = np.zeros((h, w, 3), dtype=np.float32)
        out_display = np.zeros((h, w, 3), dtype=np.float32)
        tiles = list(iter_tiles(h, w, tile_size=tile_size, overlap=48))
        ghost_pixels = 0

        for t_idx, (y0, y1, x0, x1, iy0, iy1, ix0, ix1) in enumerate(tiles):
            if cancel_token:
                cancel_token.raise_if_cancelled()
            tile_rgb = np.asarray(stack.arr[:, y0:y1, x0:x1, :], dtype=np.float32)
            th, tw = y1 - y0, x1 - x0

            # Compute exposure-normalized irradiance estimates & weights
            irrad = np.empty_like(tile_rgb)
            w_mat = np.empty((n, th, tw), dtype=np.float32)
            for k in range(n):
                irrad[k] = tile_rgb[k] / float(exp_scales[k])
                luma_k = 0.2126 * tile_rgb[k, ..., 0] + 0.7152 * tile_rgb[k, ..., 1] + 0.0722 * tile_rgb[k, ..., 2]
                w_mat[k] = _hdr_weight(luma_k, k == darkest_k, k == brightest_k)

            # Pilot anchor irradiance from weighted average of unclipped frames
            w_sum = np.sum(w_mat, axis=0) + 1e-8
            pilot = np.sum(irrad * w_mat[..., None], axis=0) / w_sum[..., None]

            if deghost and n >= 3:
                # Reference anchor = frame with highest weight at each pixel
                anchor_k = np.argmax(w_mat, axis=0)
                anchor_irrad = np.take_along_axis(irrad, anchor_k[None, ..., None], axis=0)[0]
                anchor_luma = 0.2126 * anchor_irrad[..., 0] + 0.7152 * anchor_irrad[..., 1] + 0.0722 * anchor_irrad[..., 2]
                for k in range(n):
                    k_luma = 0.2126 * irrad[k, ..., 0] + 0.7152 * irrad[k, ..., 1] + 0.0722 * irrad[k, ..., 2]
                    # Only test deghosting where frame k is neither deeply underexposed nor saturated
                    valid_k = (tile_rgb[k].max(axis=-1) < 0.94) & (tile_rgb[k].min(axis=-1) > 0.01)
                    rel_diff = np.abs(k_luma - anchor_luma) / np.maximum(anchor_luma, 0.025)
                    rel_diff = cv2.GaussianBlur(rel_diff.astype(np.float32), (0, 0), 2.5)
                    ghost_mask = valid_k & (rel_diff > deghost_thresh)
                    if k == 0:
                        ghost_pixels += int(np.sum(ghost_mask[(iy0 - y0):(iy1 - y0), (ix0 - x0):(ix1 - x0)]))
                    penalty = np.where(ghost_mask, np.exp(-((rel_diff - deghost_thresh) / 0.15) ** 2), 1.0)
                    w_mat[k] *= penalty.astype(np.float32)

                # Re-ensure anchor survives at 1.0 if all other frames got penalized
                for k in range(n):
                    is_anc = (anchor_k == k)
                    w_mat[k] = np.where(is_anc & (np.sum(w_mat, axis=0) < 1e-4), 1.0, w_mat[k])

            merged_tile = np.sum(irrad * w_mat[..., None], axis=0) / (np.sum(w_mat, axis=0, keepdims=False)[..., None] + 1e-8)
            hdr_linear[iy0:iy1, ix0:ix1] = merged_tile[(iy0 - y0):(iy1 - y0), (ix0 - x0):(ix1 - x0)]

            if mode == "fusion":
                fused_tile = _merge_exposure_fusion_tile(tile_rgb, ghost_weights=w_mat if deghost else None)
                out_display[iy0:iy1, ix0:ix1] = fused_tile[(iy0 - y0):(iy1 - y0), (ix0 - x0):(ix1 - x0)]

            if progress_cb:
                progress_cb(40.0 + (t_idx + 1) / len(tiles) * 50.0, f"Merged HDR tile {t_idx + 1}/{len(tiles)}")

        stack.close()

    if mode == "hdr":
        out_display = _tone_map_filmic_local(hdr_linear, exposure_bias=exposure_bias, local_contrast=local_contrast)

    elapsed = time.perf_counter() - t0
    metrics = {
        "frame_count": n,
        "mode": mode,
        "estimated_exposure_scales": [round(float(x), 4) for x in exp_scales],
        "deghost_flagged_pct": round(ghost_pixels / max(1, h * w) * 100.0, 3),
        "hdr_dynamic_range_stops": round(float(math.log2(max(float(np.percentile(hdr_linear, 99.8)), 1e-5) / max(float(np.percentile(hdr_linear, 0.5)), 1e-5))), 2),
    }

    # Note: float TIFF & EXR store the true unbounded scene-referred hdr_linear; 16-bit TIFF stores tone-mapped display output!
    res = save_merge_product(
        output_path,
        out_display,
        engine="hdr_merge",
        color_space=color_space,
        save_float_tiff=False,
        save_exr=False,
        input_records=input_records,
        parameters={
            "mode": mode,
            "align": align,
            "deghost": deghost,
            "deghost_thresh": deghost_thresh,
            "exposure_bias": exposure_bias,
            "local_contrast": local_contrast,
        },
        metrics=metrics,
        elapsed_s=elapsed,
        tile_size=tile_size,
    )
    # Write unbounded float32 HDR linear files alongside if requested
    out_p = Path(res["output_path"])
    if save_float_tiff:
        from lsl.color import write_tiff_32f
        ft = out_p.with_name(f"{out_p.stem}_linear32f.tif")
        write_tiff_32f(ft, hdr_linear, color_space=color_space, description="LSL Unbounded Linear HDR 32-bit float")
        res["float_tiff_path"] = str(ft)
    if save_exr:
        from lsl.color import write_exr_32f
        ep = out_p.with_suffix(".exr")
        write_exr_32f(ep, hdr_linear)
        res["exr_path"] = str(ep)

    if progress_cb:
        progress_cb(100.0, "HDR merge complete")
    return res
