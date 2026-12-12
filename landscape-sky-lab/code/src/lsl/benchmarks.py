"""Deterministic synthetic ground-truth generators, open-source reference comparisons, and 67 MP stress benchmarks."""

from __future__ import annotations

import json
import math
import time
import tracemalloc
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric

from lsl.color import srgb_oetf
from lsl.merge import focus_stack, merge_hdr, process_timelapse, stack_night_sky, stitch_panorama
from lsl.raw_io import DecodedFrame, PhotoMetadata


def _make_synthetic_frame(rgb_lin: np.ndarray, name: str, **meta_kwargs: Any) -> DecodedFrame:
    meta = PhotoMetadata(
        path=name,
        file_name=name,
        file_size=int(rgb_lin.nbytes),
        extension=".dng",
        is_raw=True,
        make="SYNTHETIC",
        model="SYNTH-67MP",
        width=rgb_lin.shape[1],
        height=rgb_lin.shape[0],
        **meta_kwargs,
    )
    return DecodedFrame(linear_rgb=rgb_lin.astype(np.float32), metadata=meta, is_scene_referred=True)


def _linear_to_u8(rgb_lin: np.ndarray) -> np.ndarray:
    disp = srgb_oetf(np.clip(rgb_lin / (1.0 + 0.08 * np.maximum(0.0, rgb_lin)), 0.0, 1.0))
    return np.clip(np.round(disp * 255.0), 0, 255).astype(np.uint8)


def generate_focus_stack_truth(h: int = 480, w: int = 640, n_frames: int = 7) -> tuple[np.ndarray, list[DecodedFrame]]:
    """Generate textured alpine rock scene with known all-in-focus ground truth, depth ramp, focus breathing & wind sway."""
    rng = np.random.default_rng(101)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Rich multi-frequency rock & ridge texture
    gt = np.zeros((h, w, 3), dtype=np.float32)
    base_noise = rng.normal(0.5, 0.2, (h, w)).astype(np.float32)
    for sigma, weight in ((1.0, 0.35), (3.0, 0.35), (10.0, 0.30)):
        gt[..., 0] += weight * cv2.GaussianBlur(base_noise, (0, 0), sigma)
    gt[..., 1] = gt[..., 0] * 0.92 + 0.04 * np.sin(xx * 0.08 + yy * 0.05)
    gt[..., 2] = gt[..., 0] * 0.78 + 0.05 * np.cos(xx * 0.04)
    # Crisp foreground boulders & distant peak bands
    for cx, cy, rad, col in [(150, 380, 65, (0.55, 0.42, 0.30)), (480, 360, 80, (0.48, 0.44, 0.38)), (320, 140, 110, (0.70, 0.75, 0.85))]:
        m = ((xx - cx) ** 2 + (yy - cy) ** 2) < rad * rad
        gt[m] = np.clip(gt[m] * 0.5 + np.array(col, dtype=np.float32) * 0.5, 0.05, 0.95)
    gt = np.clip(gt, 0.04, 0.94).astype(np.float32)

    # Depth field: bottom = near (0), top = far (1)
    depth = np.clip(1.0 - yy / h, 0.0, 1.0)
    focus_planes = np.linspace(0.05, 0.95, n_frames)

    frames: list[DecodedFrame] = []
    mid = n_frames // 2
    for k, fp in enumerate(focus_planes):
        # Depth-dependent defocus stack
        frame_img = np.zeros_like(gt)
        for b_idx, sigma in enumerate([0.0, 1.5, 3.0, 5.0, 7.5]):
            blurred = gt if sigma == 0.0 else cv2.GaussianBlur(gt, (0, 0), sigma)
            dist = np.abs(depth - fp)
            target_b = np.clip(np.round(dist * 6.0), 0, 4).astype(np.int32)
            sel = target_b == b_idx
            frame_img[sel] = blurred[sel]

        # Focus breathing: up to 1.2% scale drift + small shift
        sc = 1.0 + 0.003 * (k - mid)
        tx = 0.6 * (k - mid)
        M = np.array([[sc, 0.0, (1.0 - sc) * w * 0.5 + tx], [0.0, sc, (1.0 - sc) * h * 0.5]], dtype=np.float32)
        warped = cv2.warpAffine(frame_img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        frames.append(_make_synthetic_frame(warped, f"focus_{k:02d}.dng", focal_length_mm=50.0, aperture_f=5.6, exposure_time_s=0.01, iso=100))
    return gt, frames


def generate_hdr_truth(h: int = 420, w: int = 640) -> tuple[np.ndarray, list[DecodedFrame], np.ndarray]:
    """Generate high-dynamic-range linear scene (~12 EV) + 5 brackets with a moving cloud ghost."""
    rng = np.random.default_rng(202)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Bright sun/sky top [0.4..12.0], dark shadow valley bottom [0.003..0.25]
    hdr_gt = np.zeros((h, w, 3), dtype=np.float32)
    sky = yy < h * 0.45
    hdr_gt[sky, 0] = 0.9 + 6.0 * np.exp(-((xx[sky] - w * 0.72) ** 2 + (yy[sky] - h * 0.22) ** 2) / 2800.0)
    hdr_gt[sky, 1] = 1.1 + 5.2 * np.exp(-((xx[sky] - w * 0.72) ** 2 + (yy[sky] - h * 0.22) ** 2) / 3200.0)
    hdr_gt[sky, 2] = 1.6 + 4.5 * np.exp(-((xx[sky] - w * 0.72) ** 2 + (yy[sky] - h * 0.22) ** 2) / 3600.0)

    valley = ~sky
    tex = 0.5 + 0.4 * np.sin(xx * 0.07) * np.cos(yy * 0.09) + 0.1 * rng.normal(0, 1, (h, w)).astype(np.float32)
    tex = np.clip(cv2.GaussianBlur(tex, (0, 0), 1.2), 0.15, 1.0)
    hdr_gt[valley, 0] = 0.012 * tex[valley]
    hdr_gt[valley, 1] = 0.018 * tex[valley]
    hdr_gt[valley, 2] = 0.014 * tex[valley]

    evs = [-4.0, -2.0, 0.0, 2.0, 4.0]  # relative EV shifts
    frames: list[DecodedFrame] = []
    shutters = [1 / 1000, 1 / 250, 1 / 60, 1 / 15, 1 / 4]
    for k, (ev_s, sh) in enumerate(zip(evs, shutters)):
        scale = 2.0 ** ev_s
        scene = hdr_gt.copy()
        # Add moving ghost bright cloud patch in frame 1 & frame 4
        if k in (1, 4):
            cx = 160 + k * 45
            m = ((xx - cx) ** 2 + (yy - 110) ** 2) < 900
            scene[m] += np.array([1.2, 1.1, 0.9], dtype=np.float32)
        noisy = np.clip(scene * scale * 0.15 + rng.normal(0, 0.0025, hdr_gt.shape).astype(np.float32), 0.0, 1.0)
        frames.append(_make_synthetic_frame(noisy, f"hdr_{k:02d}.dng", focal_length_mm=24.0, aperture_f=8.0, exposure_time_s=sh, iso=100, ev_100=12.0 - ev_s))
    return hdr_gt * 0.15, frames, np.ones((h, w), dtype=bool)


def generate_pano_truth(h: int = 420, w: int = 600, n_frames: int = 4, low_texture_frame: int | None = None) -> tuple[np.ndarray, list[DecodedFrame]]:
    """Project a richly textured synthetic mountain+sky equirectangular scene into overlapping camera views."""
    rng = np.random.default_rng(303)
    pano_h, pano_w = 840, 2100
    yy, xx = np.mgrid[0:pano_h, 0:pano_w].astype(np.float32)
    world = np.zeros((pano_h, pano_w, 3), dtype=np.float32)
    # Sky gradient + distinct wispy cloud landmarks
    world[..., 0] = 0.14 + 0.16 * (yy / pano_h)
    world[..., 1] = 0.28 + 0.20 * (yy / pano_h)
    world[..., 2] = 0.62 + 0.18 * (1.0 - yy / pano_h)
    # Asymmetric mountain ridge with unique crags + distinct multi-scale boulders/trees for unambiguous SIFT keypoints
    ridge = pano_h * 0.46 + 65 * np.sin(xx * 0.008) + 34 * np.cos(xx * 0.023 + 0.7) + 18 * np.sin(xx * 0.061)
    mtn = yy > ridge
    world[mtn, 0] = 0.26
    world[mtn, 1] = 0.23
    world[mtn, 2] = 0.19

    # Stamp 450 distinct multi-scale rocky/alpine landmarks & fine fractal grain below ridge
    grain = cv2.GaussianBlur(rng.normal(0.0, 0.18, (pano_h, pano_w)).astype(np.float32), (0, 0), 0.9)
    for c in range(3):
        world[..., c] = np.where(mtn, np.clip(world[..., c] + grain, 0.04, 0.92), world[..., c])
    for _ in range(550):
        lx = int(rng.integers(30, pano_w - 30))
        ly = int(rng.integers(int(pano_h * 0.44), pano_h - 30))
        if ly <= ridge[ly, lx] - 10:
            continue
        rad = int(rng.integers(4, 18))
        col = rng.uniform(0.08, 0.88, 3).tolist()
        cv2.circle(world, (lx, ly), rad, col, -1)
        if rng.random() > 0.4:
            cv2.rectangle(world, (lx - rad, ly - 2), (lx + rad, ly + 2), rng.uniform(0.1, 0.9, 3).tolist(), -1)

    f_px = w * 28.0 / 36.0
    frames: list[DecodedFrame] = []
    yaws = np.linspace(-0.42, 0.42, n_frames)
    for k, yaw in enumerate(yaws):
        if low_texture_frame == k:
            # Pure featureless clear-sky frame (zero SIFT keypoints) to stress-test EXIF/order fallback
            yy_f = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
            view = np.zeros((h, w, 3), dtype=np.float32)
            view[..., 0] = 0.14 + 0.08 * yy_f
            view[..., 1] = 0.28 + 0.10 * yy_f
            view[..., 2] = 0.65 + 0.06 * (1.0 - yy_f)
        else:
            R, _ = cv2.Rodrigues(np.array([0.0, yaw, 0.015 * math.sin(k)], dtype=np.float64))
            gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
            rays = np.stack([(gx - w * 0.5) / f_px, (gy - h * 0.5) / f_px, np.ones_like(gx)], axis=-1)
            w_rays = rays @ R.T
            lon = np.arctan2(w_rays[..., 0], w_rays[..., 2])
            lat = np.arcsin(np.clip(w_rays[..., 1] / np.linalg.norm(w_rays, axis=-1), -1.0, 1.0))
            mx = ((lon / math.pi + 0.5) * pano_w).astype(np.float32)
            my = ((lat / (math.pi * 0.5) + 0.5) * pano_h).astype(np.float32)
            view = cv2.remap(world, mx, my, interpolation=cv2.INTER_LINEAR)
            r2 = ((gx - w * 0.5) ** 2 + (gy - h * 0.5) ** 2) / ((w * 0.5) ** 2 + (h * 0.5) ** 2)
            vig = np.exp(-0.18 * r2)[..., None].astype(np.float32)
            gain = 1.0 + 0.07 * (k - n_frames / 2)
            view = np.clip(view * vig * gain, 0.0, 1.0)
        frames.append(_make_synthetic_frame(view, f"pano_{k:02d}.dng", focal_length_mm=28.0, focal_length_35mm=28.0, aperture_f=8.0, exposure_time_s=1 / 250, iso=100))
    return world, frames


def generate_astro_truth(h: int = 420, w: int = 600, n_frames: int = 12) -> tuple[np.ndarray, list[DecodedFrame], np.ndarray]:
    """Generate synthetic rotating star field + radial distortion + static mountain mask + satellite trail + skyglow gradient."""
    rng = np.random.default_rng(404)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ridge = h * 0.72 + 28 * np.sin(xx * 0.015) + 12 * np.cos(xx * 0.045)
    gt_sky_mask = yy < ridge

    # 85 stars at known positions
    star_xy = np.column_stack([rng.uniform(25, w - 25, 85), rng.uniform(15, h * 0.68, 85)])
    star_flux = rng.uniform(0.25, 0.95, 85)

    def render_stars(pts: np.ndarray) -> np.ndarray:
        canvas = np.zeros((h, w, 3), dtype=np.float32)
        for (sx, sy), fl in zip(pts, star_flux):
            if 2 <= sx < w - 2 and 2 <= sy < h - 2:
                x0, x1 = int(sx) - 3, int(sx) + 4
                y0, y1 = int(sy) - 3, int(sy) + 4
                py, px = np.mgrid[y0:y1, x0:x1]
                g = np.exp(-((px - sx) ** 2 + (py - sy) ** 2) / (2 * 1.15 ** 2)) * fl
                canvas[y0:y1, x0:x1, 0] += g * 0.95
                canvas[y0:y1, x0:x1, 1] += g * 0.95
                canvas[y0:y1, x0:x1, 2] += g * 1.00
        return canvas

    fg_base = np.zeros((h, w, 3), dtype=np.float32)
    fg_base[~gt_sky_mask, 0] = 0.045
    fg_base[~gt_sky_mask, 1] = 0.052
    fg_base[~gt_sky_mask, 2] = 0.065
    # Texture on ground rocks
    fg_base[~gt_sky_mask] += 0.015 * np.sin(xx[~gt_sky_mask, None] * 0.2) * np.cos(yy[~gt_sky_mask, None] * 0.2)

    # Light pollution skyglow gradient
    skyglow = np.zeros((h, w, 3), dtype=np.float32)
    skyglow[..., 0] = 0.06 * (yy / h)
    skyglow[..., 1] = 0.04 * (yy / h)
    skyglow[..., 2] = 0.02 * (yy / h)

    frames: list[DecodedFrame] = []
    mid = n_frames // 2
    cx, cy = w * 0.5, h * 0.5
    for k in range(n_frames):
        ang = math.radians(0.45 * (k - mid))
        ca, sa = math.cos(ang), math.sin(ang)
        dx = star_xy[:, 0] - cx
        dy = star_xy[:, 1] - cy
        rot_pts = np.column_stack([cx + ca * dx - sa * dy + 0.4 * (k - mid), cy + sa * dx + ca * dy])
        sky_layer = render_stars(rot_pts) + skyglow + 0.012
        comp = np.where(gt_sky_mask[..., None], sky_layer, fg_base)
        # Add read noise + hot pixels + satellite trail on frames 2 & 7
        comp += rng.normal(0, 0.016, comp.shape).astype(np.float32)
        for _ in range(25):
            comp[int(rng.integers(5, h - 5)), int(rng.integers(5, w - 5))] += 0.85
        if k in (2, 7):
            cv2.line(comp, (40, 60 + k * 10), (w - 50, 140 + k * 8), (0.85, 0.85, 0.90), thickness=2)
        comp = np.clip(comp, 0.0, 1.0)
        frames.append(_make_synthetic_frame(comp, f"astro_{k:02d}.dng", focal_length_mm=24.0, aperture_f=2.8, exposure_time_s=15.0, iso=3200))

    return render_stars(star_xy), frames, gt_sky_mask


def generate_timelapse_truth(h: int = 240, w: int = 360, n_frames: int = 30) -> list[DecodedFrame]:
    """Generate 30-frame sunset holy-grail sequence with 3 discrete EV steps + +-12% mechanical aperture flicker."""
    rng = np.random.default_rng(505)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[..., 0] = 0.35 * np.exp(-yy / (h * 0.6)) + 0.08
    base[..., 1] = 0.25 * np.exp(-yy / (h * 0.5)) + 0.06
    base[..., 2] = 0.20 * (1.0 - yy / h) + 0.05

    frames: list[DecodedFrame] = []
    iso_steps = [100 if i < 10 else (200 if i < 20 else 400) for i in range(n_frames)]
    for k in range(n_frames):
        # Smooth sunset decay: scene dims smoothly over 2 stops
        scene_mul = math.exp(-1.4 * k / max(1, n_frames - 1))
        ev_gain = iso_steps[k] / 100.0
        flicker = 1.0 + rng.uniform(-0.12, 0.12)
        img = np.clip(base * scene_mul * ev_gain * flicker, 0.0, 1.0)
        ev_100 = 11.0 - math.log2(ev_gain)
        frames.append(_make_synthetic_frame(img, f"tl_{k:03d}.dng", focal_length_mm=24.0, aperture_f=8.0, exposure_time_s=1 / 60, iso=iso_steps[k], ev_100=ev_100))
    return frames


def run_all_benchmarks(work_dir: Path, assets_dir: Path | None = None) -> dict[str, Any]:
    """Run all synthetic ground-truth benchmarks, open-source comparisons, and 67 MP stress benchmark."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    # 1. Focus Stack Benchmark (Pyramid vs Depth-Map)
    gt_focus, f_frames = generate_focus_stack_truth()
    res_pyr = focus_stack(f_frames, work_dir / "bench_focus_pyr.tif", mode="pyramid")
    res_dm = focus_stack(f_frames, work_dir / "bench_focus_dm.tif", mode="depth_map")
    import tifffile
    out_pyr = (tifffile.imread(res_pyr["output_path"]).astype(np.float32) / 65535.0)
    out_dm = (tifffile.imread(res_dm["output_path"]).astype(np.float32) / 65535.0)
    from lsl.color import srgb_eotf
    gt_disp = srgb_oetf(gt_focus)
    out_pyr_disp = srgb_oetf(srgb_eotf(out_pyr))
    out_dm_disp = srgb_oetf(srgb_eotf(out_dm))
    report["focus_stack"] = {
        "pyramid_psnr_db": round(float(psnr_metric(gt_disp, out_pyr_disp, data_range=1.0)), 2),
        "pyramid_ssim": round(float(ssim_metric(gt_disp, out_pyr_disp, channel_axis=-1, data_range=1.0)), 4),
        "pyramid_time_s": res_pyr["elapsed_seconds"],
        "depth_map_psnr_db": round(float(psnr_metric(gt_disp, out_dm_disp, data_range=1.0)), 2),
        "depth_map_ssim": round(float(ssim_metric(gt_disp, out_dm_disp, channel_axis=-1, data_range=1.0)), 4),
        "depth_map_time_s": res_dm["elapsed_seconds"],
        "single_frame_psnr_db": round(float(psnr_metric(gt_disp, srgb_oetf(f_frames[3].linear_rgb), data_range=1.0)), 2),
    }

    # 2. HDR Merge & Exposure Fusion + OpenCV MergeMertens reference
    hdr_gt, hdr_frames, _ = generate_hdr_truth()
    res_hdr = merge_hdr(hdr_frames, work_dir / "bench_hdr.tif", mode="hdr", save_float_tiff=True, save_exr=True)
    res_fus = merge_hdr(hdr_frames, work_dir / "bench_fusion.tif", mode="fusion", save_float_tiff=False)
    lin32 = tifffile.imread(res_hdr["float_tiff_path"]).astype(np.float32)
    # Linear HDR log-RMSE against synthetic GT
    log_rmse = float(np.sqrt(np.mean((np.log1p(lin32 * 50.0) - np.log1p(hdr_gt * 50.0)) ** 2)))
    # OpenCV MergeMertens comparison (without LSL ghost mask)
    cv_mertens = cv2.createMergeMertens()
    u8_list = [_linear_to_u8(f.linear_rgb) for f in hdr_frames]
    cv_fus = cv_mertens.process(u8_list)
    lsl_fus_u8 = tifffile.imread(res_fus["output_path"]).astype(np.float32) / 65535.0
    # Ghost region (around x=205, y=110) ghost variance indicator vs clean reference
    report["hdr"] = {
        "linear_hdr_log_rmse": round(log_rmse, 4),
        "hdr_time_s": res_hdr["elapsed_seconds"],
        "fusion_time_s": res_fus["elapsed_seconds"],
        "deghost_flagged_pct": res_hdr["metrics"]["deghost_flagged_pct"],
        "opencv_mertens_contrast_std": round(float(np.std(cv_fus)), 4),
        "lsl_fusion_contrast_std": round(float(np.std(lsl_fus_u8)), 4),
    }

    # 3. Panorama + OpenCV Stitcher Comparison (textured + low-texture sky stress test)
    _, pano_frames = generate_pano_truth(low_texture_frame=None)
    res_pano = stitch_panorama(pano_frames, work_dir / "bench_pano.tif")
    # OpenCV Stitcher reference
    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    st_status, st_img = stitcher.stitch([cv2.cvtColor(_linear_to_u8(f.linear_rgb), cv2.COLOR_RGB2BGR) for f in pano_frames])
    # Low-texture sky stress test
    _, sky_frames = generate_pano_truth(low_texture_frame=3)
    res_sky_pano = stitch_panorama(sky_frames, work_dir / "bench_pano_sky.tif")
    st_sky_status, st_sky_img = stitcher.stitch([cv2.cvtColor(_linear_to_u8(f.linear_rgb), cv2.COLOR_RGB2BGR) for f in sky_frames])
    report["panorama"] = {
        "lsl_reprojection_rms_px": res_pano["metrics"]["reprojection_rms_px"],
        "lsl_fallback_used": res_pano["metrics"]["fallback_used"],
        "lsl_final_shape": res_pano["metrics"]["final_shape"],
        "lsl_time_s": res_pano["elapsed_seconds"],
        "opencv_stitcher_ok": st_status == cv2.Stitcher_OK,
        "opencv_stitcher_shape": list(st_img.shape[:2]) if st_img is not None else None,
        "low_texture_sky_lsl_fallback_used": res_sky_pano["metrics"]["fallback_used"],
        "low_texture_sky_lsl_shape": res_sky_pano["metrics"]["final_shape"],
        "low_texture_sky_opencv_ok": st_sky_status == cv2.Stitcher_OK,
        "low_texture_sky_opencv_shape": list(st_sky_img.shape[:2]) if st_sky_img is not None else None,
    }

    # 4. Night-Sky Astro Stack Benchmark
    _, astro_frames, gt_sky_mask = generate_astro_truth()
    res_astro = stack_night_sky(astro_frames, work_dir / "bench_astro.tif")
    report["astro"] = res_astro["metrics"]
    report["astro"]["elapsed_s"] = res_astro["elapsed_seconds"]

    # 5. Time-Lapse Deflicker Benchmark
    tl_frames = generate_timelapse_truth()
    res_tl = process_timelapse(tl_frames, work_dir / "bench_tl", resolution="native", render_video=False)
    report["timelapse"] = res_tl["metrics"]
    report["timelapse"]["elapsed_s"] = res_tl["elapsed_seconds"]

    # 6. 67 MP (10032 x 6688 = 67.09 MP) Tiled Memmap Streaming Benchmark from Disk TIFFs
    h67, w67 = 6688, 10032
    file_67 = []
    for k in range(3):
        p67 = work_dir / f"synth_67mp_{k}.tif"
        arr = np.zeros((h67, w67, 3), dtype=np.uint16)
        arr[..., 0] = 18000 + 2500 * k
        arr[..., 1] = 22000
        arr[..., 2] = 28000
        arr[3000:3400, 4500:5500, :] = 46000 if k == 1 else 24000
        tifffile.imwrite(p67, arr, photometric="rgb")
        file_67.append(p67)
    del arr

    tracemalloc.start()
    t67 = time.perf_counter()
    res_67 = focus_stack(file_67, work_dir / "bench_67mp_focus.tif", mode="depth_map", align=False)
    dt67 = time.perf_counter() - t67
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    report["stress_67mp"] = {
        "dimensions": [h67, w67],
        "megapixels": round(h67 * w67 / 1e6, 2),
        "frames": 3,
        "wall_time_s": round(dt67, 2),
        "peak_traced_py_mb": round(peak_bytes / (1024 * 1024), 1),
    }

    # Export crisp PNG before/after demos for website if assets_dir supplied
    if assets_dir is not None:
        assets_dir = Path(assets_dir)
        assets_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(_linear_to_u8(f_frames[0].linear_rgb)).save(assets_dir / "demo_focus_before.png")
        Image.fromarray((out_pyr * 255).clip(0, 255).astype(np.uint8)).save(assets_dir / "demo_focus_after.png")

        Image.fromarray(_linear_to_u8(hdr_frames[2].linear_rgb)).save(assets_dir / "demo_hdr_before.png")
        hdr_u8 = (tifffile.imread(res_hdr["output_path"]) >> 8).astype(np.uint8)
        Image.fromarray(hdr_u8).save(assets_dir / "demo_hdr_after.png")

        Image.fromarray(_linear_to_u8(astro_frames[2].linear_rgb * 3.0)).save(assets_dir / "demo_astro_before.png")
        astro_u8 = np.clip((tifffile.imread(res_astro["output_path"]).astype(np.float32) / 65535.0) * 3.0 * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(astro_u8).save(assets_dir / "demo_astro_after.png")

        pano_u8 = (tifffile.imread(res_pano["output_path"]) >> 8).astype(np.uint8)
        Image.fromarray(pano_u8).save(assets_dir / "demo_pano_after.png")
        # Create side-by-side unaligned input strip for before comparison
        p_thumbs = [Image.fromarray(_linear_to_u8(f.linear_rgb)).resize((240, 168), Image.Resampling.LANCZOS) for f in pano_frames]
        strip = Image.new("RGB", (240 * len(p_thumbs), 168), (15, 20, 28))
        for idx_p, im_p in enumerate(p_thumbs):
            strip.paste(im_p, (idx_p * 240, 0))
        strip.save(assets_dir / "demo_pano_before.png")

    (work_dir / "benchmark_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
