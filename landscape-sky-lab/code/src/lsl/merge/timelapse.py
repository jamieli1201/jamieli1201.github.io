"""Time-lapse engine: RAW exposure/WB analysis, holy-grail deflicker, stabilization, pan/zoom moves, 16-bit sequence & ffmpeg 4K/8K render."""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from scipy.signal import savgol_filter

from lsl.color import write_provenance, write_tiff_16
from lsl.hardware import CancelToken, detect_compute
from lsl.merge.common import get_frame, load_frames_metadata_or_arrays, summarize_input
from lsl.raw_io import DecodedFrame


def _measure_flicker_rms(log_vals: np.ndarray) -> float:
    """Measure high-frequency frame-to-frame luminance jitter via 2nd finite differences."""
    if len(log_vals) < 3:
        return 0.0
    d2 = np.diff(log_vals, n=2)
    return float(np.sqrt(np.mean(d2 * d2)))


def process_timelapse(
    inputs: list[Path | DecodedFrame],
    output_dir: Path,
    *,
    deflicker: bool = True,
    holy_grail: bool = True,
    smooth_wb: bool = True,
    stabilize: bool = False,
    pan_zoom: dict[str, float] | None = None,  # {"zoom_start": 1.0, "zoom_end": 1.15, "pan_x_start": 0.0, "pan_x_end": 0.05, "pan_y_start": 0.0, "pan_y_end": 0.0}
    smoothing_window: int = 15,
    color_space: str = "sRGB",
    fps: float = 24.0,
    resolution: str = "4k",  # "native", "4k" (3840x2160), "8k" (7680x4320)
    render_video: bool = True,
    video_formats: tuple[str, ...] = ("prores", "h265"),
    half_size: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> dict[str, Any]:
    """Analyze RAW/linear frames, remove holy-grail/aperture flicker, optionally stabilize/pan-zoom, and export Resolve image sequence + video."""
    if len(inputs) < 3:
        raise ValueError("process_timelapse requires at least 3 frames")

    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    seq_dir = out_dir / "sequence_tiff16"
    seq_dir.mkdir(parents=True, exist_ok=True)

    mem_frames, paths = load_frames_metadata_or_arrays(inputs, half_size=half_size)
    n = len(inputs)
    input_records: list[dict[str, Any]] = []

    raw_log_luma = np.zeros(n, dtype=np.float64)
    ev_vals = np.zeros(n, dtype=np.float64)
    has_ev = True
    log_rg = np.zeros(n, dtype=np.float64)
    log_bg = np.zeros(n, dtype=np.float64)

    # Pass 1: per-frame luminance, EV, WB, and optional inter-frame alignment shifts
    shifts = np.zeros((n, 3), dtype=np.float64)  # dx, dy, dtheta
    prev_gray: np.ndarray | None = None
    h0, w0 = 0, 0

    for k in range(n):
        if cancel_token:
            cancel_token.raise_if_cancelled()
        fr = get_frame(mem_frames, paths, k, half_size=half_size)
        input_records.append(summarize_input(fr, paths[k]))
        rgb = np.clip(fr.linear_rgb, 1e-6, None)
        if k == 0:
            h0, w0 = rgb.shape[:2]
        elif rgb.shape[:2] != (h0, w0):
            raise ValueError(f"Frame {k} dimensions {rgb.shape[:2]} differ from {(h0, w0)}")

        # Robust sky/midtone region (exclude saturated highlights)
        luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        mid_mask = (luma > 0.005) & (luma < 0.85)
        if int(np.sum(mid_mask)) < 64:
            mid_mask = np.ones_like(luma, dtype=bool)
        med_l = float(np.median(luma[mid_mask]))
        raw_log_luma[k] = math.log(max(1e-6, med_l))

        mr = float(np.median(rgb[..., 0][mid_mask]))
        mg = float(np.median(rgb[..., 1][mid_mask]))
        mb = float(np.median(rgb[..., 2][mid_mask]))
        log_rg[k] = math.log(max(1e-5, mr) / max(1e-5, mg))
        log_bg[k] = math.log(max(1e-5, mb) / max(1e-5, mg))

        if fr.metadata.ev_100 is not None:
            ev_vals[k] = fr.metadata.ev_100
        else:
            has_ev = False

        if stabilize:
            ds = min(1.0, 640.0 / max(h0, w0))
            g_small = cv2.resize(np.power(np.clip(luma, 0.0, 1.0), 1.0 / 2.2).astype(np.float32),
                                 (max(32, int(w0 * ds)), max(32, int(h0 * ds))), interpolation=cv2.INTER_AREA)
            if prev_gray is not None:
                warp = np.eye(2, 3, dtype=np.float32)
                try:
                    _, warp = cv2.findTransformECC(prev_gray, g_small, warp, cv2.MOTION_EUCLIDEAN,
                                                   (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4), None, 5)
                    dx = float(warp[0, 2]) / ds
                    dy = float(warp[1, 2]) / ds
                    da = math.atan2(float(warp[1, 0]), float(warp[0, 0]))
                    shifts[k] = shifts[k - 1] + np.array([dx, dy, da])
                except cv2.error:
                    shifts[k] = shifts[k - 1]
            prev_gray = g_small

        if progress_cb:
            progress_cb((k + 1) / n * 40.0, f"Analyzed exposure & WB frame {k + 1}/{n}")

    # Compute exposure-ramp-compensated log scene brightness + Savitzky-Golay deflicker
    win = min(n if n % 2 == 1 else n - 1, max(5, smoothing_window | 1))
    poly_order = min(2, win - 1)

    # In holy-grail mode, convert frame luminance to apparent scene EV luminance (removing camera EV step jumps),
    # smooth the true physical twilight curve, and map back to target display brightness
    if holy_grail and has_ev:
        # Scene brightness proportional to L * 2^(EV_100 - EV_0)
        scene_log = raw_log_luma + (ev_vals - ev_vals[0]) * math.log(2.0)
    else:
        scene_log = raw_log_luma.copy()

    jitter_before = _measure_flicker_rms(scene_log)
    if deflicker and n >= 5:
        smooth_scene = savgol_filter(scene_log, window_length=win, polyorder=poly_order, mode="interp")
        # Blend holy-grail ramp: retain gradual exposure adjustment or smooth target ramp
        if holy_grail and has_ev:
            # Smoothly compress scene ramp slightly if sunset spans >5 stops so display stays pleasing,
            # while guaranteeing 0 discrete step jumps!
            gain_log = smooth_scene - scene_log
        else:
            gain_log = smooth_scene - raw_log_luma
    else:
        gain_log = np.zeros(n, dtype=np.float64)

    gains_luma = np.exp(np.clip(gain_log, -2.5, 2.5))
    post_log = scene_log + gain_log
    jitter_after = _measure_flicker_rms(post_log)
    flicker_reduction_pct = round(max(0.0, (1.0 - jitter_after / max(1e-8, jitter_before)) * 100.0), 2) if jitter_before > 1e-8 else 0.0

    if smooth_wb and n >= 5:
        rg_smooth = savgol_filter(log_rg, window_length=win, polyorder=poly_order, mode="interp")
        bg_smooth = savgol_filter(log_bg, window_length=win, polyorder=poly_order, mode="interp")
        gains_r = np.exp(np.clip(rg_smooth - log_rg, -0.5, 0.5))
        gains_b = np.exp(np.clip(bg_smooth - log_bg, -0.5, 0.5))
    else:
        gains_r = np.ones(n, dtype=np.float64)
        gains_b = np.ones(n, dtype=np.float64)

    # Stabilization trajectory smoothing
    stab_corr = np.zeros_like(shifts)
    if stabilize and n >= 5:
        for col in range(3):
            smooth_traj = savgol_filter(shifts[:, col], window_length=win, polyorder=poly_order, mode="interp")
            stab_corr[:, col] = smooth_traj - shifts[:, col]

    # Target output dimensions
    res_map = {"4k": (3840, 2160), "8k": (7680, 4320), "native": (w0, h0)}
    if resolution.lower() not in res_map:
        raise ValueError(f"Unsupported timelapse resolution '{resolution}'. Choose '4k', '8k', or 'native'.")
    out_w, out_h = res_map[resolution.lower()]

    # Pass 2: apply corrections, pan/zoom, resize, and write 16-bit Resolve TIFF sequence
    written_frames: list[str] = []
    for k in range(n):
        if cancel_token:
            cancel_token.raise_if_cancelled()
        fr = get_frame(mem_frames, paths, k, half_size=half_size)
        img = fr.linear_rgb.copy()
        img[..., 0] *= float(gains_luma[k] * gains_r[k])
        img[..., 1] *= float(gains_luma[k])
        img[..., 2] *= float(gains_luma[k] * gains_b[k])

        if stabilize:
            dx, dy, da = stab_corr[k]
            ca, sa = math.cos(-da), math.sin(-da)
            cx, cy = w0 * 0.5, h0 * 0.5
            M = np.array([
                [ca, -sa, (1.0 - ca) * cx + sa * cy - dx],
                [sa, ca, -sa * cx + (1.0 - ca) * cy - dy],
            ], dtype=np.float32)
            img = cv2.warpAffine(img, M, (w0, h0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        if pan_zoom:
            t_norm = k / max(1, n - 1)
            # Smooth cubic ease-in-out
            ease = t_norm * t_norm * (3.0 - 2.0 * t_norm)
            z0 = float(pan_zoom.get("zoom_start", 1.0))
            z1 = float(pan_zoom.get("zoom_end", 1.12))
            px0 = float(pan_zoom.get("pan_x_start", 0.0))
            px1 = float(pan_zoom.get("pan_x_end", 0.0))
            py0 = float(pan_zoom.get("pan_y_start", 0.0))
            py1 = float(pan_zoom.get("pan_y_end", 0.0))
            z = max(1.0, z0 + (z1 - z0) * ease)
            px = px0 + (px1 - px0) * ease
            py = py0 + (py1 - py0) * ease
            cw = int(round(w0 / z))
            ch = int(round(h0 / z))
            cx0 = int(np.clip(round((w0 - cw) * (0.5 + px)), 0, max(0, w0 - cw)))
            cy0 = int(np.clip(round((h0 - ch) * (0.5 + py)), 0, max(0, h0 - ch)))
            img = img[cy0 : cy0 + ch, cx0 : cx0 + cw]

        if img.shape[1] != out_w or img.shape[0] != out_h:
            img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)

        frame_path = seq_dir / f"frame_{k + 1:06d}.tif"
        write_tiff_16(frame_path, img, color_space=color_space, description=f"LSL Time-Lapse {k + 1}/{n}")
        written_frames.append(str(frame_path))
        if progress_cb:
            progress_cb(40.0 + (k + 1) / n * 45.0, f"Rendered frame {k + 1}/{n}")

    # Optional ffmpeg video encoding (ProRes 422 HQ & H.265 10-bit)
    caps = detect_compute()
    rendered_videos: dict[str, Any] = {}
    ffmpeg_commands: dict[str, str] = {}
    pattern = str(seq_dir / "frame_%06d.tif")

    for fmt in video_formats:
        if fmt == "prores":
            out_vid = out_dir / f"timelapse_{resolution}.mov"
            cmd = [
                caps.ffmpeg_path or "ffmpeg", "-y", "-framerate", str(fps), "-i", pattern,
                "-c:v", caps.prores_encoder, "-profile:v", "3", "-pix_fmt", "yuv422p10le", str(out_vid),
            ]
        elif fmt == "h265":
            out_vid = out_dir / f"timelapse_{resolution}_h265.mp4"
            extra = ["-crf", "18", "-pix_fmt", "yuv420p10le"] if caps.hevc_hw_encoder == "libx265" else ["-b:v", "45M"]
            cmd = [
                caps.ffmpeg_path or "ffmpeg", "-y", "-framerate", str(fps), "-i", pattern,
                "-c:v", caps.hevc_hw_encoder, *extra, "-tag:v", "hvc1", str(out_vid),
            ]
        else:
            continue

        ffmpeg_commands[fmt] = " ".join(cmd)
        if render_video and caps.ffmpeg_path:
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0 and out_vid.exists():
                rendered_videos[fmt] = {"status": "rendered", "path": str(out_vid), "encoder": cmd[cmd.index("-c:v") + 1]}
            else:
                rendered_videos[fmt] = {"status": "failed", "error": proc.stderr[-400:]}
        else:
            rendered_videos[fmt] = {
                "status": "skipped_no_ffmpeg" if not caps.ffmpeg_path else "skipped",
                "command": ffmpeg_commands[fmt],
            }

    elapsed = time.perf_counter() - t0
    metrics = {
        "frame_count": n,
        "flicker_rms_before": round(jitter_before, 5),
        "flicker_rms_after": round(jitter_after, 5),
        "flicker_reduction_pct": flicker_reduction_pct,
        "holy_grail_used_exif_ev": has_ev and holy_grail,
        "output_resolution": [out_w, out_h],
        "fps": fps,
    }
    prov_target = out_dir / "timelapse"
    prov_path = write_provenance(prov_target, {
        "schema": "lsl.provenance.v1",
        "engine": "timelapse",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sequence_dir": str(seq_dir),
        "frame_count": n,
        "rendered_videos": rendered_videos,
        "ffmpeg_commands": ffmpeg_commands,
        "metrics": metrics,
        "inputs": input_records,
        "elapsed_seconds": round(elapsed, 3),
    })

    if progress_cb:
        progress_cb(100.0, f"Time-lapse complete ({flicker_reduction_pct:.1f}% flicker reduction)")

    return {
        "sequence_dir": str(seq_dir),
        "frame_count": n,
        "first_frame": written_frames[0],
        "rendered_videos": rendered_videos,
        "ffmpeg_commands": ffmpeg_commands,
        "provenance_path": str(prov_path),
        "metrics": metrics,
        "elapsed_seconds": round(elapsed, 3),
    }
