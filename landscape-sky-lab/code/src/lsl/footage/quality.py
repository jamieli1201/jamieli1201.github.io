"""Video quality analysis: stability/shake, focus blur, exposure/clipping, black frames, accidental clips, and usable segments."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class SegmentQuality:
    start_s: float
    end_s: float
    duration_s: float
    stability_score: float    # 0..1 (1 = rock steady)
    sharpness_score: float    # 0..1
    exposure_score: float     # 0..1
    overall_score: float      # 0..1
    reason_codes: list[str]


@dataclass
class VideoQualityReport:
    clip_id: str
    file_name: str
    duration_s: float
    mean_shake_px: float
    stability_score: float
    sharpness_score: float
    clip_hi_pct: float
    black_frame_pct: float
    is_accidental: bool
    accidental_reason: str | None
    segments: list[SegmentQuality]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_frame_sequence(
    frames_rgb: list[tuple[float, np.ndarray]],
    *,
    clip_id: str = "clip",
    file_name: str = "clip.mp4",
    total_duration_s: float | None = None,
    is_slog3: bool = False,
) -> VideoQualityReport:
    """Analyze sampled video frames for camera shake, focus blur, black frames, clipping, and accidental clips."""
    if not frames_rgb:
        return VideoQualityReport(
            clip_id=clip_id, file_name=file_name, duration_s=total_duration_s or 0.0,
            mean_shake_px=0.0, stability_score=0.0, sharpness_score=0.0,
            clip_hi_pct=0.0, black_frame_pct=100.0, is_accidental=True,
            accidental_reason="NO_DECODABLE_FRAMES", segments=[],
        )

    dur = total_duration_s if total_duration_s is not None else max(0.1, frames_rgb[-1][0] - frames_rgb[0][0] + 0.5)
    n = len(frames_rgb)
    lumas = []
    sharpness_vals = []
    black_flags = []
    clip_hi_vals = []
    shifts = np.zeros((n, 2), dtype=np.float64)

    prev_gray: np.ndarray | None = None
    # S-Log3 intentionally sits between ~3.5% black and ~94% diffuse white
    black_thresh = 0.032 if is_slog3 else 0.025
    hi_thresh = 0.96 if is_slog3 else 0.985

    for idx, (ts, rgb) in enumerate(frames_rgb):
        f = rgb.astype(np.float32) / 255.0
        gray = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
        mean_l = float(np.mean(gray))
        std_l = float(np.std(gray))
        lumas.append(mean_l)

        is_blk = mean_l < black_thresh and std_l < 0.018
        black_flags.append(is_blk)

        hi_pct = float(np.mean(np.max(f, axis=-1) >= hi_thresh) * 100.0)
        clip_hi_vals.append(hi_pct)

        # Contrast-normalized sharpness
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        p5, p95 = np.percentile(gray, [5.0, 95.0])
        contrast = max(0.08, float(p95 - p5))
        sharp = math.sqrt(float(np.percentile(gx * gx + gy * gy, 92.0))) / contrast
        sharpness_vals.append(min(1.0, sharp / 1.4))

        # Inter-frame translational jitter via phase correlation on downsampled frame
        g_sm = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
        if prev_gray is not None:
            (dx, dy), resp = cv2.phaseCorrelate(prev_gray, g_sm)
            # Normalize to fraction of frame width
            shifts[idx] = [dx / 160.0, dy / 90.0] if resp > 0.04 else [0.15, 0.15]
        prev_gray = g_sm

    # Separate deliberate smooth camera pan (moving mean of 5 samples) from unwanted hand shake
    if n >= 5:
        kernel = np.ones(5) / 5.0
        smooth_dx = np.convolve(shifts[:, 0], kernel, mode="same")
        smooth_dy = np.convolve(shifts[:, 1], kernel, mode="same")
        jitter = np.sqrt((shifts[:, 0] - smooth_dx) ** 2 + (shifts[:, 1] - smooth_dy) ** 2)
    else:
        jitter = np.sqrt(shifts[:, 0] ** 2 + shifts[:, 1] ** 2)

    jitter_px_1080 = jitter * 1920.0
    mean_shake = float(np.mean(jitter_px_1080[1:])) if n > 1 else 0.0
    stability_per_frame = [max(0.0, 1.0 - float(j) / 65.0) for j in jitter_px_1080]
    exp_per_frame = [
        0.0 if blk else max(0.0, 1.0 - max(0.0, ch - 2.0) / 18.0 - max(0.0, 0.08 - lu) * 4.0)
        for blk, ch, lu in zip(black_flags, clip_hi_vals, lumas)
    ]

    black_pct = float(np.mean(black_flags) * 100.0)
    mean_stab = float(np.mean(stability_per_frame))
    mean_sharp = float(np.mean(sharpness_vals))
    mean_clip_hi = float(np.mean(clip_hi_vals))

    accidental = False
    acc_reason = None
    if dur < 1.3:
        accidental = True
        acc_reason = f"TOO_SHORT_{dur:.2f}S"
    elif black_pct >= 55.0:
        accidental = True
        acc_reason = f"MOSTLY_BLACK_FRAMES_{black_pct:.0f}PCT"
    elif mean_stab < 0.25 and mean_sharp < 0.28:
        accidental = True
        acc_reason = "VIOLENT_SHAKE_AND_BLUR_ACCIDENTAL"

    # Build usable contiguous segments (windowed at >= 1.5s when frame quality >= threshold)
    frame_scores = [
        0.0 if blk else (0.38 * st + 0.37 * sh + 0.25 * ex)
        for blk, st, sh, ex in zip(black_flags, stability_per_frame, sharpness_vals, exp_per_frame)
    ]
    segments: list[SegmentQuality] = []
    dt_step = dur / max(1, n)
    cur_start: int | None = None
    for idx, sc in enumerate(frame_scores):
        good = sc >= 0.42 and not black_flags[idx]
        if good and cur_start is None:
            cur_start = idx
        elif (not good or idx == n - 1) and cur_start is not None:
            end_idx = idx if (not good) else (idx + 1)
            s_t = frames_rgb[cur_start][0]
            e_t = min(dur, frames_rgb[min(end_idx, n - 1)][0] + (dt_step if end_idx == n else 0.0))
            if e_t - s_t >= 1.2 or (n <= 3 and e_t > s_t):
                sl_stab = float(np.mean(stability_per_frame[cur_start:end_idx]))
                sl_sharp = float(np.mean(sharpness_vals[cur_start:end_idx]))
                sl_exp = float(np.mean(exp_per_frame[cur_start:end_idx]))
                sl_all = 0.38 * sl_stab + 0.37 * sl_sharp + 0.25 * sl_exp
                rcodes = []
                if sl_stab >= 0.78:
                    rcodes.append("STEADY_MOTION")
                elif sl_stab < 0.55:
                    rcodes.append("MODERATE_SHAKE")
                if sl_sharp >= 0.65:
                    rcodes.append("CRISP_FOCUS")
                if sl_exp >= 0.80:
                    rcodes.append("CLEAN_EXPOSURE")
                segments.append(SegmentQuality(
                    start_s=round(s_t, 3),
                    end_s=round(e_t, 3),
                    duration_s=round(e_t - s_t, 3),
                    stability_score=round(sl_stab, 3),
                    sharpness_score=round(sl_sharp, 3),
                    exposure_score=round(sl_exp, 3),
                    overall_score=round(sl_all, 3),
                    reason_codes=rcodes,
                ))
            cur_start = None

    return VideoQualityReport(
        clip_id=clip_id,
        file_name=file_name,
        duration_s=round(dur, 3),
        mean_shake_px=round(mean_shake, 2),
        stability_score=round(mean_stab, 3),
        sharpness_score=round(mean_sharp, 3),
        clip_hi_pct=round(mean_clip_hi, 3),
        black_frame_pct=round(black_pct, 2),
        is_accidental=accidental,
        accidental_reason=acc_reason,
        segments=segments,
    )


def analyze_video_file(clip: Any, sample_fps: float = 2.0) -> VideoQualityReport:
    """Decode sampled frames from a VideoClipInfo and compute full quality report."""
    from lsl.footage.scanner import _sample_video_frames

    frames = _sample_video_frames(Path(clip.path), sample_fps=sample_fps, max_samples=240)
    is_slog3 = bool(clip.gamma_profile and "slog3" in clip.gamma_profile.lower())
    return analyze_frame_sequence(
        frames,
        clip_id=clip.clip_id,
        file_name=clip.file_name,
        total_duration_s=clip.duration_s,
        is_slog3=is_slog3,
    )
