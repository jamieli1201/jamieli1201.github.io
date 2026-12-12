"""Sequence detection (burst, AEB, focus stack, panorama, astro, time-lapse) and explainable best-of-group picks."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class SequenceMember:
    asset_id: str
    order_index: int
    role: str          # "pick", "keep", "reject"
    score: float
    reason_codes: list[str]


@dataclass
class DetectedSequence:
    sequence_id: str
    sequence_type: str  # exposure_bracket, focus_stack, panorama, astro, timelapse, burst, single
    confidence: float
    reason: str
    asset_ids: list[str]
    best_asset_id: str
    members: list[SequenceMember]
    user_overridden: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def compute_visual_signature(rgb_preview: np.ndarray) -> np.ndarray:
    """Compute fast 48x32 perceptual luma fingerprint for similarity & phase-overlap tests."""
    small = cv2.resize(rgb_preview, (48, 32), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    return gray


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    az = a - np.mean(a)
    bz = b - np.mean(b)
    den = float(np.linalg.norm(az) * np.linalg.norm(bz))
    if den < 1e-6:
        return 1.0 if float(np.mean(np.abs(a - b))) < 0.02 else 0.0
    return float(np.sum(az * bz) / den)


def _translational_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Estimate fractional overlap [0, 1] via phase correlation shift on 48x32 fingerprints."""
    shift, resp = cv2.phaseCorrelate(a, b)
    dx, dy = shift
    h, w = a.shape
    if abs(dx) >= w * 0.9 or abs(dy) >= h * 0.9:
        return 0.0
    ov_x = max(0.0, 1.0 - abs(dx) / w)
    ov_y = max(0.0, 1.0 - abs(dy) / h)
    # Require decent correlation peak or fallback NCC on overlap crop
    overlap = ov_x * ov_y
    if resp < 0.08:
        return max(0.0, _ncc(a, b))
    return float(np.clip(overlap, 0.0, 1.0))


def _score_and_reasons(
    item: dict[str, Any],
    seq_type: str,
    group_items: list[dict[str, Any]],
) -> tuple[float, list[str]]:
    """Score a frame and emit human-readable reason codes (never auto-deletes)."""
    ana = item["analysis"]
    meta = item["meta"]
    reasons: list[str] = []

    max_sharp = max((g["analysis"]["sharpness_peak_tile"] for g in group_items), default=1.0) or 1.0
    rel_sharp = ana["sharpness_peak_tile"] / max_sharp

    score = 50.0 * rel_sharp
    if rel_sharp >= 0.92:
        reasons.append("PEAK_SUBJECT_SHARPNESS")
    elif rel_sharp < 0.60 and seq_type != "focus_stack":
        reasons.append(f"SOFTER_THAN_GROUP_BEST_{int(rel_sharp * 100)}PCT")

    if ana["shallow_dof_ratio"] >= 2.2 and rel_sharp >= 0.85:
        reasons.append("INTENTIONAL_SHALLOW_DOF_PRESERVED")

    shake = ana["shake_score"]
    score += 22.0 * (1.0 - shake)
    if shake <= 0.20:
        reasons.append("LOW_CAMERA_SHAKE")
    elif shake >= 0.45:
        reasons.append(f"CAMERA_SHAKE_BLUR_{shake:.2f}")

    clip_hi = ana["raw_clip_hi_pct"]
    score -= min(25.0, clip_hi * 4.5)
    if clip_hi <= 0.05:
        reasons.append("ZERO_RAW_HIGHLIGHT_CLIP" if ana["clipping_source"] == "raw_bayer" else "CLEAN_HIGHLIGHTS")
    elif clip_hi >= 1.0 and seq_type != "exposure_bracket":
        reasons.append(f"HIGHLIGHT_CLIP_{clip_hi:.2f}PCT")

    # Horizon level bonus
    if ana["horizon_deg"] is not None and ana["horizon_conf"] >= 0.4:
        tilt = abs(ana["horizon_deg"])
        if tilt <= 0.6:
            score += 6.0
            reasons.append("HORIZON_LEVEL")
        elif tilt >= 2.0:
            score -= min(8.0, tilt)
            reasons.append(f"HORIZON_TILTED_{ana['horizon_deg']:+.1f}DEG")

    # For exposure brackets, prefer center EV as single-frame representative
    if seq_type == "exposure_bracket" and meta.get("ev_100") is not None:
        evs = [g["meta"]["ev_100"] for g in group_items if g["meta"].get("ev_100") is not None]
        if evs:
            med_ev = float(np.median(evs))
            dist = abs(meta["ev_100"] - med_ev)
            score += max(0.0, 15.0 - dist * 5.0)
            if dist <= 0.35:
                reasons.append("BRACKET_CENTER_EV")

    return round(score, 2), reasons


def _classify_cluster(cluster: list[dict[str, Any]]) -> tuple[str, float, str]:
    """Classify a contiguous temporal/visual sequence into its computational photography type."""
    if len(cluster) == 1:
        return "single", 1.0, "Standalone frame"

    dts = [
        max(0.0, (cluster[i]["meta"]["captured_epoch_utc"] or 0.0) - (cluster[i - 1]["meta"]["captured_epoch_utc"] or 0.0))
        for i in range(1, len(cluster))
    ]
    max_dt = max(dts) if dts else 0.0
    evs = [c["meta"].get("ev_100") for c in cluster if c["meta"].get("ev_100") is not None]
    ev_span = (max(evs) - min(evs)) if len(evs) >= 2 else 0.0

    nccs = [_ncc(cluster[i - 1]["sig"], cluster[i]["sig"]) for i in range(1, len(cluster))]
    overlaps = [_translational_overlap(cluster[i - 1]["sig"], cluster[i]["sig"]) for i in range(1, len(cluster))]
    min_ncc = min(nccs)
    mean_ov = float(np.mean(overlaps))

    shutters = [c["meta"].get("exposure_time_s") or 0.0 for c in cluster]
    isos = [c["meta"].get("iso") or 100 for c in cluster]
    mean_lumas = [c["analysis"]["mean_luma"] for c in cluster]
    sharp_pts = [c["analysis"]["sharpest_tile_xy"] for c in cluster]

    # 1. Exposure bracket: varying EV, high alignment
    if ev_span >= 0.45 and min_ncc >= 0.55 and max_dt <= 15.0:
        conf = min(0.98, 0.72 + 0.08 * min(ev_span, 3.0))
        return "exposure_bracket", round(conf, 3), f"{len(cluster)} frames spanning {ev_span:.1f} EV"

    # 2. Astro / Night-sky stack: long exposures or dark high-ISO frames
    if (max(shutters) >= 1.0 or (min(isos) >= 800 and float(np.mean(mean_lumas)) < 0.22)) and min_ncc >= 0.65:
        conf = min(0.95, 0.70 + 0.04 * min(len(cluster), 6))
        return "astro", round(conf, 3), f"{len(cluster)} low-light night frames (ISO {min(isos)}+, max {max(shutters):.1f}s)"

    # 3. Focus stack: tight framing, identical EV, shifting sharpest tile across frames
    if len(cluster) >= 3 and ev_span < 0.35 and min_ncc >= 0.78:
        xs = [p[0] for p in sharp_pts]
        ys = [p[1] for p in sharp_pts]
        focus_travel = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        if focus_travel >= 0.22:
            conf = min(0.93, 0.68 + focus_travel * 0.45)
            return "focus_stack", round(conf, 3), f"{len(cluster)} aligned frames with focus sweep ({focus_travel:.2f} frame span)"

    # 4. Time-lapse: >= 4 frames, stationary framing, regular cadence
    if len(cluster) >= 4 and min_ncc >= 0.75:
        mean_dt = float(np.mean(dts))
        std_dt = float(np.std(dts))
        cv = std_dt / max(0.1, mean_dt)
        if cv <= 0.40:
            conf = min(0.96, 0.75 + (0.40 - cv) * 0.5)
            return "timelapse", round(conf, 3), f"{len(cluster)} stationary frames at ~{mean_dt:.1f}s interval (CV={cv:.2f})"

    # 5. Panorama: sequential shift with partial overlap (15%-80%) and lower global NCC
    if len(cluster) >= 2 and min_ncc < 0.80 and 0.12 <= mean_ov <= 0.85:
        conf = min(0.90, 0.60 + 0.25 * (1.0 - abs(mean_ov - 0.45)))
        return "panorama", round(conf, 3), f"{len(cluster)} sequential frames with ~{int(mean_ov * 100)}% overlap"

    # 6. Burst / near-duplicates
    if max_dt <= 4.0 and min_ncc >= 0.82:
        return "burst", round(min(0.95, 0.70 + 0.25 * min_ncc), 3), f"{len(cluster)} near-duplicate frames within {max_dt:.1f}s"

    if mean_ov >= 0.15:
        return "panorama", 0.58, f"{len(cluster)} loosely overlapping frames"

    return "burst", 0.60, f"{len(cluster)} temporally clustered frames"


def detect_sequences(items: list[dict[str, Any]]) -> list[DetectedSequence]:
    """Group cataloged frames into editable sequences with confidence & reason codes."""
    if not items:
        return []

    ordered = sorted(
        items,
        key=lambda x: (
            x["meta"].get("model") or "",
            x["meta"].get("captured_epoch_utc") or 0.0,
            x["meta"].get("file_name") or "",
        ),
    )

    clusters: list[list[dict[str, Any]]] = [[ordered[0]]]
    for cur in ordered[1:]:
        prev = clusters[-1][-1]
        same_cam = (cur["meta"].get("model") or "") == (prev["meta"].get("model") or "")
        same_focal = (
            cur["meta"].get("focal_length_mm") is None
            or prev["meta"].get("focal_length_mm") is None
            or abs((cur["meta"]["focal_length_mm"] or 0.0) - (prev["meta"]["focal_length_mm"] or 0.0)) < 1.5
        )
        dt = abs((cur["meta"].get("captured_epoch_utc") or 0.0) - (prev["meta"].get("captured_epoch_utc") or 0.0))
        ncc = _ncc(prev["sig"], cur["sig"])
        ov = _translational_overlap(prev["sig"], cur["sig"])

        # Connect if tight time & same lens + either visual similarity or sequential pano overlap
        can_link = same_cam and same_focal and (
            (dt <= 12.0 and (ncc >= 0.45 or ov >= 0.14))
            or (dt <= 45.0 and ncc >= 0.75)
            or (dt <= 90.0 and ncc >= 0.88)
        )
        if can_link:
            clusters[-1].append(cur)
        else:
            clusters.append([cur])

    sequences: list[DetectedSequence] = []
    for idx, cl in enumerate(clusters, start=1):
        seq_type, conf, reason = _classify_cluster(cl)
        scored: list[tuple[dict[str, Any], float, list[str]]] = []
        for item in cl:
            sc, rcodes = _score_and_reasons(item, seq_type, cl)
            scored.append((item, sc, rcodes))
        best_item = max(scored, key=lambda t: t[1])[0]

        members: list[SequenceMember] = []
        for order_i, (item, sc, rcodes) in enumerate(scored):
            aid = item["asset_id"]
            if len(cl) == 1:
                role = "pick" if sc >= 55.0 else "keep"
            elif aid == best_item["asset_id"]:
                role = "pick"
            elif any(r.startswith("CAMERA_SHAKE_BLUR") or r.startswith("SOFTER_THAN_GROUP_BEST") for r in rcodes):
                role = "reject"
            else:
                role = "keep"
            members.append(SequenceMember(
                asset_id=aid,
                order_index=order_i,
                role=role,
                score=sc,
                reason_codes=rcodes,
            ))

        sequences.append(DetectedSequence(
            sequence_id=f"seq_{idx:04d}",
            sequence_type=seq_type,
            confidence=conf,
            reason=reason,
            asset_ids=[x["asset_id"] for x in cl],
            best_asset_id=best_item["asset_id"],
            members=members,
        ))
    return sequences
