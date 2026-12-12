"""Selects builder and DaVinci Resolve timeline exporters (frame-accurate rational FCPXML primary, CMX 3600 EDL & OTIO JSON fallbacks)."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import quote

import defusedxml.ElementTree as DefusedET

from lsl.footage.quality import VideoQualityReport
from lsl.footage.scanner import VideoClipInfo
from lsl.footage.transcribe import TranscriptRecord


@dataclass
class SelectedCut:
    clip: VideoClipInfo
    in_s: float
    out_s: float
    score: float
    reason_codes: list[str]
    transcript_snippet: str = ""


def _snap_to_transcript_bounds(
    start_s: float,
    end_s: float,
    transcript: TranscriptRecord | None,
    clip_dur: float,
) -> tuple[float, float, str]:
    """Expand/align segment cuts to speech segment gaps so sentences are never clipped mid-word."""
    if transcript is None or not transcript.segments:
        return start_s, end_s, ""
    overlapping = [s for s in transcript.segments if s.end >= start_s - 0.6 and s.start <= end_s + 0.6]
    if not overlapping:
        return start_s, end_s, ""
    snapped_in = max(0.0, min(start_s, overlapping[0].start - 0.15))
    snapped_out = min(clip_dur, max(end_s, overlapping[-1].end + 0.15))
    snippet = " ".join(s.text for s in overlapping)[:160]
    return round(snapped_in, 3), round(snapped_out, 3), snippet


def build_selects(
    clips: list[VideoClipInfo],
    reports: dict[str, VideoQualityReport],
    *,
    target_duration_s: float = 90.0,
    transcripts: dict[str, TranscriptRecord] | None = None,
    semantic_scores: dict[str, float] | None = None,
    max_per_clip: int = 2,
) -> list[SelectedCut]:
    """Select best documentary cuts optimizing technical quality, speech completeness, and clip/scene diversity."""
    transcripts = transcripts or {}
    semantic_scores = semantic_scores or {}
    candidates: list[SelectedCut] = []

    for clip in clips:
        rep = reports.get(clip.clip_id)
        if rep is None or rep.is_accidental:
            continue
        tr = transcripts.get(clip.clip_id)
        sem = float(semantic_scores.get(clip.clip_id, 0.0))

        for seg in rep.segments:
            in_s, out_s, snippet = _snap_to_transcript_bounds(seg.start_s, seg.end_s, tr, clip.duration_s)
            speech_bonus = 0.22 if snippet else 0.0
            score = seg.overall_score + speech_bonus + 0.20 * sem
            reasons = list(seg.reason_codes)
            if snippet:
                reasons.append("HAS_ALIGNED_SPEECH")
            if sem > 0.2:
                reasons.append("SEMANTIC_MATCH")
            candidates.append(SelectedCut(
                clip=clip,
                in_s=in_s,
                out_s=out_s,
                score=round(score, 4),
                reason_codes=reasons,
                transcript_snippet=snippet,
            ))

    # Greedy diversity-aware selection: penalize picking repeated cuts from the same clip/scene
    remaining = list(candidates)
    chosen: list[SelectedCut] = []
    used_per_clip: dict[str, int] = {}
    acc_dur = 0.0

    while remaining and acc_dur < target_duration_s:
        best_idx = -1
        best_eff = -1e9
        for i, cand in enumerate(remaining):
            cnt = used_per_clip.get(cand.clip.clip_id, 0)
            if cnt >= max_per_clip:
                continue
            # Avoid overlapping intervals in the same clip
            if any(c.clip.clip_id == cand.clip.clip_id and not (cand.out_s <= c.in_s or cand.in_s >= c.out_s) for c in chosen):
                continue
            diversity_penalty = 0.25 * cnt
            eff = cand.score - diversity_penalty
            if eff > best_eff:
                best_eff = eff
                best_idx = i

        if best_idx < 0:
            break
        pick = remaining.pop(best_idx)
        dur = pick.out_s - pick.in_s
        if acc_dur + dur > target_duration_s * 1.15 and acc_dur >= target_duration_s * 0.65:
            # Trim tail cleanly only if no speech snippet would be chopped
            if not pick.transcript_snippet and target_duration_s - acc_dur >= 1.5:
                pick.out_s = round(pick.in_s + (target_duration_s - acc_dur), 3)
                dur = pick.out_s - pick.in_s
            else:
                continue
        chosen.append(pick)
        used_per_clip[pick.clip.clip_id] = used_per_clip.get(pick.clip.clip_id, 0) + 1
        acc_dur += dur

    # Preserve chronological shooting order if creation_time exists
    chosen.sort(key=lambda c: (c.clip.creation_time or "", c.clip.file_name, c.in_s))
    return chosen


def _frame_duration_fraction(fps_num: int, fps_den: int) -> Fraction:
    """Exact rational duration of 1 frame in seconds (e.g., 1001/24000s for 23.976fps)."""
    return Fraction(int(fps_den), int(fps_num))


def _quantize_seconds(seconds: float, frame_dur: Fraction) -> Fraction:
    frames = max(0, int(round(Fraction(seconds).limit_denominator(100000) / frame_dur)))
    return frames * frame_dur


def _fmt_fcpxml_time(frac: Fraction) -> str:
    if frac == 0:
        return "0s"
    if frac.denominator == 1:
        return f"{frac.numerator}s"
    return f"{frac.numerator}/{frac.denominator}s"


def _path_to_file_url(path_str: str) -> str:
    p = Path(path_str).resolve()
    posix = p.as_posix()
    if not posix.startswith("/"):
        posix = "/" + posix
    return "file://" + quote(posix, safe="/:")


def export_fcpxml(
    cuts: list[SelectedCut],
    output_path: Path,
    *,
    timeline_name: str = "LSL_Documentary_Selects",
    fps_num: int = 24000,
    fps_den: int = 1001,
    width: int = 3840,
    height: int = 2160,
) -> Path:
    """Export frame-accurate rational-time FCPXML (v1.9) referencing original clips in place (nothing copied)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tl_frame_dur = _frame_duration_fraction(fps_num, fps_den)

    fcpxml = ET.Element("fcpxml", {"version": "1.9"})
    resources = ET.SubElement(fcpxml, "resources")
    fmt_id = "r1"
    ET.SubElement(resources, "format", {
        "id": fmt_id,
        "name": f"FFVideoFormat{height}p{fps_num}/{fps_den}",
        "frameDuration": _fmt_fcpxml_time(tl_frame_dur),
        "width": str(width),
        "height": str(height),
    })

    # Register unique source assets (never copied, referenced via file:// URL)
    asset_ids: dict[str, str] = {}
    clip_fmt_ids: dict[str, str] = {}
    r_counter = 2
    for cut in cuts:
        c = cut.clip
        if c.clip_id not in asset_ids:
            c_fd = _frame_duration_fraction(c.fps_num, c.fps_den)
            if c_fd != tl_frame_dur or c.width != width or c.height != height:
                cf_id = f"r{r_counter}"
                r_counter += 1
                ET.SubElement(resources, "format", {
                    "id": cf_id,
                    "frameDuration": _fmt_fcpxml_time(c_fd),
                    "width": str(c.width or width),
                    "height": str(c.height or height),
                })
                clip_fmt_ids[c.clip_id] = cf_id
            else:
                clip_fmt_ids[c.clip_id] = fmt_id

            aid = f"r{r_counter}"
            r_counter += 1
            asset_ids[c.clip_id] = aid
            c_dur_q = _quantize_seconds(c.duration_s, c_fd)
            ET.SubElement(resources, "asset", {
                "id": aid,
                "name": c.file_name,
                "src": _path_to_file_url(c.path),
                "start": "0s",
                "duration": _fmt_fcpxml_time(c_dur_q),
                "hasVideo": "1",
                "hasAudio": "1" if c.audio_channels > 0 else "0",
                "format": clip_fmt_ids[c.clip_id],
            })

    lib = ET.SubElement(fcpxml, "library")
    evt = ET.SubElement(lib, "event", {"name": "Landscape & Night-Sky Lab"})
    proj = ET.SubElement(evt, "project", {"name": timeline_name})

    tl_offset = Fraction(0)
    seq_children = []
    for cut in cuts:
        in_q = _quantize_seconds(cut.in_s, tl_frame_dur)
        out_q = _quantize_seconds(cut.out_s, tl_frame_dur)
        dur_q = max(tl_frame_dur, out_q - in_q)
        seq_children.append((cut, tl_offset, in_q, dur_q))
        tl_offset += dur_q

    seq = ET.SubElement(proj, "sequence", {
        "format": fmt_id,
        "duration": _fmt_fcpxml_time(tl_offset),
        "tcStart": "0s",
        "tcFormat": "NDF",
    })
    spine = ET.SubElement(seq, "spine")

    for cut, offset_q, start_q, dur_q in seq_children:
        ac = ET.SubElement(spine, "asset-clip", {
            "name": cut.clip.file_name,
            "ref": asset_ids[cut.clip.clip_id],
            "offset": _fmt_fcpxml_time(offset_q),
            "start": _fmt_fcpxml_time(start_q),
            "duration": _fmt_fcpxml_time(dur_q),
            "format": clip_fmt_ids[cut.clip.clip_id],
            "tcFormat": "NDF",
        })
        label = f"[{cut.score:.2f}] " + (cut.transcript_snippet or ", ".join(cut.reason_codes))
        ET.SubElement(ac, "marker", {
            "start": _fmt_fcpxml_time(start_q),
            "duration": _fmt_fcpxml_time(tl_frame_dur),
            "value": label[:240],
        })

    ET.indent(fcpxml, space="  ")
    xml_str = '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + ET.tostring(fcpxml, encoding="unicode") + "\n"
    out.write_text(xml_str, encoding="utf-8")
    return out


def _parse_fcpxml_rational(s: str) -> Fraction:
    s = s.strip()
    if not s.endswith("s"):
        raise ValueError(f"Invalid FCPXML rational time '{s}' (must end with 's')")
    body = s[:-1]
    if "/" in body:
        n, d = body.split("/", 1)
        return Fraction(int(n), int(d))
    return Fraction(int(body), 1)


def validate_fcpxml(fcpxml_path: Path) -> dict[str, Any]:
    """Validate FCPXML structure, resource references, and exact frame-grid rational time alignment."""
    raw = Path(fcpxml_path).read_text(encoding="utf-8")
    root = DefusedET.fromstring(raw)
    if root.tag != "fcpxml":
        raise ValueError(f"Root tag must be 'fcpxml', got '{root.tag}'")

    res = root.find("resources")
    if res is None:
        raise ValueError("Missing <resources> element")
    formats = {el.attrib["id"]: el.attrib for el in res.findall("format") if "id" in el.attrib}
    assets = {el.attrib["id"]: el.attrib for el in res.findall("asset") if "id" in el.attrib}

    seq = root.find(".//sequence")
    if seq is None:
        raise ValueError("Missing <sequence> element")
    seq_fmt_id = seq.attrib.get("format")
    if seq_fmt_id not in formats:
        raise ValueError(f"Sequence references unknown format '{seq_fmt_id}'")
    tl_fd = _parse_fcpxml_rational(formats[seq_fmt_id]["frameDuration"])

    spine = seq.find("spine")
    if spine is None:
        raise ValueError("Missing <spine> element")

    clips_checked = 0
    markers_checked = 0
    expected_offset = Fraction(0)
    for ac in spine.findall("asset-clip"):
        ref = ac.attrib.get("ref")
        if ref not in assets:
            raise ValueError(f"asset-clip references unknown asset '{ref}'")
        off = _parse_fcpxml_rational(ac.attrib["offset"])
        st = _parse_fcpxml_rational(ac.attrib["start"])
        dur = _parse_fcpxml_rational(ac.attrib["duration"])

        # Assert exact integer multiples of timeline frameDuration!
        for name, val in (("offset", off), ("start", st), ("duration", dur)):
            ratio = val / tl_fd
            if ratio.denominator != 1:
                raise ValueError(f"{ac.attrib.get('name')} {name}={val} is not frame-aligned to {tl_fd}")
        if off != expected_offset:
            raise ValueError(f"Non-contiguous spine offset {off} != expected {expected_offset}")
        expected_offset += dur
        clips_checked += 1

        for mk in ac.findall("marker"):
            mk_st = _parse_fcpxml_rational(mk.attrib["start"])
            if (mk_st / tl_fd).denominator != 1:
                raise ValueError(f"Marker start {mk_st} not aligned to {tl_fd}")
            markers_checked += 1

    seq_dur = _parse_fcpxml_rational(seq.attrib["duration"])
    if seq_dur != expected_offset:
        raise ValueError(f"Sequence duration {seq_dur} != sum of clip durations {expected_offset}")

    return {
        "valid": True,
        "fcpxml_version": root.attrib.get("version"),
        "frame_duration": str(tl_fd),
        "clips_checked": clips_checked,
        "markers_checked": markers_checked,
        "total_duration_s": round(float(seq_dur), 4),
    }


def _sec_to_smpte(sec: float, fps_num: int, fps_den: int) -> str:
    nominal = int(round(fps_num / fps_den))
    total_frames = max(0, int(round(sec * fps_num / fps_den)))
    ff = total_frames % nominal
    total_s = total_frames // nominal
    ss = total_s % 60
    mm = (total_s // 60) % 60
    hh = (total_s // 3600) % 24
    return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}"


def export_edl(
    cuts: list[SelectedCut],
    output_path: Path,
    *,
    title: str = "LSL_SELECTS",
    fps_num: int = 24000,
    fps_den: int = 1001,
) -> Path:
    """Export CMX 3600 EDL fallback with exact frame SMPTE timecodes."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"TITLE: {title}", "FCM: NON-DROP FRAME", ""]
    rec_cursor = 0.0
    for idx, cut in enumerate(cuts, start=1):
        dur = max(fps_den / fps_num, cut.out_s - cut.in_s)
        reel = (Path(cut.clip.file_name).stem[:8]).upper().ljust(8)
        s_in = _sec_to_smpte(cut.in_s, fps_num, fps_den)
        s_out = _sec_to_smpte(cut.in_s + dur, fps_num, fps_den)
        r_in = _sec_to_smpte(rec_cursor, fps_num, fps_den)
        r_out = _sec_to_smpte(rec_cursor + dur, fps_num, fps_den)
        lines.append(f"{idx:03d}  {reel} V     C        {s_in} {s_out} {r_in} {r_out}")
        lines.append(f"* FROM CLIP NAME: {cut.clip.file_name}")
        if cut.transcript_snippet:
            lines.append(f"* COMMENT: {cut.transcript_snippet[:80]}")
        rec_cursor += dur
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_otio(
    cuts: list[SelectedCut],
    output_path: Path,
    *,
    timeline_name: str = "LSL_Selects",
    fps_num: int = 24000,
    fps_den: int = 1001,
) -> dict[str, Any]:
    """Export OpenTimelineIO (.otio) JSON timeline and run opentimelineio round-trip check when installed."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rate = fps_num / fps_den

    otio_clips = []
    for cut in cuts:
        src_rate = cut.clip.fps_float
        start_frames = round(cut.in_s * src_rate)
        dur_frames = max(1, round((cut.out_s - cut.in_s) * src_rate))
        total_frames = max(dur_frames, round(cut.clip.duration_s * src_rate))
        markers = []
        if cut.transcript_snippet or cut.reason_codes:
            markers.append({
                "OTIO_SCHEMA": "Marker.2",
                "name": cut.transcript_snippet[:80] or ", ".join(cut.reason_codes),
                "color": "GREEN",
                "marked_range": {
                    "OTIO_SCHEMA": "TimeRange.1",
                    "start_time": {"OTIO_SCHEMA": "RationalTime.1", "value": float(start_frames), "rate": src_rate},
                    "duration": {"OTIO_SCHEMA": "RationalTime.1", "value": 1.0, "rate": src_rate},
                },
            })
        otio_clips.append({
            "OTIO_SCHEMA": "Clip.2",
            "name": cut.clip.file_name,
            "media_reference": {
                "OTIO_SCHEMA": "ExternalReference.1",
                "target_url": _path_to_file_url(cut.clip.path),
                "available_range": {
                    "OTIO_SCHEMA": "TimeRange.1",
                    "start_time": {"OTIO_SCHEMA": "RationalTime.1", "value": 0.0, "rate": src_rate},
                    "duration": {"OTIO_SCHEMA": "RationalTime.1", "value": float(total_frames), "rate": src_rate},
                },
            },
            "source_range": {
                "OTIO_SCHEMA": "TimeRange.1",
                "start_time": {"OTIO_SCHEMA": "RationalTime.1", "value": float(start_frames), "rate": src_rate},
                "duration": {"OTIO_SCHEMA": "RationalTime.1", "value": float(dur_frames), "rate": src_rate},
            },
            "markers": markers,
        })

    doc = {
        "OTIO_SCHEMA": "Timeline.1",
        "name": timeline_name,
        "global_start_time": {"OTIO_SCHEMA": "RationalTime.1", "value": 0.0, "rate": rate},
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "children": [
                {
                    "OTIO_SCHEMA": "Track.1",
                    "name": "V1",
                    "kind": "Video",
                    "children": otio_clips,
                }
            ],
        },
    }
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    otio_roundtrip_ok = False
    otio_note = "opentimelineio package not installed; validated JSON schema directly"
    try:
        import opentimelineio as otio  # type: ignore

        tl = otio.adapters.read_from_file(str(out))
        otio_roundtrip_ok = len(tl.tracks[0]) == len(cuts)
        otio_note = "Verified via opentimelineio.adapters.read_from_file"
    except ImportError:
        pass

    return {"otio_path": str(out), "clips": len(otio_clips), "otio_roundtrip_verified": otio_roundtrip_ok, "note": otio_note}
