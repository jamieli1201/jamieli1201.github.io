"""Footage folder scanner: ffprobe metadata, Sony NonRealTimeMeta XML sidecar parser, keyframes, contact sheets, and hardware proxies."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

import cv2
import defusedxml.ElementTree as DefusedET
import numpy as np
from PIL import Image, ImageDraw

from lsl.hardware import CancelToken, detect_compute

VIDEO_EXTS = {".mp4", ".mov", ".mxf", ".mts", ".m2ts", ".mkv"}


@dataclass
class VideoClipInfo:
    clip_id: str
    path: str
    file_name: str
    file_size: int
    duration_s: float
    fps_num: int
    fps_den: int
    width: int
    height: int
    video_codec: str | None = None
    audio_codec: str | None = None
    audio_channels: int = 0
    creation_time: str | None = None
    sony_xml_path: str | None = None
    camera_model: str | None = None
    lens_model: str | None = None
    gamma_profile: str | None = None
    color_primaries: str | None = None
    shutter_speed: str | None = None
    iso: int | None = None
    keyframes: list[dict[str, Any]] = field(default_factory=list)
    contact_sheet_path: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def fps_float(self) -> float:
        return self.fps_num / max(1, self.fps_den)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["fps"] = round(self.fps_float, 4)
        return d


def _parse_fps_fraction(rate_str: str | None) -> tuple[int, int]:
    if not rate_str:
        return 24000, 1001
    s = rate_str.strip().lower()
    if "/" in s:
        a, b = s.split("/", 1)
        try:
            f = Fraction(int(a), int(b))
            return f.numerator, f.denominator
        except Exception:
            pass
    # Common Sony XML strings like "23.98p", "29.97p", "59.94p", "24.00p"
    clean = s.rstrip("pi")
    try:
        val = float(clean)
        if abs(val - 23.976) < 0.03:
            return 24000, 1001
        if abs(val - 29.97) < 0.03:
            return 30000, 1001
        if abs(val - 59.94) < 0.05:
            return 60000, 1001
        if abs(val - 119.88) < 0.1:
            return 120000, 1001
        f = Fraction(val).limit_denominator(1001)
        return f.numerator, f.denominator
    except Exception:
        return 24000, 1001


def find_sony_sidecar_xml(video_path: Path) -> Path | None:
    """Locate Sony *M01.XML (or <stem>.XML) sidecar next to a video clip."""
    candidates = [
        video_path.with_name(f"{video_path.stem}M01.XML"),
        video_path.with_name(f"{video_path.stem}M01.xml"),
        video_path.with_suffix(".XML"),
        video_path.with_suffix(".xml"),
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def parse_sony_sidecar_xml(xml_path: Path) -> dict[str, Any]:
    """Parse Sony NonRealTimeMeta XML sidecar safely via defusedxml."""
    root = DefusedET.fromstring(Path(xml_path).read_text(encoding="utf-8"))
    info: dict[str, Any] = {}

    def _find_by_local(node: Any, local_name: str) -> Any:
        for el in node.iter():
            tag = el.tag.split("}")[-1] if "}" in el.tag else el.tag
            if tag == local_name:
                return el
        return None

    dur_el = _find_by_local(root, "Duration")
    if dur_el is not None and dur_el.attrib.get("value"):
        info["duration_frames"] = int(dur_el.attrib["value"])

    cd_el = _find_by_local(root, "CreationDate")
    if cd_el is not None and cd_el.attrib.get("value"):
        info["creation_time"] = cd_el.attrib["value"]

    dev_el = _find_by_local(root, "Device")
    if dev_el is not None:
        mfr = dev_el.attrib.get("manufacturer", "")
        mdl = dev_el.attrib.get("modelName", "")
        info["camera_model"] = f"{mfr} {mdl}".strip() or None

    lens_el = _find_by_local(root, "Lens")
    if lens_el is not None:
        info["lens_model"] = lens_el.attrib.get("modelName")

    vf_el = _find_by_local(root, "VideoFrame")
    if vf_el is not None:
        info["video_codec"] = vf_el.attrib.get("videoCodec")
        if vf_el.attrib.get("captureFps"):
            info["capture_fps"] = vf_el.attrib["captureFps"]
        if vf_el.attrib.get("formatFps"):
            info["format_fps"] = vf_el.attrib["formatFps"]

    vl_el = _find_by_local(root, "VideoLayout")
    if vl_el is not None and vl_el.attrib.get("pixel") and vl_el.attrib.get("numOfVerticalLine"):
        info["width"] = int(vl_el.attrib["pixel"])
        info["height"] = int(vl_el.attrib["numOfVerticalLine"])

    # Scan Item tags inside AcquisitionRecord / Group for Exposure, Gamma, ColorPrimaries
    for el in root.iter():
        tag = el.tag.split("}")[-1] if "}" in el.tag else el.tag
        if tag == "Item":
            name = el.attrib.get("name", "")
            val = el.attrib.get("value", "")
            if not val:
                continue
            if "Gamma" in name or "CaptureGamma" in name:
                info["gamma_profile"] = val
            elif "ColorPrimaries" in name or "ColorGamut" in name:
                info["color_primaries"] = val
            elif "ShutterSpeed" in name:
                info["shutter_speed"] = val
            elif name in ("ISO", "ExposureIndex", "ISOSensitivity"):
                try:
                    info["iso"] = int(float(val))
                except ValueError:
                    pass
    return info


def probe_video(video_path: Path) -> VideoClipInfo:
    """Extract metadata from ffprobe (when available) + OpenCV VideoCapture + Sony sidecar XML."""
    p = Path(video_path)
    if not p.exists():
        raise FileNotFoundError(f"Video file not found: {p}")
    st = p.stat()
    if st.st_size < 16:
        raise ValueError(f"Video file too small/corrupt: {p}")

    caps = detect_compute()
    warnings: list[str] = []
    width, height = 0, 0
    fps_num, fps_den = 24000, 1001
    duration_s = 0.0
    vcodec, acodec, ach = None, None, 0
    creation_time = None

    if caps.ffprobe_path:
        proc = subprocess.run(
            [caps.ffprobe_path, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(p)],
            capture_output=True, text=True, timeout=15,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            fmt = data.get("format", {})
            duration_s = float(fmt.get("duration") or 0.0)
            tags = fmt.get("tags", {})
            creation_time = tags.get("creation_time")
            for stream in data.get("streams", []):
                if stream.get("codec_type") == "video" and width == 0:
                    width = int(stream.get("width") or 0)
                    height = int(stream.get("height") or 0)
                    vcodec = stream.get("codec_name")
                    fps_num, fps_den = _parse_fps_fraction(stream.get("r_frame_rate") or stream.get("avg_frame_rate"))
                    if duration_s <= 0.0 and stream.get("duration"):
                        duration_s = float(stream["duration"])
                elif stream.get("codec_type") == "audio" and acodec is None:
                    acodec = stream.get("codec_name")
                    ach = int(stream.get("channels") or 0)
        else:
            warnings.append("ffprobe returned non-zero; falling back to OpenCV/sidecar")
    else:
        warnings.append("ffprobe not installed; probing via OpenCV/sidecar XML")

    # OpenCV VideoCapture fallback if dimensions or duration missing
    if width == 0 or duration_s <= 0.0:
        cap = cv2.VideoCapture(str(p))
        if cap.isOpened():
            width = width or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = height or int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps_cv = cap.get(cv2.CAP_PROP_FPS) or 0.0
            n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
            if fps_cv > 0.1:
                fps_num, fps_den = _parse_fps_fraction(str(fps_cv))
            if duration_s <= 0.0 and fps_cv > 0.1 and n_frames > 0:
                duration_s = float(n_frames / fps_cv)
        cap.release()

    xml_path = find_sony_sidecar_xml(p)
    sony_meta: dict[str, Any] = {}
    if xml_path is not None:
        try:
            sony_meta = parse_sony_sidecar_xml(xml_path)
        except Exception as exc:
            warnings.append(f"Sony sidecar XML parse warning ({xml_path.name}): {exc}")

    if duration_s <= 0.0 and sony_meta.get("duration_frames"):
        if sony_meta.get("format_fps"):
            fps_num, fps_den = _parse_fps_fraction(sony_meta["format_fps"])
        duration_s = float(sony_meta["duration_frames"]) * fps_den / max(1, fps_num)

    width = width or int(sony_meta.get("width") or 0)
    height = height or int(sony_meta.get("height") or 0)
    creation_time = creation_time or sony_meta.get("creation_time")
    vcodec = vcodec or sony_meta.get("video_codec")

    import hashlib
    cid = hashlib.sha1(str(p.resolve()).encode("utf-8")).hexdigest()[:12]

    return VideoClipInfo(
        clip_id=cid,
        path=str(p.resolve()),
        file_name=p.name,
        file_size=st.st_size,
        duration_s=round(duration_s, 4),
        fps_num=fps_num,
        fps_den=fps_den,
        width=width,
        height=height,
        video_codec=vcodec,
        audio_codec=acodec,
        audio_channels=ach,
        creation_time=creation_time,
        sony_xml_path=str(xml_path) if xml_path else None,
        camera_model=sony_meta.get("camera_model"),
        lens_model=sony_meta.get("lens_model"),
        gamma_profile=sony_meta.get("gamma_profile"),
        color_primaries=sony_meta.get("color_primaries"),
        shutter_speed=sony_meta.get("shutter_speed"),
        iso=sony_meta.get("iso"),
        warnings=warnings,
    )


def extract_keyframes_from_arrays(
    frames_rgb: list[tuple[float, np.ndarray]],
    clip: VideoClipInfo,
    out_dir: Path,
    *,
    scene_thresh: float = 0.35,
    max_keyframes: int = 12,
) -> tuple[list[dict[str, Any]], Path | None]:
    """Extract scene-aware keyframes and render a labeled filmstrip contact sheet."""
    if not frames_rgb:
        return [], None
    kf_dir = Path(out_dir) / "keyframes" / clip.clip_id
    kf_dir.mkdir(parents=True, exist_ok=True)

    selected: list[tuple[float, np.ndarray, str]] = []
    prev_hist: np.ndarray | None = None

    for idx, (ts, rgb) in enumerate(frames_rgb):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        is_cut = idx == 0
        if prev_hist is not None:
            dist = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
            if dist >= scene_thresh:
                is_cut = True
        if is_cut or (len(selected) < 3 and idx == len(frames_rgb) // 2):
            reason = "scene_cut" if idx > 0 and is_cut else ("start" if idx == 0 else "midpoint")
            selected.append((ts, rgb, reason))
            prev_hist = hist
        if len(selected) >= max_keyframes:
            break

    if len(selected) < 2 and len(frames_rgb) >= 2:
        selected.append((frames_rgb[-1][0], frames_rgb[-1][1], "end"))

    kf_records: list[dict[str, Any]] = []
    thumbs: list[Image.Image] = []
    for k_i, (ts, rgb, reason) in enumerate(selected):
        kp = kf_dir / f"kf_{k_i:02d}_{ts:.2f}s.jpg"
        im = Image.fromarray(rgb)
        im.thumbnail((640, 360), Image.Resampling.LANCZOS)
        im.save(kp, format="JPEG", quality=86)
        kf_records.append({"timestamp_s": round(ts, 3), "path": str(kp), "reason": reason})

        th = im.copy()
        th.thumbnail((320, 180), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(th)
        draw.rectangle([0, 0, 110, 20], fill=(16, 20, 28))
        draw.text((6, 4), f"{ts:.1f}s ({reason})", fill=(240, 244, 248))
        thumbs.append(th)

    # Render filmstrip contact sheet
    cols = min(4, len(thumbs))
    rows = (len(thumbs) + cols - 1) // cols
    tw, th_h = 320, 180
    hdr_h = 34
    sheet = Image.new("RGB", (cols * tw, hdr_h + rows * th_h), (20, 24, 32))
    s_draw = ImageDraw.Draw(sheet)
    badge = f"{clip.file_name} | {clip.width}x{clip.height} @ {clip.fps_float:.2f}fps | {clip.duration_s:.1f}s"
    if clip.gamma_profile:
        badge += f" | {clip.gamma_profile}"
    s_draw.text((10, 9), badge, fill=(230, 236, 242))

    for i, t_im in enumerate(thumbs):
        r, c = divmod(i, cols)
        sheet.paste(t_im, (c * tw, hdr_h + r * th_h))

    sheet_path = Path(out_dir) / "contact_sheets" / f"{clip.clip_id}_{clip.file_name}.jpg"
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(sheet_path, format="JPEG", quality=88)
    return kf_records, sheet_path


def _sample_video_frames(video_path: Path, sample_fps: float = 1.0, max_samples: int = 120) -> list[tuple[float, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    step = max(1, int(round(fps / max(0.2, sample_fps))))
    frames: list[tuple[float, np.ndarray]] = []
    idx = 0
    while len(frames) < max_samples:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % step == 0:
            ts = idx / fps
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            # Downscale sampling copy for speed
            h, w = rgb.shape[:2]
            if max(h, w) > 960:
                sc = 960.0 / max(h, w)
                rgb = cv2.resize(rgb, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
            frames.append((ts, rgb))
        idx += 1
    cap.release()
    return frames


def scan_footage_folder(
    folder: Path,
    out_dir: Path,
    *,
    recursive: bool = True,
    extract_keyframes: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> list[VideoClipInfo]:
    """Scan footage folder for video clips, Sony sidecars, scene keyframes, and contact sheets."""
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"Footage folder does not exist: {root}")
    it = root.rglob("*") if recursive else root.glob("*")
    files = sorted(f for f in it if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in VIDEO_EXTS)

    clips: list[VideoClipInfo] = []
    n = max(1, len(files))
    for i, fp in enumerate(files):
        if cancel_token:
            cancel_token.raise_if_cancelled()
        clip = probe_video(fp)
        if extract_keyframes:
            samples = _sample_video_frames(fp, sample_fps=1.0)
            kfs, sheet = extract_keyframes_from_arrays(samples, clip, out_dir)
            clip.keyframes = kfs
            clip.contact_sheet_path = str(sheet) if sheet else None
        clips.append(clip)
        if progress_cb:
            progress_cb((i + 1) / n * 100.0, f"Scanned {fp.name}")
    return clips


def generate_proxy(
    video_path: Path,
    output_proxy: Path,
    *,
    max_height: int = 1080,
    codec: str = "h264",  # "h264" or "prores"
) -> dict[str, Any]:
    """Generate editing proxy using VideoToolbox (Mac) / NVENC (Windows) / libx264 (CPU)."""
    caps = detect_compute()
    out = Path(output_proxy)
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = caps.prores_encoder if codec == "prores" else caps.video_hw_encoder
    vf = f"scale=-2:min(ih\\,{int(max_height)})"

    if codec == "prores":
        cmd = [caps.ffmpeg_path or "ffmpeg", "-y", "-i", str(video_path), "-vf", vf, "-c:v", enc, "-profile:v", "0", "-c:a", "pcm_s16le", str(out)]
    elif enc == "libx264":
        cmd = [caps.ffmpeg_path or "ffmpeg", "-y", "-i", str(video_path), "-vf", vf, "-c:v", enc, "-preset", "fast", "-crf", "20", "-c:a", "aac", "-b:a", "192k", str(out)]
    else:
        cmd = [caps.ffmpeg_path or "ffmpeg", "-y", "-i", str(video_path), "-vf", vf, "-c:v", enc, "-b:v", "14M", "-c:a", "aac", "-b:a", "192k", str(out)]

    if not caps.ffmpeg_path:
        return {"status": "skipped_no_ffmpeg", "encoder": enc, "command": " ".join(cmd)}
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Proxy generation failed: {proc.stderr[-500:]}")
    return {"status": "ok", "path": str(out), "encoder": enc}
