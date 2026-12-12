"""Local EN/ZH transcription with faster-whisper (CUDA on PC, CPU/Apple-Silicon on Mac), SRT/VTT export, and search."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from lsl.hardware import detect_compute


@dataclass
class TranscriptWord:
    start: float
    end: float
    word: str
    probability: float = 1.0


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    language: str = "en"
    words: list[TranscriptWord] = field(default_factory=list)


@dataclass
class TranscriptRecord:
    clip_id: str
    file_name: str
    language: str
    language_probability: float
    backend: str
    segments: list[TranscriptSegment]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def transcribe_video(
    video_path: Path,
    *,
    clip_id: str | None = None,
    model_size: str = "base",
    language: str | None = None,  # None -> auto-detect (EN/ZH)
) -> TranscriptRecord:
    """Transcribe local video audio with faster-whisper (auto CUDA/CPU + EN/ZH detection + word timestamps)."""
    p = Path(video_path)
    if not p.exists():
        raise FileNotFoundError(f"Video file not found: {p}")

    caps = detect_compute()
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Install with `pip install lsl[video]` (plus ffmpeg) "
            "or import an existing .srt/.vtt transcript."
        ) from exc

    device = "cuda" if caps.torch_device == "cuda" else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    seg_iter, info = model.transcribe(str(p), language=language, word_timestamps=True, vad_filter=True)

    segments: list[TranscriptSegment] = []
    for seg in seg_iter:
        words = [
            TranscriptWord(
                start=round(float(w.start), 3),
                end=round(float(w.end), 3),
                word=w.word,
                probability=round(float(getattr(w, "probability", 1.0)), 3),
            )
            for w in (getattr(seg, "words", None) or [])
        ]
        segments.append(TranscriptSegment(
            start=round(float(seg.start), 3),
            end=round(float(seg.end), 3),
            text=seg.text.strip(),
            language=info.language,
            words=words,
        ))

    return TranscriptRecord(
        clip_id=clip_id or p.stem,
        file_name=p.name,
        language=info.language,
        language_probability=round(float(info.language_probability), 3),
        backend=f"faster-whisper ({device}/{compute_type})",
        segments=segments,
    )


def _fmt_srt_ts(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    hh, rem = divmod(ms, 3600000)
    mm, rem = divmod(rem, 60000)
    ss, milli = divmod(rem, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{milli:03d}"


def _fmt_vtt_ts(sec: float) -> str:
    return _fmt_srt_ts(sec).replace(",", ".")


def export_srt(record: TranscriptRecord, output_path: Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    blocks = []
    for idx, seg in enumerate(record.segments, start=1):
        blocks.append(f"{idx}\n{_fmt_srt_ts(seg.start)} --> {_fmt_srt_ts(seg.end)}\n{seg.text}\n")
    out.write_text("\n".join(blocks), encoding="utf-8")
    return out


def export_vtt(record: TranscriptRecord, output_path: Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    blocks = ["WEBVTT\n"]
    for seg in record.segments:
        blocks.append(f"{_fmt_vtt_ts(seg.start)} --> {_fmt_vtt_ts(seg.end)}\n{seg.text}\n")
    out.write_text("\n".join(blocks), encoding="utf-8")
    return out


def search_transcripts(records: list[TranscriptRecord], query: str) -> list[dict[str, Any]]:
    """Search EN/ZH transcripts returning matching segments with exact clip and word-level offsets."""
    q = query.strip().lower()
    if not q:
        return []
    hits = []
    for rec in records:
        for seg in rec.segments:
            if q in seg.text.lower():
                hits.append({
                    "clip_id": rec.clip_id,
                    "file_name": rec.file_name,
                    "language": rec.language,
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text,
                })
    return hits
