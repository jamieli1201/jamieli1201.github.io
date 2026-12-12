"""Module 3 tests: Sony XML sidecar parsing, quality QA, EN/ZH transcript search & SRT/VTT, selects builder, and rational FCPXML/EDL/OTIO."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from lsl.footage import (
    VideoClipInfo,
    analyze_frame_sequence,
    build_selects,
    export_edl,
    export_fcpxml,
    export_otio,
    export_srt,
    export_vtt,
    parse_sony_sidecar_xml,
    search_transcripts,
    validate_fcpxml,
)
from lsl.footage.scanner import extract_keyframes_from_arrays
from lsl.footage.transcribe import TranscriptRecord, TranscriptSegment


def test_sony_sidecar_xml_and_keyframes(tmp_path: Path) -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<NonRealTimeMeta xmlns="urn:schemas-professionalDisc:nonRealTimeMeta:ver.2.00">
  <Duration value="720"/>
  <CreationDate value="2026-10-12T18:05:11+08:00"/>
  <VideoFormat>
    <VideoFrame videoCodec="XAVC_HS_422_10bit" captureFps="23.98p" formatFps="23.98p"/>
    <VideoLayout pixel="3840" numOfVerticalLine="2160"/>
  </VideoFormat>
  <Device manufacturer="Sony" modelName="ILCE-7RM6"/>
  <Lens modelName="FE 24-70mm F2.8 GM II"/>
  <AcquisitionRecord>
    <Group name="CameraUnitMetadataSet">
      <Item name="CaptureGammaEquation" value="S-Log3"/>
      <Item name="ColorPrimaries" value="S-Gamut3.Cine"/>
      <Item name="ISOSensitivity" value="800"/>
    </Group>
  </AcquisitionRecord>
</NonRealTimeMeta>"""
    xp = tmp_path / "C0001M01.XML"
    xp.write_text(xml, encoding="utf-8")
    meta = parse_sony_sidecar_xml(xp)
    assert meta["camera_model"] == "Sony ILCE-7RM6"
    assert meta["gamma_profile"] == "S-Log3"
    assert meta["iso"] == 800
    assert meta["width"] == 3840

    clip = VideoClipInfo(
        clip_id="c0001", path=str(tmp_path / "C0001.MP4"), file_name="C0001.MP4",
        file_size=1024, duration_s=10.0, fps_num=24000, fps_den=1001, width=3840, height=2160,
        gamma_profile="S-Log3", audio_channels=2,
    )
    frames = []
    for i in range(6):
        img = np.full((180, 320, 3), 40 + i * 35 if i < 3 else 200, dtype=np.uint8)
        if i >= 3:
            img[:, :, 2] = 50  # scene color cut
        frames.append((i * 1.5, img))
    kfs, sheet = extract_keyframes_from_arrays(frames, clip, tmp_path / "out")
    assert len(kfs) >= 2
    assert sheet is not None and sheet.exists()


def test_video_quality_and_selects_fcpxml_rational_times(tmp_path: Path) -> None:
    # Build crisp steady clip vs black accidental clip
    steady_frames = []
    yy, xx = np.mgrid[0:180, 0:320].astype(np.float32)
    base = np.clip((0.5 + 0.4 * np.sin(xx * 0.25) * np.cos(yy * 0.25)) * 255, 10, 240).astype(np.uint8)
    rgb = np.stack([base] * 3, axis=-1)
    for i in range(16):
        steady_frames.append((i * 0.5, rgb.copy()))

    rep_good = analyze_frame_sequence(steady_frames, clip_id="good1", file_name="C0001.MP4", total_duration_s=8.0)
    assert not rep_good.is_accidental
    assert len(rep_good.segments) >= 1

    black_frames = [(i * 0.5, np.zeros((180, 320, 3), dtype=np.uint8)) for i in range(8)]
    rep_bad = analyze_frame_sequence(black_frames, clip_id="bad1", file_name="C0002.MP4", total_duration_s=4.0)
    assert rep_bad.is_accidental

    # Transcript EN/ZH search & SRT/VTT export
    tr = TranscriptRecord(
        clip_id="good1", file_name="C0001.MP4", language="zh", language_probability=0.98, backend="test",
        segments=[TranscriptSegment(start=1.2, end=4.8, text="前面就是纳木错北岸的雪山", language="zh")],
    )
    assert len(search_transcripts([tr], "纳木错")) == 1
    assert export_srt(tr, tmp_path / "t.srt").exists()
    assert export_vtt(tr, tmp_path / "t.vtt").exists()

    clip_good = VideoClipInfo(
        clip_id="good1", path=str(tmp_path / "C0001.MP4"), file_name="C0001.MP4",
        file_size=5000, duration_s=8.0, fps_num=24000, fps_den=1001, width=3840, height=2160, audio_channels=2,
    )
    cuts = build_selects([clip_good], {"good1": rep_good}, target_duration_s=6.0, transcripts={"good1": tr})
    assert len(cuts) == 1
    assert "纳木错" in cuts[0].transcript_snippet

    # Test BOTH 23.976 (24000/1001) and 29.97 (30000/1001) FCPXML rational time precision
    for num, den in ((24000, 1001), (30000, 1001)):
        xml_p = tmp_path / f"selects_{num}.fcpxml"
        export_fcpxml(cuts, xml_p, fps_num=num, fps_den=den)
        val = validate_fcpxml(xml_p)
        assert val["valid"]
        assert val["frame_duration"] == f"{den}/{num}"
        assert val["clips_checked"] == 1
        assert val["markers_checked"] == 1

    edl_p = export_edl(cuts, tmp_path / "selects.edl")
    assert "C0001.MP4" in edl_p.read_text(encoding="utf-8")

    otio_res = export_otio(cuts, tmp_path / "selects.otio")
    otio_doc = json.loads(Path(otio_res["otio_path"]).read_text(encoding="utf-8"))
    assert otio_doc["OTIO_SCHEMA"] == "Timeline.1"
    assert len(otio_doc["tracks"]["children"][0]["children"]) == 1
