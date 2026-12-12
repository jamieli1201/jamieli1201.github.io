"""Module 3: Travel documentary footage scanning, Sony XML parsing, QA, transcription, selects builder, and FCPXML export."""

from lsl.footage.quality import VideoQualityReport, analyze_frame_sequence, analyze_video_file
from lsl.footage.scanner import VideoClipInfo, generate_proxy, parse_sony_sidecar_xml, scan_footage_folder
from lsl.footage.timeline import build_selects, export_edl, export_fcpxml, export_otio, validate_fcpxml
from lsl.footage.transcribe import TranscriptRecord, export_srt, export_vtt, search_transcripts, transcribe_video

__all__ = [
    "TranscriptRecord",
    "VideoClipInfo",
    "VideoQualityReport",
    "analyze_frame_sequence",
    "analyze_video_file",
    "build_selects",
    "export_edl",
    "export_fcpxml",
    "export_otio",
    "export_srt",
    "export_vtt",
    "generate_proxy",
    "parse_sony_sidecar_xml",
    "scan_footage_folder",
    "search_transcripts",
    "transcribe_video",
    "validate_fcpxml",
]
