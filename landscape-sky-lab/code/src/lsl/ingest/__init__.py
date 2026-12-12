"""Module 1: Card offload, SQLite catalog, per-image QA, sequence detection, XMP, and semantic search."""

from lsl.ingest.analysis import ImageAnalysis, analyze_image, detect_persistent_dust
from lsl.ingest.catalog import LibraryCatalog
from lsl.ingest.offload import safe_offload, verify_manifest
from lsl.ingest.semantic import SemanticIndex
from lsl.ingest.sequences import DetectedSequence, detect_sequences
from lsl.ingest.xmp import export_catalog_xmp, merge_xmp_sidecar

__all__ = [
    "DetectedSequence",
    "ImageAnalysis",
    "LibraryCatalog",
    "SemanticIndex",
    "analyze_image",
    "detect_persistent_dust",
    "detect_sequences",
    "export_catalog_xmp",
    "merge_xmp_sidecar",
    "safe_offload",
    "verify_manifest",
]
