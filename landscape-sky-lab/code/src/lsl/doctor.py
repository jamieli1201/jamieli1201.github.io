"""Environment diagnostics ('lsl doctor') checking Python dependencies, LibRaw Sony support, ffmpeg, and SSL certs."""

from __future__ import annotations

import ctypes
import importlib
import os
import platform
import shutil
import ssl
import sys
from pathlib import Path

from lsl.hardware import detect_compute


def _libraw_sony_models() -> tuple[str, list[str]]:
    try:
        import rawpy
        import rawpy._rawpy  # type: ignore

        ver = ".".join(str(x) for x in rawpy.libraw_version)
        lib = ctypes.CDLL(rawpy._rawpy.__file__)
        if hasattr(lib, "libraw_cameraList") and hasattr(lib, "libraw_cameraCount"):
            lib.libraw_cameraList.restype = ctypes.POINTER(ctypes.c_char_p)
            lib.libraw_cameraCount.restype = ctypes.c_int
            n = lib.libraw_cameraCount()
            arr = lib.libraw_cameraList()
            cams = [arr[i].decode("utf-8", "ignore") for i in range(n) if arr[i]]
            return ver, [c for c in cams if "ILCE-7RM" in c]
        return ver, []
    except Exception:
        return "unavailable", []


def run_doctor() -> dict:
    """Check runtime environment, optional accelerators, RAW support, and external binaries."""
    caps = detect_compute()
    checks: list[dict[str, str]] = []

    py_ok = sys.version_info >= (3, 11)
    checks.append({
        "name": "Python",
        "status": "ok" if py_ok else "fail",
        "detail": f"{platform.python_version()} ({sys.executable})",
        "fix": "" if py_ok else "Install Python >= 3.11",
    })

    core_mods = [
        ("numpy", "Core array math"),
        ("scipy", "Signal, spline & optimization routines"),
        ("cv2", "Feature alignment, optical flow & multi-band blending"),
        ("PIL", "Thumbnails, filmstrips & ICC profiles"),
        ("tifffile", "16/32-bit TIFF & EXIF/IFD parsing"),
        ("imagecodecs", "OpenEXR 32-bit float & compressed TIFF codecs"),
        ("rawpy", "LibRaw ARW/DNG decoding"),
        ("defusedxml", "Safe Sony XML & XMP sidecar parsing"),
    ]
    for mod, desc in core_mods:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "installed")
            checks.append({"name": mod, "status": "ok", "detail": f"{ver} ({desc})", "fix": ""})
        except Exception as exc:
            checks.append({
                "name": mod,
                "status": "fail",
                "detail": f"Missing ({desc}): {exc}",
                "fix": f"pip install {mod if mod != 'PIL' else 'pillow'}",
            })

    libraw_ver, a7r_models = _libraw_sony_models()
    has_a7r6 = any("7RM6" in m for m in a7r_models)
    checks.append({
        "name": "LibRaw Sony ILCE-7RM6",
        "status": "ok" if has_a7r6 else "warn",
        "detail": (
            f"LibRaw {libraw_ver} lists ILCE-7RM6 natively"
            if has_a7r6
            else f"LibRaw {libraw_ver} stops at {a7r_models[-1] if a7r_models else 'unknown'}; ILCE-7RM6 .ARW not natively listed"
        ),
        "fix": "" if has_a7r6 else "Convert ILCE-7RM6 .ARW to lossless .DNG with Adobe DNG Converter or export 16-bit linear TIFF.",
    })

    if caps.ffmpeg_path and caps.ffprobe_path:
        checks.append({
            "name": "ffmpeg / ffprobe",
            "status": "ok",
            "detail": f"{caps.ffmpeg_path} (H.264={caps.video_hw_encoder}, HEVC={caps.hevc_hw_encoder}, ProRes={caps.prores_encoder})",
            "fix": "",
        })
    else:
        fix = "brew install ffmpeg" if caps.os_name == "Darwin" else "winget install Gyan.FFmpeg"
        checks.append({
            "name": "ffmpeg / ffprobe",
            "status": "warn",
            "detail": "Not found on PATH (needed for video scanning, proxies, and time-lapse MP4/ProRes rendering; image-sequence TIFF output still works)",
            "fix": fix,
        })

    checks.append({
        "name": "exiftool (optional)",
        "status": "ok" if caps.exiftool_path else "info",
        "detail": caps.exiftool_path or "Not found (built-in Python TIFF/EXIF + XMP sidecar parser active; exiftool optional)",
        "fix": "" if caps.exiftool_path else ("brew install exiftool" if caps.os_name == "Darwin" else "winget install OliverBetz.ExifTool"),
    })

    for mod, extra, note in [
        ("torch", "lsl[ml]", f"Device: {caps.torch_device}" if caps.torch_installed else "Optional: enables CUDA/MPS acceleration & CLIP"),
        ("open_clip", "lsl[ml]", "Multilingual CLIP image/text semantic search"),
        ("faster_whisper", "lsl[video]", "Local EN/ZH video transcription"),
        ("pillow_heif", "lsl[heif]", "Native HEIF/HEIC decoding (macOS can also use sips)"),
        ("opentimelineio", "opentimelineio", "Optional OTIO C++ round-trip verifier (built-in FCPXML/EDL/OTIO-JSON writer active)"),
    ]:
        try:
            m = importlib.import_module(mod)
            checks.append({"name": f"{mod} (optional)", "status": "ok", "detail": getattr(m, "__version__", "installed"), "fix": ""})
        except Exception:
            checks.append({"name": f"{mod} (optional)", "status": "info", "detail": f"Not installed ({note})", "fix": f"pip install {extra}"})

    # SSL trust check (common macOS Python.org pitfall)
    ca_file = ssl.get_default_verify_paths().cafile
    cert_ok = bool(ca_file and os.path.exists(ca_file))
    try:
        import certifi
        certifi_ca = certifi.where()
        has_certifi = os.path.exists(certifi_ca)
        checks.append({
            "name": "SSL CA bundle",
            "status": "ok" if (cert_ok or has_certifi) else "warn",
            "detail": f"system={ca_file or 'missing'}, certifi={certifi_ca}",
            "fix": "" if (cert_ok or has_certifi) else "Run macOS Python 'Install Certificates.command' or pip install certifi",
        })
    except Exception:
        checks.append({
            "name": "SSL CA bundle",
            "status": "ok" if cert_ok else "warn",
            "detail": f"system={ca_file or 'missing'}",
            "fix": "" if cert_ok else "pip install certifi",
        })

    usage = shutil.disk_usage(Path.cwd())
    free_gb = round(usage.free / (1024**3), 1)
    checks.append({
        "name": "Working disk space",
        "status": "ok" if free_gb >= 10.0 else "warn",
        "detail": f"{free_gb} GB free at {Path.cwd()}",
        "fix": "" if free_gb >= 10.0 else "Free at least 10 GB for 67 MP temporary tiles and exports",
    })

    return {"capabilities": caps.to_dict(), "checks": checks}


def format_doctor_report(report: dict) -> str:
    caps = report["capabilities"]
    lines = [
        f"Landscape & Night-Sky Lab Doctor — {caps['os_name']} {caps['arch']} | {caps['cpu_count']} cores | {caps['total_ram_gb']} GB RAM | Compute={caps['torch_device'].upper()}",
        "-" * 88,
    ]
    for c in report["checks"]:
        tag = {"ok": "[OK]  ", "warn": "[WARN]", "fail": "[FAIL]", "info": "[INFO]"}[c["status"]]
        lines.append(f"{tag} {c['name']}: {c['detail']}")
        if c["fix"]:
            lines.append(f"       -> {c['fix']}")
    return "\n".join(lines)
