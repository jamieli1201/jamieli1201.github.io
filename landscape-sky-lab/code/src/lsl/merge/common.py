"""Shared memory-mapped buffer, tiling helpers, Laplacian pyramids, and output/provenance writers."""

from __future__ import annotations

import platform
import time
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from lsl import __version__
from lsl.color import write_exr_32f, write_provenance, write_tiff_16, write_tiff_32f
from lsl.hardware import choose_tile_size, detect_compute
from lsl.ingest.offload import sha256_file
from lsl.raw_io import DecodedFrame, decode_linear


class MemmapStack:
    """Disk-backed float32 (N, H, W, C) memory map so 67 MP multi-frame merges fit in laptop RAM."""

    def __init__(self, temp_dir: Path, n_frames: int, height: int, width: int, channels: int = 3, name: str = "stack") -> None:
        self.path = Path(temp_dir) / f"{name}.dat"
        self.shape = (n_frames, height, width, channels)
        self.arr = np.memmap(self.path, dtype=np.float32, mode="w+", shape=self.shape)

    def flush(self) -> None:
        self.arr.flush()

    def close(self) -> None:
        try:
            del self.arr
        except Exception:
            pass


def iter_tiles(height: int, width: int, tile_size: int, overlap: int = 64) -> Iterator[tuple[int, int, int, int, int, int, int, int]]:
    """Yield (y0, y1, x0, x1, iy0, iy1, ix0, ix1) padded tiles and valid interior destination slices."""
    if height <= tile_size and width <= tile_size:
        yield 0, height, 0, width, 0, height, 0, width
        return
    step = max(64, tile_size - 2 * overlap)
    for y in range(0, height, step):
        y0 = max(0, y - overlap)
        y1 = min(height, y + step + overlap)
        iy0 = y
        iy1 = min(height, y + step)
        for x in range(0, width, step):
            x0 = max(0, x - overlap)
            x1 = min(width, x + step + overlap)
            ix0 = x
            ix1 = min(width, x + step)
            yield y0, y1, x0, x1, iy0, iy1, ix0, ix1
            if x1 == width:
                break
        if y1 == height:
            break


def load_frames_metadata_or_arrays(
    inputs: list[Path | DecodedFrame],
    *,
    half_size: bool = False,
) -> tuple[list[DecodedFrame | None], list[Path | None]]:
    """Separate in-memory synthetic/test DecodedFrames from file paths (streamed one-by-one for RAM safety)."""
    mem_frames: list[DecodedFrame | None] = []
    paths: list[Path | None] = []
    for item in inputs:
        if isinstance(item, DecodedFrame):
            mem_frames.append(item)
            paths.append(None)
        else:
            mem_frames.append(None)
            paths.append(Path(item))
    return mem_frames, paths


def get_frame(mem_frames: list[DecodedFrame | None], paths: list[Path | None], idx: int, *, half_size: bool = False) -> DecodedFrame:
    if mem_frames[idx] is not None:
        return mem_frames[idx]  # type: ignore[return-value]
    p = paths[idx]
    assert p is not None
    return decode_linear(p, half_size=half_size)


def build_gaussian_pyramid(img: np.ndarray, levels: int) -> list[np.ndarray]:
    gp = [img.astype(np.float32)]
    cur = gp[0]
    for _ in range(levels - 1):
        if min(cur.shape[:2]) < 4:
            break
        cur = cv2.pyrDown(cur)
        gp.append(cur)
    return gp


def build_laplacian_pyramid(img: np.ndarray, levels: int) -> list[np.ndarray]:
    gp = build_gaussian_pyramid(img, levels)
    lp: list[np.ndarray] = []
    for i in range(len(gp) - 1):
        h, w = gp[i].shape[:2]
        up = cv2.pyrUp(gp[i + 1], dstsize=(w, h))
        lp.append((gp[i] - up).astype(np.float32))
    lp.append(gp[-1])
    return lp


def reconstruct_laplacian_pyramid(lp: list[np.ndarray]) -> np.ndarray:
    cur = lp[-1].astype(np.float32)
    for i in range(len(lp) - 2, -1, -1):
        h, w = lp[i].shape[:2]
        up = cv2.pyrUp(cur, dstsize=(w, h))
        cur = up + lp[i]
    return cur


def save_merge_product(
    output_path: Path,
    linear_srgb: np.ndarray,
    *,
    engine: str,
    color_space: str = "sRGB",
    save_float_tiff: bool = False,
    save_exr: bool = False,
    input_records: list[dict[str, Any]],
    parameters: dict[str, Any],
    metrics: dict[str, Any],
    elapsed_s: float,
    tile_size: int | None = None,
) -> dict[str, Any]:
    """Write 16-bit TIFF (+ optional 32-bit float TIFF / OpenEXR) and provenance JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ext = out.suffix.lower()
    written_files: list[str] = []

    if ext == ".exr":
        write_exr_32f(out, linear_srgb)
        written_files.append(str(out))
    else:
        tiff_target = out if ext in (".tif", ".tiff") else out.with_suffix(".tif")
        write_tiff_16(tiff_target, linear_srgb, color_space=color_space, description=f"LSL {engine} ({color_space})")
        written_files.append(str(tiff_target))
        out = tiff_target

    float_tiff_path: str | None = None
    exr_path: str | None = None
    if save_float_tiff:
        ft = out.with_name(f"{out.stem}_32f.tif")
        write_tiff_32f(ft, linear_srgb, color_space=color_space, description=f"LSL {engine} 32-bit float linear")
        float_tiff_path = str(ft)
        written_files.append(float_tiff_path)
    if save_exr and out.suffix.lower() != ".exr":
        ep = out.with_suffix(".exr")
        write_exr_32f(ep, linear_srgb)
        exr_path = str(ep)
        written_files.append(exr_path)

    caps = detect_compute()
    versions: dict[str, str] = {
        "lsl": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
    }
    try:
        import rawpy
        versions["rawpy"] = rawpy.__version__
        versions["libraw"] = ".".join(str(x) for x in rawpy.libraw_version)
    except Exception:
        pass

    provenance = {
        "schema": "lsl.provenance.v1",
        "engine": engine,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "outputs": {
            "primary": str(out),
            "color_space": color_space,
            "float_tiff": float_tiff_path,
            "exr": exr_path,
            "shape": [int(linear_srgb.shape[0]), int(linear_srgb.shape[1]), int(linear_srgb.shape[2])],
        },
        "inputs": input_records,
        "parameters": parameters,
        "metrics": metrics,
        "environment": {
            "os": caps.os_name,
            "arch": caps.arch,
            "ram_gb": caps.total_ram_gb,
            "compute_device": caps.torch_device,
            "tile_size": tile_size or choose_tile_size(linear_srgb.shape[0], linear_srgb.shape[1]),
            "versions": versions,
        },
        "elapsed_seconds": round(elapsed_s, 3),
    }
    prov_path = write_provenance(out, provenance)
    return {
        "output_path": str(out),
        "float_tiff_path": float_tiff_path,
        "exr_path": exr_path,
        "provenance_path": str(prov_path),
        "written_files": written_files,
        "metrics": metrics,
        "elapsed_seconds": round(elapsed_s, 3),
    }


def summarize_input(frame: DecodedFrame, path: Path | None) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "file": str(path) if path else frame.metadata.file_name,
        "is_scene_referred": frame.is_scene_referred,
        "model": frame.metadata.model,
        "focal_length_mm": frame.metadata.focal_length_mm,
        "aperture_f": frame.metadata.aperture_f,
        "exposure_time_s": frame.metadata.exposure_time_s,
        "iso": frame.metadata.iso,
        "ev_100": frame.metadata.ev_100,
        "shape": list(frame.linear_rgb.shape),
        "warnings": frame.warnings,
    }
    if path and path.exists():
        rec["sha256_16"] = sha256_file(path)[:16]
    return rec
