"""Scene-referred RAW/DNG/TIFF/HEIF/JPEG decoding & real EXIF/IFD metadata reader (zero invented camera specs)."""

from __future__ import annotations

import datetime as _dt
import io
import math
import platform
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import imagecodecs
import numpy as np
import rawpy
import tifffile
from PIL import ExifTags, Image

from lsl.color import adobe_eotf, prophoto_eotf, srgb_eotf, convert_linear_color_space

RAW_EXTENSIONS = {".arw", ".dng", ".cr2", ".cr3", ".nef", ".raf", ".orf", ".rw2", ".pef", ".srw"}
TIFF_EXTENSIONS = {".tif", ".tiff"}
EXR_EXTENSIONS = {".exr"}
DISPLAY_EXTENSIONS = {".jpg", ".jpeg", ".png"}
HEIF_EXTENSIONS = {".heif", ".heic", ".hif"}
ALL_IMAGE_EXTENSIONS = RAW_EXTENSIONS | TIFF_EXTENSIONS | EXR_EXTENSIONS | DISPLAY_EXTENSIONS | HEIF_EXTENSIONS


class CorruptedMediaError(ValueError):
    """Raised when an image file is truncated, unreadable, or structurally corrupt."""


class UnsupportedRawError(RuntimeError):
    """Raised when a proprietary RAW file (e.g., newer ILCE-7RM6 ARW) is not supported by installed LibRaw."""


@dataclass
class PhotoMetadata:
    path: str
    file_name: str
    file_size: int
    extension: str
    is_raw: bool
    make: str | None = None
    model: str | None = None
    lens_model: str | None = None
    focal_length_mm: float | None = None
    focal_length_35mm: float | None = None
    aperture_f: float | None = None
    exposure_time_s: float | None = None
    iso: int | None = None
    captured_at: str | None = None
    tz_offset: str | None = None
    captured_epoch_utc: float | None = None
    width: int | None = None
    height: int | None = None
    orientation: int = 1
    ev_100: float | None = None
    bit_depth: int | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DecodedFrame:
    linear_rgb: np.ndarray  # float32 (H, W, 3), linear sRGB primaries
    metadata: PhotoMetadata
    is_scene_referred: bool
    raw_bayer: np.ndarray | None = None
    black_level: float | None = None
    white_level: float | None = None
    warnings: list[str] = field(default_factory=list)


def _ratio_to_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val) if math.isfinite(val) else None
    if hasattr(val, "numerator") and hasattr(val, "denominator"):
        return float(val.numerator) / float(val.denominator) if val.denominator else None
    if isinstance(val, (tuple, list)) and len(val) == 2:
        num, den = val
        return float(num) / float(den) if den else None
    try:
        return float(val)
    except Exception:
        return None


def _clean_str(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, bytes):
        val = val.decode("utf-8", "ignore")
    s = str(val).replace("\x00", "").strip()
    return s if s and s != "----" else None


def _parse_exif_datetime(dt_str: str | None, offset_str: str | None) -> tuple[str | None, str | None, float | None]:
    if not dt_str:
        return None, offset_str, None
    s = dt_str.strip()
    tz = offset_str.strip() if offset_str else None
    parsed: _dt.datetime | None = None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            parsed = _dt.datetime.strptime(s[:19], fmt[:17] if "%f" not in fmt else fmt)
            break
        except ValueError:
            continue
    if parsed is None:
        return s, tz, None

    tz_info: _dt.tzinfo = _dt.timezone.utc
    if tz:
        try:
            sign = -1 if tz.startswith("-") else 1
            clean = tz.lstrip("+-")
            if ":" in clean:
                hh, mm = clean.split(":", 1)
            elif len(clean) == 4:
                hh, mm = clean[:2], clean[2:]
            else:
                hh, mm = clean, "0"
            delta = _dt.timedelta(hours=int(hh), minutes=int(mm)) * sign
            tz_info = _dt.timezone(delta)
        except Exception:
            tz_info = _dt.timezone.utc
    aware = parsed.replace(tzinfo=tz_info)
    return aware.isoformat(), tz, aware.timestamp()


def _compute_ev100(aperture: float | None, shutter: float | None, iso: int | None) -> float | None:
    if not aperture or not shutter or aperture <= 0 or shutter <= 0:
        return None
    iso_val = float(iso) if iso and iso > 0 else 100.0
    try:
        return round(math.log2((aperture * aperture) / shutter) - math.log2(iso_val / 100.0), 4)
    except ValueError:
        return None


def _apply_orientation_arr(arr: np.ndarray, orientation: int) -> np.ndarray:
    if orientation == 2:
        return np.fliplr(arr)
    if orientation == 3:
        return np.rot90(arr, 2)
    if orientation == 4:
        return np.flipud(arr)
    if orientation == 5:
        return np.transpose(arr, (1, 0, 2))
    if orientation == 6:
        return np.rot90(arr, 3)
    if orientation == 7:
        return np.rot90(np.fliplr(arr), 1)
    if orientation == 8:
        return np.rot90(arr, 1)
    return arr


def read_metadata(path: Path) -> PhotoMetadata:
    """Read real EXIF/IFD/image metadata directly from ARW, DNG, TIFF, EXR, JPEG, PNG, or HEIF."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    size = p.stat().st_size
    if size < 16:
        raise CorruptedMediaError(f"File too small ({size} bytes) to be a valid image: {p}")
    ext = p.suffix.lower()
    is_raw = ext in RAW_EXTENSIONS
    meta = PhotoMetadata(
        path=str(p),
        file_name=p.name,
        file_size=size,
        extension=ext,
        is_raw=is_raw,
    )

    if ext in RAW_EXTENSIONS or ext in TIFF_EXTENSIONS:
        try:
            with tifffile.TiffFile(p) as tf:
                if not tf.pages:
                    raise CorruptedMediaError(f"TIFF/RAW container has zero IFD pages: {p}")
                p0 = tf.pages[0]
                tags = p0.tags
                meta.make = _clean_str(tags["Make"].value) if "Make" in tags else None
                meta.model = _clean_str(tags["Model"].value) if "Model" in tags else None
                if "Orientation" in tags:
                    try:
                        meta.orientation = int(tags["Orientation"].value)
                    except Exception:
                        meta.orientation = 1

                # Find largest image dimensions across pages/subifds
                best_area = 0
                for page in tf.pages:
                    h, w = page.shape[:2] if len(page.shape) >= 2 else (0, 0)
                    if h * w > best_area:
                        best_area = h * w
                        meta.height, meta.width = int(h), int(w)
                    for sub in getattr(page, "pages", []) or []:
                        sh, sw = sub.shape[:2] if len(sub.shape) >= 2 else (0, 0)
                        if sh * sw > best_area:
                            best_area = sh * sw
                            meta.height, meta.width = int(sh), int(sw)

                exif = tags["ExifTag"].value if "ExifTag" in tags and isinstance(tags["ExifTag"].value, dict) else {}
                dt_raw = _clean_str(exif.get("DateTimeOriginal") or exif.get("DateTimeDigitized") or (tags["DateTime"].value if "DateTime" in tags else None))
                off_raw = _clean_str(exif.get("OffsetTimeOriginal") or exif.get("OffsetTime"))
                iso_raw, tz_out, epoch = _parse_exif_datetime(dt_raw, off_raw)
                meta.captured_at = iso_raw
                meta.tz_offset = tz_out
                meta.captured_epoch_utc = epoch

                meta.exposure_time_s = _ratio_to_float(exif.get("ExposureTime"))
                meta.aperture_f = _ratio_to_float(exif.get("FNumber"))
                iso_val = exif.get("ISOSpeedRatings") or exif.get("PhotographicSensitivity")
                if isinstance(iso_val, (tuple, list)):
                    iso_val = iso_val[0]
                meta.iso = int(iso_val) if iso_val else None
                meta.focal_length_mm = _ratio_to_float(exif.get("FocalLength"))
                fl35 = exif.get("FocalLengthIn35mmFilm")
                meta.focal_length_35mm = float(fl35) if fl35 else None
                meta.lens_model = _clean_str(exif.get("LensModel"))
                meta.bit_depth = int(p0.bitspersample) if hasattr(p0, "bitspersample") else None
        except tifffile.TiffFileError as exc:
            # Some RAW formats (e.g. CR3 ISOBMFF or Fuji RAF) are not TIFF containers; fall through to rawpy probe
            if ext in TIFF_EXTENSIONS:
                raise CorruptedMediaError(f"Corrupted TIFF file {p.name}: {exc}") from exc
            meta.warnings.append(f"Non-TIFF RAW container ({type(exc).__name__}); probing via rawpy")

        if meta.width is None and is_raw:
            try:
                with rawpy.imread(str(p)) as r:
                    sz = r.sizes
                    meta.width, meta.height = int(sz.width), int(sz.height)
            except Exception:
                pass

    elif ext in EXR_EXTENSIONS:
        try:
            raw_bytes = p.read_bytes()
            info = imagecodecs.exr_info(raw_bytes)
            arr = imagecodecs.exr_decode(raw_bytes)
            meta.height, meta.width = int(arr.shape[0]), int(arr.shape[1])
            meta.bit_depth = 32
            _ = info
        except Exception as exc:
            raise CorruptedMediaError(f"Corrupted OpenEXR file {p.name}: {exc}") from exc

    elif ext in DISPLAY_EXTENSIONS or ext in HEIF_EXTENSIONS:
        im: Image.Image | None = None
        if ext in HEIF_EXTENSIONS:
            try:
                import pillow_heif  # type: ignore

                pillow_heif.register_heif_opener()
                im = Image.open(p)
            except ImportError:
                if platform.system() == "Darwin" and shutil.which("sips"):
                    with tempfile.TemporaryDirectory() as td:
                        tmp_jpg = Path(td) / "probe.jpg"
                        subprocess.run(["sips", "-s", "format", "jpeg", str(p), "--out", str(tmp_jpg)], capture_output=True, check=False)
                        if tmp_jpg.exists():
                            im = Image.open(tmp_jpg)
                            im.load()
                if im is None:
                    meta.warnings.append("HEIF metadata limited without pillow-heif")
        else:
            try:
                im = Image.open(p)
                im.load()
            except Exception as exc:
                raise CorruptedMediaError(f"Corrupted image file {p.name}: {exc}") from exc

        if im is not None:
            meta.width, meta.height = im.size
            meta.bit_depth = 8
            exif_obj = im.getexif()
            named = {ExifTags.TAGS.get(k, k): v for k, v in exif_obj.items()}
            try:
                ifd = exif_obj.get_ifd(0x8769)
                for k, v in ifd.items():
                    named[ExifTags.TAGS.get(k, k)] = v
            except Exception:
                pass
            meta.make = _clean_str(named.get("Make"))
            meta.model = _clean_str(named.get("Model"))
            meta.lens_model = _clean_str(named.get("LensModel"))
            meta.orientation = int(named.get("Orientation") or 1)
            meta.exposure_time_s = _ratio_to_float(named.get("ExposureTime"))
            meta.aperture_f = _ratio_to_float(named.get("FNumber"))
            iso_v = named.get("ISOSpeedRatings") or named.get("PhotographicSensitivity")
            if isinstance(iso_v, (tuple, list)):
                iso_v = iso_v[0]
            meta.iso = int(iso_v) if iso_v else None
            meta.focal_length_mm = _ratio_to_float(named.get("FocalLength"))
            fl35 = named.get("FocalLengthIn35mmFilm")
            meta.focal_length_35mm = float(fl35) if fl35 else None
            dt_raw = _clean_str(named.get("DateTimeOriginal") or named.get("DateTime"))
            off_raw = _clean_str(named.get("OffsetTimeOriginal") or named.get("OffsetTime"))
            meta.captured_at, meta.tz_offset, meta.captured_epoch_utc = _parse_exif_datetime(dt_raw, off_raw)

    if meta.captured_epoch_utc is None:
        # Explicit fallback to filesystem mtime when EXIF timestamp is missing
        mtime = p.stat().st_mtime
        meta.captured_epoch_utc = mtime
        meta.captured_at = _dt.datetime.fromtimestamp(mtime, tz=_dt.timezone.utc).isoformat()
        meta.warnings.append("Missing EXIF DateTimeOriginal; fell back to file mtime (UTC)")

    meta.ev_100 = _compute_ev100(meta.aperture_f, meta.exposure_time_s, meta.iso)
    return meta


def _extract_tiff_jpeg_preview(path: Path) -> Image.Image | None:
    """Extract embedded JPEG preview from ARW/DNG IFDs without needing LibRaw support."""
    try:
        with tifffile.TiffFile(path) as tf:
            best_img: Image.Image | None = None
            best_area = 0
            for page in tf.pages:
                comp_val = getattr(page.compression, "value", page.compression)
                if comp_val in (6, 7):  # OJPEG or JPEG
                    # Read raw JPEG stream from bytecounts/offsets
                    offsets = page.dataoffsets
                    counts = page.databytecounts
                    if offsets and counts:
                        with open(path, "rb") as fh:
                            buf = bytearray()
                            for off, cnt in zip(offsets, counts):
                                fh.seek(off)
                                buf.extend(fh.read(cnt))
                        try:
                            im = Image.open(io.BytesIO(buf))
                            im.load()
                            area = im.size[0] * im.size[1]
                            if area > best_area:
                                best_area = area
                                best_img = im.convert("RGB")
                        except Exception:
                            pass
            return best_img
    except Exception:
        return None


def extract_preview(path: Path, max_dim: int = 1600) -> tuple[Image.Image, list[str]]:
    """Generate a displayable RGB preview image (uses embedded JPEG for speed/new cameras, or decodes)."""
    p = Path(path)
    warnings: list[str] = []
    meta = read_metadata(p)
    ext = p.suffix.lower()

    if ext in RAW_EXTENSIONS:
        embedded = _extract_tiff_jpeg_preview(p)
        if embedded is not None:
            if meta.orientation != 1:
                arr = _apply_orientation_arr(np.asarray(embedded), meta.orientation)
                embedded = Image.fromarray(arr)
            embedded.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            return embedded, warnings
        try:
            with rawpy.imread(str(p)) as raw:
                thumb = raw.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    im = Image.open(io.BytesIO(thumb.data)).convert("RGB")
                    im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                    return im, warnings
        except Exception:
            pass

    decoded = decode_linear(p, half_size=True)
    warnings.extend(decoded.warnings)
    # Apply gentle highlight-preserving sRGB display transform
    disp = np.clip(decoded.linear_rgb, 0.0, None)
    disp = disp / (1.0 + 0.15 * disp)
    srgb = np.where(disp <= 0.0031308, disp * 12.92, 1.055 * np.power(np.clip(disp, 0.0, 1.0), 1.0 / 2.4) - 0.055)
    im = Image.fromarray(np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8))
    im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    return im, warnings


def decode_linear(path: Path, half_size: bool = False) -> DecodedFrame:
    """Decode ARW / DNG / 16-bit TIFF / 32-bit EXR / HEIF / JPEG to linear float32 sRGB."""
    p = Path(path)
    meta = read_metadata(p)
    ext = p.suffix.lower()
    warnings = list(meta.warnings)

    if ext in RAW_EXTENSIONS:
        try:
            with rawpy.imread(str(p)) as raw:
                raw_bayer = np.array(raw.raw_image_visible, copy=True)
                bl_list = list(raw.black_level_per_channel or [0])
                black_level = float(np.mean(bl_list))
                white_level = float(raw.white_level or 16383)
                rgb16 = raw.postprocess(
                    output_bps=16,
                    no_auto_bright=True,
                    gamma=(1, 1),
                    output_color=rawpy.ColorSpace.sRGB,
                    use_camera_wb=True,
                    half_size=half_size,
                    user_flip=None,
                )
                lin = rgb16.astype(np.float32) / 65535.0
                return DecodedFrame(
                    linear_rgb=lin,
                    metadata=meta,
                    is_scene_referred=True,
                    raw_bayer=raw_bayer,
                    black_level=black_level,
                    white_level=white_level,
                    warnings=warnings,
                )
        except Exception as exc:
            cam = f"{meta.make or 'Unknown'} {meta.model or ''}".strip()
            ver = ".".join(str(x) for x in rawpy.libraw_version)
            raise UnsupportedRawError(
                f"Cannot decode RAW sensor data for '{p.name}' (camera: {cam}) with LibRaw {ver}: {exc}. "
                f"Convert {ext.upper()} to Lossless DNG using Adobe DNG Converter or export 16-bit linear TIFF."
            ) from exc

    if ext in TIFF_EXTENSIONS:
        try:
            with tifffile.TiffFile(p) as tf:
                arr = tf.asarray()
                p0 = tf.pages[0]
                icc_bytes = p0.tags["InterColorProfile"].value if "InterColorProfile" in p0.tags else None
                desc = _clean_str(p0.tags["ImageDescription"].value) if "ImageDescription" in p0.tags else ""
        except Exception as exc:
            raise CorruptedMediaError(f"Failed to read TIFF '{p.name}': {exc}") from exc

        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.shape[-1] > 3:
            arr = arr[..., :3]

        is_linear_hint = bool(desc and "linear" in desc.lower())
        if arr.dtype == np.float32 or arr.dtype == np.float64:
            lin = arr.astype(np.float32)
            scene_referred = True
        elif arr.dtype == np.uint16:
            norm = arr.astype(np.float32) / 65535.0
            if is_linear_hint:
                lin = norm
            elif icc_bytes and b"Adobe" in icc_bytes:
                lin = convert_linear_color_space(adobe_eotf(norm), "AdobeRGB", "sRGB")
            elif icc_bytes and (b"ProPhoto" in icc_bytes or b"ROMM" in icc_bytes):
                lin = convert_linear_color_space(prophoto_eotf(norm), "ProPhotoRGB", "sRGB")
            else:
                lin = srgb_eotf(norm)
            scene_referred = True
        else:
            lin = srgb_eotf(arr.astype(np.float32) / 255.0)
            scene_referred = False
            warnings.append("8-bit TIFF input treated as display-referred sRGB and linearized")

        if meta.orientation != 1:
            lin = _apply_orientation_arr(lin, meta.orientation)
        return DecodedFrame(linear_rgb=lin, metadata=meta, is_scene_referred=scene_referred, warnings=warnings)

    if ext in EXR_EXTENSIONS:
        try:
            arr = imagecodecs.exr_decode(p.read_bytes())
        except Exception as exc:
            raise CorruptedMediaError(f"Failed to decode OpenEXR '{p.name}': {exc}") from exc
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.shape[-1] > 3:
            arr = arr[..., :3]
        return DecodedFrame(linear_rgb=arr.astype(np.float32), metadata=meta, is_scene_referred=True, warnings=warnings)

    if ext in HEIF_EXTENSIONS:
        im = None
        try:
            import pillow_heif  # type: ignore

            pillow_heif.register_heif_opener()
            im = Image.open(p).convert("RGB")
        except ImportError:
            if platform.system() == "Darwin" and shutil.which("sips"):
                with tempfile.TemporaryDirectory() as td:
                    tmp_png = Path(td) / "heif.png"
                    subprocess.run(["sips", "-s", "format", "png", str(p), "--out", str(tmp_png)], capture_output=True, check=False)
                    if tmp_png.exists():
                        im = Image.open(tmp_png).convert("RGB")
            if im is None:
                raise UnsupportedRawError(
                    f"Cannot decode HEIF/HEIC '{p.name}': install optional support (`pip install pillow-heif`) or convert to 16-bit TIFF."
                )
        arr = np.asarray(im, dtype=np.float32) / 255.0
        lin = srgb_eotf(_apply_orientation_arr(arr, meta.orientation))
        warnings.append("HEIF input is display-referred; inverse-sRGB linearized")
        return DecodedFrame(linear_rgb=lin, metadata=meta, is_scene_referred=False, warnings=warnings)

    if ext in DISPLAY_EXTENSIONS:
        try:
            im = Image.open(p).convert("RGB")
            arr = np.asarray(im, dtype=np.float32) / 255.0
        except Exception as exc:
            raise CorruptedMediaError(f"Failed to decode image '{p.name}': {exc}") from exc
        lin = srgb_eotf(_apply_orientation_arr(arr, meta.orientation))
        warnings.append(f"{ext.upper()} input is display-referred; inverse-sRGB linearized (not raw linear data)")
        return DecodedFrame(linear_rgb=lin, metadata=meta, is_scene_referred=False, warnings=warnings)

    raise ValueError(f"Unsupported image extension '{ext}' for file '{p.name}'")
