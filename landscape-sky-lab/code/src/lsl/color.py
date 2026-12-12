"""Scene-referred linear color transforms, ICC profile generation, and 16-bit TIFF / 32-bit EXR output."""

from __future__ import annotations

import datetime as _dt
import io
import json
import struct
from pathlib import Path
from typing import Any

import imagecodecs
import numpy as np
import tifffile
from PIL import ImageCms

SUPPORTED_COLOR_SPACES = ("sRGB", "AdobeRGB", "ProPhotoRGB")

# D65 <-> D50 Bradford chromatic adaptation matrix
_MA_BRADFORD = np.array([
    [0.8951000, 0.2664000, -0.1614000],
    [-0.7502000, 1.7135000, 0.0367000],
    [0.0389000, -0.0685000, 1.0296000],
], dtype=np.float64)
_D65_XYZ = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
_D50_XYZ = np.array([0.96422, 1.00000, 0.82521], dtype=np.float64)


def _bradford_adapt(src_white: np.ndarray, dst_white: np.ndarray) -> np.ndarray:
    src_cone = _MA_BRADFORD @ src_white
    dst_cone = _MA_BRADFORD @ dst_white
    diag = np.diag(dst_cone / src_cone)
    return np.linalg.inv(_MA_BRADFORD) @ diag @ _MA_BRADFORD


_D65_TO_D50 = _bradford_adapt(_D65_XYZ, _D50_XYZ)
_D50_TO_D65 = _bradford_adapt(_D50_XYZ, _D65_XYZ)

# Exact sRGB <-> XYZ (D65)
_SRGB_TO_XYZ_D65 = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)
_XYZ_D65_TO_SRGB = np.linalg.inv(_SRGB_TO_XYZ_D65)

# Exact Adobe RGB (1998) <-> XYZ (D65)
_ADOBE_TO_XYZ_D65 = np.array([
    [0.5767309, 0.1855540, 0.1881852],
    [0.2973769, 0.6273491, 0.0752741],
    [0.0270343, 0.0706872, 0.9911085],
], dtype=np.float64)
_XYZ_D65_TO_ADOBE = np.linalg.inv(_ADOBE_TO_XYZ_D65)

# Exact ProPhoto RGB (ROMM RGB) <-> XYZ (D50 native)
_PROPHOTO_TO_XYZ_D50 = np.array([
    [0.7976749, 0.1351917, 0.0313534],
    [0.2880402, 0.7118741, 0.0000857],
    [0.0000000, 0.0000000, 0.8252100],
], dtype=np.float64)
_XYZ_D50_TO_PROPHOTO = np.linalg.inv(_PROPHOTO_TO_XYZ_D50)

_LINEAR_SRGB_TO_TARGET = {
    "sRGB": np.eye(3, dtype=np.float32),
    "AdobeRGB": (_XYZ_D65_TO_ADOBE @ _SRGB_TO_XYZ_D65).astype(np.float32),
    "ProPhotoRGB": (_XYZ_D50_TO_PROPHOTO @ _D65_TO_D50 @ _SRGB_TO_XYZ_D65).astype(np.float32),
}

_TARGET_TO_LINEAR_SRGB = {
    k: np.linalg.inv(m.astype(np.float64)).astype(np.float32)
    for k, m in _LINEAR_SRGB_TO_TARGET.items()
}


def srgb_eotf(x: np.ndarray) -> np.ndarray:
    """Display-referred sRGB [0,1] -> linear scene light."""
    a = np.asarray(x, dtype=np.float32)
    neg = a < 0.0
    pos = np.abs(a)
    lin = np.where(pos <= 0.04045, pos / 12.92, ((pos + 0.055) / 1.055) ** 2.4)
    return np.where(neg, -lin, lin).astype(np.float32)


def srgb_oetf(x: np.ndarray) -> np.ndarray:
    """Linear light -> display-referred sRGB [0,1]."""
    a = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * np.power(a, 1.0 / 2.4) - 0.055).astype(np.float32)


def adobe_oetf(x: np.ndarray) -> np.ndarray:
    a = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    return np.power(a, 256.0 / 563.0).astype(np.float32)


def adobe_eotf(x: np.ndarray) -> np.ndarray:
    a = np.clip(np.asarray(x, dtype=np.float32), 0.0, None)
    return np.power(a, 563.0 / 256.0).astype(np.float32)


def prophoto_oetf(x: np.ndarray) -> np.ndarray:
    a = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    et = 1.0 / 512.0
    return np.where(a < et, 16.0 * a, np.power(a, 1.0 / 1.8)).astype(np.float32)


def prophoto_eotf(x: np.ndarray) -> np.ndarray:
    a = np.clip(np.asarray(x, dtype=np.float32), 0.0, None)
    et = 16.0 / 512.0
    return np.where(a < et, a / 16.0, np.power(a, 1.8)).astype(np.float32)


def convert_linear_color_space(rgb: np.ndarray, src: str, dst: str) -> np.ndarray:
    """Convert linear float32 RGB array between sRGB, AdobeRGB, and ProPhotoRGB primaries."""
    if src == dst:
        return np.asarray(rgb, dtype=np.float32)
    if src not in _TARGET_TO_LINEAR_SRGB or dst not in _LINEAR_SRGB_TO_TARGET:
        raise ValueError(f"Unsupported color space conversion: {src} -> {dst}")
    mat = _LINEAR_SRGB_TO_TARGET[dst] @ _TARGET_TO_LINEAR_SRGB[src]
    shape = rgb.shape
    flat = np.asarray(rgb, dtype=np.float32).reshape(-1, 3)
    out = flat @ mat.T
    return out.reshape(shape).astype(np.float32)


def linear_srgb_to_encoded(rgb_linear_srgb: np.ndarray, color_space: str) -> np.ndarray:
    """Convert linear sRGB float32 [0,1] into target color space encoded [0,1] float32."""
    if color_space not in SUPPORTED_COLOR_SPACES:
        raise ValueError(f"Unsupported color_space '{color_space}'. Choose from {SUPPORTED_COLOR_SPACES}.")
    lin = convert_linear_color_space(rgb_linear_srgb, "sRGB", color_space)
    if color_space == "sRGB":
        return srgb_oetf(lin)
    if color_space == "AdobeRGB":
        return adobe_oetf(lin)
    return prophoto_oetf(lin)


def _s15fixed16(val: float) -> int:
    return int(round(val * 65536.0))


def _pad4(b: bytes) -> bytes:
    rem = len(b) % 4
    return b if rem == 0 else b + b"\x00" * (4 - rem)


def _icc_xyz_tag(xyz: np.ndarray) -> bytes:
    return b"XYZ " + b"\x00\x00\x00\x00" + struct.pack(">iii", _s15fixed16(xyz[0]), _s15fixed16(xyz[1]), _s15fixed16(xyz[2]))


def _icc_curv_gamma(gamma: float) -> bytes:
    u8_8 = int(round(gamma * 256.0))
    return b"curv" + b"\x00\x00\x00\x00" + struct.pack(">IH", 1, u8_8) + b"\x00\x00"


def _icc_curv_lut(table: np.ndarray) -> bytes:
    n = len(table)
    vals = np.clip(np.round(table * 65535.0), 0, 65535).astype(">u2").tobytes()
    return _pad4(b"curv" + b"\x00\x00\x00\x00" + struct.pack(">I", n) + vals)


def _icc_desc_tag(text: str) -> bytes:
    asc = text.encode("ascii", "replace") + b"\x00"
    body = struct.pack(">I", len(asc)) + asc + struct.pack(">II", 0, 0) + b"\x00" * 67
    return _pad4(b"desc" + b"\x00\x00\x00\x00" + body)


def _icc_text_tag(text: str) -> bytes:
    asc = text.encode("ascii", "replace") + b"\x00"
    return _pad4(b"text" + b"\x00\x00\x00\x00" + asc)


def build_icc_profile(color_space: str, linear_trc: bool = False) -> bytes:
    """Build an ICC v2 RGB Matrix/TRC profile for sRGB, AdobeRGB, or ProPhotoRGB."""
    if color_space == "sRGB" and not linear_trc:
        return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()

    if color_space == "sRGB":
        pcs_mat = _D65_TO_D50 @ _SRGB_TO_XYZ_D65
        desc = "Linear sRGB (LSL)"
        trc = _icc_curv_gamma(1.0)
    elif color_space == "AdobeRGB":
        pcs_mat = _D65_TO_D50 @ _ADOBE_TO_XYZ_D65
        desc = "Linear Adobe RGB (LSL)" if linear_trc else "Adobe RGB (1998) (LSL)"
        trc = _icc_curv_gamma(1.0 if linear_trc else 563.0 / 256.0)
    elif color_space == "ProPhotoRGB":
        pcs_mat = _PROPHOTO_TO_XYZ_D50
        desc = "Linear ProPhoto RGB (LSL)" if linear_trc else "ProPhoto RGB (ROMM) (LSL)"
        if linear_trc:
            trc = _icc_curv_gamma(1.0)
        else:
            x = np.linspace(0.0, 1.0, 1024, dtype=np.float64)
            y = np.where(x < 16.0 / 512.0, x / 16.0, np.power(x, 1.8))
            trc = _icc_curv_lut(y)
    else:
        raise ValueError(f"Unsupported color_space: {color_space}")

    tags: list[tuple[bytes, bytes]] = [
        (b"desc", _icc_desc_tag(desc)),
        (b"cprt", _icc_text_tag("Landscape & Night-Sky Lab ICC Profile (CC0)")),
        (b"wtpt", _icc_xyz_tag(_D50_XYZ)),
        (b"bkpt", _icc_xyz_tag(np.array([0.0, 0.0, 0.0]))),
        (b"rXYZ", _icc_xyz_tag(pcs_mat[:, 0])),
        (b"gXYZ", _icc_xyz_tag(pcs_mat[:, 1])),
        (b"bXYZ", _icc_xyz_tag(pcs_mat[:, 2])),
        (b"rTRC", trc),
        (b"gTRC", trc),
        (b"bTRC", trc),
    ]

    header_size = 128
    table_size = 4 + 12 * len(tags)
    offset = header_size + table_size
    tag_table = bytearray(struct.pack(">I", len(tags)))
    tag_data = bytearray()
    for sig, payload in tags:
        padded = _pad4(payload)
        tag_table.extend(struct.pack(">4sII", sig, offset, len(payload)))
        tag_data.extend(padded)
        offset += len(padded)

    now = _dt.datetime.now(_dt.timezone.utc)
    total_size = offset
    # Build exact 128-byte ICC header per ICC.1 spec
    hdr = bytearray(128)
    struct.pack_into(">III", hdr, 0, total_size, 0, 0x02400000)
    hdr[12:16] = b"mntr"
    hdr[16:20] = b"RGB "
    hdr[20:24] = b"XYZ "
    struct.pack_into(">HHHHHH", hdr, 24, now.year, now.month, now.day, now.hour, now.minute, now.second)
    hdr[36:40] = b"acsp"
    hdr[40:44] = b"APPL"
    struct.pack_into(">II", hdr, 44, 0, 0)
    hdr[48:52] = b"LSL "
    struct.pack_into(">I", hdr, 64, 0)  # Rendering intent: perceptual
    struct.pack_into(">iii", hdr, 68, _s15fixed16(_D50_XYZ[0]), _s15fixed16(_D50_XYZ[1]), _s15fixed16(_D50_XYZ[2]))
    hdr[80:84] = b"LSL "
    return bytes(hdr) + bytes(tag_table) + bytes(tag_data)


def write_tiff_16(
    path: Path,
    linear_srgb: np.ndarray,
    color_space: str = "sRGB",
    description: str = "",
) -> Path:
    """Write a 16-bit lossless DEFLATE TIFF with embedded ICC profile."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = linear_srgb_to_encoded(linear_srgb, color_space)
    u16 = np.clip(np.round(encoded * 65535.0), 0, 65535).astype(np.uint16)
    icc = build_icc_profile(color_space, linear_trc=False)
    tifffile.imwrite(
        path,
        u16,
        photometric="rgb",
        compression="deflate",
        iccprofile=icc,
        description=description or f"Landscape & Night-Sky Lab 16-bit ({color_space})",
    )
    return path


def write_tiff_32f(
    path: Path,
    linear_srgb: np.ndarray,
    color_space: str = "sRGB",
    description: str = "",
) -> Path:
    """Write a 32-bit float linear scene-referred TIFF with embedded linear ICC profile."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lin = convert_linear_color_space(linear_srgb, "sRGB", color_space).astype(np.float32)
    icc = build_icc_profile(color_space, linear_trc=True)
    tifffile.imwrite(
        path,
        lin,
        photometric="rgb",
        compression="deflate",
        iccprofile=icc,
        description=description or f"Landscape & Night-Sky Lab 32-bit float linear ({color_space})",
    )
    return path


def write_exr_32f(path: Path, linear_srgb: np.ndarray) -> Path:
    """Write a 32-bit float linear scene-referred OpenEXR image."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(linear_srgb, dtype=np.float32)
    data = imagecodecs.exr_encode(arr)
    path.write_bytes(data)
    return path


def write_provenance(output_path: Path, provenance: dict[str, Any]) -> Path:
    """Write reproducible provenance JSON sidecar beside any output image or timeline."""
    prov_path = Path(f"{output_path}.provenance.json")
    prov_path.parent.mkdir(parents=True, exist_ok=True)
    prov_path.write_text(json.dumps(provenance, indent=2, default=str), encoding="utf-8")
    return prov_path
