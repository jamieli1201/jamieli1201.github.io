"""Cross-platform hardware detection (CUDA / Apple MPS / CPU), VideoToolbox/NVENC, and memory budgeting."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ComputeCapabilities:
    os_name: str
    arch: str
    cpu_count: int
    total_ram_gb: float
    torch_installed: bool
    torch_device: str  # "cuda", "mps", or "cpu"
    cuda_name: str | None
    mps_available: bool
    ffmpeg_path: str | None
    ffprobe_path: str | None
    exiftool_path: str | None
    video_hw_encoder: str  # "h264_videotoolbox", "h264_nvenc", or "libx264"
    hevc_hw_encoder: str   # "hevc_videotoolbox", "hevc_nvenc", or "libx265"
    prores_encoder: str    # "prores_videotoolbox" or "prores_ks"

    def to_dict(self) -> dict:
        return asdict(self)


def get_total_ram_bytes() -> int:
    """Return physical RAM in bytes on macOS, Windows, and Linux without requiring psutil."""
    sys_name = platform.system()
    if sys_name == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip()
            return int(out)
        except Exception:
            pass
    elif sys_name == "Linux":
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) * 1024
        except Exception:
            pass
    elif sys_name == "Windows":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys)
        except Exception:
            pass
    return 8 * 1024**3


def _probe_ffmpeg_encoders(ffmpeg_path: str | None) -> set[str]:
    if not ffmpeg_path:
        return set()
    try:
        proc = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        encoders = set()
        for line in proc.stdout.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and len(parts[0]) == 6:
                encoders.add(parts[1])
        return encoders
    except Exception:
        return set()


def detect_compute(prefer_device: str = "auto") -> ComputeCapabilities:
    """Detect OS, GPU acceleration (CUDA/MPS/CPU), RAM, and video hardware encoders."""
    os_name = platform.system()
    arch = platform.machine()
    cpu_count = os.cpu_count() or 4
    total_ram_gb = round(get_total_ram_bytes() / (1024**3), 2)

    torch_installed = False
    torch_device = "cpu"
    cuda_name = None
    mps_available = False

    try:
        import torch  # type: ignore

        torch_installed = True
        cuda_ok = bool(torch.cuda.is_available())
        mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        mps_available = mps_ok
        if cuda_ok:
            cuda_name = torch.cuda.get_device_name(0)
        if prefer_device == "cpu":
            torch_device = "cpu"
        elif prefer_device == "cuda" and cuda_ok:
            torch_device = "cuda"
        elif prefer_device == "mps" and mps_ok:
            torch_device = "mps"
        elif cuda_ok:
            torch_device = "cuda"
        elif mps_ok:
            torch_device = "mps"
    except Exception:
        pass

    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    exiftool_path = shutil.which("exiftool")
    enc = _probe_ffmpeg_encoders(ffmpeg_path)

    if os_name == "Darwin" and "h264_videotoolbox" in enc:
        video_hw = "h264_videotoolbox"
    elif "h264_nvenc" in enc and (cuda_name is not None or os_name == "Windows"):
        video_hw = "h264_nvenc"
    else:
        video_hw = "libx264"

    if os_name == "Darwin" and "hevc_videotoolbox" in enc:
        hevc_hw = "hevc_videotoolbox"
    elif "hevc_nvenc" in enc and (cuda_name is not None or os_name == "Windows"):
        hevc_hw = "hevc_nvenc"
    else:
        hevc_hw = "libx265"

    if os_name == "Darwin" and "prores_videotoolbox" in enc:
        prores_enc = "prores_videotoolbox"
    else:
        prores_enc = "prores_ks"

    return ComputeCapabilities(
        os_name=os_name,
        arch=arch,
        cpu_count=cpu_count,
        total_ram_gb=total_ram_gb,
        torch_installed=torch_installed,
        torch_device=torch_device,
        cuda_name=cuda_name,
        mps_available=mps_available,
        ffmpeg_path=ffmpeg_path,
        ffprobe_path=ffprobe_path,
        exiftool_path=exiftool_path,
        video_hw_encoder=video_hw,
        hevc_hw_encoder=hevc_hw,
        prores_encoder=prores_enc,
    )


def choose_tile_size(
    height: int,
    width: int,
    max_tile: int = 2048,
    min_tile: int = 512,
    ram_budget_gb: float | None = None,
) -> int:
    """Select tile edge length so tiled float32 operations stay bounded in laptop RAM."""
    if ram_budget_gb is None:
        ram_budget_gb = max(4.0, get_total_ram_bytes() / (1024**3) * 0.25)
    # 12 working float32 RGB buffers per tile (~144 bytes/pixel)
    max_pixels = int((ram_budget_gb * 1024**3) / 144)
    side = int(max_pixels**0.5)
    side = max(min_tile, min(max_tile, side))
    # Round down to multiple of 64 for alignment-friendly pyramid tiling
    side = max(min_tile, (side // 64) * 64)
    return min(max(height, width), side) if max(height, width) <= side else side


from lsl.jobs import (  # noqa: E402, F401
    CancelToken,
    JobCancelledError,
    JobRecord,
    JobStore,
    check_disk_space,
    managed_temp_dir,
)

