"""Safe card offload with SHA-256 verification, dual destinations, template renaming, resume, and manifest re-verification."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from lsl.hardware import CancelToken, check_disk_space
from lsl.raw_io import ALL_IMAGE_EXTENSIONS, read_metadata

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mxf", ".mts", ".m2ts", ".avi"}
SIDECAR_EXTENSIONS = {".xml", ".xmp", ".srt", ".lrf", ".thm"}
OFFLOAD_EXTENSIONS = ALL_IMAGE_EXTENSIONS | VIDEO_EXTENSIONS | SIDECAR_EXTENSIONS

_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_token(s: str | None, fallback: str) -> str:
    if not s:
        return fallback
    cleaned = _SAFE_RE.sub("_", s.strip()).strip("_")
    return cleaned or fallback


def sha256_file(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _copy_and_verify_single(src: Path, dst: Path, expected_sha: str | None = None) -> tuple[str, int]:
    """Stream-copy src -> tmp file in dst.parent, fsync, re-read verify SHA-256, and atomically rename."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.name}.lsl_part")
    h_src = hashlib.sha256()
    total = 0
    try:
        with open(src, "rb") as f_in, open(tmp_dst, "wb") as f_out:
            while True:
                buf = f_in.read(1024 * 1024)
                if not buf:
                    break
                h_src.update(buf)
                f_out.write(buf)
                total += len(buf)
            f_out.flush()
            os.fsync(f_out.fileno())
        src_digest = h_src.hexdigest()
        if expected_sha and src_digest != expected_sha:
            raise OSError(f"Source file changed during read ({src}): {src_digest} != {expected_sha}")
        dst_digest = sha256_file(tmp_dst)
        if dst_digest != src_digest:
            raise OSError(f"Checksum mismatch after copy to {dst}: src={src_digest}, dst={dst_digest}")
        os.replace(tmp_dst, dst)
        return src_digest, total
    except Exception:
        if tmp_dst.exists():
            tmp_dst.unlink(missing_ok=True)
        raise


def _render_rel_dest(src: Path, template: str) -> tuple[str, list[str]]:
    warnings: list[str] = []
    dt = _dt.datetime.fromtimestamp(src.stat().st_mtime)
    model_tok = "Camera"
    if src.suffix.lower() in ALL_IMAGE_EXTENSIONS:
        try:
            meta = read_metadata(src)
            warnings.extend(meta.warnings)
            model_tok = _sanitize_token(meta.model, "Camera")
            if meta.captured_at:
                try:
                    dt = _dt.datetime.fromisoformat(meta.captured_at)
                except ValueError:
                    pass
        except Exception as exc:
            warnings.append(f"Metadata probe skipped for {src.name}: {exc}")
    rel = template.format(
        YYYY=f"{dt.year:04d}",
        MM=f"{dt.month:02d}",
        DD=f"{dt.day:02d}",
        YYYYMMDD=f"{dt.year:04d}{dt.month:02d}{dt.day:02d}",
        HHMMSS=f"{dt.hour:02d}{dt.minute:02d}{dt.second:02d}",
        model=model_tok,
        stem=_sanitize_token(src.stem, "file"),
        orig_name=src.stem,
        ext=src.suffix,
    )
    return rel, warnings


@dataclass
class OffloadEntry:
    rel_source: str
    rel_dest: str
    size: int
    mtime: float
    sha256: str
    status: str  # verified, failed
    warnings: list[str]


def _resolve_conflict(dest: Path, src_sha: str, policy: str) -> tuple[Path, str]:
    """Handle existing file at destination safely without clobbering differing contents."""
    if not dest.exists():
        return dest, "copy"
    existing_sha = sha256_file(dest)
    if existing_sha == src_sha:
        return dest, "already_verified"
    if policy == "skip":
        return dest, "conflict_skipped"
    # Default safe behavior: append short hash suffix so nothing is overwritten
    idx = 1
    while True:
        cand = dest.with_name(f"{dest.stem}_{src_sha[:6]}_{idx}{dest.suffix}")
        if not cand.exists():
            return cand, "renamed_conflict"
        if sha256_file(cand) == src_sha:
            return cand, "already_verified"
        idx += 1


def safe_offload(
    source_dir: Path,
    dest_primary: Path,
    dest_secondary: Path | None = None,
    *,
    template: str = "{YYYY}/{MM}/{DD}/{YYYYMMDD}_{HHMMSS}_{model}_{stem}{ext}",
    include_all_files: bool = False,
    resume: bool = True,
    conflict_policy: str = "rename",
    dry_run: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> dict[str, Any]:
    """Safely offload media from card to 1-2 destinations with SHA-256 verification and resumable manifest."""
    src_root = Path(source_dir)
    if not src_root.is_dir():
        raise FileNotFoundError(f"Source card directory does not exist: {src_root}")
    p_root = Path(dest_primary)
    s_root = Path(dest_secondary) if dest_secondary else None

    files = sorted(
        f for f in src_root.rglob("*")
        if f.is_file() and not f.name.startswith(".") and (include_all_files or f.suffix.lower() in OFFLOAD_EXTENSIONS)
    )
    total_bytes = sum(f.stat().st_size for f in files)
    if not dry_run:
        check_disk_space(p_root, total_bytes)
        if s_root is not None:
            check_disk_space(s_root, total_bytes)

    manifest_path = p_root / "lsl_offload_manifest.json"
    prior_map: dict[str, dict[str, Any]] = {}
    if resume and manifest_path.exists():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in old.get("entries", []):
                if item.get("status") == "verified":
                    prior_map[item["rel_source"]] = item
        except Exception:
            pass

    entries: list[OffloadEntry] = []
    copied_count = 0
    resumed_count = 0
    bytes_copied = 0
    n_files = max(1, len(files))

    for idx, src in enumerate(files):
        if cancel_token:
            cancel_token.raise_if_cancelled()
        rel_src = str(src.relative_to(src_root))
        st = src.stat()

        # Resume check: verify existing entry still matches source size/mtime and dest exists with matching sha
        prior = prior_map.get(rel_src)
        if prior and prior.get("size") == st.st_size and abs(prior.get("mtime", 0.0) - st.st_mtime) < 1e-3:
            dst1 = p_root / prior["rel_dest"]
            dst2 = (s_root / prior["rel_dest"]) if s_root else None
            ok1 = dst1.exists() and sha256_file(dst1) == prior["sha256"]
            ok2 = True if dst2 is None else (dst2.exists() and sha256_file(dst2) == prior["sha256"])
            if ok1 and ok2:
                entries.append(OffloadEntry(
                    rel_source=rel_src,
                    rel_dest=prior["rel_dest"],
                    size=st.st_size,
                    mtime=st.st_mtime,
                    sha256=prior["sha256"],
                    status="verified",
                    warnings=prior.get("warnings", []),
                ))
                resumed_count += 1
                if progress_cb:
                    progress_cb((idx + 1) / n_files * 100.0, f"Verified resumed {rel_src}")
                continue

        rel_dest, warn = _render_rel_dest(src, template)
        src_sha = sha256_file(src)
        if dry_run:
            entries.append(OffloadEntry(rel_src, rel_dest, st.st_size, st.st_mtime, src_sha, "dry_run", warn))
            continue

        dst1, action1 = _resolve_conflict(p_root / rel_dest, src_sha, conflict_policy)
        final_rel = str(dst1.relative_to(p_root))
        if action1 in ("copy", "renamed_conflict"):
            _copy_and_verify_single(src, dst1, expected_sha=src_sha)
            copied_count += 1
            bytes_copied += st.st_size
        elif action1 == "conflict_skipped":
            warn.append(f"Skipped primary destination conflict at {dst1}")

        if s_root is not None:
            dst2, action2 = _resolve_conflict(s_root / final_rel, src_sha, conflict_policy)
            if action2 in ("copy", "renamed_conflict"):
                _copy_and_verify_single(src, dst2, expected_sha=src_sha)

        entries.append(OffloadEntry(
            rel_source=rel_src,
            rel_dest=final_rel,
            size=st.st_size,
            mtime=st.st_mtime,
            sha256=src_sha,
            status="verified" if action1 != "conflict_skipped" else "skipped",
            warnings=warn,
        ))

        if progress_cb:
            progress_cb((idx + 1) / n_files * 100.0, f"Copied & verified {src.name}")

    manifest = {
        "schema": "lsl.offload.manifest.v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_dir": str(src_root),
        "dest_primary": str(p_root),
        "dest_secondary": str(s_root) if s_root else None,
        "total_files": len(entries),
        "total_bytes": total_bytes,
        "copied_count": copied_count,
        "resumed_count": resumed_count,
        "bytes_copied": bytes_copied,
        "entries": [asdict(e) for e in entries],
    }

    if not dry_run:
        p_root.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if s_root is not None:
            s_root.mkdir(parents=True, exist_ok=True)
            (s_root / "lsl_offload_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest


def verify_manifest(manifest_path: Path, root_override: Path | None = None) -> dict[str, Any]:
    """Re-verify every file listed in an offload manifest against its recorded SHA-256."""
    mp = Path(manifest_path)
    data = json.loads(mp.read_text(encoding="utf-8"))
    base = Path(root_override) if root_override else mp.parent
    ok = 0
    missing: list[str] = []
    mismatches: list[dict[str, str]] = []
    for entry in data.get("entries", []):
        if entry.get("status") not in ("verified",):
            continue
        fp = base / entry["rel_dest"]
        if not fp.exists():
            missing.append(entry["rel_dest"])
            continue
        actual = sha256_file(fp)
        if actual != entry["sha256"]:
            mismatches.append({"file": entry["rel_dest"], "expected": entry["sha256"], "actual": actual})
        else:
            ok += 1
    return {
        "manifest": str(mp),
        "verified_root": str(base),
        "ok": ok,
        "missing": missing,
        "mismatches": mismatches,
        "passed": len(missing) == 0 and len(mismatches) == 0,
    }
