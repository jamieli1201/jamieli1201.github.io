"""Step 1: Fetch and cache public corpora (When-in-Rome + music21 core inventory)."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import music21
import requests

from config import DATA_PROCESSED_DIR, DATA_RAW_DIR, WHEN_IN_ROME_URL, WHEN_IN_ROME_ZIP, ensure_dirs


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_when_in_rome(force: bool = False) -> Path:
    ensure_dirs()
    if WHEN_IN_ROME_ZIP.exists() and not force and WHEN_IN_ROME_ZIP.stat().st_size > 1_000_000:
        print(f"[fetch] Using cached archive: {WHEN_IN_ROME_ZIP} ({WHEN_IN_ROME_ZIP.stat().st_size / 1e6:.2f} MB)")
        return WHEN_IN_ROME_ZIP

    print(f"[fetch] Downloading When-in-Rome corpus from {WHEN_IN_ROME_URL}...")
    tmp_path = WHEN_IN_ROME_ZIP.with_suffix(".zip.part")
    try:
        resp = requests.get(WHEN_IN_ROME_URL, stream=True, timeout=120)
        resp.raise_for_status()
        with tmp_path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
        tmp_path.replace(WHEN_IN_ROME_ZIP)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download When-in-Rome archive from {WHEN_IN_ROME_URL}: {exc}"
        ) from exc

    print(f"[fetch] Saved {WHEN_IN_ROME_ZIP.stat().st_size / 1e6:.2f} MB to {WHEN_IN_ROME_ZIP}")
    return WHEN_IN_ROME_ZIP


def inventory_music21_corpus() -> list[dict]:
    paths = music21.corpus.getCorePaths()
    rows = []
    for p in paths:
        parts = p.parts
        idx = parts.index("corpus") if "corpus" in parts else 0
        rel = parts[idx + 1 :]
        composer_dir = rel[0] if rel else "unknown"
        rows.append(
            {
                "composer_dir": composer_dir,
                "rel_path": "/".join(rel),
                "suffix": p.suffix.lower(),
            }
        )
    return rows


def run(force_download: bool = False) -> dict:
    ensure_dirs()
    zip_path = fetch_when_in_rome(force=force_download)
    m21_inv = inventory_music21_corpus()

    manifest = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "when_in_rome_url": WHEN_IN_ROME_URL,
        "when_in_rome_zip_bytes": zip_path.stat().st_size,
        "when_in_rome_sha256": sha256_file(zip_path),
        "music21_version": music21.__version__,
        "music21_core_files": len(m21_inv),
    }
    manifest_path = DATA_PROCESSED_DIR / "fetch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[fetch] Manifest saved -> {manifest_path}")
    return manifest


if __name__ == "__main__":
    run()
