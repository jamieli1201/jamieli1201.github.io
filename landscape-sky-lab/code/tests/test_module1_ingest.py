"""Module 1 tests: safe offload, verify, resume, QA analysis (shallow DoF, shake, tilt, dust), sequences, XMP merge, semantic EN/ZH search."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image

from lsl.ingest import LibraryCatalog, SemanticIndex, analyze_image, export_catalog_xmp, merge_xmp_sidecar, safe_offload, verify_manifest
from lsl.raw_io import DecodedFrame, PhotoMetadata, decode_linear


def _write_test_tiff(path: Path, arr_u16: np.ndarray, *, dt: str = "2026:10:01 12:00:00", focal: int = 50, fnum: int = 8, iso: int = 100, exp_den: int = 125) -> None:
    tifffile.imwrite(
        path, arr_u16, photometric="rgb",
        extratags=[
            (271, "s", 0, "SONY", True),
            (272, "s", 0, "ILCE-7RM6", True),
            (306, "s", 0, dt, True),
        ],
    )


def test_offload_verify_resume_and_manifest(tmp_path: Path) -> None:
    card = tmp_path / "card" / "DCIM"
    card.mkdir(parents=True)
    for i in range(3):
        (card / f"DSC000{i}.JPG").write_bytes(b"\xff\xd8\xff\xe0" + bytes([i]) * 2048)

    dst1 = tmp_path / "ssd1"
    dst2 = tmp_path / "ssd2"
    m = safe_offload(card, dst1, dst2)
    assert m["total_files"] == 3
    assert m["copied_count"] == 3
    assert verify_manifest(dst1 / "lsl_offload_manifest.json")["passed"]
    assert verify_manifest(dst2 / "lsl_offload_manifest.json")["passed"]

    # Source must be completely untouched
    assert len(list(card.glob("*"))) == 3

    # Re-run offload -> resumes cleanly without re-copying verified files
    m2 = safe_offload(card, dst1, dst2, resume=True)
    assert m2["resumed_count"] == 3
    assert m2["copied_count"] == 0

    # Simulate bit-rot in dst1 -> verify_manifest catches hash mismatch!
    target = dst1 / m["entries"][0]["rel_dest"]
    data = bytearray(target.read_bytes())
    data[-1] ^= 0xFF
    target.write_bytes(bytes(data))
    ver = verify_manifest(dst1 / "lsl_offload_manifest.json")
    assert not ver["passed"]
    assert len(ver["mismatches"]) == 1


def test_shallow_dof_shake_tilt_and_dust_detection() -> None:
    h, w = 256, 320
    # 1. Shallow DoF: crisp subject block on blurred bokeh background
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = np.full((h, w, 3), 0.35, dtype=np.float32)
    subject = 0.5 + 0.4 * np.sin(xx * 0.9) * np.cos(yy * 0.9)
    mask = ((xx - 160) ** 2 + (yy - 128) ** 2) < 42 ** 2
    img = bg.copy()
    img[mask] = np.stack([subject[mask]] * 3, axis=-1)
    fr_dof = DecodedFrame(img, PhotoMetadata("dof.tif", "dof.tif", 1, ".tif", False, aperture_f=2.8), True)
    ana_dof = analyze_image(fr_dof)
    assert ana_dof.shallow_dof_ratio > 2.0
    assert ana_dof.sharpness_peak_tile > 0.4
    # Out-of-focus blurred version should have much lower peak tile sharpness
    fr_blur = DecodedFrame(cv2.GaussianBlur(img, (0, 0), 4.0), PhotoMetadata("blur.tif", "blur.tif", 1, ".tif", False), True)
    assert ana_dof.sharpness_peak_tile > analyze_image(fr_blur).sharpness_peak_tile * 2.0

    # 2. Directional motion blur (15px horizontal streak)
    sharp_scene = np.clip(0.5 + 0.4 * np.sin(xx * 0.6) * np.cos(yy * 0.6), 0.05, 0.95).astype(np.float32)
    sharp_rgb = np.stack([sharp_scene] * 3, axis=-1)
    ker = np.zeros((1, 17), dtype=np.float32)
    ker[0, :] = 1.0 / 17.0
    shaken = cv2.filter2D(sharp_rgb, -1, ker)
    fr_sharp = DecodedFrame(sharp_rgb, PhotoMetadata("ok.tif", "ok.tif", 1, ".tif", False), True)
    fr_shaken = DecodedFrame(shaken, PhotoMetadata("shake.tif", "shake.tif", 1, ".tif", False), True)
    assert analyze_image(fr_shaken).shake_score > analyze_image(fr_sharp).shake_score

    # 3. Tilted horizon (+4.5 deg line)
    tilted = np.zeros((h, w, 3), dtype=np.float32)
    tilted[yy < (128 + (xx - 160) * np.tan(np.deg2rad(4.5)))] = [0.6, 0.75, 0.9]
    tilted[yy >= (128 + (xx - 160) * np.tan(np.deg2rad(4.5)))] = [0.2, 0.2, 0.18]
    ana_tilt = analyze_image(DecodedFrame(tilted, PhotoMetadata("tilt.tif", "tilt.tif", 1, ".tif", False), True))
    assert ana_tilt.horizon_deg is not None
    assert abs(ana_tilt.horizon_deg - 4.5) < 1.2
    assert ana_tilt.horizon_conf > 0.3

    # 4. Persistent dust blob across 4 distinct bright scenes
    from lsl.ingest.analysis import detect_persistent_dust
    cands = []
    for k in range(4):
        sky = np.full((h, w, 3), 0.75 - 0.05 * k, dtype=np.float32)
        cv2.circle(sky, (210, 88), 4, (0.50 - 0.04 * k, 0.50 - 0.04 * k, 0.50 - 0.04 * k), -1)
        a = analyze_image(DecodedFrame(sky, PhotoMetadata(f"sky_{k}.tif", f"sky_{k}.tif", 1, ".tif", False, aperture_f=11.0), True))
        cands.append((f"id_{k}", 11.0, a.dust_candidates))
    dust = detect_persistent_dust(cands, min_frames=3)
    assert len(dust) >= 1
    assert abs(dust[0]["x_norm"] - 210 / w) < 0.02
    assert abs(dust[0]["y_norm"] - 88 / h) < 0.02


def test_catalog_xmp_safe_merge_and_bilingual_search(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    # Create night starry image + snowy bright mountain image
    starry = np.full((180, 240, 3), 12, dtype=np.uint8)
    for x, y in [(40, 30), (90, 50), (140, 40), (180, 25), (200, 60)]:
        cv2.circle(starry, (x, y), 2, (255, 255, 255), -1)
    Image.fromarray(starry).save(photos / "night_stars.png")

    snow = np.full((180, 240, 3), 210, dtype=np.uint8)
    snow[:70, :, :] = [60, 130, 220]
    Image.fromarray(snow).save(photos / "snow_peak.png")

    # Pre-existing XMP with Lightroom edits that MUST NOT be clobbered
    existing_xmp = """<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/">
    <rdf:Description rdf:about="" crs:Exposure2012="+0.85" crs:Clarity2012="+15"/>
  </rdf:RDF>
</x:xmpmeta>"""
    (photos / "night_stars.xmp").write_text(existing_xmp, encoding="utf-8")

    cat = LibraryCatalog(tmp_path / "cat.sqlite")
    res = cat.ingest_directory(photos)
    assert res["ingested"] == 2
    assets = cat.query_assets()
    star_asset = [a for a in assets if "night_stars" in a["file_name"]][0]
    cat.set_cull_state(star_asset["asset_id"], rating=5, color_label="Green", flag="pick")

    # Dry run default leaves existing XMP untouched
    dry = export_catalog_xmp(cat, dry_run=True)
    assert len(dry) == 1
    assert "xmp:Rating" not in (photos / "night_stars.xmp").read_text(encoding="utf-8")

    # Apply creates backup and preserves crs:Exposure2012
    applied = export_catalog_xmp(cat, dry_run=False)
    assert applied[0]["backup_path"] is not None
    assert Path(applied[0]["backup_path"]).exists()
    merged_text = (photos / "night_stars.xmp").read_text(encoding="utf-8")
    assert 'Exposure2012="+0.85"' in merged_text
    assert 'Rating="5"' in merged_text
    assert 'Label="Green"' in merged_text

    # CSV export
    csv_p = cat.export_csv(tmp_path / "report.csv")
    assert csv_p.exists() and "night_stars.png" in csv_p.read_text(encoding="utf-8")

    # Bilingual semantic search (Chinese & English)
    idx = SemanticIndex()
    idx.index_catalog(cat)
    zh_res = idx.search(cat, "银河星空")
    assert zh_res["results"][0]["file_name"] == "night_stars.png"
    en_res = idx.search(cat, "snow mountain")
    assert en_res["results"][0]["file_name"] == "snow_peak.png"


def test_sequence_detection_and_cli_smoke(tmp_path: Path) -> None:
    from lsl.cli import main as cli_main
    from lsl.ingest.sequences import compute_visual_signature, detect_sequences

    sig = compute_visual_signature(np.full((64, 96, 3), 120, dtype=np.uint8))
    # Synthetic exposure bracket + timelapse sequence
    aeb_items = [
        {
            "asset_id": f"aeb_{k}",
            "meta": {"file_name": f"aeb_{k}.dng", "model": "ILCE-7RM6", "focal_length_mm": 24.0, "ev_100": 10.0 + k * 2.0, "captured_epoch_utc": 1000.0 + k * 1.5},
            "analysis": {"sharpness_peak_tile": 1.2, "shallow_dof_ratio": 1.1, "sharpest_tile_xy": (0.5, 0.5), "shake_score": 0.05, "raw_clip_hi_pct": 0.0, "clipping_source": "raw_bayer", "horizon_deg": 0.1, "horizon_conf": 0.7, "mean_luma": 0.3},
            "sig": sig,
        }
        for k in range(3)
    ]
    tl_items = [
        {
            "asset_id": f"tl_{k}",
            "meta": {"file_name": f"tl_{k}.dng", "model": "ILCE-7RM6", "focal_length_mm": 24.0, "ev_100": 11.0, "captured_epoch_utc": 5000.0 + k * 5.0},
            "analysis": {"sharpness_peak_tile": 1.1, "shallow_dof_ratio": 1.0, "sharpest_tile_xy": (0.5, 0.5), "shake_score": 0.05, "raw_clip_hi_pct": 0.0, "clipping_source": "raw_bayer", "horizon_deg": None, "horizon_conf": 0.0, "mean_luma": 0.35},
            "sig": sig,
        }
        for k in range(5)
    ]
    seqs = detect_sequences(aeb_items + tl_items)
    types = [s.sequence_type for s in seqs]
    assert "exposure_bracket" in types
    assert "timelapse" in types
    assert len(seqs[0].members[0].reason_codes) >= 1

    # CLI doctor smoke test
    assert cli_main(["doctor", "--json"]) == 0

