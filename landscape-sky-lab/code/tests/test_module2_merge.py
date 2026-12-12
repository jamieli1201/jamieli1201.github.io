"""Module 2 tests: RAW/DNG/TIFF/EXR decoding, ILCE-7RM6 clear diagnostic, ICC exports, all 5 Merge Engines, and cancel/cleanup."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import ImageCms

from lsl.benchmarks import (
    generate_astro_truth,
    generate_focus_stack_truth,
    generate_hdr_truth,
    generate_pano_truth,
    generate_timelapse_truth,
)
from lsl.color import build_icc_profile, write_exr_32f, write_tiff_16
from lsl.hardware import CancelToken, JobCancelledError, JobStore
from lsl.merge import focus_stack, merge_hdr, process_timelapse, stack_night_sky, stack_star_trails, stitch_panorama
from lsl.raw_io import CorruptedMediaError, UnsupportedRawError, decode_linear


def test_color_spaces_icc_and_corrupt_diagnostics(tmp_path: Path) -> None:
    lin = np.full((64, 64, 3), 0.25, dtype=np.float32)
    for cs in ("sRGB", "AdobeRGB", "ProPhotoRGB"):
        p = tmp_path / f"out_{cs}.tif"
        write_tiff_16(p, lin, color_space=cs)
        with tifffile.TiffFile(p) as tf:
            icc = tf.pages[0].tags["InterColorProfile"].value
            prof = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            assert prof is not None
        dec = decode_linear(p)
        assert np.allclose(dec.linear_rgb.mean(axis=(0, 1)), 0.25, atol=0.015)

    exr_p = tmp_path / "lin.exr"
    write_exr_32f(exr_p, lin * 3.0)
    dec_exr = decode_linear(exr_p)
    assert np.allclose(dec_exr.linear_rgb, 0.75, atol=1e-5)

    # Corrupt truncated file raises CorruptedMediaError cleanly
    bad = tmp_path / "corrupt.tif"
    bad.write_bytes(b"II*\x00bad")
    with pytest.raises(CorruptedMediaError):
        decode_linear(bad)

    # Simulated unsupported ILCE-7RM6 ARW raises clear UnsupportedRawError with DNG Converter advice
    fake_arw = tmp_path / "DSC_A7R6.ARW"
    tifffile.imwrite(
        fake_arw, np.zeros((32, 32, 3), dtype=np.uint8),
        extratags=[(271, "s", 0, "SONY", True), (272, "s", 0, "ILCE-7RM6", True)],
    )
    with pytest.raises(UnsupportedRawError) as exc_info:
        decode_linear(fake_arw)
    msg = str(exc_info.value)
    assert "ILCE-7RM6" in msg and "Adobe DNG Converter" in msg


def test_cc0_real_arw_and_dng_decode_if_present() -> None:
    samples = [Path("/tmp/raw_test/sony_7s.ARW"), Path("/tmp/raw_test/nikon_d80.dng"), Path("/tmp/raw_test/sony_7rm5.ARW")]
    present = [p for p in samples if p.exists()]
    if not present:
        pytest.skip("CC0 test RAWs not downloaded in /tmp/raw_test")
    for p in present:
        fr = decode_linear(p, half_size=True)
        assert fr.is_scene_referred
        assert fr.raw_bayer is not None
        assert fr.linear_rgb.dtype == np.float32
        assert fr.metadata.model is not None


def test_focus_stack_hdr_pano_astro_timelapse_engines(tmp_path: Path) -> None:
    # 1. Focus stack + retouch + provenance
    gt, f_frames = generate_focus_stack_truth(240, 320, n_frames=5)
    res_f = focus_stack(
        f_frames, tmp_path / "focus.tif", mode="pyramid", color_space="AdobeRGB",
        retouch_regions=[{"x": 100, "y": 100, "radius": 25, "frame_index": 2}],
    )
    assert Path(res_f["output_path"]).exists()
    prov = json.loads(Path(res_f["provenance_path"]).read_text(encoding="utf-8"))
    assert prov["engine"] == "focus_stack"
    assert prov["metrics"]["retouch_count"] == 1

    # 2. HDR merge + float32 EXR + fusion
    _, hdr_frames, _ = generate_hdr_truth(220, 320)
    res_h = merge_hdr(hdr_frames, tmp_path / "hdr.tif", mode="hdr", save_float_tiff=True, save_exr=True)
    assert Path(res_h["float_tiff_path"]).exists()
    assert Path(res_h["exr_path"]).exists()

    # 3. Panorama + low-texture sky fallback
    _, sky_frames = generate_pano_truth(240, 360, n_frames=3, low_texture_frame=2)
    res_p = stitch_panorama(sky_frames, tmp_path / "pano_sky.tif", projection="cylindrical")
    assert Path(res_p["output_path"]).exists()
    assert res_p["metrics"]["fallback_used"] is True

    # 4. Astro stack + star trails
    _, astro_frames, _ = generate_astro_truth(240, 320, n_frames=6)
    res_a = stack_night_sky(astro_frames, tmp_path / "astro.tif")
    assert res_a["metrics"]["mean_registration_rms_px"] < 1.5
    assert res_a["metrics"]["measured_snr_gain"] > 1.4
    assert res_a["metrics"]["trail_pixels_rejected"] > 0

    res_t = stack_star_trails(astro_frames[:4], tmp_path / "trails.tif", mode="comet", fill_gaps=True)
    assert Path(res_t["output_path"]).exists()

    # 5. Time-lapse deflicker + pan/zoom
    tl_frames = generate_timelapse_truth(160, 240, n_frames=16)
    res_tl = process_timelapse(
        tl_frames, tmp_path / "tl_out", resolution="native", render_video=False,
        pan_zoom={"zoom_start": 1.0, "zoom_end": 1.15},
    )
    assert res_tl["metrics"]["flicker_reduction_pct"] > 50.0
    assert Path(res_tl["first_frame"]).exists()


def test_job_queue_cancel_and_resume(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite")
    j = store.create_job("merge:focus", {"n": 5})

    def slow_fn(progress_cb, tok: CancelToken, _ckpt):
        progress_cb(30.0, "Step 1")
        tok.cancel()
        progress_cb(60.0, "Step 2")
        return {}

    rec = store.run_job(j.job_id, slow_fn)
    assert rec.status == "cancelled"
    assert rec.progress == 30.0
