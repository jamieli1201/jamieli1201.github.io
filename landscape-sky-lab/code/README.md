# Landscape & Night-Sky Lab (`lsl`)

Local-first computational photography, library catalog, travel-footage engine, and offline field planner built for Sony Alpha (`ILCE-7RM6` DNG/TIFF, `ARW` via LibRaw) and DaVinci Resolve Studio workflows on macOS (Apple Silicon) and Windows (CUDA/NVENC).

**Privacy guarantee:** Everything runs locally. Never uploads your photos or footage. Network access is strictly opt-in in the Field Planner (key-free Open-Meteo elevation/forecast/air-quality endpoints, cached offline) or optional local model weights.

---

## Install (macOS & Windows)

### 1. System tools (`ffmpeg` & optional `exiftool`)
- **macOS (Homebrew):**
  ```bash
  brew install ffmpeg exiftool
  ```
- **Windows (winget):**
  ```powershell
  winget install Gyan.FFmpeg
  winget install OliverBetz.ExifTool
  ```

### 2. Python package (`pip`)
Requires Python 3.11+.
```bash
cd code
python -m pip install -e .
```

Optional extras:
- **Multilingual CLIP semantic search (CUDA / Apple MPS / CPU):** `python -m pip install -e ".[ml]"`
- **Local EN/ZH transcription (`faster-whisper`):** `python -m pip install -e ".[video]"`
- **Native HEIF/HEIC decoding (outside macOS `sips`):** `python -m pip install -e ".[heif]"`
- **Test & Astropy validation suite:** `python -m pip install -e ".[dev]"`

### 3. Verify setup
```bash
lsl doctor
```

---

## Sony a7R VI (`ILCE-7RM6`) RAW Support Note

Installed LibRaw (`0.22.2` in `rawpy 0.28.0`) currently lists Sony bodies up through `ILCE-7RM5`. Until LibRaw ships native `ILCE-7RM6` support:
1. Metadata (`Make`, `Model`, exposure, lens, embedded JPEG preview) still reads directly from `.ARW` TIFF/EXIF tags for catalog browsing and sequence grouping.
2. For linear scene-referred Merge Engine work (`focus`, `hdr`, `pano`, `astro`, `trails`, `timelapse`), convert `.ARW` to **Lossless DNG** with **Adobe DNG Converter** or export **16-bit linear TIFF**. Unsupported `.ARW` pixel decodes raise an explicit error explaining what to convert to rather than silently degrading.

---

## Quick CLI Commands

```bash
# Safe dual-destination offload with SHA-256 verification
lsl offload /Volumes/CARD/DCIM /Volumes/SSD_A/Trip /Volumes/SSD_B/Trip
lsl verify /Volumes/SSD_A/Trip/lsl_offload_manifest.json

# Ingest library, detect dust/sequences, dry-run XMP export, and launch Workbench UI
lsl ingest /Volumes/SSD_A/Trip --db catalog.sqlite --csv catalog.csv --xmp-dry-run
lsl search catalog.sqlite "银河雪山"
lsl serve --db catalog.sqlite --port 8765

# Merge Engine (16-bit TIFF + 32-bit float TIFF/OpenEXR + .provenance.json)
lsl merge focus out_focus.tif frame_*.dng --mode pyramid --color-space ProPhotoRGB
lsl merge hdr out_hdr.tif bracket_*.dng --mode hdr --save-exr --save-float-tiff
lsl merge pano out_pano.tif pano_*.dng --projection spherical
lsl merge astro out_astro.tif lights_*.dng --darks dark_*.dng
lsl merge trails out_trails.tif lights_*.dng --mode comet
lsl merge timelapse out_tl_dir tl_*.dng --fps 24 --resolution 4k --stabilize

# Footage Engine -> DaVinci Resolve FCPXML
lsl footage scan /Volumes/SSD_A/Video --out-dir ./footage_cache --selects-fcpxml selects.fcpxml --duration 90
lsl footage transcribe C0001.MP4 --model base --srt C0001.srt
```

---

## Tests & Benchmarks

```bash
pytest
```
See `../docs/benchmarks.html` and `../docs/workflows.html` for full formulas, synthetic ground-truth benchmark results, and Resolve import notes.
