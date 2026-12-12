# Cantus & Lattice — Computational Musicology Pipeline

Reproducible Python pipeline for **Cantus & Lattice** (`harmonic-geometry-lab`), analyzing five centuries of Western harmony and voice-leading across two complementary public corpora:

1. **When in Rome** (`https://github.com/MarkGotham/When-in-Rome`, CC BY-SA 4.0 + source licenses): human-expert Roman-numeral functional harmony analyses (`analysis.txt` RomanText files) and paired CC0/public-domain `.mxl` scores.
2. **music21 Public-Domain Score Corpus** (`https://github.com/cuthbertLab/music21`, BSD-3-Clause / public-domain scores): polyphonic scores from Medieval Trecento and Palestrina through Monteverdi, J.S. Bach, Haydn, Mozart, Beethoven, Schumann, Chopin, and Joplin.

---

## Requirements

- **Python 3.11+** (tested on Python 3.15 macOS arm64; compatible with Python 3.11–3.15 on Windows & macOS)
- ~200 MB free disk space (`data/raw/` caches the ~35 MB `when-in-rome.zip` archive)
- Internet access on the first run to download `When-in-Rome` (subsequent runs reuse the cached archive unless `--force-download` is passed)

---

## Setup & Execution

### macOS / Linux (`zsh` / `bash`)

```bash
cd harmonic-geometry-lab/code
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python run_all.py
```

### Windows (PowerShell — CPU or NVIDIA RTX 4070 Ti)

```powershell
cd harmonic-geometry-lab\code
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python run_all.py
```

#### Optional GPU Acceleration (Windows NVIDIA RTX 4070 Ti)

`train_models.py` automatically detects if `torch` with CUDA (or Apple MPS) is available for training the neural-network MLP models and falls back seamlessly to `scikit-learn` `MLPClassifier` on CPU when `torch` is not installed. To enable CUDA GPU acceleration on Windows before running `run_all.py`:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu124
python run_all.py
```

---

## CLI Options

- `python run_all.py` — Runs the full end-to-end pipeline (`fetch_data` → `parse_corpus` → `analyze_theory` → `train_models` → `export_web`) using cached raw downloads if already present.
- `python run_all.py --force-download` — Re-downloads `when-in-rome.zip` from GitHub.
- `python run_all.py --skip-parse` — Reuses `data/processed/` parsed tables and reruns analysis, modeling, and web/figure exports.

---

## Pipeline Modules

| File | Role |
| :--- | :--- |
| `config.py` | Shared paths, verified composer metadata, era mappings, canonical Roman-numeral parser, and figure palette. |
| `fetch_data.py` | Downloads & caches `when-in-rome.zip`, computes SHA-256 checksum, inventories `music21` core corpus. |
| `parse_corpus.py` | Parallel parser (`ProcessPoolExecutor`) extracting harmonic progressions (`When-in-Rome`), polyphonic voice-leading slices (`music21` + `.mxl`), and curated public-domain playable excerpts. |
| `analyze_theory.py` | Computes era/composer aggregates, bootstrap 95% CIs, Kruskal-Wallis tests, tonal function transition matrices, and directed `networkx` chord-network topology. |
| `train_models.py` | Trains & evaluates Next-Chord Sequence Models (Uniform/Unigram baselines, Bigram, Interpolated Trigram, Logistic Regression, MLP) and Work-Grouped Composer/Era Attribution models (`StratifiedGroupKFold`), exporting browser inference weights. |
| `export_web.py` | Exports `data/results.json`, compact lazy-loaded `data/web_*.json`, cleaned CSV/JSON datasets in `data/datasets/`, `data/data_dictionary.json`, and publication SVG/PNG figures in `data/figures/`. |
| `run_all.py` | Single entrypoint orchestrating all stages and running schema checks on web exports. |
