# US Bank Fragility, Rate-Shock Pass-Through & Deposit-Flight Lab — Code Pipeline

This folder contains the complete, reproducible Python 3.11+ pipeline behind the **US Bank Fragility Lab**. One command (`python run_all.py`) downloads public regulatory and macroeconomic data (with local caching), builds the harmonized bank-quarter panel (1994Q1–present), estimates panel econometrics and survival/hazard models, runs walk-forward machine-learning early-warning benchmarks, executes the latest-quarter balance-sheet stress test across all active U.S. banks, generates SVG/PNG figures, and exports all JSON/CSV outputs directly into `../data/` for the static web pages.

---

## Data Sources (Zero API Keys Required)

1. **FDIC BankFind Suite API** (`https://api.fdic.gov/banks/`)
   - `financials`: Quarterly Call Report / RISVIEW balance sheets and income statements (1994Q1 through latest reported quarter).
   - `failures`: Complete FDIC-insured bank failure ledger (1990–present).
   - `institutions`: Active and historical institution directory metadata.
2. **U.S. Department of the Treasury** (`https://home.treasury.gov`)
   - Daily Treasury Par Yield Curve Rates (1993–present; 3M, 2Y, 5Y, 10Y, 30Y).
3. **Federal Reserve Bank of New York** (`https://markets.newyorkfed.org`)
   - Daily Effective Federal Funds Rate (EFFR, 2000–present).
4. **Federal Reserve Bank of St. Louis (FRED-MD)** (`https://www.stlouisfed.org`)
   - Monthly macro series (`FEDFUNDS` pre-2000, `UNRATE`, `BAA`, `AAA`), plus optional single-series `fredgraph.csv` supplements (`FEDFUNDS`, `UNRATE`, `BAA10YM`, `DRTSCILM`).

---

## Setup & Running the Pipeline

Open a terminal inside the `code/` directory (the directory containing `run_all.py`).

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python run_all.py
```

### Windows (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python run_all.py
```

### Windows (Command Prompt / cmd.exe)
```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
python run_all.py
```

### Useful Flags
- `python run_all.py` — Uses cached files in `code/data/raw/` if already present, checks for any new quarters, runs cleaning, econometrics, ML, stress test, figures, and web exports.
- `python run_all.py --refresh` — Re-downloads all raw API/CSV datasets from scratch.
- `python run_all.py --skip-fetch` — Runs cleaning, modeling, and web export strictly from existing `code/data/raw/` cache (works offline after first download).

---

## Pipeline Structure

- `run_all.py` — End-to-end orchestrator writing web outputs to `../data/` and `../data/figures/`.
- `fetch_data.py` — Resilient parallel downloader with retries and atomic gzip caching under `data/raw/`.
- `clean_panel.py` — Builds the harmonized bank-quarter panel (`data/processed/bank_panel.parquet` / `.csv.gz`), links failure horizons (`fail_next_4q`, `stress_next_4q`), computes exact HTM/AFS unrealized securities gains/losses, unencumbered liquid buffers, deposit interest cost, and merges quarterly macro yields/EFFR.
- `econometrics.py` — Two-way fixed-effects deposit-beta pass-through (`linearmodels.PanelOLS`), Jordà-style local projections across 0–8 quarter horizons, and discrete-time failure/stress hazard models comparing the 2008–2012 GFC wave vs. the 2022–2026 monetary tightening wave.
- `ml_early_warning.py` — Strict temporal walk-forward and out-of-sample cross-regime evaluation comparing CAMELS Logistic Regression, Interaction L2-Logit, HistGradientBoostingClassifier, and Random Forest (`scikit-learn`).
- `stress_test.py` — Latest-quarter counterfactual mark-to-market equity and uninsured depositor run-coverage stress test across all active U.S. banks.
- `make_figures.py` — Generates publication-grade static figures in both `.svg` and `.png` under `../data/figures/`.

---

## Output Contract

Running `python run_all.py` writes directly into the site's `data/` folder:
- `../data/results.json` — Every statistical finding, model metric, and summary count quoted across the web pages.
- `../data/banks_latest.json` — Compact latest-quarter snapshot of all active U.S. banks for the interactive explorer and counterfactual stress simulator.
- `../data/macro_quarterly.json`, `../data/states_summary.json`, `../data/failures_history.json`, `../data/model_eval.json` — Structured data powering interactive D3 visualizations.
- `../data/*.csv` — Clean downloadable CSV tables.
- `../data/figures/*.png` and `*.svg` — Static figures.

Notice `code/data/raw/` and `code/data/processed/` hold the full multi-decade panel cache and are listed in `.gitignore` so the static web repository remains small (< 25 MB).
