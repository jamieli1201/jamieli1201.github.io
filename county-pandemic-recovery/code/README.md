# Uneven Recovery or Structural Reallocation? Pre-Pandemic High-Contact Exposure and U.S. County Labor Market Recovery (2018–Latest)

An independent empirical economics research project examining how U.S. counties with different pre-pandemic concentrations in high-contact service industries (Hospitality, Arts & Recreation, and Retail) recovered in employment, real wages, and business establishments from 2018 through the latest available quarter of Bureau of Labor Statistics (BLS) Quarterly Census of Employment and Wages (QCEW) data.

## Research Summary

- **Empirical Strategy:** Continuous-treatment dynamic difference-in-differences (event study) across a balanced county-by-quarter panel (`2018 Q1`–latest), absorbing **County × Calendar-Quarter** fixed effects (seasonality + permanent county traits) and **State × Year-Quarter** fixed effects (all state-level COVID policies, UI rules, and macro shocks).
- **Mechanisms & Heterogeneity:** Separates composition-driven wage spikes in 2020 from persistent tightening in 2021–2025+ using a **County × Sector × Quarter** panel across 7 major NAICS sectors, and compares Metro vs. Non-Metro counties (USDA RUCC 2023) and High vs. Low remote-work-capable counties (2019 NAICS 54 share).
- **Interactive Output:** Generates publication-quality static figures (`figures/*.svg`, `figures/*.png`) and JSON datasets powering an interactive static research page (`../index.html`, the page published at jamieli1201.github.io/county-pandemic-recovery/) featuring a county-level U.S. choropleth map, event-study specification switcher, and sector explorer.

## Quick Start

Run the entire pipeline (fetch → clean → analyze → export) with one command after installing dependencies:

```bash
python run_all.py
```

Optional flags:
- `python run_all.py --refresh`: Bypass local `data/raw/` caches and re-download source CSVs (useful when a new QCEW quarter is released).
- `python run_all.py --skip-fetch`: Re-run cleaning, estimation, and export using already-cached files in `data/raw/`.

After the pipeline completes, preview the interactive web page locally from the root of the website repo (one level above this project folder):

```bash
python -m http.server 8000
```

Then open `http://localhost:8000/county-pandemic-recovery/` in your browser.

## Repository Structure

```text
county-pandemic-recovery/
├── README.md
├── requirements.txt
├── run_all.py
├── src/
│   ├── __init__.py
│   ├── config.py        # Paths, industry slices, URLs, state FIPS lookup
│   ├── fetch.py         # Key-free downloads & caching (BLS QCEW, FRED, USDA ERS)
│   ├── clean.py         # Harmonized balanced county & county-sector panels
│   ├── analyze.py       # AbsorbingLS event studies, DiD, triple-diff, robustness
│   └── export.py        # Static SVG/PNG figures + JSON outputs for web page
├── data/
│   ├── raw/             # Cached source CSV downloads
│   └── processed/       # Cleaned Parquet/CSV analysis datasets
├── figures/             # Generated SVG and PNG research figures
└── research/
    └── county-pandemic-recovery/   (in this repo the page sits one level above code/)
        ├── index.html   # Interactive research paper & explorer
        ├── style.css    # CSS-variable-driven responsive light/dark styles
        ├── app.js       # Vanilla JS + D3 v7 map & interactive charts
        └── data/        # Exported results.json, chart_data.json, county_map_data.json
```

## Public Data Sources (No API Keys Required)

1. **BLS Quarterly Census of Employment and Wages (QCEW) Open Data CSV API** (`https://data.bls.gov/cew/data/api/{year}/{qtr}/industry/{code}.csv`): County, state, and national quarterly employment, establishments, and average weekly wages across NAICS sectors (`10`, `72`, `71`, `44_45`, `54`, `62`, `31_33`, `23`).
2. **FRED Consumer Price Index (`CPIAUCSL`)** (`https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL`): Monthly CPI for All Urban Consumers, averaged quarterly and rebased to `2019 Q4 = 100` to deflate wages to real constant dollars.
3. **USDA ERS 2023 Rural-Urban Continuum Codes (RUCC)** (`https://www.ers.usda.gov/webdocs/DataFiles/53225/Ruralurbancontinuumcodes2023.csv`, fallback built into `clean.py`): County metro/non-metro classifications (`1–3` Metro, `4–9` Non-Metro) and 2020 Census population.
4. **BLS QCEW Area Titles** (`https://data.bls.gov/cew/doc/titles/area/area_titles.csv` / `https://www.bls.gov/cew/classifications/areas/area-titles-csv.csv`, with fallback): County and state labels.

## License & Attribution

- Code in this repository is released under the MIT License for personal/educational use.
- Public datasets remain in the public domain or under the terms of their issuing U.S. government agencies (U.S. Bureau of Labor Statistics, Federal Reserve Bank of St. Louis / BEA/BLS, and USDA Economic Research Service).
- Built independently as a personal empirical economics research project with AI coding assistance.
