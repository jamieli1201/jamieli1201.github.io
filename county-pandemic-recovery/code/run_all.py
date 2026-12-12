"""End-to-end empirical pipeline runner: fetch -> clean -> analyze -> export."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

from src.analyze import analyze_all
from src.clean import clean_all
from src.export import export_all
from src.fetch import fetch_all


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch BLS QCEW / FRED / USDA data, run econometric analysis, "
            "and export figures + interactive web JSONs."
        )
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-download raw files instead of reusing data/raw/ caches.",
    )
    parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Skip HTTP downloads and run clean/analyze/export from local cache.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    args = parser.parse_args()
    _setup_logging(verbose=args.verbose)
    logger = logging.getLogger("run_all")

    t0 = time.perf_counter()
    logger.info("Starting empirical pipeline: fetch -> clean -> analyze -> export")

    fetch_info = fetch_all(refresh=args.refresh, skip_fetch=args.skip_fetch)
    quarters: list[tuple[int, int]] = fetch_info["quarters"]  # type: ignore[assignment]
    clean_all(quarters)
    payload = analyze_all()
    results = export_all(payload)

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 72)
    print("PIPELINE SUMMARY — County Pandemic Labor Market Recovery")
    print("=" * 72)
    print(f"Elapsed time               : {elapsed:.1f}s")
    print(
        f"Coverage                   : {results['sample_start_yq']} to "
        f"{results['sample_latest_yq']} ({results['n_quarters']} quarters)"
    )
    print(
        f"Balanced county sample     : {results['n_counties_balanced']} counties "
        f"across {results['n_states']} states+DC ({results['n_panel_obs']} obs)"
    )
    print(
        f"Dropped counties           : {results['n_counties_dropped_ct']} CT boundary change, "
        f"{results['n_counties_dropped_incomplete']} incomplete/suppressed"
    )
    print(f"CPI wage deflation         : {results['cpi_deflated']}")
    print(f"USDA RUCC 2023 matched     : {results['rucc_matched_counties']} counties")
    print(
        f"2019 High-Contact Share    : mean={results['hc_share_mean_pct']}%, "
        f"sd={results['hc_share_sd_pct']}%, median={results['hc_share_p50_pct']}%"
    )
    print("-" * 72)
    print("Headline Event-Study & DiD Estimates (per +10pp High-Contact Share):")
    print(
        f"  Pre-trend Wald p (Emp)   : p = {results['es_emp_pretrend_p']} "
        f"(Wage p = {results['es_wage_pretrend_p']}, Estabs p = {results['es_estab_pretrend_p']})"
    )
    print(
        f"  Emp Acute (2020Q2-21Q1)  : {results['did_emp_acute_coef']} "
        f"(SE {results['did_emp_acute_se']}, p={results['did_emp_acute_p']})"
    )
    print(
        f"  Emp Reopen (2021Q2-22Q4) : {results['did_emp_reopen_coef']} "
        f"(SE {results['did_emp_reopen_se']}, p={results['did_emp_reopen_p']})"
    )
    print(
        f"  Emp Late (2023Q1-Latest) : {results['did_emp_late_coef']} "
        f"(SE {results['did_emp_late_se']}, p={results['did_emp_late_p']})"
    )
    print(
        f"  Wage Acute / Late        : {results['did_wage_acute_coef']} (SE {results['did_wage_acute_se']}) "
        f"/ {results['did_wage_late_coef']} (SE {results['did_wage_late_se']})"
    )
    print(
        f"  Estabs Acute / Late      : {results['did_estab_acute_coef']} (SE {results['did_estab_acute_se']}) "
        f"/ {results['did_estab_late_coef']} (SE {results['did_estab_late_se']})"
    )
    print(
        f"  Metro vs Non-Metro Late  : {results['het_metro_emp_late_coef']} "
        f"vs {results['het_nonmetro_emp_late_coef']}"
    )
    print(
        f"  Within-County Sector Late: Emp {results['td_hc_sector_late_coef']} "
        f"| Real Wage {results['td_hc_sector_wage_late_coef']}"
    )
    print("-" * 72)
    print("Full results.json written to county-pandemic-recovery/data/results.json (one level above code/)")
    print("Copy the JSON below if pasting results back for interpretation:")
    print(json.dumps(results, indent=2))
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
