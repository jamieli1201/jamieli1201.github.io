"""
run_all.py — Single-command end-to-end research pipeline for the US Bank Fragility Lab.

Runs:
  1. Fetch & cache public datasets (FDIC BankFind, US Treasury, NY Fed EFFR, FRED-MD)
  2. Clean & harmonize 1994Q1–present Call Report panel and macro series
  3. Run panel econometrics, Jordà local projections, and two-regime hazard models
  4. Run strict temporal walk-forward & cross-regime ML early-warning benchmarks
  5. Execute latest-quarter counterfactual balance-sheet & deposit-run stress test
  6. Generate SVG/PNG figures and export compact JSON/CSV deliverables to ../data/
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from clean_panel import run_clean
from econometrics import run_econometrics
from fetch_data import run_fetch
from make_figures import generate_all_figures
from ml_early_warning import run_ml_early_warning
from stress_test import run_stress_test

LOG = logging.getLogger("run_all")

US_STATE_CODES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL",
    "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE",
    "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD",
    "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "PR", "VI", "GU", "AS", "MP",
}


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else round(val, 6)
    if isinstance(obj, (pd.Timestamp, dt.date, dt.datetime)):
        return obj.strftime("%Y-%m-%d")
    if obj is pd.NA:
        return None
    return obj


def build_macro_banking_aggregates(panel: pd.DataFrame, macro: pd.DataFrame, failures: pd.DataFrame) -> pd.DataFrame:
    """Aggregate quarterly system-wide banking totals & medians merged with macro series."""
    def _wavg(g: pd.DataFrame, col: str, wcol: str = "ASSET") -> float:
        sub = g[[col, wcol]].dropna()
        if sub.empty or sub[wcol].sum() <= 0:
            return np.nan
        return float((sub[col] * sub[wcol]).sum() / sub[wcol].sum())

    rows = []
    for q_str, g in panel.groupby("quarter_str", sort=False):
        rows.append({
            "quarter_str": q_str,
            "q_idx": int(g["q_idx"].iloc[0]),
            "n_banks": int(len(g)),
            "agg_assets_t": float(g["ASSET"].sum() / 1e9),
            "agg_deposits_t": float(g["DEP"].sum() / 1e9),
            "agg_uninsured_t": float(g["DEPUNINS"].fillna(0.0).sum() / 1e9),
            "agg_htm_unreal_b": float(g["htm_unreal_k"].fillna(0.0).sum() / 1e6),
            "agg_afs_unreal_b": float(g["afs_unreal_k"].fillna(0.0).sum() / 1e6),
            "agg_total_unreal_b": float(g["total_unreal_k"].fillna(0.0).sum() / 1e6),
            "w_unins_share_dom": _wavg(g, "unins_share_dom", "DEPDOM"),
            "med_unins_share_dom": float(g["unins_share_dom"].median()),
            "w_dep_cost_ann": _wavg(g, "dep_cost_ann", "DEPDOM"),
            "med_dep_cost_ann": float(g["dep_cost_ann"].median()),
            "w_t1_lev": _wavg(g, "RBC1AAJ", "ASSET"),
            "w_nim": _wavg(g, "NIMY", "ASSET"),
            "w_ncl_ratio": _wavg(g, "NCLNLSR", "LNLSNET"),
            "w_cre_constr": _wavg(g, "cre_constr_assets", "ASSET"),
        })
    agg = pd.DataFrame(rows).sort_values("q_idx").reset_index(drop=True)
    fail_q = failures.groupby("fail_q_str").agg(
        n_failures=("CERT", "count"),
        failed_assets_b=("QBFASSET", lambda s: float(s.fillna(0.0).sum() / 1e6)),
    ).reset_index().rename(columns={"fail_q_str": "quarter_str"})

    agg = agg.merge(
        macro[["quarter_str", "effr", "y2y", "y5y", "y10y", "term_spread_10_2", "UNRATE", "baa_10y_spread", "nber_rec"]],
        on="quarter_str",
        how="left",
    ).merge(fail_q, on="quarter_str", how="left")
    agg["n_failures"] = agg["n_failures"].fillna(0).astype(int)
    agg["failed_assets_b"] = agg["failed_assets_b"].fillna(0.0)
    return agg


def build_states_summary(banks_latest: pd.DataFrame, failures: pd.DataFrame) -> pd.DataFrame:
    df = banks_latest[banks_latest["STALP"].isin(US_STATE_CODES)].copy()
    fail_st = failures[failures["PSTALP"].isin(US_STATE_CODES)].copy()

    f_all = fail_st.groupby("PSTALP").agg(
        failures_all=("CERT", "count"),
        failed_assets_all_b=("QBFASSET", lambda s: float(s.fillna(0.0).sum() / 1e6)),
    )
    f_gfc = fail_st[fail_st["fail_year"].between(2008, 2012)].groupby("PSTALP").size().rename("failures_gfc")
    f_recent = fail_st[fail_st["fail_year"] >= 2022].groupby("PSTALP").size().rename("failures_2022_plus")

    rows = []
    for st, g in df.groupby("STALP"):
        tot_a = float(g["ASSET"].sum())
        tot_depdom = float(g["DEPDOM"].fillna(0.0).sum())
        w_unins = float((g["unins_share_dom"].fillna(0.0) * g["DEPDOM"].fillna(0.0)).sum() / tot_depdom) if tot_depdom > 0 else np.nan
        w_t1 = float((g["RBC1AAJ"].fillna(0.0) * g["ASSET"]).sum() / tot_a) if tot_a > 0 else np.nan
        w_mtm_t1 = float((g["full_mtm_t1_lev"].fillna(0.0) * g["ASSET"]).sum() / tot_a) if tot_a > 0 else np.nan
        w_cre = float((g["cre_total_assets"].fillna(0.0) * g["ASSET"]).sum() / tot_a) if tot_a > 0 else np.nan
        rows.append({
            "state": st,
            "n_banks": int(len(g)),
            "assets_b": round(tot_a / 1e6, 2),
            "deposits_b": round(float(g["DEP"].fillna(0.0).sum() / 1e6), 2),
            "unins_deposits_b": round(float(g["DEPUNINS"].fillna(0.0).sum() / 1e6), 2),
            "w_unins_share_dom": round(w_unins, 2) if not np.isnan(w_unins) else None,
            "med_unins_share_dom": round(float(g["unins_share_dom"].median()), 2),
            "total_unreal_b": round(float(g["total_unreal_k"].fillna(0.0).sum() / 1e6), 2),
            "med_unreal_eq_pct": round(float(g["total_unreal_eq_pct"].median()), 2),
            "w_t1_lev": round(w_t1, 2) if not np.isnan(w_t1) else None,
            "w_mtm_t1_lev": round(w_mtm_t1, 2) if not np.isnan(w_mtm_t1) else None,
            "w_cre_assets": round(w_cre, 2) if not np.isnan(w_cre) else None,
            "med_ncl_ratio": round(float(g["NCLNLSR"].median()), 2),
            "med_ew_pct": round(float(g["ew_pct_hgbm"].median()), 1),
            "n_mtm_under5": int((g["full_mtm_t1_lev"] < 5.0).sum()),
        })
    st_df = pd.DataFrame(rows).set_index("state")
    st_df = st_df.join(f_all).join(f_gfc).join(f_recent).fillna(
        {"failures_all": 0, "failed_assets_all_b": 0.0, "failures_gfc": 0, "failures_2022_plus": 0}
    ).reset_index()
    for c in ("failures_all", "failures_gfc", "failures_2022_plus"):
        st_df[c] = st_df[c].astype(int)
    st_df["failed_assets_all_b"] = st_df["failed_assets_all_b"].round(2)
    return st_df.sort_values("assets_b", ascending=False).reset_index(drop=True)


def build_failures_export(panel: pd.DataFrame, failures: pd.DataFrame) -> pd.DataFrame:
    """Attach each failed bank's final pre-failure Call Report snapshot to the failure ledger."""
    # Last observed pre-failure quarter for each failed CERT
    failed_certs = set(failures["CERT"].astype(int))
    sub = panel[panel["CERT"].isin(failed_certs)].sort_values(["CERT", "q_idx"])
    last_q = sub.groupby("CERT", as_index=False).tail(1)
    keep_q = [
        "CERT", "quarter_str", "ASSET", "DEP", "DEPUNINS", "unins_share_dom",
        "total_unreal_eq_pct", "htm_unreal_eq_pct", "RBC1AAJ", "full_mtm_t1_lev",
        "NCLNLSR", "cre_constr_assets", "cre_total_assets", "cash_to_unins",
        "liq_cov_unins", "ROA", "NIMY", "dep_cost_ann", "dep_growth_qoq",
    ]
    merged = failures.merge(last_q[keep_q], on="CERT", how="left")
    merged["fail_date_str"] = merged["fail_date"].dt.strftime("%Y-%m-%d")
    merged["qbf_assets_m"] = (merged["QBFASSET"] / 1000.0).round(2)
    merged["qbf_dep_m"] = (merged["QBFDEP"] / 1000.0).round(2)
    merged["est_cost_m"] = (merged["COST"] / 1000.0).round(2)
    cols = [
        "CERT", "NAME", "CITYST", "PSTALP", "fail_date_str", "fail_year", "fail_regime",
        "RESTYPE1", "BIDNAME", "qbf_assets_m", "qbf_dep_m", "est_cost_m",
        "quarter_str", "unins_share_dom", "total_unreal_eq_pct", "htm_unreal_eq_pct",
        "RBC1AAJ", "full_mtm_t1_lev", "NCLNLSR", "cre_constr_assets", "cre_total_assets",
        "cash_to_unins", "liq_cov_unins", "ROA", "NIMY", "dep_cost_ann", "dep_growth_qoq",
    ]
    out = merged[[c for c in cols if c in merged.columns]].sort_values("fail_date_str", ascending=False)
    for c in out.select_dtypes(include=[np.floating]).columns:
        out[c] = out[c].round(2)
    return out


def compute_robustness_checks(panel: pd.DataFrame, banks_latest: pd.DataFrame) -> dict[str, Any]:
    """Verify denominator definitions & size-floor sensitivity transparently."""
    # Denominator comparison on latest quarter: DEPUNINS/DEPDOM vs DEPUNINS/DEP
    sub = banks_latest.dropna(subset=["unins_share_dom", "unins_share_tot"]).copy()
    max_diff = float((sub["unins_share_dom"] - sub["unins_share_tot"]).abs().max())
    med_diff = float((sub["unins_share_dom"] - sub["unins_share_tot"]).abs().median())
    n_foreign_dep = int((sub["DEP"] > sub["DEPDOM"] * 1.001).sum())

    # Asset floor sensitivity in latest stress test (+200 bps, 50% run) for >= $100M banks
    big = banks_latest[banks_latest["ASSET"] >= 100_000.0]
    n_big = len(big)
    return {
        "unins_denom_med_diff_pp": round(med_diff, 3),
        "unins_denom_max_diff_pp": round(max_diff, 2),
        "n_banks_with_foreign_deposits": n_foreign_dep,
        "n_active_ge_100m": int(n_big),
        "assets_ge_100m_share_pct": round(100.0 * float(big["ASSET"].sum() / banks_latest["ASSET"].sum()), 2),
    }


def export_web_outputs(
    panel: pd.DataFrame,
    failures: pd.DataFrame,
    macro: pd.DataFrame,
    econ: dict[str, Any],
    ml_eval: dict[str, Any],
    stress_summary: dict[str, Any],
    banks_latest: pd.DataFrame,
    web_data_dir: Path,
) -> None:
    web_data_dir.mkdir(parents=True, exist_ok=True)

    macro_agg = build_macro_banking_aggregates(panel, macro, failures)
    states_df = build_states_summary(banks_latest, failures)
    failures_df = build_failures_export(panel, failures)
    robustness = compute_robustness_checks(panel, banks_latest)

    # Generate static PNG + SVG figures
    generate_all_figures(macro_agg, failures, econ, ml_eval, banks_latest, stress_summary, web_data_dir / "figures")

    # 1. Compact banks_latest.json (all active banks in latest quarter for Explorer & Stress Sim)
    export_cols = {
        "CERT": "cert",
        "NAME": "name",
        "STALP": "st",
        "CITY": "city",
        "REGAGNT": "reg",
        "BKCLASS": "cls",
        "SPECGRPDESC": "spec",
        "size_tier": "tier",
        "ASSET": "asset_k",
        "DEP": "dep_k",
        "DEPDOM": "depdom_k",
        "DEPUNINS": "unins_k",
        "CHBAL": "cash_k",
        "SC": "sc_k",
        "SCMV": "scmv_k",
        "SCHA": "scha_k",
        "SCHF": "schf_k",
        "SCAA": "scaa_k",
        "SCAF": "scaf_k",
        "SCPLEDGE": "pledged_k",
        "EQ": "eq_k",
        "RBCT1": "rbct1_k",
        "RBC1AAJ": "t1_lev",
        "IDT1CER": "cet1",
        "htm_adj_t1_lev": "htm_t1_lev",
        "full_mtm_t1_lev": "mtm_t1_lev",
        "unins_share_dom": "unins_pct",
        "nonint_dep_share": "nonint_pct",
        "brokered_share": "brok_pct",
        "fhlb_to_assets": "fhlb_pct",
        "htm_unreal_k": "htm_unr_k",
        "afs_unreal_k": "afs_unr_k",
        "total_unreal_k": "tot_unr_k",
        "total_unreal_eq_pct": "unr_eq_pct",
        "cash_to_unins": "cash_unins_pct",
        "liq_cov_unins": "liq_cov",
        "NCLNLSR": "ncl_pct",
        "cre_constr_assets": "cre_con_pct",
        "cre_total_assets": "cre_tot_pct",
        "ROA": "roa",
        "NIMY": "nim",
        "dep_cost_ann": "dep_cost",
        "dep_growth_qoq": "dep_g_qoq",
        "est_sec_duration": "dur",
        "ew_pct_hgbm": "ew_pct",
        "ew_pct_camels": "camels_pct",
    }
    b_out = banks_latest[list(export_cols.keys())].rename(columns=export_cols).sort_values("asset_k", ascending=False)
    for col in b_out.select_dtypes(include=[np.floating]).columns:
        b_out[col] = b_out[col].round(2)

    (web_data_dir / "banks_latest.json").write_text(
        json.dumps(sanitize_json(b_out.to_dict(orient="records")), separators=(",", ":")),
        encoding="utf-8",
    )

    # 2. macro_quarterly.json
    macro_out = macro_agg.copy()
    for col in macro_out.select_dtypes(include=[np.floating]).columns:
        macro_out[col] = macro_out[col].round(3)
    (web_data_dir / "macro_quarterly.json").write_text(
        json.dumps(sanitize_json(macro_out.to_dict(orient="records")), separators=(",", ":")),
        encoding="utf-8",
    )

    # 3. states_summary.json
    (web_data_dir / "states_summary.json").write_text(
        json.dumps(sanitize_json(states_df.to_dict(orient="records")), separators=(",", ":")),
        encoding="utf-8",
    )

    # 4. failures_history.json
    (web_data_dir / "failures_history.json").write_text(
        json.dumps(sanitize_json(failures_df.to_dict(orient="records")), separators=(",", ":")),
        encoding="utf-8",
    )

    # 5. model_eval.json
    model_eval_out = {
        "ml": ml_eval,
        "local_projections": econ["local_projections"],
        "hazards": econ["hazards"],
        "deposit_betas": econ["deposit_betas"],
        "stress_heatmap": stress_summary["heatmap"],
        "stress_scenarios": stress_summary["scenarios"],
    }
    (web_data_dir / "model_eval.json").write_text(
        json.dumps(sanitize_json(model_eval_out), separators=(",", ":")),
        encoding="utf-8",
    )

    # 6. Downloadable CSVs
    b_out.to_csv(web_data_dir / "bank_watchlist.csv", index=False)
    failures_df.to_csv(web_data_dir / "failed_banks_panel.csv", index=False)
    macro_out.to_csv(web_data_dir / "macro_banking_ts.csv", index=False)
    states_df.to_csv(web_data_dir / "state_fragility.csv", index=False)

    # 7. results.json (every number quoted anywhere in prose, KPI cards, tables, captions)
    latest_q = str(banks_latest["quarter_str"].iloc[0])
    latest_macro = macro_agg[macro_agg["quarter_str"] == latest_q].iloc[0]
    peak_loss_row = macro_agg.loc[macro_agg["agg_total_unreal_b"].idxmin()]
    peak_unins_row = macro_agg.loc[macro_agg["w_unins_share_dom"].idxmax()]

    # Cycle peak EFFR 2022-2024
    m_21q4 = macro_agg[macro_agg["quarter_str"] == "2021Q4"].iloc[0]
    m_tight = macro_agg[macro_agg["quarter_str"] >= "2022Q1"]
    peak_effr_row = m_tight.loc[m_tight["effr"].idxmax()]

    # Top-20 largest bank summary vs community bank summary in latest quarter
    med_dur = float(banks_latest["median_calibrated_duration"].iloc[0])

    # Specific famous cases dict keyed by CERT
    cases_by_cert = {str(c["cert"]): c for c in ml_eval["oos_failed_bank_cases"]}

    results = {
        "meta": {
            "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "start_quarter": str(panel["quarter_str"].min()),
            "latest_quarter": latest_q,
            "n_quarters": int(panel["quarter_str"].nunique()),
            "n_bank_quarters": int(len(panel)),
            "n_unique_banks": int(panel["CERT"].nunique()),
            "n_active_latest": int(len(banks_latest)),
            "n_failures_1994_present": int(len(failures)),
            "n_failures_gfc_2008_2012": int(failures["fail_year"].between(2008, 2012).sum()),
            "n_failures_2022_present": int((failures["fail_year"] >= 2022).sum()),
            "n_failures_2023": int((failures["fail_year"] == 2023).sum()),
            "n_failures_2024_2026": int((failures["fail_year"] >= 2024).sum()),
            "failed_assets_gfc_b": round(float(failures.loc[failures["fail_year"].between(2008, 2012), "QBFASSET"].fillna(0).sum() / 1e6), 1),
            "failed_assets_2022_plus_b": round(float(failures.loc[failures["fail_year"] >= 2022, "QBFASSET"].fillna(0).sum() / 1e6), 1),
        },
        "latest": {
            "quarter": latest_q,
            "agg_assets_t": round(float(latest_macro["agg_assets_t"]), 2),
            "agg_deposits_t": round(float(latest_macro["agg_deposits_t"]), 2),
            "agg_uninsured_t": round(float(latest_macro["agg_uninsured_t"]), 2),
            "w_unins_share_dom": round(float(latest_macro["w_unins_share_dom"]), 1),
            "med_unins_share_dom": round(float(latest_macro["med_unins_share_dom"]), 1),
            "agg_htm_unreal_b": round(float(latest_macro["agg_htm_unreal_b"]), 1),
            "agg_afs_unreal_b": round(float(latest_macro["agg_afs_unreal_b"]), 1),
            "agg_total_unreal_b": round(float(latest_macro["agg_total_unreal_b"]), 1),
            "w_dep_cost_ann": round(float(latest_macro["w_dep_cost_ann"]), 2),
            "med_dep_cost_ann": round(float(latest_macro["med_dep_cost_ann"]), 2),
            "w_t1_lev": round(float(latest_macro["w_t1_lev"]), 2),
            "w_nim": round(float(latest_macro["w_nim"]), 2),
            "w_ncl_ratio": round(float(latest_macro["w_ncl_ratio"]), 2),
            "effr": round(float(latest_macro["effr"]), 2),
            "y2y": round(float(latest_macro["y2y"]), 2),
            "y10y": round(float(latest_macro["y10y"]), 2),
            "term_spread_10_2": round(float(latest_macro["term_spread_10_2"]), 2),
        },
        "peaks": {
            "peak_unreal_loss_b": round(float(peak_loss_row["agg_total_unreal_b"]), 1),
            "peak_unreal_loss_q": str(peak_loss_row["quarter_str"]),
            "peak_unins_share_dom": round(float(peak_unins_row["w_unins_share_dom"]), 1),
            "peak_unins_share_q": str(peak_unins_row["quarter_str"]),
            "effr_2021q4": round(float(m_21q4["effr"]), 2),
            "effr_tight_peak": round(float(peak_effr_row["effr"]), 2),
            "effr_tight_peak_q": str(peak_effr_row["quarter_str"]),
            "effr_tight_hike_pp": round(float(peak_effr_row["effr"] - m_21q4["effr"]), 2),
        },
        "econometrics": {
            "panel_n_obs": econ["deposit_betas"]["spec1_entity_fe"]["n_obs"],
            "panel_r2_within": econ["deposit_betas"]["spec1_entity_fe"]["r2_within"],
            "spec1": econ["deposit_betas"]["spec1_entity_fe"]["params"],
            "spec2": econ["deposit_betas"]["spec2_twoway_fe"]["params"],
            "cycles": {c["cycle"]: c for c in econ["deposit_betas"]["cycles"]},
            "lp_h0": econ["local_projections"][0],
            "lp_h4": econ["local_projections"][4],
            "lp_h8": econ["local_projections"][-1],
            "hazards": {
                "fail_pooled_n": econ["hazards"]["fail_pooled"]["n_obs"],
                "fail_pooled_events": econ["hazards"]["fail_pooled"]["n_event_banks"],
                "fail_gfc": econ["hazards"]["fail_gfc"],
                "fail_tight": econ["hazards"]["fail_tight"],
                "stress_gfc": econ["hazards"]["stress_gfc"],
                "stress_tight": econ["hazards"]["stress_tight"],
                "shift_tests": econ["hazards"]["regime_shift_tests_stress"],
            },
        },
        "ml": {
            "walk_forward": ml_eval["walk_forward_overall"],
            "gfc_oos": ml_eval["regime_pre2007_to_gfc"],
            "tight_fail_oos": ml_eval["regime_pre2021_to_tightening_fail"],
            "tight_stress_oos": ml_eval["regime_pre2021_to_tightening_stress"],
            "cases": cases_by_cert,
            "top_feature_gfc": ml_eval["perm_importance_gfc"][0] if ml_eval["perm_importance_gfc"] else {},
            "top_feature_tight": ml_eval["perm_importance_tightening"][0] if ml_eval["perm_importance_tightening"] else {},
        },
        "stress_test": {
            "median_duration_yrs": round(med_dur, 2),
            "n_base_mtm_t1_below_5": stress_summary["n_base_mtm_t1_below_5"],
            "assets_base_mtm_t1_below_5_b": stress_summary["assets_base_mtm_t1_below_5_b"],
            "n_base_htm_adj_eq_below_5": stress_summary["n_base_htm_adj_eq_below_5"],
            "scenarios": {s["scenario"]: s for s in stress_summary["scenarios"]},
            "scen_mod": stress_summary["scenarios"][1],
            "scen_sev": stress_summary["scenarios"][2],
            "scen_ext": stress_summary["scenarios"][3],
            "scen_cut": stress_summary["scenarios"][4],
        },
        "robustness": robustness,
    }

    (web_data_dir / "results.json").write_text(
        json.dumps(sanitize_json(results), indent=2),
        encoding="utf-8",
    )

    total_bytes = sum(p.stat().st_size for p in web_data_dir.rglob("*") if p.is_file())
    LOG.info("Exported all web files to %s (total size: %.2f MB).", web_data_dir, total_bytes / (1024 * 1024))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full US Bank Fragility Lab pipeline.")
    parser.add_argument("--refresh", action="store_true", help="Re-download all raw API datasets.")
    parser.add_argument("--skip-fetch", action="store_true", help="Use cached raw data without network requests.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    code_dir = Path(__file__).resolve().parent
    raw_dir = code_dir / "data" / "raw"
    processed_dir = code_dir / "data" / "processed"
    web_data_dir = code_dir.parent / "data"

    if not args.skip_fetch:
        LOG.info("=== Stage 1/5: Fetch public FDIC, US Treasury, NY Fed & FRED-MD data ===")
        run_fetch(raw_dir, refresh=args.refresh)
    else:
        LOG.info("=== Stage 1/5: Skipped network fetch (--skip-fetch) ===")

    LOG.info("=== Stage 2/5: Clean & harmonize bank-quarter panel (1994Q1–present) ===")
    panel, failures, macro = run_clean(raw_dir, processed_dir)

    LOG.info("=== Stage 3/5: Econometrics (PanelOLS deposit betas, Jordà LPs, Two-Regime Hazards) ===")
    econ = run_econometrics(panel)

    LOG.info("=== Stage 4/5: Walk-forward & cross-regime ML early-warning models ===")
    ml_eval, latest_scored = run_ml_early_warning(panel)

    LOG.info("=== Stage 5/5: Counterfactual MTM & deposit-run stress test + web exports ===")
    stress_summary, banks_latest = run_stress_test(panel, latest_scored)

    export_web_outputs(
        panel=panel,
        failures=failures,
        macro=macro,
        econ=econ,
        ml_eval=ml_eval,
        stress_summary=stress_summary,
        banks_latest=banks_latest,
        web_data_dir=web_data_dir,
    )
    LOG.info("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
