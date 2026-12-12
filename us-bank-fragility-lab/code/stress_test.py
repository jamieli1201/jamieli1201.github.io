"""
stress_test.py — Latest-quarter Mark-to-Market unrealized loss & uninsured deposit-flight
counterfactual stress simulator across all active U.S. FDIC-insured banks.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

LOG = logging.getLogger("stress_test")


def calibrate_bank_securities_duration(panel: pd.DataFrame, latest_df: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate each active bank's effective securities portfolio duration empirically from
    actual mark-to-market securities price changes during the 2021Q4–2023Q1 tightening shock
    (~ +2.72 pp jump in 5Y Treasury yield), falling back to the cross-sectional median
    empirical duration (~3.8 years) for institutions formed after 2021Q4 or lacking 2021Q4 data.
    """
    p_21 = panel[panel["quarter_str"] == "2021Q4"][["CERT", "SC", "SCMV", "y5y", "y10y"]].set_index("CERT")
    p_23 = panel[panel["quarter_str"] == "2023Q1"][["CERT", "SC", "SCMV", "SCHA", "SCHF", "SCAA", "SCAF", "y5y", "y10y"]].set_index("CERT")
    common = p_21.index.intersection(p_23.index)

    # Observed unrealized mark-to-market ratio in 2023Q1 vs 2021Q4
    dy5 = float(p_23["y5y"].median() - p_21["y5y"].median())
    dy5 = dy5 if abs(dy5) > 0.5 else 2.5

    sub23 = p_23.loc[common]
    sub21 = p_21.loc[common]
    book23 = sub23["SCHA"].fillna(0.0) + sub23["SCAA"].fillna(0.0)
    mv23 = sub23["SCHF"].fillna(0.0) + sub23["SCAF"].fillna(0.0)
    unreal_pct_23 = np.where(book23 > 1000.0, (mv23 - book23) / book23, np.nan)

    book21 = sub21["SC"]
    mv21 = sub21["SCMV"].fillna(sub21["SC"])
    unreal_pct_21 = np.where(book21 > 1000.0, (mv21 - book21) / book21, 0.0)

    # Implied effective duration D = -(dP/P) / dy (in years, clipped to [0.5, 9.0])
    implied_dur = pd.Series(-(unreal_pct_23 - unreal_pct_21) / (dy5 / 100.0), index=common)
    implied_dur = implied_dur.where(implied_dur.between(0.5, 9.0))
    med_dur = float(implied_dur.median()) if implied_dur.notna().any() else 3.8
    LOG.info("Calibrated empirical bank securities duration: median=%.2f yrs (n=%d banks).",
             med_dur, int(implied_dur.notna().sum()))

    out = latest_df.copy()
    out["est_sec_duration"] = out["CERT"].map(implied_dur).fillna(med_dur).round(2)
    out["median_calibrated_duration"] = med_dur
    return out


def evaluate_counterfactual_grid(banks: pd.DataFrame) -> dict[str, Any]:
    """
    Evaluate a structured grid of parallel rate shocks (bps) and uninsured deposit runoff rates
    across all active U.S. banks in the latest quarter, returning summary tables and key metrics.
    """
    df = banks.copy()
    assets_tot_b = float(df["ASSET"].sum() / 1e6)
    n_banks = len(df)

    # Baseline (0 bps shock, actual latest Call Report balance sheet)
    eq_k = df["EQ"].fillna(0.0).values
    htm_unr = df["htm_unreal_k"].fillna(0.0).values
    afs_unr = df["afs_unreal_k"].fillna(0.0).values
    tot_unr = df["total_unreal_k"].fillna(0.0).values
    assets_k = df["ASSET"].values
    rbct1_k = df["RBCT1"].fillna(df["EQ"]).fillna(0.0).values
    sc_mv_k = df["SCMV"].fillna(df["SC"]).fillna(0.0).values
    pledged_k = df["SCPLEDGE"].fillna(0.0).clip(lower=0.0).values
    chbal_k = df["CHBAL"].fillna(0.0).values
    unins_k = df["DEPUNINS"].fillna(0.0).values
    dur = df["est_sec_duration"].fillna(3.8).values

    # Baseline MTM Tier 1 leverage and HTM-adjusted equity ratio
    base_mtm_t1_lev = 100.0 * (rbct1_k + tot_unr) / assets_k
    base_htm_adj_eq = 100.0 * (eq_k + htm_unr) / assets_k

    # Baseline scenarios for table & hero KPIs
    scenarios = [
        ("Baseline (Current 2026Q3, 0 bps)", 0, 0.25, 0.05),
        ("Moderate Tightening (+100 bps, 25% run)", 100, 0.25, 0.05),
        ("Severe Rate Shock (+200 bps, 50% run)", 200, 0.50, 0.10),
        ("Extreme Tail Shock (+200 bps, 75% run)", 200, 0.75, 0.15),
        ("Rate Cut Relief (-150 bps, 25% run)", -150, 0.25, 0.05),
    ]

    scen_rows = []
    for label, dr_bps, runoff, haircut in scenarios:
        dr = dr_bps / 10_000.0
        # Incremental MTM change on securities: -duration * dr * MV_securities
        d_sec_mv = -dur * dr * sc_mv_k
        stressed_sc_mv = np.maximum(sc_mv_k + d_sec_mv, 0.0)
        stressed_unencumb = np.maximum(stressed_sc_mv - pledged_k, 0.0)
        # Capital impact: starting from MTM Tier 1 capital (RBC1AAJ already excludes AOCI for opt-out banks,
        # so total_unreal + incremental d_sec_mv gives true MTM capital buffer)
        stressed_t1_lev = 100.0 * (rbct1_k + tot_unr + d_sec_mv) / assets_k

        # Liquidity coverage against uninsured runoff
        liq_avail = chbal_k + (1.0 - haircut) * stressed_unencumb
        run_need = runoff * unins_k
        liq_shortfall_mask = (unins_k > 0) & (liq_avail < run_need)
        cap_under5_mask = stressed_t1_lev < 5.0
        dual_fragile_mask = liq_shortfall_mask & cap_under5_mask

        scen_rows.append({
            "scenario": label,
            "dr_bps": dr_bps,
            "runoff_pct": int(runoff * 100),
            "haircut_pct": int(haircut * 100),
            "n_cap_below_5pct": int(cap_under5_mask.sum()),
            "assets_cap_below_5pct_b": round(float(assets_k[cap_under5_mask].sum() / 1e6), 1),
            "n_liq_shortfall": int(liq_shortfall_mask.sum()),
            "assets_liq_shortfall_b": round(float(assets_k[liq_shortfall_mask].sum() / 1e6), 1),
            "n_dual_fragile": int(dual_fragile_mask.sum()),
            "assets_dual_fragile_b": round(float(assets_k[dual_fragile_mask].sum() / 1e6), 1),
            "agg_unrealized_loss_b": round(float((tot_unr + d_sec_mv).sum() / 1e6), 1),
        })

    # Also build heatmap grid: dr_bps in [-150, -100, -50, 0, +50, +100, +150, +200] x runoff in [15, 25, 40, 50, 75]
    heatmap = []
    for dr_bps in (-150, -100, -50, 0, 50, 100, 150, 200):
        dr = dr_bps / 10_000.0
        d_sec_mv = -dur * dr * sc_mv_k
        stressed_sc_mv = np.maximum(sc_mv_k + d_sec_mv, 0.0)
        stressed_unencumb = np.maximum(stressed_sc_mv - pledged_k, 0.0)
        stressed_t1_lev = 100.0 * (rbct1_k + tot_unr + d_sec_mv) / assets_k
        cap_under5 = stressed_t1_lev < 5.0
        for run_pct in (15, 25, 40, 50, 75):
            runoff = run_pct / 100.0
            liq_avail = chbal_k + 0.90 * stressed_unencumb
            liq_fail = (unins_k > 0) & (liq_avail < runoff * unins_k)
            dual = cap_under5 & liq_fail
            heatmap.append({
                "dr_bps": dr_bps,
                "runoff_pct": run_pct,
                "n_cap_below_5pct": int(cap_under5.sum()),
                "n_liq_shortfall": int(liq_fail.sum()),
                "n_dual_fragile": int(dual.sum()),
                "assets_liq_shortfall_b": round(float(assets_k[liq_fail].sum() / 1e6), 1),
            })

    return {
        "n_active_banks": int(n_banks),
        "total_assets_b": round(assets_tot_b, 1),
        "total_assets_t": round(assets_tot_b / 1000.0, 2),
        "total_deposits_t": round(float(df["DEP"].sum() / 1e9), 2),
        "total_uninsured_t": round(float(unins_k.sum() / 1e9), 2),
        "agg_htm_unreal_b": round(float(htm_unr.sum() / 1e6), 1),
        "agg_afs_unreal_b": round(float(afs_unr.sum() / 1e6), 1),
        "agg_total_unreal_b": round(float(tot_unr.sum() / 1e6), 1),
        "n_base_mtm_t1_below_5": int((base_mtm_t1_lev < 5.0).sum()),
        "assets_base_mtm_t1_below_5_b": round(float(assets_k[base_mtm_t1_lev < 5.0].sum() / 1e6), 1),
        "n_base_htm_adj_eq_below_5": int((base_htm_adj_eq < 5.0).sum()),
        "scenarios": scen_rows,
        "heatmap": heatmap,
    }


def run_stress_test(panel: pd.DataFrame, latest_scored: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    banks = calibrate_bank_securities_duration(panel, latest_scored)
    summary = evaluate_counterfactual_grid(banks)
    return summary, banks
