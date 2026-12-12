"""
make_figures.py — Publication-grade static figures (saved as both .svg and .png)
into ../data/figures/.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ubfl_mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

LOG = logging.getLogger("make_figures")

PALETTE = {
    "navy": "#1e3a8a",
    "blue": "#2563eb",
    "teal": "#0f766e",
    "amber": "#d97706",
    "red": "#dc2626",
    "purple": "#6d28d9",
    "slate": "#475569",
    "light_slate": "#94a3b8",
    "grid": "#e2e8f0",
}


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#e2e8f0",
        "legend.fontsize": 8.8,
        "svg.fonttype": "path",
    })


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig.savefig(fig_dir / f"{stem}.png", dpi=240, bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)
    LOG.info("Generated %s (.png and .svg)", stem)


def plot_fig1_two_regimes(macro_agg: pd.DataFrame, failures: pd.DataFrame, fig_dir: Path) -> None:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.05]})

    q_dates = pd.PeriodIndex(macro_agg["quarter_str"], freq="Q").to_timestamp(how="end")

    # Failure counts per quarter
    fail_q = failures.groupby("fail_q_str").size().rename("fail_cnt")
    merged = macro_agg.set_index("quarter_str").join(fail_q).fillna({"fail_cnt": 0})
    cnts = merged["fail_cnt"].values

    ax1.bar(q_dates, cnts, width=72, color=PALETTE["red"], alpha=0.72, label="Quarterly FDIC Bank Failures (left)")
    ax1.set_ylabel("Failed Banks / Quarter", color=PALETTE["red"])
    ax1.tick_params(axis="y", labelcolor=PALETTE["red"])
    ax1.set_title("A. Two Crises, Two Mechanisms: Bank Failures & Federal Funds Rate (1994–2026)", loc="left")

    ax1b = ax1.twinx()
    ax1b.grid(False)
    ax1b.plot(q_dates, merged["effr"], color=PALETTE["navy"], linewidth=2.1, label="Effective Fed Funds Rate % (right)")
    ax1b.set_ylabel("Fed Funds Rate (%)", color=PALETTE["navy"])
    ax1b.tick_params(axis="y", labelcolor=PALETTE["navy"])
    ax1b.set_ylim(0, max(6.8, float(merged["effr"].max()) * 1.15))

    # Shaded crisis windows
    ax1.axvspan(pd.Timestamp("2008-01-01"), pd.Timestamp("2012-12-31"), color="#fef3c7", alpha=0.45, zorder=0)
    ax1.axvspan(pd.Timestamp("2022-03-01"), q_dates.max(), color="#dbeafe", alpha=0.45, zorder=0)
    ax1.text(pd.Timestamp("2010-06-01"), ax1.get_ylim()[1] * 0.87, "GFC Credit Wave\n(2008–2012)", ha="center", fontsize=8.5, fontweight="bold", color="#92400e")
    ax1.text(pd.Timestamp("2024-06-01"), ax1.get_ylim()[1] * 0.87, "Tightening & Duration Wave\n(2022–2026)", ha="center", fontsize=8.5, fontweight="bold", color="#1e40af")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1b.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    # Bottom panel: Unrealized Securities Gains/Losses ($B) + Asset-weighted Uninsured Share (%)
    ax2.axhline(0, color="#64748b", linewidth=0.9)
    ax2.fill_between(q_dates, 0, merged["agg_afs_unreal_b"], color=PALETTE["amber"], alpha=0.45, label="AFS Unrealized Gain/Loss ($B, left)")
    ax2.fill_between(q_dates, merged["agg_afs_unreal_b"], merged["agg_afs_unreal_b"] + merged["agg_htm_unreal_b"],
                     color=PALETTE["red"], alpha=0.42, label="HTM Unrecognized Gain/Loss ($B, left)")
    ax2.set_ylabel("Aggregate Unrealized Securities ($B)")
    ax2.set_title("B. Mark-to-Market Securities Exposure (AFS + HTM) vs. Uninsured Deposit Share", loc="left")

    ax2b = ax2.twinx()
    ax2b.grid(False)
    ax2b.plot(q_dates, merged["w_unins_share_dom"], color=PALETTE["teal"], linewidth=2.0, linestyle="-",
              label="Asset-Weighted Uninsured Share (% Dom. Dep., right)")
    ax2b.set_ylabel("Uninsured Deposit Share (%)", color=PALETTE["teal"])
    ax2b.tick_params(axis="y", labelcolor=PALETTE["teal"])

    l3, lb3 = ax2.get_legend_handles_labels()
    l4, lb4 = ax2b.get_legend_handles_labels()
    ax2.legend(l3 + l4, lb3 + lb4, loc="lower left")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig1_two_regimes_failure_rates")


def plot_fig2_deposit_betas(econ: dict[str, Any], fig_dir: Path) -> None:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.7))

    # Left: Cycle Deposit Betas by Uninsured Quartile
    cycles = econ["deposit_betas"]["cycles"]
    q_labels = ["Q1 (Lowest Unins.)", "Q2", "Q3", "Q4 (Highest Unins.)"]
    x = np.arange(len(q_labels))
    width = 0.25
    colors = [PALETTE["slate"], PALETTE["teal"], PALETTE["blue"]]
    for idx, cyc in enumerate(cycles):
        vals = [cyc["by_unins_quartile"].get(q, {}).get("weighted_beta", np.nan) for q in q_labels]
        ax1.bar(x + (idx - 1) * width, vals, width=width, color=colors[idx % len(colors)],
                label=f"{cyc['cycle']} (+{cyc['d_effr_pp']:.2f} pp)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Q1\n(Lowest Unins.)", "Q2", "Q3", "Q4\n(Highest Unins.)"], fontsize=8.8)
    ax1.set_ylim(0, 0.58)
    ax1.set_ylabel("Cumulative Deposit Beta (ΔCost / ΔEFFR)")
    ax1.set_title("A. Cycle Pass-Through by Uninsured Deposit Quartile", loc="left")
    ax1.legend(loc="upper right", fontsize=8.3)

    # Right: Local Projection IRFs (Deposit Cost + NIM)
    lp = pd.DataFrame(econ["local_projections"])
    h = lp["h"].values
    ax2.axhline(0, color="#64748b", linewidth=0.8)
    ax2.plot(h, lp["dep_cost_low_unins"], color=PALETTE["teal"], marker="o", linewidth=2.0, label="Deposit Cost IRF: Lower Uninsured")
    ax2.fill_between(h, lp["dep_cost_low_unins"] - 1.96 * lp["dep_cost_low_se"],
                     lp["dep_cost_low_unins"] + 1.96 * lp["dep_cost_low_se"], color=PALETTE["teal"], alpha=0.14)

    ax2.plot(h, lp["dep_cost_high_unins"], color=PALETTE["blue"], marker="s", linewidth=2.2, label="Deposit Cost IRF: Top-Quartile Uninsured")
    ax2.fill_between(h, lp["dep_cost_high_unins"] - 1.96 * lp["dep_cost_high_se"],
                     lp["dep_cost_high_unins"] + 1.96 * lp["dep_cost_high_se"], color=PALETTE["blue"], alpha=0.16)

    ax2.plot(h, lp["nim_high_unins"], color=PALETTE["red"], marker="^", linestyle="--", linewidth=1.9, label="NIM IRF: Top-Quartile Uninsured")
    ax2.fill_between(h, lp["nim_high_unins"] - 1.96 * lp["nim_high_se"],
                     lp["nim_high_unins"] + 1.96 * lp["nim_high_se"], color=PALETTE["red"], alpha=0.12)

    ax2.set_xlabel("Horizon (Quarters After +100 bps Fed Funds Shock)")
    ax2.set_ylabel("Cumulative Response (pp)")
    ax2.set_title("B. Jordà Local Projections (95% Two-Way Clustered CI)", loc="left")
    ax2.legend(loc="upper left", fontsize=8.2)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig2_deposit_beta_pass_through")


def plot_fig3_hazard_shift(econ: dict[str, Any], fig_dir: Path) -> None:
    _apply_style()
    gfc = econ["hazards"]["stress_gfc"]["coefficients"]
    tight = econ["hazards"]["stress_tight"]["coefficients"]
    shift = econ["hazards"]["regime_shift_tests_stress"]

    keys = list(gfc.keys())
    labels = [gfc[k]["label"] for k in keys]
    y = np.arange(len(keys))

    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    ax.axvline(0, color="#475569", linewidth=1.0, linestyle="--")

    g_b = [gfc[k]["beta"] for k in keys]
    g_err = [1.96 * gfc[k]["se"] for k in keys]
    t_b = [tight[k]["beta"] for k in keys]
    t_err = [1.96 * tight[k]["se"] for k in keys]

    ax.errorbar(g_b, y + 0.16, xerr=g_err, fmt="o", color=PALETTE["amber"], ecolor=PALETTE["amber"],
                capsize=3, markersize=6, label="GFC Wave (2007–2012): Acute Stress / Failure")
    ax.errorbar(t_b, y - 0.16, xerr=t_err, fmt="s", color=PALETTE["blue"], ecolor=PALETTE["blue"],
                capsize=3, markersize=6, label="Tightening Era (2022–2026): Acute Stress / Failure")

    for i, k in enumerate(keys):
        p_diff = shift[k]["diff_p"]
        sig = " ***" if p_diff < 0.001 else (" **" if p_diff < 0.01 else (" *" if p_diff < 0.05 else ""))
        if sig:
            x_max = max(g_b[i] + g_err[i], t_b[i] + t_err[i])
            ax.text(x_max + 0.04, y[i], f"Δ{sig}", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["red"])

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(-0.88, 1.32)
    ax.set_xlabel("Standardized Log-Odds Coefficient (per +1 SD predictor, 95% Bank-Clustered CI)")
    ax.set_title("Regime Inversion in Bank Fragility Predictors (Δ* indicates p < 0.05 shift)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig3_hazard_coefficient_shift")


def plot_fig4_walkforward_ml(ml_eval: dict[str, Any], fig_dir: Path) -> None:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.8))

    wf = pd.DataFrame(ml_eval["walk_forward_by_period"])
    x = np.arange(len(wf))
    models = [
        ("CAMELS Logit (Baseline)", PALETTE["slate"], "--", "o"),
        ("Structural Interaction Logit", PALETTE["teal"], "-", "^"),
        ("HistGradientBoosting", PALETTE["blue"], "-", "s"),
        ("Random Forest", PALETTE["amber"], "-.", "D"),
    ]
    for m_name, col, ls, mk in models:
        if m_name in wf.columns:
            ax1.plot(x, wf[m_name], color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.5, label=m_name)

    ax1.set_xticks(x)
    ax1.set_xticklabels(wf["period"], rotation=25, ha="right", fontsize=8.5)
    ax1.set_ylim(0.55, 1.01)
    ax1.set_ylabel("Out-of-Sample AUROC")
    ax1.set_title("A. Expanding-Window Walk-Forward Failure AUROC (2004–2026)", loc="left")
    ax1.legend(loc="lower left", fontsize=8.2)

    # Right: Permutation Importance in 2022–2026 Tightening Out-of-Sample Test
    imp = pd.DataFrame(ml_eval["perm_importance_tightening"][:10])
    if not imp.empty:
        y = np.arange(len(imp))
        ax2.barh(y, imp["auc_drop_mean"], xerr=imp["auc_drop_std"], color=PALETTE["blue"], alpha=0.82, capsize=3)
        ax2.set_yticks(y)
        ax2.set_yticklabels(imp["label"], fontsize=8.5)
        ax2.invert_yaxis()
        ax2.set_xlabel("Out-of-Sample AUROC Drop When Permuted (2022–2026)")
        ax2.set_title("B. Top Predictors in Held-Out 2022–2026 Tightening Wave", loc="left")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig4_walkforward_ml_auc")


def plot_fig5_stress_test(banks_latest: pd.DataFrame, stress_summary: dict[str, Any], fig_dir: Path) -> None:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.8))

    # Left: Active banks MTM Tier 1 Leverage vs Uninsured Share
    df = banks_latest.dropna(subset=["full_mtm_t1_lev", "unins_share_dom", "ASSET"]).copy()
    sub = df[df["full_mtm_t1_lev"].between(-5, 25)].copy()
    sizes = np.clip(np.sqrt(sub["ASSET"] / 1000.0) * 1.1, 8, 220)
    dual = (sub["full_mtm_t1_lev"] < 5.0) & (sub["liq_cov_unins"].fillna(9) < 1.0)
    ax1.scatter(sub.loc[~dual, "unins_share_dom"], sub.loc[~dual, "full_mtm_t1_lev"],
                s=sizes[~dual], color=PALETTE["blue"], alpha=0.25, edgecolors="none", label="Other Active Banks")
    ax1.scatter(sub.loc[dual, "unins_share_dom"], sub.loc[dual, "full_mtm_t1_lev"],
                s=sizes[dual], color=PALETTE["red"], alpha=0.80, edgecolors="#7f1d1d", linewidth=0.7,
                label="MTM Lev < 5% & Liq. Cov < 1.0x")
    ax1.axhline(5.0, color=PALETTE["red"], linestyle="--", linewidth=1.2, label="5% Well-Capitalized Leverage Threshold")
    ax1.set_xlabel("Uninsured Deposits / Domestic Deposits (%)")
    ax1.set_ylabel("Full-MTM Tier 1 Leverage Ratio (%)")
    ax1.set_title(f"A. Active US Banks MTM Capital vs. Run Exposure ({banks_latest['quarter_str'].iloc[0]})", loc="left")
    ax1.legend(loc="upper right", fontsize=8.0)

    # Right: Scenario Bar Chart
    scens = pd.DataFrame(stress_summary["scenarios"])
    y = np.arange(len(scens))
    ax2.barh(y - 0.18, scens["n_liq_shortfall"], height=0.35, color=PALETTE["amber"], label="Liquidity Shortfall (Banks)")
    ax2.barh(y + 0.18, scens["n_cap_below_5pct"], height=0.35, color=PALETTE["red"], label="MTM Tier 1 Lev < 5% (Banks)")
    ax2.set_yticks(y)
    ax2.set_yticklabels([s.split("(")[0].strip() for s in scens["scenario"]], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Number of Active US Banks Triggered")
    ax2.set_title("B. Counterfactual Rate-Shock & Runoff Stress Scenarios", loc="left")
    ax2.legend(loc="lower right", fontsize=8.2)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig5_stress_test_vulnerability")


def generate_all_figures(
    macro_agg: pd.DataFrame,
    failures: pd.DataFrame,
    econ: dict[str, Any],
    ml_eval: dict[str, Any],
    banks_latest: pd.DataFrame,
    stress_summary: dict[str, Any],
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_fig1_two_regimes(macro_agg, failures, fig_dir)
    plot_fig2_deposit_betas(econ, fig_dir)
    plot_fig3_hazard_shift(econ, fig_dir)
    plot_fig4_walkforward_ml(ml_eval, fig_dir)
    plot_fig5_stress_test(banks_latest, stress_summary, fig_dir)
