"""Export static SVG/PNG figures and interactive JSON payloads for the web page."""

from __future__ import annotations

import json
import logging
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analyze import _sanitize_json
from src.config import (
    DATA_PROCESSED_DIR,
    FIGURES_DIR,
    QCEW_INDUSTRIES,
    REF_YQ,
    WEB_DATA_DIR,
)

LOGGER = logging.getLogger(__name__)

# Colorblind-safe academic palette (Okabe-Ito inspired)
PALETTE = {
    "navy": "#1d3557",
    "teal": "#0f766e",
    "amber": "#b45309",
    "crimson": "#b91c1c",
    "slate": "#475569",
    "purple": "#6d28d9",
    "sky": "#0284c7",
    "emerald": "#047857",
    "muted": "#94a3b8",
}

SECTOR_COLORS = {
    "10": "#1e293b",
    "72": "#b91c1c",
    "71": "#d97706",
    "44-45": "#ea580c",
    "54": "#0284c7",
    "62": "#0f766e",
    "31-33": "#6d28d9",
    "23": "#4d7c0f",
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_national_sectors(us_panel: pd.DataFrame, quarters: list[str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True)
    x_pos = np.arange(len(quarters))
    tick_idx = [i for i, q in enumerate(quarters) if q.endswith("Q1")]
    tick_lbl = [quarters[i] for i in tick_idx]

    ordered_codes = ["10", "54", "62", "23", "31-33", "44-45", "71", "72"]
    meta_by_code = {str(v["industry_code"]): v for v in QCEW_INDUSTRIES.values()}

    for code in ordered_codes:
        sub = (
            us_panel[us_panel["industry_code"] == code]
            .set_index("yq")
            .reindex(quarters)
        )
        label = str(meta_by_code[code]["short"])
        color = SECTOR_COLORS.get(code, PALETTE["slate"])
        lw = 2.4 if code in ("10", "72", "54") else 1.6
        ls = "--" if code == "10" else "-"
        axes[0].plot(
            x_pos, sub["emp_pct_vs_2019"], label=label, color=color, linewidth=lw, linestyle=ls
        )
        axes[1].plot(
            x_pos, sub["wage_pct_vs_2019"], label=label, color=color, linewidth=lw, linestyle=ls
        )

    for ax, title, ylabel in (
        (axes[0], "A. U.S. Employment vs. Same Quarter 2019", "Percent Change (%)"),
        (axes[1], "B. Real Average Weekly Wage vs. Same Quarter 2019", "Percent Change (%)"),
    ):
        ax.axhline(0.0, color="#64748b", linewidth=0.9, linestyle=":")
        if "2020 Q1" in quarters:
            ax.axvline(quarters.index("2020 Q1"), color="#94a3b8", linewidth=0.9, linestyle="--")
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xticks(tick_idx)
        ax.set_xticklabels(tick_lbl, rotation=35, ha="right", fontsize=8.5)

    axes[1].legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=False,
        fontsize=8.5,
    )
    fig.suptitle(
        "U.S. National Sectoral Trajectories: Employment vs. Real Weekly Wages",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    _save_fig(fig, "fig1_national_sector_trajectories")


def _plot_event_studies(payload: dict[str, Any]) -> None:
    quarters = payload["quarters"]
    x_pos = np.arange(len(quarters))
    tick_idx = [i for i, q in enumerate(quarters) if q.endswith("Q1")]
    tick_lbl = [quarters[i] for i in tick_idx]
    ref_idx = quarters.index(REF_YQ) if REF_YQ in quarters else 7

    panels = [
        ("log_emp_baseline", "A. Log Employment", PALETTE["navy"]),
        ("log_real_wage_baseline", "B. Log Real Weekly Wage", PALETTE["teal"]),
        ("log_estabs_baseline", "C. Log Establishments", PALETTE["amber"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True)

    for ax, (key, title, color) in zip(axes, panels):
        es = payload["event_studies"][key]
        series = es["series"]
        coefs = [r["coef"] for r in series]
        lo = [r["ci_low"] for r in series]
        hi = [r["ci_high"] for r in series]

        ax.axhline(0.0, color="#64748b", linewidth=0.9, linestyle="--")
        ax.axvline(ref_idx, color="#94a3b8", linewidth=0.9, linestyle=":")
        ax.fill_between(x_pos, lo, hi, color=color, alpha=0.18)
        ax.plot(x_pos, coefs, color=color, marker="o", markersize=3.5, linewidth=1.8)
        ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left")
        ax.set_ylabel("Log pts per +10pp High-Contact Share", fontsize=9)
        ax.set_xticks(tick_idx)
        ax.set_xticklabels(tick_lbl, rotation=40, ha="right", fontsize=8)
        pre_p = es.get("pretrend_p")
        if pre_p is not None:
            ax.text(
                0.03,
                0.06,
                f"Pre-trend Wald p = {pre_p:.3f}",
                transform=ax.transAxes,
                fontsize=8.5,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
            )

    fig.suptitle(
        "Dynamic Event Study: Effect of +10pp Pre-Pandemic High-Contact Share (Ref = 2019 Q4)",
        fontsize=12,
        fontweight="bold",
        y=1.03,
    )
    _save_fig(fig, "fig2_event_study_main")


def _plot_heterogeneity(payload: dict[str, Any]) -> None:
    quarters = payload["quarters"]
    x_pos = np.arange(len(quarters))
    tick_idx = [i for i, q in enumerate(quarters) if q.endswith("Q1")]
    tick_lbl = [quarters[i] for i in tick_idx]
    ref_idx = quarters.index(REF_YQ) if REF_YQ in quarters else 7

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))

    for key, label, color in (
        ("log_emp_metro", "Metro Counties (RUCC 1–3)", PALETTE["navy"]),
        ("log_emp_nonmetro", "Non-Metro Counties (RUCC 4–9)", PALETTE["amber"]),
    ):
        series = payload["event_studies"][key]["series"]
        coefs = [r["coef"] for r in series]
        lo = [r["ci_low"] for r in series]
        hi = [r["ci_high"] for r in series]
        axes[0].fill_between(x_pos, lo, hi, color=color, alpha=0.16)
        axes[0].plot(x_pos, coefs, color=color, linewidth=2.0, marker="o", markersize=3.2, label=label)

    axes[0].axhline(0.0, color="#64748b", linewidth=0.9, linestyle="--")
    axes[0].axvline(ref_idx, color="#94a3b8", linewidth=0.9, linestyle=":")
    axes[0].set_title("A. Metro vs. Non-Metro Employment Event Study", fontsize=10.5, fontweight="bold", loc="left")
    axes[0].set_ylabel("Log pts per +10pp High-Contact Share", fontsize=9.5)
    axes[0].set_xticks(tick_idx)
    axes[0].set_xticklabels(tick_lbl, rotation=35, ha="right", fontsize=8.5)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")

    het = payload["heterogeneity"]
    groups = [
        ("Metro", het["metro_emp"]),
        ("Non-Metro", het["nonmetro_emp"]),
        ("High Remote (NAICS 54)", het["high_remote_emp"]),
        ("Low Remote (NAICS 54)", het["low_remote_emp"]),
        ("High Baseline Wage", het["high_wage_emp"]),
        ("Low Baseline Wage", het["low_wage_emp"]),
    ]
    y_pos = np.arange(len(groups))
    acute_vals = [g[1]["acute"]["coef"] or 0.0 for g in groups]
    acute_err = [1.96 * (g[1]["acute"]["se"] or 0.0) for g in groups]
    late_vals = [g[1]["late"]["coef"] or 0.0 for g in groups]
    late_err = [1.96 * (g[1]["late"]["se"] or 0.0) for g in groups]

    axes[1].errorbar(
        acute_vals, y_pos - 0.14, xerr=acute_err, fmt="o", color=PALETTE["crimson"],
        capsize=3, label="Acute (2020 Q2–2021 Q1)"
    )
    axes[1].errorbar(
        late_vals, y_pos + 0.14, xerr=late_err, fmt="s", color=PALETTE["teal"],
        capsize=3, label="Late Recovery (2023 Q1–Latest)"
    )
    axes[1].axvline(0.0, color="#64748b", linewidth=0.9, linestyle="--")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([g[0] for g in groups], fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set_title("B. Subgroup Employment Effects (Acute vs. Late)", fontsize=10.5, fontweight="bold", loc="left")
    axes[1].set_xlabel("Log pts per +10pp High-Contact Share (95% CI)", fontsize=9.5)
    axes[1].legend(frameon=False, fontsize=8.5, loc="lower left")

    _save_fig(fig, "fig3_heterogeneity_metro_remote")


def _plot_robustness(payload: dict[str, Any]) -> None:
    rows = payload["robustness"]
    y_pos = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)

    for ax, phase, color, title in (
        (axes[0], "acute", PALETTE["crimson"], "A. Acute Shock (2020 Q2–2021 Q1)"),
        (axes[1], "late", PALETTE["navy"], "B. Late Recovery (2023 Q1–Latest)"),
    ):
        vals = [r[phase]["coef"] or 0.0 for r in rows]
        errs = [1.96 * (r[phase]["se"] or 0.0) for r in rows]
        ax.errorbar(vals, y_pos, xerr=errs, fmt="o", color=color, capsize=3.5, markersize=5.5)
        ax.axvline(0.0, color="#64748b", linewidth=0.9, linestyle="--")
        ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left")
        ax.set_xlabel("Log pts per +10pp Exposure (95% CI)", fontsize=9.5)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([r["label"] for r in rows], fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle(
        "Specification & Robustness Checks on County Log Employment",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    _save_fig(fig, "fig4_robustness_forest")


def export_all(payload: dict[str, Any] | None = None) -> dict[str, object]:
    """Generate all static figures and web JSON files."""
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if payload is None:
        payload = json.loads(
            (DATA_PROCESSED_DIR / "analysis_payload.json").read_text(encoding="utf-8")
        )

    county_panel = pd.read_parquet(DATA_PROCESSED_DIR / "county_panel.parquet")
    county_meta = pd.read_parquet(DATA_PROCESSED_DIR / "county_meta.parquet")
    state_panel = pd.read_parquet(DATA_PROCESSED_DIR / "state_panel.parquet")
    us_panel = pd.read_parquet(DATA_PROCESSED_DIR / "national_sector_panel.parquet")

    quarters: list[str] = payload["quarters"]

    _configure_matplotlib()
    LOGGER.info("[export] Rendering static SVG/PNG figures...")
    _plot_national_sectors(us_panel, quarters)
    _plot_event_studies(payload)
    _plot_heterogeneity(payload)
    _plot_robustness(payload)

    # 1. Export results.json (every number quoted on the web page)
    results_path = WEB_DATA_DIR / "results.json"
    results_clean = _sanitize_json(payload["results"])
    results_path.write_text(
        json.dumps(results_clean, indent=2, allow_nan=False), encoding="utf-8"
    )

    # 2. Export chart_data.json (event studies, sectors, heterogeneity, robustness, states)
    meta_by_code = {str(v["industry_code"]): v for v in QCEW_INDUSTRIES.values()}
    national_sectors: list[dict[str, object]] = []
    for code in ["10", "72", "71", "44-45", "54", "62", "31-33", "23"]:
        sub = (
            us_panel[us_panel["industry_code"] == code]
            .set_index("yq")
            .reindex(quarters)
        )
        national_sectors.append(
            {
                "code": code,
                "label": str(meta_by_code[code]["label"]),
                "short": str(meta_by_code[code]["short"]),
                "group": str(meta_by_code[code]["group"]),
                "emp_pct": [
                    round(float(v), 2) if pd.notna(v) else None
                    for v in sub["emp_pct_vs_2019"]
                ],
                "wage_pct": [
                    round(float(v), 2) if pd.notna(v) else None
                    for v in sub["wage_pct_vs_2019"]
                ],
                "estabs_pct": [
                    round(float(v), 2) if pd.notna(v) else None
                    for v in sub["estabs_pct_vs_2019"]
                ],
            }
        )

    # Per-state quarterly series for Total ("10") and headline sectors
    state_series: dict[str, dict[str, object]] = {}
    for st_row in payload["state_summary"]:
        sf = st_row["state_fips"]
        st_sub = state_panel[state_panel["state_fips"] == sf]
        sec_dict: dict[str, dict[str, list[float | None]]] = {}
        for code in ["10", "72", "44-45", "54", "62", "31-33"]:
            s_idx = (
                st_sub[st_sub["industry_code"] == code]
                .set_index("yq")
                .reindex(quarters)
            )
            sec_dict[code] = {
                "emp_pct": [
                    round(float(v), 2) if pd.notna(v) else None
                    for v in s_idx["emp_pct_vs_2019"]
                ],
                "wage_pct": [
                    round(float(v), 2) if pd.notna(v) else None
                    for v in s_idx["wage_pct_vs_2019"]
                ],
            }
        state_series[sf] = {
            "state_abbr": st_row["state_abbr"],
            "state_name": st_row["state_name"],
            "sectors": sec_dict,
        }

    chart_data = _sanitize_json(
        {
            "quarters": quarters,
            "ref_yq": REF_YQ,
            "event_studies": payload["event_studies"],
            "pooled_did": payload["pooled_did"],
            "heterogeneity": payload["heterogeneity"],
            "robustness": payload["robustness"],
            "triple_diff": payload["triple_diff"],
            "national_sectors": national_sectors,
            "state_summary": payload["state_summary"],
            "state_series": state_series,
        }
    )
    (WEB_DATA_DIR / "chart_data.json").write_text(
        json.dumps(chart_data, allow_nan=False), encoding="utf-8"
    )

    # 3. Export county_map_data.json (compact county arrays aligned with quarters)
    us_total = (
        us_panel[us_panel["industry_code"] == "10"]
        .set_index("yq")
        .reindex(quarters)
    )
    q_to_pos = {q: idx for idx, q in enumerate(quarters)}
    n_q = len(quarters)

    county_dict: dict[str, dict[str, object]] = {}
    meta_indexed = county_meta.set_index("area_fips")

    for fips, grp in county_panel.groupby("area_fips"):
        m = meta_indexed.loc[fips]
        emp_arr: list[float | None] = [None] * n_q
        wage_arr: list[float | None] = [None] * n_q
        est_arr: list[float | None] = [None] * n_q
        for _, row in grp.iterrows():
            pos = q_to_pos.get(row["yq"])
            if pos is not None:
                emp_arr[pos] = round(float(row["emp_pct_vs_2019"]), 2)
                wage_arr[pos] = round(float(row["wage_pct_vs_2019"]), 2)
                est_arr[pos] = round(float(row["estabs_pct_vs_2019"]), 2)

        county_dict[str(fips)] = {
            "n": str(m["county_name"]),
            "s": str(m["state_abbr"]),
            "sf": str(m["state_fips"]),
            "m": str(m["metro_status"]),
            "r": int(m["rucc_2023"]) if pd.notna(m["rucc_2023"]) else None,
            "e19": int(round(float(m["base_emp_2019"]))),
            "w19": int(round(float(m["base_wage_2019"]))),
            "hc": round(float(m["high_contact_share_2019"] * 100.0), 1),
            "s54": round(float(m["share_54_2019"] * 100.0), 1),
            "emp": emp_arr,
            "wage": wage_arr,
            "est": est_arr,
        }

    map_payload = _sanitize_json(
        {
            "quarters": quarters,
            "national_emp_pct": [
                round(float(v), 2) if pd.notna(v) else None
                for v in us_total["emp_pct_vs_2019"]
            ],
            "national_wage_pct": [
                round(float(v), 2) if pd.notna(v) else None
                for v in us_total["wage_pct_vs_2019"]
            ],
            "counties": county_dict,
        }
    )
    (WEB_DATA_DIR / "county_map_data.json").write_text(
        json.dumps(map_payload, allow_nan=False), encoding="utf-8"
    )

    LOGGER.info(
        "[export] Exported 4 SVG+PNG figures and 3 JSON files to %s",
        WEB_DATA_DIR,
    )
    return results_clean
