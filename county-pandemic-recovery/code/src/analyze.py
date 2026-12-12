"""Econometric estimation: event study, pooled DiD, within-county sector test, heterogeneity, and robustness."""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import pandas as pd
from linearmodels.iv import AbsorbingLS
from scipy import stats

from src.config import DATA_PROCESSED_DIR, HIGH_CONTACT_CODES, REF_YQ, SECTOR_CODES

LOGGER = logging.getLogger(__name__)


def _fit_absorbing(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    absorb_cols: list[str],
    cluster_col: str,
    weight_col: str | None = None,
) -> Any:
    """Fit AbsorbingLS with categorical FEs and cluster-robust SEs."""
    needed = [y_col] + x_cols + absorb_cols + [cluster_col]
    if weight_col:
        needed.append(weight_col)
    sub = df.dropna(subset=needed).copy()
    if weight_col:
        sub = sub[sub[weight_col] > 0].copy()

    absorb_df = pd.DataFrame(index=sub.index)
    for col in absorb_cols:
        absorb_df[col] = pd.Categorical(sub[col])

    clusters = pd.Series(
        pd.Categorical(sub[cluster_col]).codes,
        index=sub.index,
        name="cluster",
    )
    weights = sub[weight_col] if weight_col else None
    method = "lsmr" if weight_col else "hdfe"

    mod = AbsorbingLS(
        dependent=sub[y_col],
        exog=sub[x_cols],
        absorb=absorb_df,
        weights=weights,
        drop_absorbed=True,
    )
    return mod.fit(cov_type="clustered", clusters=clusters, debiased=True, method=method)


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats to None for strict RFC-8259 JSON."""
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def _extract_coef_dict(res: Any, name: str) -> dict[str, float | None]:
    """Return coef, se, pval, ci_low, ci_high for a parameter."""
    if name not in res.params.index:
        return {"coef": None, "se": None, "p": None, "ci_low": None, "ci_high": None}
    coef = float(res.params[name])
    se = float(res.std_errors[name])
    pval = float(res.pvalues[name])
    return {
        "coef": round(coef, 5),
        "se": round(se, 5),
        "p": round(pval, 6),
        "ci_low": round(coef - 1.96 * se, 5),
        "ci_high": round(coef + 1.96 * se, 5),
    }


def _compute_pretrend_wald(res: Any, pre_cols: list[str]) -> float:
    """Joint Wald test of pre-pandemic event-study coefficients == 0."""
    cols = [c for c in pre_cols if c in res.params.index]
    if not cols:
        return float("nan")
    b = res.params.loc[cols].to_numpy(dtype=float)
    cov = res.cov.loc[cols, cols].to_numpy(dtype=float)
    try:
        inv_cov = np.linalg.pinv(cov)
        chi2_stat = float(b.T @ inv_cov @ b)
        return round(float(stats.chi2.sf(max(chi2_stat, 0.0), df=len(cols))), 6)
    except np.linalg.LinAlgError:
        return float("nan")


def _add_phase_interactions(
    df: pd.DataFrame,
    treat_col: str,
    prefix: str = "tr",
) -> tuple[pd.DataFrame, list[str]]:
    """Build mutually exclusive phase interaction columns (pre 2018Q1-2019Q4 omitted)."""
    out = df.copy()
    is_trans = (out["year"] == 2020) & (out["qtr"] == 1)
    is_acute = ((out["year"] == 2020) & (out["qtr"] >= 2)) | (
        (out["year"] == 2021) & (out["qtr"] == 1)
    )
    is_reopen = ((out["year"] == 2021) & (out["qtr"] >= 2)) | (out["year"] == 2022)
    is_late = out["year"] >= 2023

    names = [f"{prefix}_trans", f"{prefix}_acute", f"{prefix}_reopen", f"{prefix}_late"]
    out[names[0]] = out[treat_col] * is_trans.astype(float)
    out[names[1]] = out[treat_col] * is_acute.astype(float)
    out[names[2]] = out[treat_col] * is_reopen.astype(float)
    out[names[3]] = out[treat_col] * is_late.astype(float)
    return out, names


def _estimate_event_study(
    df: pd.DataFrame,
    quarters_df: pd.DataFrame,
    y_col: str,
    treat_col: str,
    cluster_col: str = "area_fips",
    weight_col: str | None = None,
    extra_x: list[str] | None = None,
) -> dict[str, object]:
    """Estimate dynamic event study relative to REF_YQ ('2019 Q4')."""
    work = df.copy()
    yq_list = quarters_df["yq"].tolist()
    t_map = dict(zip(quarters_df["yq"], quarters_df["t_idx"]))
    ref_t = t_map[REF_YQ]

    x_cols: list[str] = []
    pre_cols: list[str] = []
    col_by_yq: dict[str, str] = {}
    new_cols: dict[str, pd.Series] = {}

    for i, yq in enumerate(yq_list):
        if yq == REF_YQ:
            continue
        cname = f"es_q_{i}"
        new_cols[cname] = work[treat_col] * (work["yq"] == yq).astype(float)
        x_cols.append(cname)
        col_by_yq[yq] = cname
        if t_map[yq] < ref_t:
            pre_cols.append(cname)

    work = pd.concat([work, pd.DataFrame(new_cols, index=work.index)], axis=1)
    all_x = x_cols + (extra_x or [])
    res = _fit_absorbing(
        work,
        y_col=y_col,
        x_cols=all_x,
        absorb_cols=["fe_county_qtr", "fe_state_yq"],
        cluster_col=cluster_col,
        weight_col=weight_col,
    )

    pretrend_p = _compute_pretrend_wald(res, pre_cols)
    series: list[dict[str, object]] = []
    for yq in yq_list:
        if yq == REF_YQ:
            series.append(
                {
                    "yq": yq,
                    "t_idx": int(t_map[yq]),
                    "coef": 0.0,
                    "se": 0.0,
                    "p": 1.0,
                    "ci_low": 0.0,
                    "ci_high": 0.0,
                }
            )
        else:
            cname = col_by_yq[yq]
            d = _extract_coef_dict(res, cname)
            series.append({"yq": yq, "t_idx": int(t_map[yq]), **d})

    return {
        "pretrend_p": pretrend_p,
        "nobs": int(res.nobs),
        "r2_within": round(float(res.absorbed_rsquared), 5),
        "series": series,
    }


def _add_controls(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Construct post-pandemic interactions with baseline controls."""
    out = df.copy()
    post = ((out["year"] > 2020) | ((out["year"] == 2020) & (out["qtr"] >= 2))).astype(
        float
    )
    out["ctrl_pretrend_post"] = out["pre_trend_emp"] * post
    out["ctrl_share54_post"] = (out["share_54_2019"] / 0.10) * post
    out["ctrl_share31_post"] = (out["share_31_33_2019"] / 0.10) * post
    return out, ["ctrl_pretrend_post", "ctrl_share54_post", "ctrl_share31_post"]


def _estimate_pooled_did(
    df: pd.DataFrame,
    y_col: str,
    treat_col: str,
    cluster_col: str = "area_fips",
    weight_col: str | None = None,
    extra_x: list[str] | None = None,
) -> dict[str, object]:
    """Estimate 3-phase pooled DiD specification."""
    work, phase_cols = _add_phase_interactions(df, treat_col=treat_col, prefix="ph")
    all_x = phase_cols + (extra_x or [])
    res = _fit_absorbing(
        work,
        y_col=y_col,
        x_cols=all_x,
        absorb_cols=["fe_county_qtr", "fe_state_yq"],
        cluster_col=cluster_col,
        weight_col=weight_col,
    )
    return {
        "trans": _extract_coef_dict(res, phase_cols[0]),
        "acute": _extract_coef_dict(res, phase_cols[1]),
        "reopen": _extract_coef_dict(res, phase_cols[2]),
        "late": _extract_coef_dict(res, phase_cols[3]),
        "nobs": int(res.nobs),
        "r2_within": round(float(res.absorbed_rsquared), 5),
    }


def analyze_all() -> dict[str, object]:
    """Run all descriptive summaries, econometric specifications, heterogeneity, and checks."""
    county_panel = pd.read_parquet(DATA_PROCESSED_DIR / "county_panel.parquet")
    county_sector = pd.read_parquet(DATA_PROCESSED_DIR / "county_sector_panel.parquet")
    county_meta = pd.read_parquet(DATA_PROCESSED_DIR / "county_meta.parquet")
    state_panel = pd.read_parquet(DATA_PROCESSED_DIR / "state_panel.parquet")
    us_panel = pd.read_parquet(DATA_PROCESSED_DIR / "national_sector_panel.parquet")
    clean_summary = json.loads(
        (DATA_PROCESSED_DIR / "cleaning_summary.json").read_text(encoding="utf-8")
    )

    quarters_df = (
        county_panel[["year", "qtr", "yq", "t_idx"]]
        .drop_duplicates()
        .sort_values("t_idx")
        .reset_index(drop=True)
    )
    latest_yq = str(quarters_df["yq"].iloc[-1])

    # Absorbed FE keys
    county_panel["fe_county_qtr"] = (
        county_panel["area_fips"] + "_q" + county_panel["qtr"].astype(str)
    )
    county_panel["fe_state_yq"] = (
        county_panel["state_fips"] + "_" + county_panel["yq"]
    )
    county_panel, ctrl_cols = _add_controls(county_panel)

    # Trimmed 1%-99% exposure sample
    q01 = float(county_meta["high_contact_share_2019"].quantile(0.01))
    q99 = float(county_meta["high_contact_share_2019"].quantile(0.99))
    trimmed_fips = set(
        county_meta.loc[
            (county_meta["high_contact_share_2019"] >= q01)
            & (county_meta["high_contact_share_2019"] <= q99),
            "area_fips",
        ]
    )
    trimmed_panel = county_panel[county_panel["area_fips"].isin(trimmed_fips)].copy()

    # 1. Main Event Studies
    LOGGER.info("[analyze] Running baseline event study (log_emp)...")
    es_emp = _estimate_event_study(
        county_panel, quarters_df, y_col="log_emp", treat_col="high_contact_10pp"
    )
    LOGGER.info("[analyze] Running baseline event study (log_real_wage)...")
    es_wage = _estimate_event_study(
        county_panel, quarters_df, y_col="log_real_wage", treat_col="high_contact_10pp"
    )
    LOGGER.info("[analyze] Running baseline event study (log_estabs)...")
    es_estabs = _estimate_event_study(
        county_panel, quarters_df, y_col="log_estabs", treat_col="high_contact_10pp"
    )

    # Alternative event studies for interactive specification switcher
    LOGGER.info("[analyze] Running robustness event studies (state cluster, WLS, controls, NAICS 72, trimmed)...")
    es_emp_state_cl = _estimate_event_study(
        county_panel,
        quarters_df,
        y_col="log_emp",
        treat_col="high_contact_10pp",
        cluster_col="state_fips",
    )
    es_emp_weighted = _estimate_event_study(
        county_panel,
        quarters_df,
        y_col="log_emp",
        treat_col="high_contact_10pp",
        weight_col="base_emp_2019",
    )
    es_emp_controls = _estimate_event_study(
        county_panel,
        quarters_df,
        y_col="log_emp",
        treat_col="high_contact_10pp",
        extra_x=ctrl_cols,
    )
    es_emp_naics72 = _estimate_event_study(
        county_panel, quarters_df, y_col="log_emp", treat_col="hc_72_10pp"
    )
    es_emp_trimmed = _estimate_event_study(
        trimmed_panel, quarters_df, y_col="log_emp", treat_col="high_contact_10pp"
    )

    # 2. Pooled Phase DiD
    LOGGER.info("[analyze] Running pooled 3-phase DiD regressions...")
    did_emp = _estimate_pooled_did(county_panel, "log_emp", "high_contact_10pp")
    did_wage = _estimate_pooled_did(county_panel, "log_real_wage", "high_contact_10pp")
    did_estabs = _estimate_pooled_did(county_panel, "log_estabs", "high_contact_10pp")

    # 3. Robustness Specifications (Pooled DiD on log_emp)
    LOGGER.info("[analyze] Running robustness specifications...")
    rob_specs = {
        "baseline": did_emp,
        "state_cluster": _estimate_pooled_did(
            county_panel, "log_emp", "high_contact_10pp", cluster_col="state_fips"
        ),
        "weighted": _estimate_pooled_did(
            county_panel, "log_emp", "high_contact_10pp", weight_col="base_emp_2019"
        ),
        "controls": _estimate_pooled_did(
            county_panel, "log_emp", "high_contact_10pp", extra_x=ctrl_cols
        ),
        "naics72_only": _estimate_pooled_did(
            county_panel, "log_emp", "hc_72_10pp"
        ),
        "ex72": _estimate_pooled_did(
            county_panel, "log_emp", "hc_ex72_10pp"
        ),
        "trimmed": _estimate_pooled_did(
            trimmed_panel, "log_emp", "high_contact_10pp"
        ),
    }

    # Bartik leave-county-out correlation & pass-through regression
    bartik_res = _fit_absorbing(
        county_panel,
        y_col="log_emp",
        x_cols=["bartik_pred_dlog"],
        absorb_cols=["fe_county_qtr", "fe_state_yq"],
        cluster_col="area_fips",
    )
    bartik_coef = _extract_coef_dict(bartik_res, "bartik_pred_dlog")
    late_sub = county_panel[county_panel["year"] >= 2023].dropna(
        subset=["bartik_pred_dlog", "emp_pct_vs_2019"]
    )
    bartik_corr = (
        float(late_sub["bartik_pred_dlog"].corr(late_sub["emp_pct_vs_2019"] / 100.0))
        if not late_sub.empty
        else float("nan")
    )

    # 4. Within-County Sectoral Reallocation (County x Sector x Quarter Triple-Diff)
    LOGGER.info("[analyze] Running within-county sectoral reallocation model...")
    sec_counts = county_sector.groupby("area_fips")["industry_code"].nunique()
    valid_sec_fips = set(sec_counts[sec_counts >= 4].index)
    sec_reg_df = county_sector[county_sector["area_fips"].isin(valid_sec_fips)].copy()
    sec_reg_df["is_hc_sector"] = (
        sec_reg_df["industry_code"].isin(HIGH_CONTACT_CODES).astype(float)
    )
    sec_reg_df["fe_county_yq"] = sec_reg_df["area_fips"] + "_" + sec_reg_df["yq"]
    sec_reg_df["fe_county_sec_qtr"] = (
        sec_reg_df["area_fips"]
        + "_"
        + sec_reg_df["industry_code"]
        + "_q"
        + sec_reg_df["qtr"].astype(str)
    )
    sec_reg_df, sec_phase_cols = _add_phase_interactions(
        sec_reg_df, treat_col="is_hc_sector", prefix="hcsec"
    )
    td_emp_res = _fit_absorbing(
        sec_reg_df,
        y_col="log_emp",
        x_cols=sec_phase_cols,
        absorb_cols=["fe_county_yq", "fe_county_sec_qtr"],
        cluster_col="area_fips",
    )
    td_wage_res = _fit_absorbing(
        sec_reg_df,
        y_col="log_real_wage",
        x_cols=sec_phase_cols,
        absorb_cols=["fe_county_yq", "fe_county_sec_qtr"],
        cluster_col="area_fips",
    )

    # 5. Heterogeneity Splits
    LOGGER.info("[analyze] Running heterogeneity analyses (Metro, Remote, Wage)...")
    metro_df = county_panel[county_panel["metro_status"] == "Metro"].copy()
    nonmetro_df = county_panel[county_panel["metro_status"] == "Non-Metro"].copy()
    high_remote_df = county_panel[
        county_panel["remote_group"] == "High Remote-Capable"
    ].copy()
    low_remote_df = county_panel[
        county_panel["remote_group"] == "Low Remote-Capable"
    ].copy()
    high_wage_df = county_panel[
        county_panel["wage_group"] == "High Baseline Wage"
    ].copy()
    low_wage_df = county_panel[
        county_panel["wage_group"] == "Low Baseline Wage"
    ].copy()

    het_metro_emp = _estimate_pooled_did(metro_df, "log_emp", "high_contact_10pp")
    het_nonmetro_emp = _estimate_pooled_did(nonmetro_df, "log_emp", "high_contact_10pp")
    het_metro_wage = _estimate_pooled_did(metro_df, "log_real_wage", "high_contact_10pp")
    het_nonmetro_wage = _estimate_pooled_did(
        nonmetro_df, "log_real_wage", "high_contact_10pp"
    )
    het_high_remote = _estimate_pooled_did(
        high_remote_df, "log_emp", "high_contact_10pp"
    )
    het_low_remote = _estimate_pooled_did(
        low_remote_df, "log_emp", "high_contact_10pp"
    )
    het_high_wage = _estimate_pooled_did(high_wage_df, "log_emp", "high_contact_10pp")
    het_low_wage = _estimate_pooled_did(low_wage_df, "log_emp", "high_contact_10pp")

    es_metro_emp = _estimate_event_study(
        metro_df, quarters_df, y_col="log_emp", treat_col="high_contact_10pp"
    )
    es_nonmetro_emp = _estimate_event_study(
        nonmetro_df, quarters_df, y_col="log_emp", treat_col="high_contact_10pp"
    )

    # 6. Descriptive Summaries & Key Checkpoints
    hc_pct = county_meta["high_contact_share_2019"] * 100.0
    latest_county = county_panel[county_panel["yq"] == latest_yq]
    rec_pcts = latest_county["emp_pct_vs_2019"]
    share_recovered = float((rec_pcts >= 0.0).mean() * 100.0)

    def _us_val(code: str, yq: str, col: str) -> float:
        sub = us_panel[(us_panel["industry_code"] == code) & (us_panel["yq"] == yq)]
        return round(float(sub[col].iloc[0]), 2) if not sub.empty else float("nan")

    # Find post-2020Q1 trough in event-study employment
    post_es_emp = [r for r in es_emp["series"] if r["t_idx"] >= 2020 * 4 + 2]
    trough_row = min(post_es_emp, key=lambda r: float(r["coef"]))
    latest_emp_row = es_emp["series"][-1]
    q2_2020_wage_row = next(
        (r for r in es_wage["series"] if r["yq"] == "2020 Q2"), es_wage["series"][-1]
    )
    latest_wage_row = es_wage["series"][-1]
    q2_2020_estab_row = next(
        (r for r in es_estabs["series"] if r["yq"] == "2020 Q2"),
        es_estabs["series"][-1],
    )
    post_es_estab = [r for r in es_estabs["series"] if r["t_idx"] >= 2020 * 4 + 2]
    trough_estab_row = (
        min(post_es_estab, key=lambda r: float(r["coef"]))
        if post_es_estab
        else q2_2020_estab_row
    )
    latest_estab_row = es_estabs["series"][-1]

    # State summary at latest quarter (excluding nothing for state totals, plus county exposure mean)
    st_latest = state_panel[
        (state_panel["industry_code"] == "10") & (state_panel["yq"] == latest_yq)
    ].copy()
    st_hc = (
        county_meta.groupby("state_fips", as_index=False)
        .agg(
            n_counties=("area_fips", "nunique"),
            mean_hc_pct=("high_contact_share_2019", lambda s: float(s.mean() * 100.0)),
            base_emp_2019=("base_emp_2019", "sum"),
        )
    )
    st_summary_df = (
        st_latest.merge(st_hc, on="state_fips", how="left")
        .dropna(subset=["emp_pct_vs_2019"])
        .sort_values("emp_pct_vs_2019", ascending=False)
    )

    top_state = st_summary_df.iloc[0]
    bottom_state = st_summary_df.iloc[-1]
    st_hc_sorted = st_summary_df.dropna(subset=["mean_hc_pct"]).sort_values(
        "mean_hc_pct", ascending=False
    )
    top_hc_state = st_hc_sorted.iloc[0]

    results_flat: dict[str, object] = {
        **clean_summary,
        "hc_share_mean_pct": round(float(hc_pct.mean()), 2),
        "hc_share_sd_pct": round(float(hc_pct.std()), 2),
        "hc_share_p10_pct": round(float(hc_pct.quantile(0.10)), 2),
        "hc_share_p50_pct": round(float(hc_pct.quantile(0.50)), 2),
        "hc_share_p90_pct": round(float(hc_pct.quantile(0.90)), 2),
        "base_wage_2019_mean": round(float(county_meta["base_wage_2019"].mean()), 2),
        "us_emp_trough_pct": _us_val("10", "2020 Q2", "emp_pct_vs_2019"),
        "us_emp_latest_pct": _us_val("10", latest_yq, "emp_pct_vs_2019"),
        "us_wage_latest_pct": _us_val("10", latest_yq, "wage_pct_vs_2019"),
        "us_72_trough_pct": _us_val("72", "2020 Q2", "emp_pct_vs_2019"),
        "us_72_latest_pct": _us_val("72", latest_yq, "emp_pct_vs_2019"),
        "us_72_wage_latest_pct": _us_val("72", latest_yq, "wage_pct_vs_2019"),
        "us_54_latest_pct": _us_val("54", latest_yq, "emp_pct_vs_2019"),
        "us_62_latest_pct": _us_val("62", latest_yq, "emp_pct_vs_2019"),
        "us_31_33_latest_pct": _us_val("31-33", latest_yq, "emp_pct_vs_2019"),
        "us_44_45_latest_pct": _us_val("44-45", latest_yq, "emp_pct_vs_2019"),
        "us_71_latest_pct": _us_val("71", latest_yq, "emp_pct_vs_2019"),
        "us_23_latest_pct": _us_val("23", latest_yq, "emp_pct_vs_2019"),
        "county_q4_emp_recovery_p25_pct": round(float(rec_pcts.quantile(0.25)), 2),
        "county_q4_emp_recovery_p50_pct": round(float(rec_pcts.quantile(0.50)), 2),
        "county_q4_emp_recovery_p75_pct": round(float(rec_pcts.quantile(0.75)), 2),
        "county_share_recovered_pct": round(share_recovered, 1),
        "es_emp_pretrend_p": es_emp["pretrend_p"],
        "es_wage_pretrend_p": es_wage["pretrend_p"],
        "es_estab_pretrend_p": es_estabs["pretrend_p"],
        "es_emp_trough_qtr": str(trough_row["yq"]),
        "es_emp_trough_coef": trough_row["coef"],
        "es_emp_trough_se": trough_row["se"],
        "es_emp_trough_p": trough_row["p"],
        "es_emp_latest_coef": latest_emp_row["coef"],
        "es_emp_latest_se": latest_emp_row["se"],
        "es_emp_latest_p": latest_emp_row["p"],
        "es_wage_2020q2_coef": q2_2020_wage_row["coef"],
        "es_wage_2020q2_se": q2_2020_wage_row["se"],
        "es_wage_2020q2_p": q2_2020_wage_row["p"],
        "es_wage_latest_coef": latest_wage_row["coef"],
        "es_wage_latest_se": latest_wage_row["se"],
        "es_wage_latest_p": latest_wage_row["p"],
        "es_estab_trough_coef": trough_estab_row["coef"],
        "es_estab_trough_se": trough_estab_row["se"],
        "es_estab_latest_coef": latest_estab_row["coef"],
        "es_estab_latest_se": latest_estab_row["se"],
        "es_estab_latest_p": latest_estab_row["p"],
        "did_emp_acute_coef": did_emp["acute"]["coef"],
        "did_emp_acute_se": did_emp["acute"]["se"],
        "did_emp_acute_p": did_emp["acute"]["p"],
        "did_emp_reopen_coef": did_emp["reopen"]["coef"],
        "did_emp_reopen_se": did_emp["reopen"]["se"],
        "did_emp_reopen_p": did_emp["reopen"]["p"],
        "did_emp_late_coef": did_emp["late"]["coef"],
        "did_emp_late_se": did_emp["late"]["se"],
        "did_emp_late_p": did_emp["late"]["p"],
        "did_emp_r2_within": did_emp["r2_within"],
        "did_wage_acute_coef": did_wage["acute"]["coef"],
        "did_wage_acute_se": did_wage["acute"]["se"],
        "did_wage_acute_p": did_wage["acute"]["p"],
        "did_wage_reopen_coef": did_wage["reopen"]["coef"],
        "did_wage_reopen_se": did_wage["reopen"]["se"],
        "did_wage_reopen_p": did_wage["reopen"]["p"],
        "did_wage_late_coef": did_wage["late"]["coef"],
        "did_wage_late_se": did_wage["late"]["se"],
        "did_wage_late_p": did_wage["late"]["p"],
        "did_wage_r2_within": did_wage["r2_within"],
        "did_estab_acute_coef": did_estabs["acute"]["coef"],
        "did_estab_acute_se": did_estabs["acute"]["se"],
        "did_estab_acute_p": did_estabs["acute"]["p"],
        "did_estab_reopen_coef": did_estabs["reopen"]["coef"],
        "did_estab_reopen_se": did_estabs["reopen"]["se"],
        "did_estab_reopen_p": did_estabs["reopen"]["p"],
        "did_estab_late_coef": did_estabs["late"]["coef"],
        "did_estab_late_se": did_estabs["late"]["se"],
        "did_estab_late_p": did_estabs["late"]["p"],
        "did_estab_r2_within": did_estabs["r2_within"],
        "td_n_obs": int(td_emp_res.nobs),
        "td_n_counties": len(valid_sec_fips),
        "td_hc_sector_acute_coef": _extract_coef_dict(td_emp_res, sec_phase_cols[1])["coef"],
        "td_hc_sector_acute_se": _extract_coef_dict(td_emp_res, sec_phase_cols[1])["se"],
        "td_hc_sector_late_coef": _extract_coef_dict(td_emp_res, sec_phase_cols[3])["coef"],
        "td_hc_sector_late_se": _extract_coef_dict(td_emp_res, sec_phase_cols[3])["se"],
        "td_hc_sector_wage_late_coef": _extract_coef_dict(td_wage_res, sec_phase_cols[3])["coef"],
        "td_hc_sector_wage_late_se": _extract_coef_dict(td_wage_res, sec_phase_cols[3])["se"],
        "het_metro_n_counties": int(metro_df["area_fips"].nunique()),
        "het_nonmetro_n_counties": int(nonmetro_df["area_fips"].nunique()),
        "het_metro_emp_acute_coef": het_metro_emp["acute"]["coef"],
        "het_metro_emp_acute_se": het_metro_emp["acute"]["se"],
        "het_metro_emp_late_coef": het_metro_emp["late"]["coef"],
        "het_metro_emp_late_se": het_metro_emp["late"]["se"],
        "het_nonmetro_emp_acute_coef": het_nonmetro_emp["acute"]["coef"],
        "het_nonmetro_emp_acute_se": het_nonmetro_emp["acute"]["se"],
        "het_nonmetro_emp_late_coef": het_nonmetro_emp["late"]["coef"],
        "het_nonmetro_emp_late_se": het_nonmetro_emp["late"]["se"],
        "het_metro_wage_late_coef": het_metro_wage["late"]["coef"],
        "het_metro_wage_late_se": het_metro_wage["late"]["se"],
        "het_nonmetro_wage_late_coef": het_nonmetro_wage["late"]["coef"],
        "het_nonmetro_wage_late_se": het_nonmetro_wage["late"]["se"],
        "het_high_remote_emp_late_coef": het_high_remote["late"]["coef"],
        "het_high_remote_emp_late_se": het_high_remote["late"]["se"],
        "het_low_remote_emp_late_coef": het_low_remote["late"]["coef"],
        "het_low_remote_emp_late_se": het_low_remote["late"]["se"],
        "het_high_wage_emp_late_coef": het_high_wage["late"]["coef"],
        "het_high_wage_emp_late_se": het_high_wage["late"]["se"],
        "het_low_wage_emp_late_coef": het_low_wage["late"]["coef"],
        "het_low_wage_emp_late_se": het_low_wage["late"]["se"],
        "rob_state_cluster_acute_coef": rob_specs["state_cluster"]["acute"]["coef"],
        "rob_state_cluster_acute_se": rob_specs["state_cluster"]["acute"]["se"],
        "rob_state_cluster_late_coef": rob_specs["state_cluster"]["late"]["coef"],
        "rob_state_cluster_late_se": rob_specs["state_cluster"]["late"]["se"],
        "rob_weighted_acute_coef": rob_specs["weighted"]["acute"]["coef"],
        "rob_weighted_acute_se": rob_specs["weighted"]["acute"]["se"],
        "rob_weighted_late_coef": rob_specs["weighted"]["late"]["coef"],
        "rob_weighted_late_se": rob_specs["weighted"]["late"]["se"],
        "rob_controls_acute_coef": rob_specs["controls"]["acute"]["coef"],
        "rob_controls_acute_se": rob_specs["controls"]["acute"]["se"],
        "rob_controls_late_coef": rob_specs["controls"]["late"]["coef"],
        "rob_controls_late_se": rob_specs["controls"]["late"]["se"],
        "rob_naics72_acute_coef": rob_specs["naics72_only"]["acute"]["coef"],
        "rob_naics72_acute_se": rob_specs["naics72_only"]["acute"]["se"],
        "rob_naics72_late_coef": rob_specs["naics72_only"]["late"]["coef"],
        "rob_naics72_late_se": rob_specs["naics72_only"]["late"]["se"],
        "rob_ex72_acute_coef": rob_specs["ex72"]["acute"]["coef"],
        "rob_ex72_acute_se": rob_specs["ex72"]["acute"]["se"],
        "rob_ex72_late_coef": rob_specs["ex72"]["late"]["coef"],
        "rob_ex72_late_se": rob_specs["ex72"]["late"]["se"],
        "rob_trimmed_acute_coef": rob_specs["trimmed"]["acute"]["coef"],
        "rob_trimmed_acute_se": rob_specs["trimmed"]["acute"]["se"],
        "rob_trimmed_late_coef": rob_specs["trimmed"]["late"]["coef"],
        "rob_trimmed_late_se": rob_specs["trimmed"]["late"]["se"],
        "rob_bartik_corr": round(bartik_corr, 4),
        "rob_bartik_iv_slope": bartik_coef["coef"],
        "rob_bartik_iv_se": bartik_coef["se"],
        "top_state_emp_name": str(top_state["state_name"]),
        "top_state_emp_pct": round(float(top_state["emp_pct_vs_2019"]), 2),
        "bottom_state_emp_name": str(bottom_state["state_name"]),
        "bottom_state_emp_pct": round(float(bottom_state["emp_pct_vs_2019"]), 2),
        "top_state_hc_name": str(top_hc_state["state_name"]),
        "top_state_hc_pct": round(float(top_hc_state["mean_hc_pct"]), 2),
    }

    payload = {
        "results": results_flat,
        "quarters": quarters_df["yq"].tolist(),
        "event_studies": {
            "log_emp_baseline": es_emp,
            "log_real_wage_baseline": es_wage,
            "log_estabs_baseline": es_estabs,
            "log_emp_state_cluster": es_emp_state_cl,
            "log_emp_weighted": es_emp_weighted,
            "log_emp_controls": es_emp_controls,
            "log_emp_naics72": es_emp_naics72,
            "log_emp_trimmed": es_emp_trimmed,
            "log_emp_metro": es_metro_emp,
            "log_emp_nonmetro": es_nonmetro_emp,
        },
        "pooled_did": {
            "log_emp": did_emp,
            "log_real_wage": did_wage,
            "log_estabs": did_estabs,
        },
        "heterogeneity": {
            "metro_emp": het_metro_emp,
            "nonmetro_emp": het_nonmetro_emp,
            "metro_wage": het_metro_wage,
            "nonmetro_wage": het_nonmetro_wage,
            "high_remote_emp": het_high_remote,
            "low_remote_emp": het_low_remote,
            "high_wage_emp": het_high_wage,
            "low_wage_emp": het_low_wage,
        },
        "robustness": [
            {"id": "baseline", "label": "Baseline (County×Qtr & State×Time FE, County SEs)", **rob_specs["baseline"]},
            {"id": "state_cluster", "label": "State-Clustered Standard Errors", **rob_specs["state_cluster"]},
            {"id": "weighted", "label": "2019 Employment-Weighted WLS", **rob_specs["weighted"]},
            {"id": "controls", "label": "+ Pre-Trend & Sector Controls × Post", **rob_specs["controls"]},
            {"id": "naics72_only", "label": "Hospitality Only (NAICS 72 Exposure)", **rob_specs["naics72_only"]},
            {"id": "ex72", "label": "Leave-Out Hospitality (Retail + Arts/Rec)", **rob_specs["ex72"]},
            {"id": "trimmed", "label": "Trimmed 1st–99th Pctile Exposure", **rob_specs["trimmed"]},
        ],
        "triple_diff": {
            "n_obs": int(td_emp_res.nobs),
            "n_counties": len(valid_sec_fips),
            "log_emp": {
                "acute": _extract_coef_dict(td_emp_res, sec_phase_cols[1]),
                "reopen": _extract_coef_dict(td_emp_res, sec_phase_cols[2]),
                "late": _extract_coef_dict(td_emp_res, sec_phase_cols[3]),
            },
            "log_real_wage": {
                "acute": _extract_coef_dict(td_wage_res, sec_phase_cols[1]),
                "reopen": _extract_coef_dict(td_wage_res, sec_phase_cols[2]),
                "late": _extract_coef_dict(td_wage_res, sec_phase_cols[3]),
            },
        },
        "state_summary": [
            {
                "state_fips": str(r["state_fips"]),
                "state_abbr": str(r["state_abbr"]),
                "state_name": str(r["state_name"]),
                "emp_pct_vs_2019": round(float(r["emp_pct_vs_2019"]), 2),
                "wage_pct_vs_2019": round(float(r["wage_pct_vs_2019"]), 2),
                "estabs_pct_vs_2019": round(float(r["estabs_pct_vs_2019"]), 2),
                "mean_hc_pct": round(float(r["mean_hc_pct"]), 2) if pd.notna(r["mean_hc_pct"]) else None,
                "n_counties": int(r["n_counties"]) if pd.notna(r["n_counties"]) else 0,
            }
            for _, r in st_summary_df.iterrows()
        ],
    }

    sanitized = _sanitize_json(payload)
    (DATA_PROCESSED_DIR / "analysis_payload.json").write_text(
        json.dumps(sanitized, indent=2, allow_nan=False), encoding="utf-8"
    )
    LOGGER.info("[analyze] Analysis complete; payload saved to data/processed/analysis_payload.json")
    return sanitized
