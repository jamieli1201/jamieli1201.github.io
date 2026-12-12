"""
econometrics.py — Panel fixed-effects deposit-beta pass-through, Jordà (2005)
local projections, and discrete-time two-regime survival/hazard models.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import PanelOLS

LOG = logging.getLogger("econometrics")

HAZARD_FEATURES = [
    ("unins_share_dom", "Uninsured Deposits / Dom. Dep. (%)"),
    ("unreal_loss_eq_pos", "Unrealized Sec. Loss / Equity (%)"),
    ("htm_assets_pct", "HTM Securities / Assets (%)"),
    ("log_cash_unins", "Log(1 + Cash / Uninsured Dep.)"),
    ("RBC1AAJ", "Tier 1 Leverage Ratio (%)"),
    ("NCLNLSR", "Noncurrent Loans / Gross Loans (%)"),
    ("cre_constr_assets", "Construction & Land Dev. / Assets (%)"),
    ("brokered_share", "Brokered Deposits / Deposits (%)"),
    ("ROA", "Return on Assets (%)"),
    ("log_assets", "Log Total Assets"),
]


def winsorize(s: pd.Series, lo: float = 0.005, hi: float = 0.995) -> pd.Series:
    valid = s.dropna()
    if valid.empty:
        return s
    q_lo, q_hi = valid.quantile([lo, hi])
    return s.clip(lower=q_lo, upper=q_hi)


def prepare_hazard_frame(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
    df = panel.copy()
    df["unreal_loss_eq_pos"] = np.maximum(-df["total_unreal_eq_pct"].fillna(0.0), 0.0)
    df["htm_assets_pct"] = (df["SCHA"].fillna(0.0) / df["ASSET"].where(df["ASSET"] > 0)) * 100.0
    df["log_cash_unins"] = np.log1p(df["cash_to_unins"].clip(lower=0.0, upper=500.0).fillna(0.0) / 100.0)

    feat_cols = [c for c, _ in HAZARD_FEATURES]
    for c in feat_cols:
        df[c] = winsorize(pd.to_numeric(df[c], errors="coerce"), 0.005, 0.995)

    # Global standardization parameters so GFC vs Tightening coefficients are on identical 1-SD scale
    stats: dict[str, tuple[float, float]] = {}
    for c in feat_cols:
        mu = float(df[c].mean())
        sd = float(df[c].std())
        sd = sd if sd > 1e-8 else 1.0
        stats[c] = (mu, sd)
        df[f"z_{c}"] = (df[c] - mu) / sd
    return df, stats


def estimate_deposit_betas(panel: pd.DataFrame) -> dict[str, Any]:
    """
    Two-way FE PanelOLS regressions of quarterly change in domestic deposit cost
    on Fed Funds changes and bank funding characteristics, plus cycle-by-cycle betas.
    """
    df = panel[
        (panel["DEPDOM"] >= 10_000.0)
        & panel["consec_lag1"]
        & panel["d_dep_cost_1q"].notna()
        & panel["d_effr_1q"].notna()
        & panel["unins_share_dom"].notna()
        & panel["nonint_dep_share"].notna()
    ].copy()

    # Lagged cross-sectional bank attributes (t-1) to avoid contemporaneous mechanical feedback
    df = df.sort_values(["CERT", "q_idx"])
    grp = df.groupby("CERT", sort=False)
    df["unins_lag1"] = grp["unins_share_dom"].shift(1)
    df["nonint_lag1"] = grp["nonint_dep_share"].shift(1)
    df["log_assets_lag1"] = grp["log_assets"].shift(1)
    df["ltd_lag1"] = grp["LNLSDEPR"].shift(1)
    df = df.dropna(subset=["unins_lag1", "nonint_lag1", "log_assets_lag1", "ltd_lag1"]).copy()

    df["d_dep_cost_1q_w"] = winsorize(df["d_dep_cost_1q"], 0.005, 0.995)
    df["unins_dm"] = (df["unins_lag1"] - df["unins_lag1"].mean()) / 10.0  # per +10 pp uninsured
    df["nonint_dm"] = (df["nonint_lag1"] - df["nonint_lag1"].mean()) / 10.0  # per +10 pp noninterest
    df["log_assets_dm"] = df["log_assets_lag1"] - df["log_assets_lag1"].mean()
    df["ltd_dm"] = (winsorize(df["ltd_lag1"], 0.01, 0.99) - df["ltd_lag1"].mean()) / 10.0

    df["d_effr_x_unins"] = df["d_effr_1q"] * df["unins_dm"]
    df["d_effr_x_nonint"] = df["d_effr_1q"] * df["nonint_dm"]
    df["d_effr_x_size"] = df["d_effr_1q"] * df["log_assets_dm"]
    df["d_effr_x_ltd"] = df["d_effr_1q"] * df["ltd_dm"]

    p_df = df.set_index(["CERT", "q_idx"])

    # Spec 1: Entity FE (estimates baseline level pass-through + heterogeneity)
    exog1 = sm.add_constant(
        p_df[["d_effr_1q", "d_effr_x_unins", "d_effr_x_nonint", "d_effr_x_size", "d_effr_x_ltd",
              "unins_dm", "nonint_dm", "ltd_dm"]]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod1 = PanelOLS(p_df["d_dep_cost_1q_w"], exog1, entity_effects=True, drop_absorbed=True)
        res1 = mod1.fit(cov_type="clustered", cluster_entity=True, cluster_time=True)

        # Spec 2: Two-way FE (Entity + Time FE)
        exog2 = p_df[["d_effr_x_unins", "d_effr_x_nonint", "d_effr_x_size", "d_effr_x_ltd",
                      "unins_dm", "nonint_dm", "ltd_dm"]]
        mod2 = PanelOLS(p_df["d_dep_cost_1q_w"], exog2, entity_effects=True, time_effects=True, drop_absorbed=True)
        res2 = mod2.fit(cov_type="clustered", cluster_entity=True, cluster_time=True)

    def _pack_res(res) -> dict[str, Any]:
        out = {
            "n_obs": int(res.nobs),
            "r2_within": float(res.rsquared_within),
            "params": {},
        }
        for name in res.params.index:
            if name == "const":
                continue
            out["params"][name] = {
                "coef": float(res.params[name]),
                "se": float(res.std_errors[name]),
                "t": float(res.tstats[name]),
                "p": float(res.pvalues[name]),
            }
        return out

    # Cumulative cycle-by-cycle deposit betas (trough -> peak of each tightening cycle)
    cycles = [
        ("2004-2006 Cycle", "2004Q1", "2006Q4"),
        ("2015-2019 Cycle", "2015Q3", "2019Q1"),
        ("2022-2024 Cycle", "2021Q4", "2024Q2"),
    ]
    cycle_rows = []
    macro_q = (
        panel[["quarter_str", "q_idx", "effr"]]
        .drop_duplicates("quarter_str")
        .set_index("quarter_str")
    )
    for label, q_start, q_end in cycles:
        if q_start not in macro_q.index or q_end not in macro_q.index:
            continue
        d_effr_cyc = float(macro_q.loc[q_end, "effr"] - macro_q.loc[q_start, "effr"])
        s0 = panel[(panel["quarter_str"] == q_start) & (panel["DEPDOM"] >= 10_000.0)].set_index("CERT")
        s1 = panel[(panel["quarter_str"] == q_end) & (panel["DEPDOM"] >= 10_000.0)].set_index("CERT")
        common = s0.index.intersection(s1.index)
        if len(common) < 50 or abs(d_effr_cyc) < 0.25:
            continue
        c0 = s0.loc[common]
        c1 = s1.loc[common]
        d_cost = (c1["dep_cost_ann"] - c0["dep_cost_ann"]).dropna()
        d_cost = d_cost[d_cost.between(-2.0, 10.0)]
        common_v = d_cost.index
        w_start = c0.loc[common_v, "DEPDOM"].sum()
        w_cost_0 = (c0.loc[common_v, "dep_cost_ann"] * c0.loc[common_v, "DEPDOM"]).sum() / w_start
        w_cost_1 = (c1.loc[common_v, "dep_cost_ann"] * c0.loc[common_v, "DEPDOM"]).sum() / w_start
        agg_beta = float((w_cost_1 - w_cost_0) / d_effr_cyc)
        med_beta = float(d_cost.median() / d_effr_cyc)

        # By size tier & uninsured deposit quartile
        tier_betas = {}
        for tier, grp_idx in c0.loc[common_v].groupby("size_tier").groups.items():
            idx_list = list(grp_idx)
            if len(idx_list) >= 10:
                w0 = c0.loc[idx_list, "DEPDOM"].sum()
                wc = ((c1.loc[idx_list, "dep_cost_ann"] - c0.loc[idx_list, "dep_cost_ann"]) * c0.loc[idx_list, "DEPDOM"]).sum() / w0
                tier_betas[tier] = {
                    "n_banks": int(len(idx_list)),
                    "weighted_beta": float(wc / d_effr_cyc),
                    "median_beta": float(d_cost.loc[idx_list].median() / d_effr_cyc),
                }

        unins_q = pd.qcut(c0.loc[common_v, "unins_share_dom"].rank(method="first"), 4,
                          labels=["Q1 (Lowest Unins.)", "Q2", "Q3", "Q4 (Highest Unins.)"])
        unins_betas = {}
        for q_lbl, grp_idx in d_cost.groupby(unins_q, observed=False).groups.items():
            idx_list = list(grp_idx)
            w0 = c0.loc[idx_list, "DEPDOM"].sum()
            wc = ((c1.loc[idx_list, "dep_cost_ann"] - c0.loc[idx_list, "dep_cost_ann"]) * c0.loc[idx_list, "DEPDOM"]).sum() / w0
            unins_betas[str(q_lbl)] = {
                "n_banks": int(len(idx_list)),
                "weighted_beta": float(wc / d_effr_cyc),
                "median_beta": float(d_cost.loc[idx_list].median() / d_effr_cyc),
            }

        cycle_rows.append({
            "cycle": label,
            "q_start": q_start,
            "q_end": q_end,
            "n_banks": int(len(common_v)),
            "d_effr_pp": d_effr_cyc,
            "agg_weighted_beta": agg_beta,
            "median_bank_beta": med_beta,
            "by_size_tier": tier_betas,
            "by_unins_quartile": unins_betas,
        })

    return {
        "spec1_entity_fe": _pack_res(res1),
        "spec2_twoway_fe": _pack_res(res2),
        "cycles": cycle_rows,
    }


def estimate_local_projections(panel: pd.DataFrame, max_h: int = 8) -> list[dict[str, Any]]:
    """
    Jordà (2005) local projections for h = 0..max_h quarters:
    Response of (a) Deposit Interest Cost and (b) Net Interest Margin (NIM)
    to a +1.00 pp Fed Funds rate shock, differentiated by top-quartile uninsured deposits.
    """
    df = panel[
        (panel["DEPDOM"] >= 10_000.0)
        & panel["dep_cost_ann"].notna()
        & panel["NIMY"].notna()
        & panel["d_effr_1q"].notna()
        & panel["unins_share_dom"].notna()
    ].sort_values(["CERT", "q_idx"]).reset_index(drop=True)

    # Merge macro lags BEFORE creating groupby/shifts so index stays aligned
    macro_q = (
        df[["q_idx", "effr", "d_effr_1q"]]
        .drop_duplicates("q_idx")
        .sort_values("q_idx")
    )
    macro_q["effr_lag1"] = macro_q["effr"].shift(1)
    macro_q["d_effr_lag1"] = macro_q["d_effr_1q"].shift(1)
    df = df.merge(macro_q[["q_idx", "effr_lag1", "d_effr_lag1"]], on="q_idx", how="left")
    df = df.sort_values(["CERT", "q_idx"]).reset_index(drop=True)

    grp = df.groupby("CERT", sort=False)
    df["consec_lag1"] = (df["q_idx"] - grp["q_idx"].shift(1)) == 1
    df["dep_cost_lag1"] = grp["dep_cost_ann"].shift(1).where(df["consec_lag1"])
    df["nim_lag1"] = grp["NIMY"].shift(1).where(df["consec_lag1"])
    df["unins_lag1"] = grp["unins_share_dom"].shift(1).where(df["consec_lag1"])
    df["log_assets_lag1"] = grp["log_assets"].shift(1).where(df["consec_lag1"])
    df["t1_lev_lag1"] = grp["RBC1AAJ"].shift(1).where(df["consec_lag1"])
    df["d_dep_cost_lag1"] = grp["d_dep_cost_1q"].shift(1).where(df["consec_lag1"])

    # High uninsured indicator (top quartile within quarter t-1)
    q75 = df.groupby("q_idx")["unins_lag1"].transform(lambda s: s.quantile(0.75))
    df["high_unins"] = (df["unins_lag1"] >= q75).astype(float)
    df["shock_x_high_unins"] = df["d_effr_1q"] * df["high_unins"]

    irf_rows: list[dict[str, Any]] = []
    for h in range(0, max_h + 1):
        consec_h = (grp["q_idx"].shift(-h) - df["q_idx"]) == h
        y_cost = (grp["dep_cost_ann"].shift(-h).where(consec_h) - df["dep_cost_lag1"])
        y_nim = (grp["NIMY"].shift(-h).where(consec_h) - df["nim_lag1"])

        sub = df.assign(y_cost=y_cost, y_nim=y_nim).dropna(
            subset=["y_cost", "y_nim", "d_effr_1q", "high_unins", "log_assets_lag1",
                    "t1_lev_lag1", "d_dep_cost_lag1", "effr_lag1", "d_effr_lag1",
                    "UNRATE", "term_spread_10_2"]
        ).copy()
        sub["y_cost"] = winsorize(sub["y_cost"], 0.005, 0.995)
        sub["y_nim"] = winsorize(sub["y_nim"], 0.005, 0.995)

        sub_idx = sub.set_index(["CERT", "q_idx"])
        exog_cols = [
            "d_effr_1q", "shock_x_high_unins", "high_unins",
            "d_dep_cost_lag1", "effr_lag1", "d_effr_lag1",
            "log_assets_lag1", "t1_lev_lag1", "UNRATE", "term_spread_10_2",
        ]
        exog = sm.add_constant(sub_idx[exog_cols])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res_c = PanelOLS(sub_idx["y_cost"], exog, entity_effects=True, drop_absorbed=True).fit(
                cov_type="clustered", cluster_entity=True, cluster_time=True
            )
            res_n = PanelOLS(sub_idx["y_nim"], exog, entity_effects=True, drop_absorbed=True).fit(
                cov_type="clustered", cluster_entity=True, cluster_time=True
            )

        # Compute SE of sum (b_shock + b_interact) using full covariance matrix
        cov_c = res_c.cov
        b_c_base = float(res_c.params["d_effr_1q"])
        b_c_int = float(res_c.params["shock_x_high_unins"])
        se_c_base = float(res_c.std_errors["d_effr_1q"])
        var_c_high = float(
            cov_c.loc["d_effr_1q", "d_effr_1q"]
            + cov_c.loc["shock_x_high_unins", "shock_x_high_unins"]
            + 2.0 * cov_c.loc["d_effr_1q", "shock_x_high_unins"]
        )
        se_c_high = float(np.sqrt(max(var_c_high, 1e-12)))

        cov_n = res_n.cov
        b_n_base = float(res_n.params["d_effr_1q"])
        b_n_int = float(res_n.params["shock_x_high_unins"])
        se_n_base = float(res_n.std_errors["d_effr_1q"])
        var_n_high = float(
            cov_n.loc["d_effr_1q", "d_effr_1q"]
            + cov_n.loc["shock_x_high_unins", "shock_x_high_unins"]
            + 2.0 * cov_n.loc["d_effr_1q", "shock_x_high_unins"]
        )
        se_n_high = float(np.sqrt(max(var_n_high, 1e-12)))

        irf_rows.append({
            "h": h,
            "n_obs": int(res_c.nobs),
            "dep_cost_low_unins": b_c_base,
            "dep_cost_low_se": se_c_base,
            "dep_cost_high_unins": b_c_base + b_c_int,
            "dep_cost_high_se": se_c_high,
            "dep_cost_diff": b_c_int,
            "dep_cost_diff_se": float(res_c.std_errors["shock_x_high_unins"]),
            "nim_low_unins": b_n_base,
            "nim_low_se": se_n_base,
            "nim_high_unins": b_n_base + b_n_int,
            "nim_high_se": se_n_high,
            "nim_diff": b_n_int,
            "nim_diff_se": float(res_n.std_errors["shock_x_high_unins"]),
        })
        LOG.info(
            "Local projection h=%d: DepCost base=%.3f high=%.3f | NIM base=%.3f high=%.3f (n=%d)",
            h, b_c_base, b_c_base + b_c_int, b_n_base, b_n_base + b_n_int, int(res_c.nobs),
        )
    return irf_rows


def _fit_clustered_logit(df_sub: pd.DataFrame, target_col: str, z_cols: list[str], l2_alpha: float = 0.0) -> dict[str, Any]:
    clean = df_sub.dropna(subset=[target_col] + z_cols).copy()
    y = clean[target_col].astype(int)
    X = sm.add_constant(clean[z_cols], has_constant="add")
    n_events = int(y.sum())
    n_banks_event = int(clean.loc[y == 1, "CERT"].nunique())

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if l2_alpha > 0.0:
            # Small ridge penalty when rare events cause quasi-separation
            alpha_vec = np.array([0.0] + [l2_alpha] * len(z_cols))
            res = sm.GLM(y, X, family=sm.families.Binomial()).fit_regularized(
                alpha=alpha_vec, L1_wt=0.0
            )
            params = pd.Series(res.params, index=X.columns)
            eta = np.clip(X.values @ params.values, -30.0, 30.0)
            mu = np.clip(1.0 / (1.0 + np.exp(-eta)), 1e-6, 1.0 - 1e-6)
            W = mu * (1.0 - mu)
            XtWX = X.values.T @ (W[:, None] * X.values) + np.diag(alpha_vec * len(y))
            cov = np.linalg.inv(XtWX)
            score_i = (y.values - mu)[:, None] * X.values
            score_df = pd.DataFrame(score_i, index=clean["CERT"]).groupby(level=0).sum()
            meat = score_df.values.T @ score_df.values
            sandwich = cov @ meat @ cov
            ses = pd.Series(np.sqrt(np.maximum(np.diag(sandwich), 1e-12)), index=X.columns)
            from scipy.stats import norm
            pvals = pd.Series(2.0 * (1.0 - norm.cdf(np.abs(params / ses))), index=X.columns)
            pseudo_r2 = np.nan
        else:
            res = sm.Logit(y, X).fit(
                disp=False,
                maxiter=100,
                cov_type="cluster",
                cov_kwds={"groups": clean["CERT"].values},
            )
            params = res.params
            ses = res.bse
            pvals = res.pvalues
            pseudo_r2 = float(res.prsquared)

    coefs = {}
    for col, label in HAZARD_FEATURES:
        z_name = f"z_{col}"
        b = float(params[z_name])
        se = float(ses[z_name])
        p = float(pvals[z_name])
        coefs[col] = {
            "label": label,
            "beta": b,
            "se": se,
            "p": p,
            "odds_ratio_1sd": float(np.exp(np.clip(b, -10, 10))),
            "ci_low": float(b - 1.96 * se),
            "ci_high": float(b + 1.96 * se),
        }

    return {
        "target": target_col,
        "n_obs": int(len(clean)),
        "n_banks": int(clean["CERT"].nunique()),
        "n_event_quarters": n_events,
        "n_event_banks": n_banks_event,
        "base_rate_pct": float(100.0 * n_events / len(clean)) if len(clean) > 0 else 0.0,
        "pseudo_r2": None if np.isnan(pseudo_r2) else pseudo_r2,
        "penalized": l2_alpha > 0.0,
        "coefficients": coefs,
    }


def estimate_two_regime_hazards(panel: pd.DataFrame) -> dict[str, Any]:
    """
    Estimate discrete-time hazard models (1-SD standardized predictors) across:
      1) Pooled full history (1994–2026)
      2) GFC Credit Crisis wave (2007–2012)
      3) Monetary Tightening era (2022–2026)
    For BOTH:
      - Actual FDIC failure within 4 quarters (fail_next_4q)
      - Acute deposit-flight or failure stress within 4 quarters (stress_next_4q)
    Plus formal regime-shift interaction Wald tests comparing GFC vs. 2022–2026.
    """
    df, _ = prepare_hazard_frame(panel)
    z_cols = [f"z_{c}" for c, _ in HAZARD_FEATURES]

    gfc = df[df["year"].between(2007, 2012)].copy()
    tight = df[df["year"] >= 2022].copy()

    # Actual FDIC failures
    fail_pooled = _fit_clustered_logit(df, "fail_next_4q", z_cols, l2_alpha=0.0)
    fail_gfc = _fit_clustered_logit(gfc, "fail_next_4q", z_cols, l2_alpha=0.0)
    # Tightening era has ~16 unique failed banks (~45-55 pre-failure quarters): use small ridge L2=1e-4 for stability
    fail_tight = _fit_clustered_logit(tight, "fail_next_4q", z_cols, l2_alpha=1e-4)

    # Severe deposit-flight or failure stress (high power in both regimes)
    stress_gfc = _fit_clustered_logit(gfc, "stress_next_4q", z_cols, l2_alpha=0.0)
    stress_tight = _fit_clustered_logit(tight, "stress_next_4q", z_cols, l2_alpha=0.0)

    # Formal interaction test on GFC + Tightening pooled for stress_next_4q
    both = pd.concat([gfc.assign(is_tight=0), tight.assign(is_tight=1)], ignore_index=True)
    both_clean = both.dropna(subset=["stress_next_4q"] + z_cols).copy()
    inter_cols = []
    for zc in z_cols:
        ic = f"{zc}_x_tight"
        both_clean[ic] = both_clean[zc] * both_clean["is_tight"]
        inter_cols.append(ic)
    X_int = sm.add_constant(both_clean[["is_tight"] + z_cols + inter_cols], has_constant="add")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_int = sm.Logit(both_clean["stress_next_4q"].astype(int), X_int).fit(
            disp=False,
            maxiter=100,
            cov_type="cluster",
            cov_kwds={"groups": both_clean["CERT"].values},
        )

    regime_shift_tests = {}
    for col, label in HAZARD_FEATURES:
        ic = f"z_{col}_x_tight"
        regime_shift_tests[col] = {
            "label": label,
            "diff_beta": float(res_int.params[ic]),
            "diff_se": float(res_int.bse[ic]),
            "diff_p": float(res_int.pvalues[ic]),
        }

    return {
        "fail_pooled": fail_pooled,
        "fail_gfc": fail_gfc,
        "fail_tight": fail_tight,
        "stress_gfc": stress_gfc,
        "stress_tight": stress_tight,
        "regime_shift_tests_stress": regime_shift_tests,
    }


def run_econometrics(panel: pd.DataFrame) -> dict[str, Any]:
    LOG.info("Running PanelOLS deposit-beta pass-through models...")
    dep_betas = estimate_deposit_betas(panel)
    LOG.info("Running Jordà (2005) local projections (h=0..8 quarters)...")
    local_proj = estimate_local_projections(panel, max_h=8)
    LOG.info("Running discrete-time two-regime hazard models...")
    hazards = estimate_two_regime_hazards(panel)
    return {
        "deposit_betas": dep_betas,
        "local_projections": local_proj,
        "hazards": hazards,
    }
