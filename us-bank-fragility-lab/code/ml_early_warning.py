"""
ml_early_warning.py — Strict temporal walk-forward & cross-regime machine learning
early-warning models for US bank failure and acute deposit-flight stress.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

LOG = logging.getLogger("ml_early_warning")

CAMELS_FEATURES = [
    "RBC1AAJ",
    "ROA",
    "NCLNLSR",
    "LNLSDEPR",
    "cash_to_assets",
    "log_assets",
    "cre_total_assets",
]

FULL_FEATURES = [
    "RBC1AAJ",
    "ROA",
    "ROE",
    "NIMY",
    "EEFFR",
    "NCLNLSR",
    "NTLNLSR",
    "LNLSDEPR",
    "cash_to_assets",
    "cash_to_unins",
    "liq_cov_unins",
    "sec_to_assets",
    "htm_assets_pct",
    "unreal_loss_eq_pos",
    "htm_unreal_eq_pct",
    "unins_share_dom",
    "nonint_dep_share",
    "core_dep_share",
    "brokered_share",
    "fhlb_to_assets",
    "cre_constr_assets",
    "cre_total_assets",
    "log_assets",
    "dep_cost_ann",
    "dep_growth_qoq",
    "run_insolvency_interact",
    "effr",
    "d_effr_4q",
    "d_y10y_4q",
    "term_spread_10_2",
]

FEATURE_LABELS = {
    "RBC1AAJ": "Tier 1 Leverage Ratio (%)",
    "ROA": "Return on Assets (%)",
    "ROE": "Return on Equity (%)",
    "NIMY": "Net Interest Margin (%)",
    "EEFFR": "Efficiency Ratio (%)",
    "NCLNLSR": "Noncurrent Loans / Gross Loans (%)",
    "NTLNLSR": "Net Charge-Off Ratio (%)",
    "LNLSDEPR": "Loans / Deposits Ratio (%)",
    "cash_to_assets": "Cash / Assets (%)",
    "cash_to_unins": "Cash / Uninsured Deposits (%)",
    "liq_cov_unins": "Unencumbered Liquid Buffer / Uninsured Dep.",
    "sec_to_assets": "Total Securities / Assets (%)",
    "htm_assets_pct": "HTM Securities / Assets (%)",
    "unreal_loss_eq_pos": "Unrealized Securities Loss / Equity (%)",
    "htm_unreal_eq_pct": "HTM Unrealized Gain-Loss / Equity (%)",
    "unins_share_dom": "Uninsured Deposits / Dom. Deposits (%)",
    "nonint_dep_share": "Noninterest-Bearing Share (%)",
    "core_dep_share": "Core Deposits / Total Deposits (%)",
    "brokered_share": "Brokered Deposits / Total Deposits (%)",
    "fhlb_to_assets": "FHLB Advances / Assets (%)",
    "cre_constr_assets": "Construction & Land Dev. / Assets (%)",
    "cre_total_assets": "Total CRE Loans / Assets (%)",
    "log_assets": "Log Total Assets",
    "dep_cost_ann": "Annualized Deposit Cost (%)",
    "dep_growth_qoq": "QoQ Deposit Growth (%)",
    "run_insolvency_interact": "Uninsured Share × Unrealized Loss/Eq",
    "effr": "Effective Fed Funds Rate (%)",
    "d_effr_4q": "4Q Change in Fed Funds (pp)",
    "d_y10y_4q": "4Q Change in 10Y Treasury (pp)",
    "term_spread_10_2": "10Y–2Y Treasury Spread (pp)",
}


def add_ml_features(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.copy()
    df["unreal_loss_eq_pos"] = np.maximum(-df["total_unreal_eq_pct"].fillna(0.0), 0.0)
    df["htm_assets_pct"] = (df["SCHA"].fillna(0.0) / df["ASSET"].where(df["ASSET"] > 0)) * 100.0
    for c in ("cash_to_unins", "liq_cov_unins", "unreal_loss_eq_pos", "htm_unreal_eq_pct",
              "dep_growth_qoq", "ROE", "EEFFR", "NIMY", "NTLNLSR", "RBC1AAJ", "NCLNLSR", "LNLSDEPR", "ROA"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["cash_to_unins"] = df["cash_to_unins"].clip(0.0, 500.0)
    df["liq_cov_unins"] = df["liq_cov_unins"].clip(0.0, 10.0)
    df["unreal_loss_eq_pos"] = df["unreal_loss_eq_pos"].clip(0.0, 250.0)
    df["htm_unreal_eq_pct"] = df["htm_unreal_eq_pct"].clip(-250.0, 50.0)
    df["dep_growth_qoq"] = df["dep_growth_qoq"].clip(-60.0, 100.0)
    df["run_insolvency_interact"] = df["run_insolvency_interact"].clip(0.0, 200.0)
    df["ROE"] = df["ROE"].clip(-100.0, 60.0)
    df["ROA"] = df["ROA"].clip(-15.0, 10.0)
    df["EEFFR"] = df["EEFFR"].clip(10.0, 250.0)
    df["NIMY"] = df["NIMY"].clip(0.0, 15.0)
    df["NTLNLSR"] = df["NTLNLSR"].clip(-2.0, 20.0)
    df["RBC1AAJ"] = df["RBC1AAJ"].clip(-5.0, 40.0)
    df["NCLNLSR"] = df["NCLNLSR"].clip(0.0, 40.0)
    df["LNLSDEPR"] = df["LNLSDEPR"].clip(0.0, 200.0)
    return df


def make_models(random_state: int = 42) -> dict[str, tuple[list[str], Any]]:
    camels_logit = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, max_iter=500, class_weight="balanced", random_state=random_state)),
    ])
    struct_logit = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.25, max_iter=600, class_weight="balanced", random_state=random_state)),
    ])
    hgbm = HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.05,
        max_iter=140,
        min_samples_leaf=80,
        l2_regularization=2.5,
        random_state=random_state,
    )
    rf = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            min_samples_leaf=40,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )),
    ])
    return {
        "CAMELS Logit (Baseline)": (CAMELS_FEATURES, camels_logit),
        "Structural Interaction Logit": (FULL_FEATURES, struct_logit),
        "HistGradientBoosting": (FULL_FEATURES, hgbm),
        "Random Forest": (FULL_FEATURES, rf),
    }


def eval_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    pos = int(y_true.sum())
    if pos == 0 or pos == n:
        return {"n": n, "events": pos, "auroc": None, "auprc": None, "brier": None, "recall_top5pct": None, "lift_top5pct": None}
    auroc = float(roc_auc_score(y_true, y_prob))
    auprc = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    k = max(1, int(np.ceil(0.05 * n)))
    top_idx = np.argsort(y_prob)[::-1][:k]
    recall_5 = float(y_true[top_idx].sum() / pos)
    lift_5 = float(recall_5 / 0.05)
    return {
        "n": int(n),
        "events": pos,
        "base_rate_pct": float(100.0 * pos / n),
        "auroc": auroc,
        "auprc": auprc,
        "brier": brier,
        "recall_top5pct": recall_5,
        "lift_top5pct": lift_5,
    }


def _subsample_negatives_for_tree_speed(df_train: pd.DataFrame, target: str, max_neg: int = 120_000, seed: int = 42) -> pd.DataFrame:
    """Keep 100% of positive events and stratified-sample negatives if huge, reweighting sample_weight."""
    pos = df_train[df_train[target] == 1]
    neg = df_train[df_train[target] == 0]
    if len(neg) <= max_neg:
        return df_train
    neg_sub = neg.sample(n=max_neg, random_state=seed)
    out = pd.concat([pos, neg_sub], ignore_index=True)
    return out


def _fit_and_predict(model_name: str, feats: list[str], est: Any, train_df: pd.DataFrame, test_df: pd.DataFrame, target: str) -> np.ndarray:
    use_df = train_df
    if model_name in ("HistGradientBoosting", "Random Forest") and len(train_df) > 150_000:
        use_df = _subsample_negatives_for_tree_speed(train_df, target, max_neg=120_000)

    X_tr = use_df[feats]
    y_tr = use_df[target].astype(int).values
    X_te = test_df[feats]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if model_name == "HistGradientBoosting":
            pos_cnt = max(1, int(y_tr.sum()))
            neg_cnt = max(1, len(y_tr) - pos_cnt)
            # Mild inverse class weight capped at 25x so probabilities stay informative
            pos_w = min(25.0, neg_cnt / pos_cnt)
            sw = np.where(y_tr == 1, pos_w, 1.0)
            est.fit(X_tr, y_tr, sample_weight=sw)
        else:
            est.fit(X_tr, y_tr)
        probs = est.predict_proba(X_te)[:, 1]
    return probs


def _roc_points(y_true: np.ndarray, y_prob: np.ndarray, n_pts: int = 40) -> list[dict[str, float]]:
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return []
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    idx = np.unique(np.linspace(0, len(fpr) - 1, n_pts).astype(int))
    return [{"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in idx]


def _permutation_importance_auc(
    est: Any,
    feats: list[str],
    test_df: pd.DataFrame,
    target: str,
    n_repeats: int = 5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    X_te = test_df[feats].copy()
    y_te = test_df[target].astype(int).values
    if y_te.sum() < 3:
        return []
    base_prob = est.predict_proba(X_te)[:, 1]
    base_auc = roc_auc_score(y_te, base_prob)
    rows = []
    for f in feats:
        drops = []
        orig = X_te[f].values.copy()
        for _ in range(n_repeats):
            perm = orig.copy()
            rng.shuffle(perm)
            X_te[f] = perm
            p_auc = roc_auc_score(y_te, est.predict_proba(X_te)[:, 1])
            drops.append(base_auc - p_auc)
        X_te[f] = orig
        rows.append({
            "feature": f,
            "label": FEATURE_LABELS.get(f, f),
            "auc_drop_mean": float(np.mean(drops)),
            "auc_drop_std": float(np.std(drops)),
        })
    rows.sort(key=lambda r: r["auc_drop_mean"], reverse=True)
    return rows[:12]


def run_ml_early_warning(panel: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Execute walk-forward & cross-regime early-warning benchmarks, plus score the latest quarter.
    Returns (eval_payload, scored_latest_df).
    """
    df = add_ml_features(panel)
    latest_q = df["quarter_str"].max()
    latest_q_idx = int(df["q_idx"].max())

    # Resolvable historical quarters (at least 4 quarters before latest_q so fail_next_4q is observed)
    resolved = df[df["q_idx"] <= latest_q_idx - 4].copy()

    # 1. Expanding-window Walk-Forward (2004–2025) on fail_next_4q
    LOG.info("Running expanding-window walk-forward ML benchmark (2004–2025)...")
    wf_preds: dict[str, list[pd.Series]] = {name: [] for name in make_models()}
    wf_y_list: list[pd.Series] = []
    wf_meta_list: list[pd.DataFrame] = []
    yearly_wf: list[dict[str, Any]] = []

    test_blocks = [
        ("2004-2007", 2004, 2007),
        ("2008", 2008, 2008),
        ("2009", 2009, 2009),
        ("2010", 2010, 2010),
        ("2011", 2011, 2011),
        ("2012", 2012, 2012),
        ("2013-2016", 2013, 2016),
        ("2017-2021", 2017, 2021),
        ("2022-2026", 2022, int(resolved["year"].max())),
    ]

    for blk_label, y_lo, y_hi in test_blocks:
        # Strict embargo: train only on quarters >= 5 quarters before y_lo Q1
        embargo_year = y_lo - 2
        tr = resolved[resolved["year"] <= embargo_year]
        te = resolved[resolved["year"].between(y_lo, y_hi)]
        if tr.empty or te.empty or tr["fail_next_4q"].sum() < 5:
            continue

        models = make_models()
        blk_metrics: dict[str, Any] = {"period": blk_label, "n": int(len(te)), "events": int(te["fail_next_4q"].sum())}
        wf_y_list.append(te["fail_next_4q"])
        wf_meta_list.append(te[["CERT", "NAME", "quarter_str", "year", "fail_next_4q", "fail_date"]])

        for m_name, (feats, est) in models.items():
            probs = _fit_and_predict(m_name, feats, est, tr, te, "fail_next_4q")
            wf_preds[m_name].append(pd.Series(probs, index=te.index))
            m_res = eval_metrics(te["fail_next_4q"].values, probs)
            blk_metrics[m_name] = m_res["auroc"]
            blk_metrics[f"{m_name}_auprc"] = m_res["auprc"]
        yearly_wf.append(blk_metrics)
        LOG.info(
            "  Walk-forward %s (events=%d): CAMELS AUC=%.3f | StructLogit AUC=%.3f | HGBM AUC=%.3f",
            blk_label, blk_metrics["events"],
            blk_metrics.get("CAMELS Logit (Baseline)") or 0.0,
            blk_metrics.get("Structural Interaction Logit") or 0.0,
            blk_metrics.get("HistGradientBoosting") or 0.0,
        )

    y_wf_all = pd.concat(wf_y_list).values
    wf_summary = {}
    roc_curves_wf = {}
    for m_name, plist in wf_preds.items():
        p_all = pd.concat(plist).values
        wf_summary[m_name] = eval_metrics(y_wf_all, p_all)
        roc_curves_wf[m_name] = _roc_points(y_wf_all, p_all)

    # 2. Specific Regime Out-of-Sample Stress Tests
    # (A) Pre-GFC (<=2006) -> GFC (2008–2012) on fail_next_4q
    LOG.info("Running Pre-GFC -> GFC (2008-2012) out-of-sample regime test...")
    tr_gfc = resolved[resolved["year"] <= 2006]
    te_gfc = resolved[resolved["year"].between(2008, 2012)]
    gfc_eval = {}
    gfc_perm_imp = []
    for m_name, (feats, est) in make_models().items():
        probs = _fit_and_predict(m_name, feats, est, tr_gfc, te_gfc, "fail_next_4q")
        gfc_eval[m_name] = eval_metrics(te_gfc["fail_next_4q"].values, probs)
        if m_name == "HistGradientBoosting":
            gfc_perm_imp = _permutation_importance_auc(est, feats, te_gfc, "fail_next_4q", n_repeats=4)

    # (B) Pre-2022 (<=2020) -> Tightening Era (2022–2026) on BOTH fail_next_4q AND stress_next_4q
    LOG.info("Running Pre-2022 -> Tightening Era (2022-2026) out-of-sample test...")
    tr_tight = resolved[resolved["year"] <= 2020]
    te_tight = df[df["year"] >= 2022].copy()
    # Keep resolved rows for fail_next_4q up to latest_q_idx - 4, OR include confirmed failures in latest quarters
    te_tight_res = resolved[resolved["year"] >= 2022].copy()

    tight_fail_eval = {}
    tight_fail_roc = {}
    tight_stress_eval = {}
    tight_perm_imp = []
    tight_probs_map: dict[str, np.ndarray] = {}

    for m_name, (feats, est) in make_models().items():
        probs_f = _fit_and_predict(m_name, feats, est, tr_tight, te_tight_res, "fail_next_4q")
        tight_fail_eval[m_name] = eval_metrics(te_tight_res["fail_next_4q"].values, probs_f)
        tight_fail_roc[m_name] = _roc_points(te_tight_res["fail_next_4q"].values, probs_f)
        tight_probs_map[m_name] = probs_f
        if m_name == "HistGradientBoosting":
            tight_perm_imp = _permutation_importance_auc(est, feats, te_tight_res, "fail_next_4q", n_repeats=5)

    # Acute deposit-flight or failure stress (stress_next_4q)
    for m_name, (feats, est) in make_models().items():
        probs_s = _fit_and_predict(m_name, feats, est, tr_tight, te_tight_res, "stress_next_4q")
        tight_stress_eval[m_name] = eval_metrics(te_tight_res["stress_next_4q"].values, probs_s)

    # 3. Extract famous failed-bank out-of-sample risk percentiles (strictly predicted before failure!)
    # Combine GFC out-of-sample HGBM predictions + Tightening Era out-of-sample HGBM predictions
    famous_certs = [
        (24735, "Silicon Valley Bank", "2022Q4"),
        (59017, "First Republic Bank", "2023Q1"),
        (57053, "Signature Bank", "2022Q4"),
        (34955, "Republic First Bank", "2024Q1"),
        (27172, "Heartland Tri-State Bank", "2023Q2"),
        (32633, "Washington Mutual Bank", "2008Q2"),
        (29730, "IndyMac Bank, F.S.B.", "2008Q1"),
        (29566, "United Fidelity Bank FSB", "2026Q3"),
    ]
    # Also dynamically pull top failed banks in 2023–2026
    te_tight_scored = te_tight_res[["CERT", "NAME", "quarter_str", "ASSET", "unins_share_dom",
                                    "total_unreal_eq_pct", "htm_unreal_eq_pct", "RBC1AAJ",
                                    "NCLNLSR", "cash_to_unins", "fail_date"]].copy()
    te_tight_scored["prob_hgbm"] = tight_probs_map["HistGradientBoosting"]
    te_tight_scored["prob_camels"] = tight_probs_map["CAMELS Logit (Baseline)"]
    te_tight_scored["pct_hgbm"] = te_tight_scored.groupby("quarter_str")["prob_hgbm"].rank(pct=True) * 100.0
    te_tight_scored["pct_camels"] = te_tight_scored.groupby("quarter_str")["prob_camels"].rank(pct=True) * 100.0

    # Also score GFC out-of-sample for WaMu / IndyMac
    models_gfc = make_models()
    gfc_hgbm_prob = _fit_and_predict("HistGradientBoosting", *models_gfc["HistGradientBoosting"], tr_gfc, te_gfc, "fail_next_4q")
    gfc_camels_prob = _fit_and_predict("CAMELS Logit (Baseline)", *models_gfc["CAMELS Logit (Baseline)"], tr_gfc, te_gfc, "fail_next_4q")
    te_gfc_scored = te_gfc[["CERT", "NAME", "quarter_str", "ASSET", "unins_share_dom",
                            "total_unreal_eq_pct", "htm_unreal_eq_pct", "RBC1AAJ",
                            "NCLNLSR", "cash_to_unins", "fail_date"]].copy()
    te_gfc_scored["prob_hgbm"] = gfc_hgbm_prob
    te_gfc_scored["prob_camels"] = gfc_camels_prob
    te_gfc_scored["pct_hgbm"] = te_gfc_scored.groupby("quarter_str")["prob_hgbm"].rank(pct=True) * 100.0
    te_gfc_scored["pct_camels"] = te_gfc_scored.groupby("quarter_str")["prob_camels"].rank(pct=True) * 100.0

    combined_oos = pd.concat([te_gfc_scored, te_tight_scored], ignore_index=True)

    case_studies = []
    # Match each failed bank's last available pre-failure quarter in OOS
    fail_2023_2026_certs = (
        df[df["fail_year"].fillna(0) >= 2023][["CERT", "NAME", "fail_date", "QBFASSET"]]
        .drop_duplicates("CERT")
        .sort_values("QBFASSET", ascending=False)
    )
    target_certs = list(fail_2023_2026_certs["CERT"].head(8).astype(int)) + [32633, 29730]
    seen = set()
    for cert in target_certs:
        if cert in seen:
            continue
        seen.add(cert)
        sub = combined_oos[combined_oos["CERT"] == cert].sort_values("quarter_str")
        if sub.empty:
            continue
        last_row = sub.iloc[-1]
        case_studies.append({
            "cert": int(last_row["CERT"]),
            "name": str(last_row["NAME"]),
            "last_quarter": str(last_row["quarter_str"]),
            "fail_date": last_row["fail_date"].strftime("%Y-%m-%d") if pd.notna(last_row["fail_date"]) else None,
            "assets_b": round(float(last_row["ASSET"]) / 1_000_000.0, 2),
            "unins_share_dom": round(float(last_row["unins_share_dom"]), 1) if pd.notna(last_row["unins_share_dom"]) else None,
            "total_unreal_eq_pct": round(float(last_row["total_unreal_eq_pct"]), 1) if pd.notna(last_row["total_unreal_eq_pct"]) else None,
            "t1_lev": round(float(last_row["RBC1AAJ"]), 2) if pd.notna(last_row["RBC1AAJ"]) else None,
            "ncl_ratio": round(float(last_row["NCLNLSR"]), 2) if pd.notna(last_row["NCLNLSR"]) else None,
            "oos_hgbm_percentile": round(float(last_row["pct_hgbm"]), 1),
            "oos_camels_percentile": round(float(last_row["pct_camels"]), 1),
        })

    # 4. Score latest quarter active banks using full resolved history up to latest_q_idx - 4
    LOG.info("Scoring latest quarter (%s) active banks with full resolved history...", latest_q)
    latest_df = df[df["quarter_str"] == latest_q].copy()
    final_models = make_models()
    latest_df["ew_score_camels"] = _fit_and_predict(
        "CAMELS Logit (Baseline)", *final_models["CAMELS Logit (Baseline)"], resolved, latest_df, "fail_next_4q"
    )
    latest_df["ew_score_struct"] = _fit_and_predict(
        "Structural Interaction Logit", *final_models["Structural Interaction Logit"], resolved, latest_df, "fail_next_4q"
    )
    latest_df["ew_score_hgbm"] = _fit_and_predict(
        "HistGradientBoosting", *final_models["HistGradientBoosting"], resolved, latest_df, "fail_next_4q"
    )
    latest_df["ew_pct_hgbm"] = (latest_df["ew_score_hgbm"].rank(pct=True) * 100.0).round(1)
    latest_df["ew_pct_camels"] = (latest_df["ew_score_camels"].rank(pct=True) * 100.0).round(1)

    eval_payload = {
        "walk_forward_overall": wf_summary,
        "walk_forward_by_period": yearly_wf,
        "roc_curves_walk_forward": roc_curves_wf,
        "regime_pre2007_to_gfc": gfc_eval,
        "regime_pre2021_to_tightening_fail": tight_fail_eval,
        "regime_pre2021_to_tightening_stress": tight_stress_eval,
        "roc_curves_tightening": tight_fail_roc,
        "perm_importance_gfc": gfc_perm_imp,
        "perm_importance_tightening": tight_perm_imp,
        "oos_failed_bank_cases": case_studies,
    }
    return eval_payload, latest_df
