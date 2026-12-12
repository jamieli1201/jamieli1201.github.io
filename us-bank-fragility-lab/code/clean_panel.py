"""
clean_panel.py — Harmonize FDIC Call Reports (1994Q1–present), failure ledger,
institution metadata, US Treasury yield curves, NY Fed EFFR, and FRED-MD macro series.

Outputs:
  code/data/processed/macro_quarterly.csv
  code/data/processed/failures_clean.csv
  code/data/processed/bank_panel.parquet  (fallback: bank_panel.csv.gz)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

LOG = logging.getLogger("clean_panel")

# Official NBER quarterly recession indicator (1 if any month in quarter is contraction)
NBER_RECESSION_QUARTERS = {
    "2001Q1", "2001Q2", "2001Q3", "2001Q4",
    "2007Q4", "2008Q1", "2008Q2", "2008Q3", "2008Q4", "2009Q1", "2009Q2",
    "2020Q1", "2020Q2",
}


def q_str_from_dt(s: pd.Series) -> pd.Series:
    p = pd.PeriodIndex(s, freq="Q")
    return p.astype(str)


def q_idx_from_dt(s: pd.Series) -> pd.Series:
    return (s.dt.year - 1994) * 4 + (s.dt.quarter - 1)


def safe_div(num: pd.Series, den: pd.Series, scale: float = 1.0) -> pd.Series:
    den_clean = den.where(den > 0)
    return (num / den_clean) * scale


def build_macro_quarterly(raw_dir: Path) -> pd.DataFrame:
    """Combine Treasury yield curve, NY Fed EFFR, and FRED-MD into quarterly macro series."""
    # 1. US Treasury daily yield curves
    tsy = pd.read_csv(raw_dir / "treasury_yields_daily.csv.gz", parse_dates=["Date"])
    col_map = {}
    for c in tsy.columns:
        cl = c.strip().lower()
        if cl == "3 mo":
            col_map[c] = "y3m"
        elif cl == "2 yr":
            col_map[c] = "y2y"
        elif cl == "5 yr":
            col_map[c] = "y5y"
        elif cl == "10 yr":
            col_map[c] = "y10y"
        elif cl == "30 yr":
            col_map[c] = "y30y"
    tsy = tsy.rename(columns=col_map)
    for col in ("y3m", "y2y", "y5y", "y10y", "y30y"):
        if col in tsy.columns:
            tsy[col] = pd.to_numeric(tsy[col], errors="coerce")
    tsy["quarter_str"] = q_str_from_dt(tsy["Date"])
    tsy_q = (
        tsy.groupby("quarter_str", as_index=False)[["y3m", "y2y", "y5y", "y10y", "y30y"]]
        .mean()
    )

    # 2. NY Fed EFFR (daily 2000-07 to present)
    effr_data = json.loads((raw_dir / "nyfed_effr.json").read_text(encoding="utf-8"))
    effr_df = pd.DataFrame(effr_data)
    effr_df["effectiveDate"] = pd.to_datetime(effr_df["effectiveDate"])
    effr_df["effr_nyfed"] = pd.to_numeric(effr_df["percentRate"], errors="coerce")
    effr_df["quarter_str"] = q_str_from_dt(effr_df["effectiveDate"])
    effr_q = effr_df.groupby("quarter_str", as_index=False)["effr_nyfed"].mean()

    # 3. FRED-MD monthly macro series (covers 1993–2025, fills 1994–2000 EFFR + BAA/AAA/UNRATE)
    fmd_path = raw_dir / "fred_md_current.csv"
    if fmd_path.exists():
        fmd = pd.read_csv(fmd_path, skiprows=[1])
        fmd["sasdate"] = pd.to_datetime(fmd["sasdate"], errors="coerce")
        fmd = fmd.dropna(subset=["sasdate"])
        fmd = fmd[fmd["sasdate"] >= "1993-01-01"].copy()
        for col in ("FEDFUNDS", "UNRATE", "BAA", "AAA", "GS2", "GS10"):
            if col in fmd.columns:
                fmd[col] = pd.to_numeric(fmd[col], errors="coerce")
        fmd["quarter_str"] = q_str_from_dt(fmd["sasdate"])
        keep_fmd = [c for c in ("FEDFUNDS", "UNRATE", "BAA", "AAA") if c in fmd.columns]
        fmd_q = fmd.groupby("quarter_str", as_index=False)[keep_fmd].mean()
    else:
        fmd_q = pd.DataFrame(columns=["quarter_str"])

    # 4. Optional standalone FRED series (if downloaded cleanly, extends UNRATE / BAA10YM / DRTSCILM)
    fred_dir = raw_dir / "fred"
    opt_frames = []
    if fred_dir.exists():
        for csv_path in sorted(fred_dir.glob("*.csv")):
            sid = csv_path.stem
            df_s = pd.read_csv(csv_path)
            if len(df_s.columns) >= 2:
                df_s.columns = ["date", sid]
                df_s["date"] = pd.to_datetime(df_s["date"], errors="coerce")
                df_s[sid] = pd.to_numeric(df_s[sid], errors="coerce")
                df_s = df_s.dropna(subset=["date", sid])
                df_s["quarter_str"] = q_str_from_dt(df_s["date"])
                opt_frames.append(df_s.groupby("quarter_str", as_index=False)[sid].mean())

    macro = tsy_q.merge(effr_q, on="quarter_str", how="outer").merge(
        fmd_q, on="quarter_str", how="outer"
    )
    for opt in opt_frames:
        col = [c for c in opt.columns if c != "quarter_str"][0]
        macro = macro.merge(opt, on="quarter_str", how="outer", suffixes=("", "_opt"))
        if f"{col}_opt" in macro.columns:
            macro[col] = macro[f"{col}_opt"].combine_first(macro[col])
            macro = macro.drop(columns=[f"{col}_opt"])

    macro["q_period"] = pd.PeriodIndex(macro["quarter_str"], freq="Q")
    macro = macro.sort_values("q_period").reset_index(drop=True)
    macro["q_end_date"] = macro["q_period"].dt.end_time.dt.normalize()
    macro["q_idx"] = (macro["q_end_date"].dt.year - 1994) * 4 + (macro["q_end_date"].dt.quarter - 1)

    # Policy rate: NY Fed EFFR from 2000Q3+, FRED FEDFUNDS pre-2000Q3, 3m T-bill fallback if needed
    macro["effr"] = macro["effr_nyfed"]
    if "FEDFUNDS" in macro.columns:
        macro["effr"] = macro["effr"].combine_first(macro["FEDFUNDS"])
    macro["effr"] = macro["effr"].combine_first(macro["y3m"])

    if "BAA" in macro.columns and "AAA" in macro.columns:
        macro["baa_aaa_spread"] = macro["BAA"] - macro["AAA"]
    if "BAA10YM" in macro.columns:
        macro["baa_10y_spread"] = macro["BAA10YM"]
    elif "BAA" in macro.columns:
        macro["baa_10y_spread"] = macro["BAA"] - macro["y10y"]
    else:
        macro["baa_10y_spread"] = np.nan

    macro["term_spread_10_2"] = macro["y10y"] - macro["y2y"]
    macro["term_spread_10_3m"] = macro["y10y"] - macro["y3m"]
    for col in ("effr", "y2y", "y5y", "y10y"):
        macro[f"d_{col}_1q"] = macro[col] - macro[col].shift(1)
        macro[f"d_{col}_4q"] = macro[col] - macro[col].shift(4)
        macro[f"d_{col}_8q"] = macro[col] - macro[col].shift(8)

    macro["nber_rec"] = macro["quarter_str"].isin(NBER_RECESSION_QUARTERS).astype(int)
    macro = macro[macro["q_idx"] >= -4].copy()
    LOG.info("Built macro quarterly table: %d quarters (%s to %s).",
             len(macro), macro["quarter_str"].iloc[0], macro["quarter_str"].iloc[-1])
    return macro


def load_failures(raw_dir: Path) -> pd.DataFrame:
    rows = json.loads((raw_dir / "fdic_failures.json").read_text(encoding="utf-8"))
    df = pd.DataFrame(rows)
    df["CERT"] = pd.to_numeric(df["CERT"], errors="coerce")
    df = df.dropna(subset=["CERT"]).copy()
    df["CERT"] = df["CERT"].astype(int)
    df["fail_date"] = pd.to_datetime(df["FAILDATE"], errors="coerce")
    df = df.dropna(subset=["fail_date"]).sort_values("fail_date")
    df = df[df["fail_date"] >= "1994-01-01"].copy()
    df["fail_year"] = df["fail_date"].dt.year
    df["fail_q_str"] = q_str_from_dt(df["fail_date"])
    df["fail_q_idx"] = q_idx_from_dt(df["fail_date"])
    for col in ("QBFASSET", "QBFDEP", "COST"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["fail_regime"] = np.where(
        df["fail_year"].between(2008, 2012),
        "GFC (2008-2012)",
        np.where(df["fail_year"] >= 2022, "Tightening Era (2022-2026)", "Other Years"),
    )
    # Keep earliest failure per CERT >= 1994 if duplicate resolution rows exist
    df = df.drop_duplicates(subset=["CERT"], keep="first").reset_index(drop=True)
    LOG.info("Cleaned %d FDIC failure records (1994–present).", len(df))
    return df


def load_financials_panel(raw_dir: Path) -> pd.DataFrame:
    files = sorted((raw_dir / "fdic_financials").glob("fdic_*.csv.gz"))
    if not files:
        raise FileNotFoundError("No FDIC quarterly CSVs found in data/raw/fdic_financials/")

    str_cols = {"NAME", "STALP", "CITY", "BKCLASS", "SPECGRPDESC", "REGAGNT", "NAMEHCR"}
    frames: list[pd.DataFrame] = []
    for f in files:
        df_q = pd.read_csv(f, low_memory=False)
        if df_q.empty:
            continue
        for c in df_q.columns:
            if c not in str_cols:
                df_q[c] = pd.to_numeric(df_q[c], errors="coerce")
        frames.append(df_q)

    panel = pd.concat(frames, ignore_index=True)
    panel = panel.dropna(subset=["CERT", "REPDTE", "ASSET"]).copy()
    panel["CERT"] = panel["CERT"].astype(int)
    panel["REPDTE_INT"] = panel["REPDTE"].astype(int)
    panel = panel[(panel["ASSET"] > 0) & (panel["DEP"].fillna(0) >= 0)].copy()
    panel = panel.drop_duplicates(subset=["CERT", "REPDTE_INT"], keep="last")

    panel["rep_date"] = pd.to_datetime(panel["REPDTE_INT"].astype(str), format="%Y%m%d")
    panel["quarter_str"] = q_str_from_dt(panel["rep_date"])
    panel["q_idx"] = q_idx_from_dt(panel["rep_date"])
    panel["year"] = panel["rep_date"].dt.year
    panel = panel.sort_values(["CERT", "q_idx"]).reset_index(drop=True)

    LOG.info(
        "Loaded raw FDIC panel: %d bank-quarters across %d unique CERTs (%s to %s).",
        len(panel), panel["CERT"].nunique(),
        panel["quarter_str"].min(), panel["quarter_str"].max(),
    )
    return panel


def engineer_features(panel: pd.DataFrame, failures: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    # Link failure ledger by CERT
    fail_cols = ["CERT", "fail_date", "fail_q_idx", "fail_q_str", "fail_year",
                 "fail_regime", "QBFASSET", "QBFDEP", "COST", "RESTYPE1", "BIDNAME"]
    df = panel.merge(failures[fail_cols], on="CERT", how="left")

    # Exclude any Call Report filed on or after bank failure date (no post-failure artifacts)
    pre_fail_mask = df["fail_date"].isna() | (df["rep_date"] < df["fail_date"])
    dropped_post = int((~pre_fail_mask).sum())
    df = df[pre_fail_mask].copy()
    if dropped_post > 0:
        LOG.info("Excluded %d post-failure Call Report rows.", dropped_post)

    # Exact forward failure indicator within (0, 375] days (~4 quarters)
    days_to_fail = (df["fail_date"] - df["rep_date"]).dt.days
    df["days_to_fail"] = days_to_fail
    df["quarters_to_fail"] = df["fail_q_idx"] - df["q_idx"]
    df["fail_next_4q"] = ((days_to_fail > 0) & (days_to_fail <= 375)).astype(int)

    # Consecutive quarter lags & leads within CERT
    df = df.sort_values(["CERT", "q_idx"]).reset_index(drop=True)
    grp = df.groupby("CERT", sort=False)
    df["q_idx_lag1"] = grp["q_idx"].shift(1)
    df["consec_lag1"] = (df["q_idx"] - df["q_idx_lag1"]) == 1

    df["dep_lag1"] = grp["DEP"].shift(1).where(df["consec_lag1"])
    df["depdom_lag1"] = grp["DEPDOM"].shift(1).where(df["consec_lag1"])
    df["depunins_lag1"] = grp["DEPUNINS"].shift(1).where(df["consec_lag1"])
    df["asset_lag1"] = grp["ASSET"].shift(1).where(df["consec_lag1"])

    df["dep_growth_qoq"] = safe_div(df["DEP"] - df["dep_lag1"], df["dep_lag1"], 100.0)
    df["unins_dep_growth_qoq"] = safe_div(df["DEPUNINS"] - df["depunins_lag1"], df["depunins_lag1"], 100.0)
    df["asset_growth_qoq"] = safe_div(df["ASSET"] - df["asset_lag1"], df["asset_lag1"], 100.0)

    # Flag likely M&A acquisition jumps (> +35% single-quarter asset jump)
    df["ma_jump_flag"] = (df["asset_growth_qoq"] > 35.0).fillna(False)

    # Forward severe deposit outflow over t+1..t+4 (>=12% single-quarter contraction without M&A jump,
    # for banks with at least $25M lagged deposits to exclude de novo shell fluctuations)
    severe_outflow_curr = (
        (df["dep_growth_qoq"] <= -12.0) & (df["dep_lag1"] >= 25_000.0)
    ).fillna(False)
    lead_flags = []
    for k in (1, 2, 3, 4):
        consec_k = (grp["q_idx"].shift(-k) - df["q_idx"]) == k
        out_k = grp["dep_growth_qoq"].shift(-k).le(-12.0) & grp["dep_lag1"].shift(-k).ge(25_000.0)
        lead_flags.append((consec_k & out_k).fillna(False))
    df["outflow_next_4q"] = (lead_flags[0] | lead_flags[1] | lead_flags[2] | lead_flags[3]).astype(int)
    df["stress_next_4q"] = ((df["fail_next_4q"] == 1) | (df["outflow_next_4q"] == 1)).astype(int)
    df["severe_outflow_curr"] = severe_outflow_curr.astype(int)

    # Annualized domestic deposit interest rate (%)
    avg_depdom = np.where(df["depdom_lag1"].notna(), 0.5 * (df["DEPDOM"] + df["depdom_lag1"]), df["DEPDOM"])
    df["dep_cost_ann"] = safe_div(df["EDEPDOMQ"], pd.Series(avg_depdom, index=df.index), 400.0)
    df["dep_cost_ann"] = df["dep_cost_ann"].where(df["dep_cost_ann"].between(-0.5, 25.0))
    df["dep_cost_lag1"] = grp["dep_cost_ann"].shift(1).where(df["consec_lag1"])
    df["d_dep_cost_1q"] = df["dep_cost_ann"] - df["dep_cost_lag1"]

    # Core structural ratios (consistent numerators & denominators)
    df["log_assets"] = np.log(np.maximum(df["ASSET"], 1.0))
    df["assets_m"] = df["ASSET"] / 1000.0
    df["assets_b"] = df["ASSET"] / 1_000_000.0
    df["size_tier"] = pd.cut(
        df["ASSET"],
        bins=[0, 1_000_000, 10_000_000, 100_000_000, np.inf],
        labels=["Community (<$1B)", "Small Regional ($1B-$10B)", "Regional ($10B-$100B)", "Large (>$100B)"],
        right=False,
    ).astype(str)

    df["unins_share_dom"] = safe_div(df["DEPUNINS"], df["DEPDOM"], 100.0).clip(0.0, 100.0)
    df["unins_share_tot"] = safe_div(df["DEPUNINS"], df["DEP"], 100.0).clip(0.0, 100.0)
    df["unins_to_assets"] = safe_div(df["DEPUNINS"], df["ASSET"], 100.0).clip(0.0, 100.0)
    df["nonint_dep_share"] = safe_div(df["DEPNIDOM"], df["DEPDOM"], 100.0).clip(0.0, 100.0)
    df["core_dep_share"] = safe_div(df["COREDEP"], df["DEP"], 100.0).clip(0.0, 100.0)
    df["brokered_share"] = safe_div(df["BRO"], df["DEP"], 100.0).clip(0.0, 100.0)
    df["fhlb_to_assets"] = safe_div(df["OTHBFHLB"].fillna(0.0), df["ASSET"], 100.0).clip(0.0, 100.0)

    df["cash_to_assets"] = safe_div(df["CHBAL"], df["ASSET"], 100.0).clip(0.0, 100.0)
    df["cash_to_unins"] = safe_div(df["CHBAL"], df["DEPUNINS"], 100.0)
    df["sec_to_assets"] = safe_div(df["SC"], df["ASSET"], 100.0).clip(0.0, 100.0)

    # Exact FAS 115 / ASC 320 HTM & AFS unrealized securities gains/losses ($K and ratios)
    df["htm_unreal_k"] = df["SCHF"] - df["SCHA"]
    df["afs_unreal_k"] = df["SCAF"] - df["SCAA"]
    df["total_unreal_k"] = df["htm_unreal_k"].fillna(0.0) + df["afs_unreal_k"].fillna(0.0)
    df["total_unreal_k"] = np.where(
        df["htm_unreal_k"].isna() & df["afs_unreal_k"].isna(), np.nan, df["total_unreal_k"]
    )
    df["htm_share_sec"] = safe_div(df["SCHA"], df["SCHA"].fillna(0.0) + df["SCAF"].fillna(0.0), 100.0).clip(0.0, 100.0)
    df["htm_unreal_eq_pct"] = safe_div(df["htm_unreal_k"], df["EQ"], 100.0)
    df["afs_unreal_eq_pct"] = safe_div(df["afs_unreal_k"], df["EQ"], 100.0)
    df["total_unreal_eq_pct"] = safe_div(df["total_unreal_k"], df["EQ"], 100.0)
    df["htm_unreal_assets_pct"] = safe_div(df["htm_unreal_k"], df["ASSET"], 100.0)
    df["total_unreal_assets_pct"] = safe_div(df["total_unreal_k"], df["ASSET"], 100.0)

    # HTM-adjusted leverage & GAAP equity ratio (GAAP EQ already embeds AFS AOCI; HTM does not)
    df["mtm_eq_assets_pct"] = safe_div(df["EQ"] + df["htm_unreal_k"].fillna(0.0), df["ASSET"], 100.0)
    df["htm_adj_t1_lev"] = df["RBC1AAJ"] + df["htm_unreal_assets_pct"].fillna(0.0)
    # Approximate fully MTM Tier 1 leverage (for opt-out banks, Tier 1 ignores both AFS & HTM AOCI)
    df["full_mtm_t1_lev"] = df["RBC1AAJ"] + df["total_unreal_assets_pct"].fillna(0.0)

    # Unencumbered liquid buffer vs uninsured deposits
    scmv_clean = df["SCMV"].fillna(df["SC"])
    pledged = df["SCPLEDGE"].fillna(0.0).clip(lower=0.0)
    df["unencumb_sec_mv_k"] = np.maximum(scmv_clean - pledged, 0.0)
    df["liq_buffer_k"] = df["CHBAL"].fillna(0.0) + df["unencumb_sec_mv_k"]
    df["liq_cov_unins"] = safe_div(df["liq_buffer_k"], df["DEPUNINS"], 1.0)
    df["pledged_sec_share"] = safe_div(pledged, scmv_clean, 100.0).clip(0.0, 100.0)

    # Credit & CRE exposures
    df["cre_constr_assets"] = safe_div(df["LNRECONS"].fillna(0.0), df["ASSET"], 100.0).clip(0.0, 100.0)
    df["cre_total_k"] = df["LNRECONS"].fillna(0.0) + df["LNREMULT"].fillna(0.0) + df["LNRENRES"].fillna(0.0)
    df["cre_total_assets"] = safe_div(df["cre_total_k"], df["ASSET"], 100.0).clip(0.0, 100.0)
    df["loans_to_assets"] = safe_div(df["LNLSNET"], df["ASSET"], 100.0).clip(0.0, 100.0)
    df["loan_loss_res_pct"] = safe_div(df["LNATRES"], df["LNLSNET"], 100.0).clip(0.0, 100.0)

    # Key fragility interaction: uninsured deposit share (%) * negative unrealized loss / equity (%)
    loss_eq_pos = np.maximum(-df["total_unreal_eq_pct"].fillna(0.0), 0.0)
    df["run_insolvency_interact"] = (df["unins_share_dom"].fillna(0.0) / 100.0) * loss_eq_pos

    # Merge quarterly macro series
    macro_cols = [
        "quarter_str", "effr", "y3m", "y2y", "y5y", "y10y", "term_spread_10_2",
        "term_spread_10_3m", "d_effr_1q", "d_effr_4q", "d_effr_8q",
        "d_y2y_1q", "d_y2y_4q", "d_y10y_1q", "d_y10y_4q", "d_y10y_8q",
        "UNRATE", "baa_aaa_spread", "baa_10y_spread", "DRTSCILM", "nber_rec",
    ]
    macro_keep = [c for c in macro_cols if c in macro.columns]
    df = df.merge(macro[macro_keep], on="quarter_str", how="left")

    # Regime indicator
    df["regime"] = np.where(
        df["year"].between(2007, 2012),
        "GFC (2007-2012)",
        np.where(df["year"] >= 2022, "Tightening Era (2022-2026)", "Intervening / Pre-GFC"),
    )
    return df


def run_clean(raw_dir: Path, processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    processed_dir.mkdir(parents=True, exist_ok=True)
    macro = build_macro_quarterly(raw_dir)
    failures = load_failures(raw_dir)
    panel_raw = load_financials_panel(raw_dir)
    panel = engineer_features(panel_raw, failures, macro)

    macro.to_csv(processed_dir / "macro_quarterly.csv", index=False)
    failures.to_csv(processed_dir / "failures_clean.csv", index=False)
    try:
        panel.to_parquet(processed_dir / "bank_panel.parquet", index=False)
        LOG.info("Saved processed panel to bank_panel.parquet (%d rows, %d cols).", *panel.shape)
    except Exception:  # noqa: BLE001
        panel.to_csv(
            processed_dir / "bank_panel.csv.gz",
            index=False,
            compression={"method": "gzip", "compresslevel": 1},
        )
        LOG.info("Saved processed panel to bank_panel.csv.gz (%d rows, %d cols).", *panel.shape)

    return panel, failures, macro


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    base = Path(__file__).resolve().parent / "data"
    run_clean(base / "raw", base / "processed")
