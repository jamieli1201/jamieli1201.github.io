"""Clean, deflate, harmonize, and balance BLS QCEW, FRED CPI, and USDA RUCC data."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    BASE_YEAR,
    DATA_PROCESSED_DIR,
    DATA_RAW_FRED_DIR,
    DATA_RAW_QCEW_DIR,
    DATA_RAW_USDA_DIR,
    EXCLUDED_COUNTY_STATE_FIPS,
    HIGH_CONTACT_CODES,
    QCEW_INDUSTRIES,
    SECTOR_CODES,
    STATE_FIPS_META,
)

LOGGER = logging.getLogger(__name__)


def _read_csv_flexible(path: Path, **kwargs: object) -> pd.DataFrame:
    """Read CSV trying UTF-8-SIG first and falling back to Latin-1."""
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, **kwargs)


def make_yq_label(year: int, qtr: int) -> str:
    """Format canonical Year-Quarter label, e.g. '2019 Q4'."""
    return f"{int(year)} Q{int(qtr)}"


def load_cpi_quarterly() -> tuple[pd.DataFrame, bool]:
    """Load FRED CPIAUCSL and compute quarterly index rebased to 2019 Q4 = 100."""
    cpi_path = DATA_RAW_FRED_DIR / "CPIAUCSL.csv"
    if not cpi_path.exists():
        LOGGER.warning("CPIAUCSL.csv missing; skipping inflation adjustment.")
        return pd.DataFrame(columns=["year", "qtr", "cpi_index"]), False

    df = _read_csv_flexible(cpi_path)
    date_col = next(
        (c for c in df.columns if c.strip().lower() in ("observation_date", "date")),
        None,
    )
    if date_col is None or len(df.columns) < 2:
        LOGGER.warning("Unrecognized CPIAUCSL.csv format; skipping deflation.")
        return pd.DataFrame(columns=["year", "qtr", "cpi_index"]), False

    val_col = "CPIAUCSL" if "CPIAUCSL" in df.columns else [c for c in df.columns if c != date_col][0]
    df["dt"] = pd.to_datetime(df[date_col], errors="coerce")
    df["cpi_raw"] = pd.to_numeric(df[val_col], errors="coerce")
    df = df.dropna(subset=["dt", "cpi_raw"]).copy()
    df["year"] = df["dt"].dt.year.astype(int)
    df["qtr"] = df["dt"].dt.quarter.astype(int)

    qtr_cpi = df.groupby(["year", "qtr"], as_index=False)["cpi_raw"].mean()
    base_row = qtr_cpi[(qtr_cpi["year"] == BASE_YEAR) & (qtr_cpi["qtr"] == 4)]
    if base_row.empty:
        LOGGER.warning("2019 Q4 missing from CPIAUCSL; skipping deflation.")
        return pd.DataFrame(columns=["year", "qtr", "cpi_index"]), False

    base_val = float(base_row["cpi_raw"].iloc[0])
    qtr_cpi["cpi_index"] = 100.0 * qtr_cpi["cpi_raw"] / base_val
    return qtr_cpi[["year", "qtr", "cpi_index"]], True


def load_rucc_metadata() -> pd.DataFrame:
    """Load USDA ERS 2023 Rural-Urban Continuum Codes in either long or wide format."""
    rucc_path = DATA_RAW_USDA_DIR / "Ruralurbancontinuumcodes2023.csv"
    empty = pd.DataFrame(
        columns=["area_fips", "rucc_2023", "pop_2020", "rucc_county_name", "rucc_state"]
    )
    if not rucc_path.exists():
        return empty

    df = _read_csv_flexible(rucc_path, dtype=str)
    cols_lower = {c.lower(): c for c in df.columns}
    fips_col = cols_lower.get("fips")
    if fips_col is None:
        LOGGER.warning("USDA RUCC file missing FIPS column; skipping RUCC merge.")
        return empty

    df["area_fips"] = (
        df[fips_col]
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.strip()
        .str.zfill(5)
    )
    state_col = cols_lower.get("state")
    name_col = cols_lower.get("county_name")

    if "attribute" in cols_lower and "value" in cols_lower:
        attr_col = cols_lower["attribute"]
        val_col = cols_lower["value"]
        wide = df.pivot_table(
            index="area_fips",
            columns=attr_col,
            values=val_col,
            aggfunc="first",
        ).reset_index()
        wide.columns = [str(c) for c in wide.columns]
        meta_cols = ["area_fips"]
        if state_col:
            meta_cols.append(state_col)
        if name_col:
            meta_cols.append(name_col)
        names = df[meta_cols].drop_duplicates("area_fips")
        merged = wide.merge(names, on="area_fips", how="left")
    else:
        merged = df.copy()

    merged_lower = {c.lower(): c for c in merged.columns}
    rucc_col = merged_lower.get("rucc_2023")
    pop_col = merged_lower.get("population_2020")
    st_col = merged_lower.get("state")
    cn_col = merged_lower.get("county_name")

    out = pd.DataFrame({"area_fips": merged["area_fips"]})
    out["rucc_2023"] = (
        pd.to_numeric(merged[rucc_col], errors="coerce") if rucc_col else np.nan
    )
    out["pop_2020"] = (
        pd.to_numeric(
            merged[pop_col].astype(str).str.replace(",", "", regex=False),
            errors="coerce",
        )
        if pop_col
        else np.nan
    )
    out["rucc_county_name"] = merged[cn_col].astype(str).str.strip() if cn_col else ""
    out["rucc_state"] = merged[st_col].astype(str).str.strip() if st_col else ""
    return out.drop_duplicates("area_fips")


def load_area_titles() -> pd.DataFrame:
    """Load BLS QCEW area_titles.csv if present."""
    path = DATA_RAW_QCEW_DIR / "area_titles.csv"
    if not path.exists():
        return pd.DataFrame(columns=["area_fips", "area_title"])
    df = _read_csv_flexible(path, dtype=str)
    cols = {c.lower(): c for c in df.columns}
    if "area_fips" not in cols or "area_title" not in cols:
        return pd.DataFrame(columns=["area_fips", "area_title"])
    out = df[[cols["area_fips"], cols["area_title"]]].copy()
    out.columns = ["area_fips", "area_title"]
    out["area_fips"] = out["area_fips"].astype(str).str.strip()
    is_num = out["area_fips"].str.isdigit()
    out.loc[is_num, "area_fips"] = out.loc[is_num, "area_fips"].str.zfill(5)
    out["area_title"] = out["area_title"].astype(str).str.strip()
    return out.drop_duplicates("area_fips")


def _extract_qcew_levels(
    df: pd.DataFrame, meta: dict[str, object]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Filter raw QCEW slice into clean county, state, and national frames."""
    if "size_code" in df.columns:
        df["size_code"] = pd.to_numeric(df["size_code"], errors="coerce")
        df = df[df["size_code"] == 0]

    df = df.copy()
    df["own_code"] = pd.to_numeric(df["own_code"], errors="coerce")
    df["agglvl_code"] = pd.to_numeric(df["agglvl_code"], errors="coerce")
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df["qtr"] = pd.to_numeric(df["qtr"], errors="coerce").astype("Int64")
    df["area_fips"] = df["area_fips"].astype(str).str.strip()
    is_num = df["area_fips"].str.isdigit()
    df.loc[is_num, "area_fips"] = df.loc[is_num, "area_fips"].str.zfill(5)

    for col in ("month1_emplvl", "month2_emplvl", "month3_emplvl", "qtrly_estabs", "avg_wkly_wage"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    disc = df.get("disclosure_code", pd.Series("", index=df.index))
    df["is_suppressed"] = disc.fillna("").astype(str).str.strip().str.upper() == "N"
    df["emp"] = df[["month1_emplvl", "month2_emplvl", "month3_emplvl"]].mean(axis=1)
    df.loc[df["is_suppressed"] | (df["emp"] <= 0), "emp"] = np.nan
    df.loc[df["is_suppressed"] | (df["avg_wkly_wage"] <= 0), "avg_wkly_wage"] = np.nan
    df.loc[df["qtrly_estabs"] <= 0, "qtrly_estabs"] = np.nan
    df["industry_code"] = str(meta["industry_code"])

    keep_cols = [
        "area_fips",
        "industry_code",
        "year",
        "qtr",
        "emp",
        "avg_wkly_wage",
        "qtrly_estabs",
        "is_suppressed",
    ]

    own = int(meta["own_code"])
    county_mask = (
        (df["agglvl_code"] == int(meta["agglvl_county"]))
        & (df["own_code"] == own)
        & df["area_fips"].str.match(r"^[0-9]{5}$", na=False)
        & df["area_fips"].str[:2].isin(STATE_FIPS_META.keys())
        & (~df["area_fips"].str[2:].isin(["000", "999"]))
    )
    state_mask = (
        (df["agglvl_code"] == int(meta["agglvl_state"]))
        & (df["own_code"] == own)
        & df["area_fips"].str.match(r"^[0-9]{2}000$", na=False)
        & df["area_fips"].str[:2].isin(STATE_FIPS_META.keys())
    )
    us_mask = (
        (df["agglvl_code"] == int(meta["agglvl_us"]))
        & (df["own_code"] == own)
        & (df["area_fips"] == "US000")
    )

    return (
        df.loc[county_mask, keep_cols].copy(),
        df.loc[state_mask, keep_cols].copy(),
        df.loc[us_mask, keep_cols].copy(),
    )


def clean_all(quarters: list[tuple[int, int]]) -> dict[str, object]:
    """Assemble cleaned county, sector, state, and national analysis panels."""
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cpi_df, cpi_deflated = load_cpi_quarterly()
    rucc_df = load_rucc_metadata()
    titles_df = load_area_titles()

    county_frames: list[pd.DataFrame] = []
    state_frames: list[pd.DataFrame] = []
    us_frames: list[pd.DataFrame] = []

    usecols_wanted = {
        "area_fips",
        "industry_code",
        "own_code",
        "agglvl_code",
        "size_code",
        "disclosure_code",
        "year",
        "qtr",
        "qtrly_estabs",
        "month1_emplvl",
        "month2_emplvl",
        "month3_emplvl",
        "avg_wkly_wage",
    }

    for year, qtr in sorted(quarters):
        for url_code, meta in QCEW_INDUSTRIES.items():
            fpath = DATA_RAW_QCEW_DIR / f"qcew_{year}_q{qtr}_{url_code}.csv"
            if not fpath.exists():
                continue
            raw_df = _read_csv_flexible(
                fpath,
                usecols=lambda c: c in usecols_wanted,
                dtype={"area_fips": str, "industry_code": str, "disclosure_code": str},
            )
            c_df, s_df, u_df = _extract_qcew_levels(raw_df, meta)
            county_frames.append(c_df)
            state_frames.append(s_df)
            us_frames.append(u_df)

    if not county_frames:
        raise RuntimeError("No county records parsed from QCEW CSV files.")

    county_all = pd.concat(county_frames, ignore_index=True)
    state_all = pd.concat(state_frames, ignore_index=True)
    us_all = pd.concat(us_frames, ignore_index=True)

    # Apply CPI deflation
    for frame in (county_all, state_all, us_all):
        frame["year"] = frame["year"].astype(int)
        frame["qtr"] = frame["qtr"].astype(int)
        frame["yq"] = [make_yq_label(y, q) for y, q in zip(frame["year"], frame["qtr"])]
        frame["t_idx"] = frame["year"] * 4 + frame["qtr"]

    if cpi_deflated:
        qtr_grid = pd.DataFrame(sorted(quarters), columns=["year", "qtr"])
        cpi_grid = qtr_grid.merge(cpi_df, on=["year", "qtr"], how="left")
        cpi_grid["cpi_index"] = cpi_grid["cpi_index"].ffill().bfill()
        county_all = county_all.merge(cpi_grid, on=["year", "qtr"], how="left")
        state_all = state_all.merge(cpi_grid, on=["year", "qtr"], how="left")
        us_all = us_all.merge(cpi_grid, on=["year", "qtr"], how="left")
        for frame in (county_all, state_all, us_all):
            frame["real_avg_wkly_wage"] = frame["avg_wkly_wage"] / (frame["cpi_index"] / 100.0)
    else:
        for frame in (county_all, state_all, us_all):
            frame["cpi_index"] = 100.0
            frame["real_avg_wkly_wage"] = frame["avg_wkly_wage"]

    # Build strictly balanced Total Covered ("10") county panel
    total_raw = county_all[county_all["industry_code"] == "10"].copy()
    total_raw["state_fips"] = total_raw["area_fips"].str[:2]
    n_counties_raw = int(total_raw["area_fips"].nunique())

    ct_fips = total_raw.loc[
        total_raw["state_fips"].isin(EXCLUDED_COUNTY_STATE_FIPS), "area_fips"
    ].unique()
    n_counties_dropped_ct = int(len(ct_fips))

    non_ct = total_raw[~total_raw["state_fips"].isin(EXCLUDED_COUNTY_STATE_FIPS)].copy()
    non_ct_valid = non_ct.dropna(subset=["emp", "real_avg_wkly_wage", "qtrly_estabs"]).copy()

    expected_quarters = sorted(quarters)
    n_quarters = len(expected_quarters)
    expected_t = {y * 4 + q for y, q in expected_quarters}

    counts_by_fips = non_ct_valid.groupby("area_fips")["t_idx"].nunique()
    balanced_fips = sorted(counts_by_fips[counts_by_fips == len(expected_t)].index.tolist())
    n_counties_dropped_incomplete = int(non_ct["area_fips"].nunique() - len(balanced_fips))

    if not balanced_fips:
        raise RuntimeError("Zero counties survived balanced panel filter.")

    county_panel = non_ct_valid[non_ct_valid["area_fips"].isin(balanced_fips)].copy()
    county_panel = county_panel.sort_values(["area_fips", "t_idx"]).reset_index(drop=True)

    # Pre-pandemic 2019 baseline characteristics
    base_2019 = county_panel[county_panel["year"] == BASE_YEAR]
    base_summary = base_2019.groupby("area_fips", as_index=False).agg(
        base_emp_2019=("emp", "mean"),
        base_wage_2019=("real_avg_wkly_wage", "mean"),
        base_estabs_2019=("qtrly_estabs", "mean"),
    )

    pre_2018 = (
        county_panel[county_panel["year"] == 2018]
        .groupby("area_fips", as_index=False)["emp"]
        .mean()
        .rename(columns={"emp": "base_emp_2018"})
    )

    # Same-calendar-quarter 2019 baseline for exact seasonal percentage recovery indices
    base_qtr_2019 = base_2019[
        ["area_fips", "qtr", "emp", "real_avg_wkly_wage", "qtrly_estabs"]
    ].rename(
        columns={
            "emp": "emp_2019_q",
            "real_avg_wkly_wage": "wage_2019_q",
            "qtrly_estabs": "estabs_2019_q",
        }
    )

    # Sector 2019 employment shares per county
    sec_2019 = (
        county_all[
            (county_all["year"] == BASE_YEAR)
            & (county_all["area_fips"].isin(balanced_fips))
            & (county_all["industry_code"].isin(SECTOR_CODES))
        ]
        .groupby(["area_fips", "industry_code"], as_index=False)["emp"]
        .mean()
    )
    sec_pivot = sec_2019.pivot(
        index="area_fips", columns="industry_code", values="emp"
    ).reindex(balanced_fips)
    for code in SECTOR_CODES:
        if code not in sec_pivot.columns:
            sec_pivot[code] = np.nan

    county_meta = base_summary.merge(pre_2018, on="area_fips", how="left")
    county_meta["state_fips"] = county_meta["area_fips"].str[:2]
    county_meta["state_abbr"] = county_meta["state_fips"].map(
        lambda s: STATE_FIPS_META[s][0]
    )
    county_meta["state_name"] = county_meta["state_fips"].map(
        lambda s: STATE_FIPS_META[s][1]
    )
    county_meta["pre_trend_emp"] = np.log(county_meta["base_emp_2019"]) - np.log(
        county_meta["base_emp_2018"]
    )

    sec_pivot = sec_pivot.reset_index()
    county_meta = county_meta.merge(sec_pivot, on="area_fips", how="left")

    for code in SECTOR_CODES:
        col_slug = code.replace("-", "_")
        county_meta[f"emp_2019_{col_slug}"] = county_meta[code].fillna(0.0)
        county_meta[f"share_{col_slug}_2019"] = (
            county_meta[f"emp_2019_{col_slug}"] / county_meta["base_emp_2019"]
        ).clip(0.0, 1.0)

    hc_emp = sum(county_meta[f"emp_2019_{c.replace('-', '_')}"] for c in HIGH_CONTACT_CODES)
    county_meta["high_contact_share_2019"] = (hc_emp / county_meta["base_emp_2019"]).clip(
        0.0, 1.0
    )
    county_meta["high_contact_10pp"] = county_meta["high_contact_share_2019"] / 0.10
    county_meta["hc_72_10pp"] = county_meta["share_72_2019"] / 0.10
    county_meta["hc_ex72_10pp"] = (
        county_meta["share_71_2019"] + county_meta["share_44_45_2019"]
    ) / 0.10

    # Merge RUCC and Area Titles
    county_meta = county_meta.merge(rucc_df, on="area_fips", how="left")
    county_meta = county_meta.merge(titles_df, on="area_fips", how="left")

    def _resolve_county_name(row: pd.Series) -> str:
        atitle = str(row.get("area_title", "") or "").strip()
        if atitle and atitle.lower() != "nan":
            return atitle.split(",")[0].strip()
        rname = str(row.get("rucc_county_name", "") or "").strip()
        if rname and rname.lower() != "nan":
            return rname
        return f"County {row['area_fips']}"

    county_meta["county_name"] = county_meta.apply(_resolve_county_name, axis=1)
    rucc_matched_counties = int(county_meta["rucc_2023"].notna().sum())

    if rucc_matched_counties > 0:
        county_meta["metro_status"] = np.where(
            county_meta["rucc_2023"].isna(),
            "Unknown",
            np.where(county_meta["rucc_2023"] <= 3, "Metro", "Non-Metro"),
        )
    else:
        med_emp = float(county_meta["base_emp_2019"].median())
        county_meta["metro_status"] = np.where(
            county_meta["base_emp_2019"] >= med_emp, "Metro", "Non-Metro"
        )

    med_54 = float(county_meta["share_54_2019"].median())
    med_wage = float(county_meta["base_wage_2019"].median())
    county_meta["remote_group"] = np.where(
        county_meta["share_54_2019"] >= med_54, "High Remote-Capable", "Low Remote-Capable"
    )
    county_meta["wage_group"] = np.where(
        county_meta["base_wage_2019"] >= med_wage, "High Baseline Wage", "Low Baseline Wage"
    )

    # Merge county metadata and seasonal baselines back into county_panel
    county_panel = county_panel.merge(base_qtr_2019, on=["area_fips", "qtr"], how="left")
    meta_cols_for_panel = [
        "area_fips",
        "state_fips",
        "state_abbr",
        "state_name",
        "county_name",
        "base_emp_2019",
        "base_wage_2019",
        "base_estabs_2019",
        "pre_trend_emp",
        "high_contact_share_2019",
        "high_contact_10pp",
        "hc_72_10pp",
        "hc_ex72_10pp",
        "share_54_2019",
        "share_31_33_2019",
        "rucc_2023",
        "pop_2020",
        "metro_status",
        "remote_group",
        "wage_group",
    ]
    county_panel = county_panel.merge(
        county_meta[meta_cols_for_panel], on="area_fips", how="left"
    )

    county_panel["log_emp"] = np.log(county_panel["emp"])
    county_panel["log_real_wage"] = np.log(county_panel["real_avg_wkly_wage"])
    county_panel["log_estabs"] = np.log(county_panel["qtrly_estabs"])
    county_panel["emp_pct_vs_2019"] = 100.0 * (
        county_panel["emp"] / county_panel["emp_2019_q"] - 1.0
    )
    county_panel["wage_pct_vs_2019"] = 100.0 * (
        county_panel["real_avg_wkly_wage"] / county_panel["wage_2019_q"] - 1.0
    )
    county_panel["estabs_pct_vs_2019"] = 100.0 * (
        county_panel["qtrly_estabs"] / county_panel["estabs_2019_q"] - 1.0
    )

    # Leave-county-out Bartik predicted log employment growth relative to same-quarter 2019
    county_sector_panel = county_all[
        (county_all["area_fips"].isin(balanced_fips))
        & (county_all["industry_code"].isin(SECTOR_CODES))
    ].copy()
    county_sector_panel = county_sector_panel.merge(
        county_meta[
            [
                "area_fips",
                "state_fips",
                "metro_status",
                "high_contact_10pp",
                "base_emp_2019",
            ]
        ],
        on="area_fips",
        how="left",
    )

    us_sec_tot = us_all[us_all["industry_code"].isin(SECTOR_CODES + ["10"])][
        ["industry_code", "year", "qtr", "emp"]
    ].rename(columns={"emp": "us_emp"})
    us_2019_q = (
        us_sec_tot[us_sec_tot["year"] == BASE_YEAR][["industry_code", "qtr", "us_emp"]]
        .rename(columns={"us_emp": "us_emp_2019_q"})
    )
    us_sec_tot = us_sec_tot.merge(us_2019_q, on=["industry_code", "qtr"], how="left")

    # Compute leave-county-out sector growth for the 7 sectors + residual other sector
    bartik_df = county_panel[["area_fips", "year", "qtr", "t_idx", "emp_2019_q"]].copy()
    bartik_sum = np.zeros(len(bartik_df), dtype=float)

    c_sec_2019_q = (
        county_sector_panel[county_sector_panel["year"] == BASE_YEAR][
            ["area_fips", "industry_code", "qtr", "emp"]
        ]
        .rename(columns={"emp": "c_sec_emp_2019_q"})
    )

    sum_sec_emp_t = np.zeros(len(bartik_df), dtype=float)
    sum_sec_emp_19 = np.zeros(len(bartik_df), dtype=float)

    for code in SECTOR_CODES:
        col_slug = code.replace("-", "_")
        c_t = county_sector_panel[county_sector_panel["industry_code"] == code][
            ["area_fips", "year", "qtr", "emp"]
        ].rename(columns={"emp": "c_sec_emp"})
        u_t = us_sec_tot[us_sec_tot["industry_code"] == code][
            ["year", "qtr", "us_emp", "us_emp_2019_q"]
        ]
        c_19 = c_sec_2019_q[c_sec_2019_q["industry_code"] == code][
            ["area_fips", "qtr", "c_sec_emp_2019_q"]
        ]

        tmp = bartik_df[["area_fips", "year", "qtr"]].merge(
            c_t, on=["area_fips", "year", "qtr"], how="left"
        )
        tmp = tmp.merge(c_19, on=["area_fips", "qtr"], how="left")
        tmp = tmp.merge(u_t, on=["year", "qtr"], how="left")
        tmp = tmp.merge(
            county_meta[["area_fips", f"share_{col_slug}_2019"]],
            on="area_fips",
            how="left",
        )

        c_emp_curr = tmp["c_sec_emp"].fillna(0.0).to_numpy()
        c_emp_base = tmp["c_sec_emp_2019_q"].fillna(0.0).to_numpy()
        sum_sec_emp_t += c_emp_curr
        sum_sec_emp_19 += c_emp_base

        loo_t = np.maximum(tmp["us_emp"].to_numpy() - c_emp_curr, 1.0)
        loo_19 = np.maximum(tmp["us_emp_2019_q"].to_numpy() - c_emp_base, 1.0)
        g_loo = np.log(loo_t) - np.log(loo_19)
        bartik_sum += tmp[f"share_{col_slug}_2019"].fillna(0.0).to_numpy() * g_loo

    # Residual ("other non-selected sectors + government") leave-county-out contribution
    us_10 = us_sec_tot[us_sec_tot["industry_code"] == "10"][
        ["year", "qtr", "us_emp", "us_emp_2019_q"]
    ].rename(columns={"us_emp": "us10_emp", "us_emp_2019_q": "us10_emp_2019_q"})
    us_7sum = (
        us_sec_tot[us_sec_tot["industry_code"].isin(SECTOR_CODES)]
        .groupby(["year", "qtr"], as_index=False)[["us_emp", "us_emp_2019_q"]]
        .sum()
        .rename(columns={"us_emp": "us7_emp", "us_emp_2019_q": "us7_emp_2019_q"})
    )
    tmp_other = (
        county_panel[["area_fips", "year", "qtr", "emp", "emp_2019_q"]]
        .merge(us_10, on=["year", "qtr"], how="left")
        .merge(us_7sum, on=["year", "qtr"], how="left")
    )
    share_other = np.clip(
        1.0
        - county_panel["area_fips"]
        .map(
            county_meta.set_index("area_fips")[
                [f"share_{c.replace('-', '_')}_2019" for c in SECTOR_CODES]
            ].sum(axis=1)
        )
        .to_numpy(),
        0.0,
        1.0,
    )
    us_other_t = np.maximum(tmp_other["us10_emp"].to_numpy() - tmp_other["us7_emp"].to_numpy(), 1.0)
    us_other_19 = np.maximum(
        tmp_other["us10_emp_2019_q"].to_numpy() - tmp_other["us7_emp_2019_q"].to_numpy(), 1.0
    )
    c_other_t = np.maximum(tmp_other["emp"].to_numpy() - sum_sec_emp_t, 0.0)
    c_other_19 = np.maximum(tmp_other["emp_2019_q"].to_numpy() - sum_sec_emp_19, 0.0)
    loo_other_t = np.maximum(us_other_t - c_other_t, 1.0)
    loo_other_19 = np.maximum(us_other_19 - c_other_19, 1.0)
    bartik_sum += share_other * (np.log(loo_other_t) - np.log(loo_other_19))

    county_panel["bartik_pred_dlog"] = bartik_sum

    # Clean county_sector_panel outcomes (drop suppressed cells)
    county_sector_panel = county_sector_panel.dropna(
        subset=["emp", "real_avg_wkly_wage", "qtrly_estabs"]
    ).copy()
    county_sector_panel = county_sector_panel.merge(
        c_sec_2019_q, on=["area_fips", "industry_code", "qtr"], how="left"
    )
    county_sector_panel["log_emp"] = np.log(county_sector_panel["emp"])
    county_sector_panel["log_real_wage"] = np.log(county_sector_panel["real_avg_wkly_wage"])
    county_sector_panel["log_estabs"] = np.log(county_sector_panel["qtrly_estabs"])
    county_sector_panel["emp_pct_vs_2019"] = np.where(
        county_sector_panel["c_sec_emp_2019_q"] > 0,
        100.0 * (county_sector_panel["emp"] / county_sector_panel["c_sec_emp_2019_q"] - 1.0),
        np.nan,
    )

    # State & National panels indexed to 2019 same-quarter
    state_panel = _build_indexed_aggregate(state_all, group_cols=["area_fips", "industry_code"])
    state_panel["state_fips"] = state_panel["area_fips"].str[:2]
    state_panel["state_abbr"] = state_panel["state_fips"].map(lambda s: STATE_FIPS_META[s][0])
    state_panel["state_name"] = state_panel["state_fips"].map(lambda s: STATE_FIPS_META[s][1])

    us_panel = _build_indexed_aggregate(us_all, group_cols=["area_fips", "industry_code"])

    # Persist cleaned outputs
    county_panel.to_parquet(DATA_PROCESSED_DIR / "county_panel.parquet", index=False)
    county_sector_panel.to_parquet(
        DATA_PROCESSED_DIR / "county_sector_panel.parquet", index=False
    )
    county_meta.to_parquet(DATA_PROCESSED_DIR / "county_meta.parquet", index=False)
    state_panel.to_parquet(DATA_PROCESSED_DIR / "state_panel.parquet", index=False)
    us_panel.to_parquet(DATA_PROCESSED_DIR / "national_sector_panel.parquet", index=False)

    summary = {
        "sample_start_yq": make_yq_label(*expected_quarters[0]),
        "sample_latest_yq": make_yq_label(*expected_quarters[-1]),
        "n_quarters": n_quarters,
        "n_counties_raw": n_counties_raw,
        "n_counties_dropped_ct": n_counties_dropped_ct,
        "n_counties_dropped_incomplete": n_counties_dropped_incomplete,
        "n_counties_balanced": len(balanced_fips),
        "n_states": int(county_meta["state_fips"].nunique()),
        "n_panel_obs": int(len(county_panel)),
        "total_base_emp_2019_millions": round(
            float(county_meta["base_emp_2019"].sum()) / 1e6, 2
        ),
        "cpi_deflated": (
            "Yes (FRED CPIAUCSL, 2019 Q4 = 100)"
            if cpi_deflated
            else "No (Nominal USD fallback)"
        ),
        "rucc_matched_counties": rucc_matched_counties,
    }
    (DATA_PROCESSED_DIR / "cleaning_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    LOGGER.info(
        "Clean complete: %d balanced counties across %d states (%s to %s, %d obs).",
        summary["n_counties_balanced"],
        summary["n_states"],
        summary["sample_start_yq"],
        summary["sample_latest_yq"],
        summary["n_panel_obs"],
    )
    return summary


def _build_indexed_aggregate(
    df: pd.DataFrame, group_cols: list[str]
) -> pd.DataFrame:
    """Index aggregate state/US series to same-quarter 2019 = 100."""
    out = df.copy()
    base = (
        out[out["year"] == BASE_YEAR][
            group_cols + ["qtr", "emp", "real_avg_wkly_wage", "qtrly_estabs"]
        ]
        .rename(
            columns={
                "emp": "base_emp_q",
                "real_avg_wkly_wage": "base_wage_q",
                "qtrly_estabs": "base_estabs_q",
            }
        )
    )
    out = out.merge(base, on=group_cols + ["qtr"], how="left")
    out["emp_index"] = 100.0 * out["emp"] / out["base_emp_q"]
    out["wage_index"] = 100.0 * out["real_avg_wkly_wage"] / out["base_wage_q"]
    out["estabs_index"] = 100.0 * out["qtrly_estabs"] / out["base_estabs_q"]
    out["emp_pct_vs_2019"] = out["emp_index"] - 100.0
    out["wage_pct_vs_2019"] = out["wage_index"] - 100.0
    out["estabs_pct_vs_2019"] = out["estabs_index"] - 100.0
    return out.sort_values(group_cols + ["t_idx"]).reset_index(drop=True)
