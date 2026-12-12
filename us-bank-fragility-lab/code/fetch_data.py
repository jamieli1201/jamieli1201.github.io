"""
fetch_data.py — Download and cache public FDIC, US Treasury, NY Fed, and St. Louis Fed datasets.

All downloads are cached under code/data/raw/ so reruns skip completed files unless
--refresh is passed. Zero API keys are required.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import gzip
import io
import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

LOG = logging.getLogger("fetch_data")

FDIC_BASE = "https://api.fdic.gov/banks"
TREASURY_URL_TMPL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
    "&field_tdr_date_value={year}&page&_format=csv"
)
NYFED_EFFR_URL = "https://markets.newyorkfed.org/api/rates/unsecured/effr/search.json"
FRED_MD_URL = (
    "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/"
    "fred-md/monthly/current.csv"
)
FRED_CSV_TMPL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=1993-01-01"

FINANCIAL_FIELDS = [
    "CERT", "NAME", "REPDTE", "STALP", "CITY", "BKCLASS", "SPECGRP",
    "SPECGRPDESC", "REGAGNT", "CB", "OFFDOM", "RSSDHCR", "NAMEHCR",
    "ASSET", "EQ", "EQV", "RBC1AAJ", "RBCT1", "RBCRWAJ", "IDT1CER", "INTAN",
    "CHBAL", "SC", "SCMV", "SCHA", "SCHF", "SCAA", "SCAF", "SCUS", "SCMTGBK",
    "SCPLEDGE", "SC1LES",
    "DEP", "DEPDOM", "DEPINS", "DEPUNINS", "DEPNIDOM", "COREDEP", "BRO",
    "OTHBFHLB", "OTHBRF", "FREPO",
    "LNLSNET", "LNLSDEPR", "LNRE", "LNRECONS", "LNREMULT", "LNRENRES",
    "LNRERES", "LNCI", "LNCON", "NCLNLS", "NCLNLSR", "LNATRES", "ORE", "NTLNLSR",
    "ROA", "ROE", "NIMY", "EEFFR", "INTINC", "EINTEXP", "EDEPDOMQ", "EDEPDOMQR",
]

INSTITUTION_FIELDS = [
    "CERT", "NAME", "ACTIVE", "STALP", "CITY", "ZIP", "BKCLASS", "CHARTER",
    "REGAGNT", "SPECGRP", "SPECGRPDESC", "CB", "ASSET", "DEP", "EQ", "ROA",
    "ROE", "ESTYMD", "INSDATE", "EFFDATE", "ENDEFYMD", "OUTMET", "NAMEHCR",
    "RSSDHCR", "WEBADDR", "OFFDOM",
]

FAILURE_FIELDS = [
    "CERT", "FIN", "NAME", "CITYST", "CITY", "PSTALP", "FAILDATE", "FAILYR",
    "RESDATE", "RESTYPE", "RESTYPE1", "CHCLASS", "CHCLASS1", "QBFASSET",
    "QBFDEP", "COST", "SAVR", "BIDNAME", "BIDCITY", "BIDSTATE",
]


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({
        "User-Agent": "USBankFragilityLab/1.0 (independent academic research script)"
    })
    return session


def get_with_retries(
    session: requests.Session,
    url: str,
    params: dict | None = None,
    timeout: int = 30,
    retries: int = 4,
) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = 1.5 * (2 ** attempt)
                LOG.warning("HTTP %s on %s; retrying in %.1fs", resp.status_code, url, wait)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            wait = 1.5 * (2 ** attempt)
            LOG.warning("Request error (%s) on %s; retry %d/%d in %.1fs", exc, url, attempt + 1, retries, wait)
            time.sleep(wait)
    raise RuntimeError(f"Failed fetching {url}: {last_exc}")


def quarter_dates(start_year: int = 1994, end_year: int | None = None) -> list[str]:
    if end_year is None:
        end_year = dt.date.today().year
    today_str = dt.date.today().strftime("%Y%m%d")
    out: list[str] = []
    for yr in range(start_year, end_year + 1):
        for mmdd in ("0331", "0630", "0930", "1231"):
            d = f"{yr}{mmdd}"
            if d <= today_str:
                out.append(d)
    return out


def _fetch_fdic_csv_paginated(
    session: requests.Session,
    endpoint: str,
    filters: str,
    fields: list[str],
    limit: int = 10000,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    offset = 0
    fields_str = ",".join(fields)
    while True:
        params = {
            "filters": filters,
            "fields": fields_str,
            "limit": limit,
            "offset": offset,
            "format": "csv",
        }
        resp = get_with_retries(session, f"{FDIC_BASE}/{endpoint}", params=params, timeout=45)
        text = resp.text.strip()
        if not text:
            break
        df = pd.read_csv(io.StringIO(text), low_memory=False)
        if df.empty:
            break
        frames.append(df)
        if len(df) < limit:
            break
        offset += limit
    if not frames:
        return pd.DataFrame(columns=fields)
    return pd.concat(frames, ignore_index=True)


def fetch_one_quarter(repdte: str, out_dir: Path, refresh: bool = False) -> tuple[str, int]:
    out_path = out_dir / f"fdic_{repdte}.csv.gz"
    empty_marker = out_dir / f"fdic_{repdte}.empty"
    if not refresh:
        if out_path.exists():
            return repdte, -1
        if empty_marker.exists():
            return repdte, 0

    session = make_session()
    df = _fetch_fdic_csv_paginated(
        session, "financials", f"REPDTE:{repdte}", FINANCIAL_FIELDS
    )
    if df.empty:
        empty_marker.write_text("0\n", encoding="utf-8")
        return repdte, 0

    tmp_path = out_dir / f".tmp_fdic_{repdte}.csv.gz"
    df.to_csv(tmp_path, index=False, compression="gzip")
    tmp_path.replace(out_path)
    return repdte, len(df)


def fetch_fdic_financials(raw_dir: Path, refresh: bool = False, max_workers: int = 6) -> list[Path]:
    q_dir = raw_dir / "fdic_financials"
    q_dir.mkdir(parents=True, exist_ok=True)
    dates = quarter_dates(1994)
    cached_count = sum(1 for d in dates if (q_dir / f"fdic_{d}.csv.gz").exists())
    if not refresh and cached_count == len(dates):
        LOG.info("All %d FDIC quarterly files already cached.", cached_count)
        return sorted(q_dir.glob("fdic_*.csv.gz"))

    LOG.info("Fetching FDIC quarterly financials (1994Q1–present, %d candidate quarters)...", len(dates))
    fetched, empty, skipped = 0, 0, 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(fetch_one_quarter, d, q_dir, refresh): d for d in dates}
        for fut in concurrent.futures.as_completed(futs):
            repdte, n_rows = fut.result()
            if n_rows == -1:
                skipped += 1
            elif n_rows == 0:
                empty += 1
            else:
                fetched += 1
                if fetched % 15 == 0 or repdte >= "20250101":
                    LOG.info("  Downloaded FDIC %s (%d banks)", repdte, n_rows)

    LOG.info(
        "FDIC financials ready: %d newly downloaded, %d cached, %d unreported.",
        fetched, skipped, empty,
    )
    return sorted(q_dir.glob("fdic_*.csv.gz"))


def fetch_fdic_failures(raw_dir: Path, refresh: bool = False) -> Path:
    out_path = raw_dir / "fdic_failures.json"
    if out_path.exists() and not refresh:
        LOG.info("Using cached FDIC failures: %s", out_path.name)
        return out_path

    session = make_session()
    all_rows: list[dict] = []
    offset = 0
    limit = 5000
    while True:
        resp = get_with_retries(
            session,
            f"{FDIC_BASE}/failures",
            params={
                "filters": "FAILYR:[1990 TO 2030]",
                "fields": ",".join(FAILURE_FIELDS),
                "limit": limit,
                "offset": offset,
                "sort_by": "FAILDATE",
                "sort_order": "DESC",
            },
        )
        payload = resp.json()
        batch = [item["data"] for item in payload.get("data", [])]
        all_rows.extend(batch)
        if len(batch) < limit:
            break
        offset += limit

    out_path.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    LOG.info("Saved %d FDIC bank failure records (1990–present).", len(all_rows))
    return out_path


def fetch_fdic_institutions(raw_dir: Path, refresh: bool = False) -> Path:
    out_path = raw_dir / "fdic_institutions.csv.gz"
    if out_path.exists() and not refresh:
        LOG.info("Using cached FDIC institutions: %s", out_path.name)
        return out_path

    session = make_session()
    df = _fetch_fdic_csv_paginated(
        session, "institutions", "CERT:[1 TO 9999999]", INSTITUTION_FIELDS
    )
    df.to_csv(out_path, index=False, compression="gzip")
    LOG.info("Saved %d FDIC institution directory records.", len(df))
    return out_path


def fetch_treasury_yields(raw_dir: Path, refresh: bool = False) -> Path:
    out_path = raw_dir / "treasury_yields_daily.csv.gz"
    if out_path.exists() and not refresh:
        LOG.info("Using cached US Treasury yield curves: %s", out_path.name)
        return out_path

    session = make_session()
    current_year = dt.date.today().year
    frames: list[pd.DataFrame] = []

    def _one_year(yr: int) -> pd.DataFrame | None:
        url = TREASURY_URL_TMPL.format(year=yr)
        resp = get_with_retries(session, url, timeout=25)
        txt = resp.text.strip()
        if not txt or "Date" not in txt.splitlines()[0]:
            return None
        return pd.read_csv(io.StringIO(txt))

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(_one_year, yr): yr for yr in range(1993, current_year + 1)}
        for fut in concurrent.futures.as_completed(futs):
            df_yr = fut.result()
            if df_yr is not None and not df_yr.empty:
                frames.append(df_yr)

    df_all = pd.concat(frames, ignore_index=True)
    df_all["Date"] = pd.to_datetime(df_all["Date"], errors="coerce")
    df_all = df_all.dropna(subset=["Date"]).sort_values("Date").drop_duplicates("Date")
    df_all.to_csv(out_path, index=False, compression="gzip")
    LOG.info("Saved %d daily US Treasury yield curve rows (1993–%d).", len(df_all), current_year)
    return out_path


def fetch_nyfed_effr(raw_dir: Path, refresh: bool = False) -> Path:
    out_path = raw_dir / "nyfed_effr.json"
    if out_path.exists() and not refresh:
        LOG.info("Using cached NY Fed EFFR rates: %s", out_path.name)
        return out_path

    session = make_session()
    end_date = dt.date.today().strftime("%Y-%m-%d")
    resp = get_with_retries(
        session,
        NYFED_EFFR_URL,
        params={"startDate": "2000-07-01", "endDate": end_date},
        timeout=30,
    )
    data = resp.json().get("refRates", [])
    out_path.write_text(json.dumps(data), encoding="utf-8")
    LOG.info("Saved %d daily NY Fed EFFR observations.", len(data))
    return out_path


def _download_with_curl_or_requests(url: str, timeout: int = 25) -> bytes | None:
    """Use curl first (avoids CDN TLS tarpits on St. Louis Fed) with requests fallback."""
    try:
        proc = subprocess.run(
            ["curl", "-sSL", "--max-time", str(timeout), url],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and len(proc.stdout) > 50:
            return proc.stdout
    except FileNotFoundError:
        pass

    session = make_session()
    try:
        resp = session.get(url, timeout=timeout)
        if resp.status_code == 200 and len(resp.content) > 50:
            return resp.content
    except Exception as exc:  # noqa: BLE001
        LOG.warning("Download fallback failed for %s: %s", url, exc)
    return None


def fetch_fred_md(raw_dir: Path, refresh: bool = False) -> Path | None:
    out_path = raw_dir / "fred_md_current.csv"
    if out_path.exists() and not refresh:
        LOG.info("Using cached FRED-MD monthly macro file: %s", out_path.name)
        return out_path

    content = _download_with_curl_or_requests(FRED_MD_URL, timeout=25)
    if content is None or b"sasdate" not in content[:200]:
        LOG.warning("Could not fetch FRED-MD CSV; continuing with NY Fed EFFR + Treasury yields.")
        return None
    out_path.write_bytes(content)
    LOG.info("Saved FRED-MD monthly dataset (%d bytes).", len(content))
    return out_path


def fetch_fred_optional_series(
    raw_dir: Path,
    series_ids: Iterable[str] = ("FEDFUNDS", "UNRATE", "BAA10YM", "DRTSCILM"),
    refresh: bool = False,
) -> dict[str, Path]:
    """
    Attempt to fetch single monthly series from FRED graph CSV via curl (fast HTTP/2)
    with requests fallback. Fails gracefully if FRED CDN throttles a series,
    because FRED-MD + NY Fed EFFR + Treasury cover core rate/macro variables.
    """
    fred_dir = raw_dir / "fred"
    fred_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    for sid in series_ids:
        out_path = fred_dir / f"{sid}.csv"
        if out_path.exists() and not refresh:
            saved[sid] = out_path
            continue
        url = FRED_CSV_TMPL.format(sid=sid)
        raw = _download_with_curl_or_requests(url, timeout=15)
        if raw is not None and raw.startswith(b"observation_date"):
            out_path.write_bytes(raw)
            saved[sid] = out_path
            LOG.info("Fetched optional FRED series %s.", sid)
        else:
            LOG.warning("Optional FRED series %s skipped; fallback to FRED-MD/NYFed.", sid)
    return saved


def run_fetch(raw_dir: Path, refresh: bool = False) -> dict:
    raw_dir.mkdir(parents=True, exist_ok=True)
    q_files = fetch_fdic_financials(raw_dir, refresh=refresh)
    failures_path = fetch_fdic_failures(raw_dir, refresh=refresh)
    inst_path = fetch_fdic_institutions(raw_dir, refresh=refresh)
    treasury_path = fetch_treasury_yields(raw_dir, refresh=refresh)
    effr_path = fetch_nyfed_effr(raw_dir, refresh=refresh)
    fred_md_path = fetch_fred_md(raw_dir, refresh=refresh)
    fred_extra = fetch_fred_optional_series(raw_dir, refresh=refresh)
    return {
        "n_quarters": len(q_files),
        "failures": str(failures_path),
        "institutions": str(inst_path),
        "treasury": str(treasury_path),
        "effr": str(effr_path),
        "fred_md": str(fred_md_path),
        "fred_extra": {k: str(v) for k, v in fred_extra.items()},
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    base = Path(__file__).resolve().parent / "data" / "raw"
    run_fetch(base, refresh=args.refresh)
