"""Key-free data ingestion and local caching for BLS QCEW, FRED, and USDA ERS."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import requests

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DATA_RAW_FRED_DIR,
    DATA_RAW_QCEW_DIR,
    DATA_RAW_USDA_DIR,
    END_YEAR_MAX,
    FIGURES_DIR,
    FRED_CPI_URL,
    HTTP_HEADERS,
    MAX_RETRIES,
    QCEW_AREA_TITLES_CANDIDATES,
    QCEW_INDUSTRIES,
    QCEW_INDUSTRY_URL_TEMPLATE,
    REQUEST_DELAY_SEC,
    REQUEST_TIMEOUT_SEC,
    START_YEAR,
    USDA_RUCC_2023_URL,
    WEB_DATA_DIR,
)

LOGGER = logging.getLogger(__name__)


def ensure_directories() -> None:
    """Create all raw, processed, figure, and web output directories."""
    for path in (
        DATA_RAW_DIR,
        DATA_RAW_QCEW_DIR,
        DATA_RAW_FRED_DIR,
        DATA_RAW_USDA_DIR,
        DATA_PROCESSED_DIR,
        FIGURES_DIR,
        WEB_DATA_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def _looks_like_html(content: bytes) -> bool:
    prefix = content[:256].lstrip().lower()
    return prefix.startswith(b"<!doctype html") or prefix.startswith(b"<html")


def download_file(
    session: requests.Session,
    url: str,
    dest: Path,
    *,
    refresh: bool = False,
    allow_not_found: bool = False,
) -> str:
    """Download a URL to dest with caching, retries, and atomic replacement.

    Returns one of: 'cached', 'downloaded', 'not_found', 'failed'.
    """
    if dest.exists() and dest.stat().st_size > 128 and not refresh:
        return "cached"

    retryable = {429, 500, 502, 503, 504}
    for attempt in range(MAX_RETRIES):
        try:
            resp = session.get(
                url,
                headers=HTTP_HEADERS,
                timeout=REQUEST_TIMEOUT_SEC,
            )
            if resp.status_code == 404 and allow_not_found:
                return "not_found"

            if resp.status_code in retryable:
                wait = 1.5 * (2**attempt)
                LOGGER.warning(
                    "HTTP %s for %s; retrying in %.1fs (%d/%d)",
                    resp.status_code,
                    url,
                    wait,
                    attempt + 1,
                    MAX_RETRIES,
                )
                time.sleep(wait)
                continue

            resp.raise_for_status()
            payload = resp.content
            if not payload or _looks_like_html(payload):
                LOGGER.warning("Unexpected empty/HTML payload from %s", url)
                return "failed"

            tmp_path = dest.with_suffix(dest.suffix + ".part")
            tmp_path.write_bytes(payload)
            tmp_path.replace(dest)
            time.sleep(REQUEST_DELAY_SEC)
            return "downloaded"

        except requests.RequestException as exc:
            wait = 1.5 * (2**attempt)
            if attempt + 1 < MAX_RETRIES:
                LOGGER.warning(
                    "Request error for %s (%s); retrying in %.1fs",
                    url,
                    exc,
                    wait,
                )
                time.sleep(wait)
            else:
                LOGGER.error("Failed after %d attempts for %s: %s", MAX_RETRIES, url, exc)
                return "failed"

    return "failed"


def fetch_qcew_slices(
    session: requests.Session,
    *,
    refresh: bool = False,
) -> tuple[list[tuple[int, int]], dict[str, int]]:
    """Fetch quarterly BLS QCEW CSV industry slices from START_YEAR through latest."""
    available_quarters: list[tuple[int, int]] = []
    stats = {"downloaded": 0, "cached": 0, "failed": 0}
    consecutive_future_404 = 0
    stop_scanning = False

    industry_codes = list(QCEW_INDUSTRIES.keys())
    primary_code = industry_codes[0]  # "10" (Total, All Industries)

    for year in range(START_YEAR, END_YEAR_MAX + 1):
        if stop_scanning:
            break
        for qtr in range(1, 5):
            primary_url = QCEW_INDUSTRY_URL_TEMPLATE.format(
                year=year, qtr=qtr, url_code=primary_code
            )
            primary_dest = DATA_RAW_QCEW_DIR / f"qcew_{year}_q{qtr}_{primary_code}.csv"
            status = download_file(
                session,
                primary_url,
                primary_dest,
                refresh=refresh,
                allow_not_found=True,
            )

            if status == "not_found":
                if year >= 2024:
                    consecutive_future_404 += 1
                    LOGGER.info(
                        "QCEW %d Q%d not yet released (404); stopping probe count=%d",
                        year,
                        qtr,
                        consecutive_future_404,
                    )
                    if consecutive_future_404 >= 2:
                        stop_scanning = True
                        break
                else:
                    LOGGER.warning("Historical QCEW %d Q%d returned 404", year, qtr)
                    stats["failed"] += 1
                continue

            if status == "failed":
                stats["failed"] += 1
                LOGGER.warning("Skipping %d Q%d because total slice failed.", year, qtr)
                continue

            consecutive_future_404 = 0
            stats[status] += 1
            available_quarters.append((year, qtr))

            # Download remaining sector slices for this released quarter
            qtr_new = 1 if status == "downloaded" else 0
            for url_code in industry_codes[1:]:
                url = QCEW_INDUSTRY_URL_TEMPLATE.format(
                    year=year, qtr=qtr, url_code=url_code
                )
                dest = DATA_RAW_QCEW_DIR / f"qcew_{year}_q{qtr}_{url_code}.csv"
                sec_status = download_file(
                    session,
                    url,
                    dest,
                    refresh=refresh,
                    allow_not_found=True,
                )
                if sec_status in ("downloaded", "cached"):
                    stats[sec_status] += 1
                    if sec_status == "downloaded":
                        qtr_new += 1
                else:
                    stats["failed"] += 1
                    LOGGER.warning(
                        "Missing sector %s for %d Q%d (status=%s)",
                        url_code,
                        year,
                        qtr,
                        sec_status,
                    )

            LOGGER.info(
                "QCEW %d Q%d ready (%d newly downloaded, %d total sectors)",
                year,
                qtr,
                qtr_new,
                len(industry_codes),
            )

    return available_quarters, stats


def fetch_auxiliary_sources(
    session: requests.Session,
    *,
    refresh: bool = False,
) -> dict[str, bool]:
    """Fetch FRED CPIAUCSL, USDA RUCC 2023, and BLS QCEW area titles."""
    status_flags: dict[str, bool] = {}

    cpi_dest = DATA_RAW_FRED_DIR / "CPIAUCSL.csv"
    cpi_res = download_file(session, FRED_CPI_URL, cpi_dest, refresh=refresh)
    status_flags["cpi_ok"] = cpi_res in ("downloaded", "cached")
    if not status_flags["cpi_ok"]:
        LOGGER.warning(
            "FRED CPIAUCSL download failed; pipeline will fall back to nominal wages."
        )

    rucc_dest = DATA_RAW_USDA_DIR / "Ruralurbancontinuumcodes2023.csv"
    rucc_res = download_file(session, USDA_RUCC_2023_URL, rucc_dest, refresh=refresh)
    status_flags["rucc_ok"] = rucc_res in ("downloaded", "cached")
    if not status_flags["rucc_ok"]:
        LOGGER.warning(
            "USDA RUCC 2023 download failed; clean.py will use 2019 employment size tiers."
        )

    titles_dest = DATA_RAW_QCEW_DIR / "area_titles.csv"
    titles_ok = False
    for cand_url in QCEW_AREA_TITLES_CANDIDATES:
        res = download_file(
            session,
            cand_url,
            titles_dest,
            refresh=refresh,
            allow_not_found=True,
        )
        if res in ("downloaded", "cached"):
            titles_ok = True
            break
    status_flags["area_titles_ok"] = titles_ok
    if not titles_ok:
        LOGGER.warning(
            "BLS area_titles.csv unavailable; clean.py will use RUCC/FIPS county names."
        )

    return status_flags


def fetch_all(*, refresh: bool = False, skip_fetch: bool = False) -> dict[str, object]:
    """Run all source downloads or inspect cached files if skip_fetch is True."""
    ensure_directories()
    if skip_fetch:
        LOGGER.info("Skipping network downloads (--skip-fetch); scanning local cache.")
        cached_quarters: list[tuple[int, int]] = []
        for path in sorted(DATA_RAW_QCEW_DIR.glob("qcew_*_q*_10.csv")):
            parts = path.stem.split("_")
            if len(parts) >= 4 and parts[1].isdigit() and parts[2].startswith("q"):
                cached_quarters.append((int(parts[1]), int(parts[2][1:])))
        cached_quarters.sort()
        return {
            "quarters": cached_quarters,
            "qcew_stats": {"downloaded": 0, "cached": len(cached_quarters), "failed": 0},
            "cpi_ok": (DATA_RAW_FRED_DIR / "CPIAUCSL.csv").exists(),
            "rucc_ok": (DATA_RAW_USDA_DIR / "Ruralurbancontinuumcodes2023.csv").exists(),
            "area_titles_ok": (DATA_RAW_QCEW_DIR / "area_titles.csv").exists(),
        }

    with requests.Session() as session:
        quarters, qcew_stats = fetch_qcew_slices(session, refresh=refresh)
        aux = fetch_auxiliary_sources(session, refresh=refresh)

    if not quarters:
        raise RuntimeError(
            "No BLS QCEW quarterly datasets could be downloaded or loaded from cache. "
            "Check internet access or proxy settings and retry."
        )

    LOGGER.info(
        "Fetch complete: %d quarters (%d Q%d to %d Q%d), downloaded=%d, cached=%d, failed=%d",
        len(quarters),
        quarters[0][0],
        quarters[0][1],
        quarters[-1][0],
        quarters[-1][1],
        qcew_stats["downloaded"],
        qcew_stats["cached"],
        qcew_stats["failed"],
    )
    return {
        "quarters": quarters,
        "qcew_stats": qcew_stats,
        **aux,
    }
