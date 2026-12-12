"""Configuration constants, paths, sector definitions, and FIPS mappings."""

from __future__ import annotations

import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_RAW_QCEW_DIR = DATA_RAW_DIR / "qcew"
DATA_RAW_FRED_DIR = DATA_RAW_DIR / "fred"
DATA_RAW_USDA_DIR = DATA_RAW_DIR / "usda"

DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"
WEB_DIR = PROJECT_ROOT.parent  # the published page lives one level up
WEB_DATA_DIR = WEB_DIR / "data"

START_YEAR = 2018
BASE_YEAR = 2019
REF_YQ = "2019 Q4"
END_YEAR_MAX = max(datetime.date.today().year, 2026)

REQUEST_TIMEOUT_SEC = 45
REQUEST_DELAY_SEC = 0.15
MAX_RETRIES = 3

HTTP_HEADERS = {
    "User-Agent": (
        "CountyPandemicRecoveryStudy/1.0 "
        "(independent-academic-research; python-requests)"
    ),
    "Accept": "text/csv,application/csv,text/plain,*/*",
}

QCEW_INDUSTRY_URL_TEMPLATE = (
    "https://data.bls.gov/cew/data/api/{year}/{qtr}/industry/{url_code}.csv"
)

# VERIFY: Secondary QCEW title CSV endpoints occasionally redirect or move;
# clean.py includes a deterministic fallback if both return non-200.
QCEW_AREA_TITLES_CANDIDATES = [
    "https://data.bls.gov/cew/doc/titles/area/area_titles.csv",
    "https://www.bls.gov/cew/classifications/areas/area-titles-csv.csv",
]

FRED_CPI_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL"

# VERIFY: USDA ERS webdocs file IDs are edition-specific; pipeline degrades
# gracefully to 2019 employment size tiers if unavailable.
USDA_RUCC_2023_URL = (
    "https://www.ers.usda.gov/webdocs/DataFiles/53225/"
    "Ruralurbancontinuumcodes2023.csv"
)

# Mapping from QCEW API filename code -> canonical metadata
QCEW_INDUSTRIES: dict[str, dict[str, object]] = {
    "10": {
        "industry_code": "10",
        "label": "Total, All Industries",
        "short": "Total Covered",
        "group": "total",
        "own_code": 0,
        "agglvl_county": 70,
        "agglvl_state": 50,
        "agglvl_us": 10,
    },
    "72": {
        "industry_code": "72",
        "label": "Accommodation & Food Services",
        "short": "Hospitality",
        "group": "high_contact",
        "own_code": 5,
        "agglvl_county": 74,
        "agglvl_state": 54,
        "agglvl_us": 14,
    },
    "71": {
        "industry_code": "71",
        "label": "Arts, Entertainment & Recreation",
        "short": "Arts & Rec",
        "group": "high_contact",
        "own_code": 5,
        "agglvl_county": 74,
        "agglvl_state": 54,
        "agglvl_us": 14,
    },
    "44_45": {
        "industry_code": "44-45",
        "label": "Retail Trade",
        "short": "Retail",
        "group": "high_contact",
        "own_code": 5,
        "agglvl_county": 74,
        "agglvl_state": 54,
        "agglvl_us": 14,
    },
    "54": {
        "industry_code": "54",
        "label": "Professional, Scientific & Technical",
        "short": "Prof & Tech",
        "group": "remote_capable",
        "own_code": 5,
        "agglvl_county": 74,
        "agglvl_state": 54,
        "agglvl_us": 14,
    },
    "62": {
        "industry_code": "62",
        "label": "Health Care & Social Assistance",
        "short": "Health Care",
        "group": "essential_services",
        "own_code": 5,
        "agglvl_county": 74,
        "agglvl_state": 54,
        "agglvl_us": 14,
    },
    "31_33": {
        "industry_code": "31-33",
        "label": "Manufacturing",
        "short": "Manufacturing",
        "group": "goods",
        "own_code": 5,
        "agglvl_county": 74,
        "agglvl_state": 54,
        "agglvl_us": 14,
    },
    "23": {
        "industry_code": "23",
        "label": "Construction",
        "short": "Construction",
        "group": "goods",
        "own_code": 5,
        "agglvl_county": 74,
        "agglvl_state": 54,
        "agglvl_us": 14,
    },
}

HIGH_CONTACT_CODES = ["72", "71", "44-45"]
SECTOR_CODES = ["72", "71", "44-45", "54", "62", "31-33", "23"]

# Connecticut transitioned from 8 counties to 9 Planning Regions in 2024 Q1,
# breaking longitudinal county FIPS continuity across 2019-2024+.
EXCLUDED_COUNTY_STATE_FIPS = {"09"}

# Standard 50 states + DC FIPS mapping
STATE_FIPS_META: dict[str, tuple[str, str]] = {
    "01": ("AL", "Alabama"),
    "02": ("AK", "Alaska"),
    "04": ("AZ", "Arizona"),
    "05": ("AR", "Arkansas"),
    "06": ("CA", "California"),
    "08": ("CO", "Colorado"),
    "09": ("CT", "Connecticut"),
    "10": ("DE", "Delaware"),
    "11": ("DC", "District of Columbia"),
    "12": ("FL", "Florida"),
    "13": ("GA", "Georgia"),
    "15": ("HI", "Hawaii"),
    "16": ("ID", "Idaho"),
    "17": ("IL", "Illinois"),
    "18": ("IN", "Indiana"),
    "19": ("IA", "Iowa"),
    "20": ("KS", "Kansas"),
    "21": ("KY", "Kentucky"),
    "22": ("LA", "Louisiana"),
    "23": ("ME", "Maine"),
    "24": ("MD", "Maryland"),
    "25": ("MA", "Massachusetts"),
    "26": ("MI", "Michigan"),
    "27": ("MN", "Minnesota"),
    "28": ("MS", "Mississippi"),
    "29": ("MO", "Missouri"),
    "30": ("MT", "Montana"),
    "31": ("NE", "Nebraska"),
    "32": ("NV", "Nevada"),
    "33": ("NH", "New Hampshire"),
    "34": ("NJ", "New Jersey"),
    "35": ("NM", "New Mexico"),
    "36": ("NY", "New York"),
    "37": ("NC", "North Carolina"),
    "38": ("ND", "North Dakota"),
    "39": ("OH", "Ohio"),
    "40": ("OK", "Oklahoma"),
    "41": ("OR", "Oregon"),
    "42": ("PA", "Pennsylvania"),
    "44": ("RI", "Rhode Island"),
    "45": ("SC", "South Carolina"),
    "46": ("SD", "South Dakota"),
    "47": ("TN", "Tennessee"),
    "48": ("TX", "Texas"),
    "49": ("UT", "Utah"),
    "50": ("VT", "Vermont"),
    "51": ("VA", "Virginia"),
    "53": ("WA", "Washington"),
    "54": ("WV", "West Virginia"),
    "55": ("WI", "Wisconsin"),
    "56": ("WY", "Wyoming"),
}
