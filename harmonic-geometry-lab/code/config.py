"""Shared configuration, metadata mappings, and canonical theory helpers."""
from __future__ import annotations

import os
import re
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
DATA_DIR = ROOT_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
WEB_DATA_DIR = DATA_DIR
DATASETS_DIR = DATA_DIR / "datasets"
FIGURES_DIR = DATA_DIR / "figures"

WHEN_IN_ROME_URL = "https://github.com/MarkGotham/When-in-Rome/archive/refs/heads/master.zip"
WHEN_IN_ROME_ZIP = DATA_RAW_DIR / "when-in-rome.zip"

ERA_ORDER = [
    "Medieval/Renaissance",
    "Baroque",
    "Classical",
    "Romantic",
    "Early Modern",
]

# Verified historical composer metadata: (display_name, birth_year, death_year, era, public_domain_score_ok)
# Note: Only works by pre-1928 public-domain composers are eligible for score-excerpt playback.
COMPOSER_META = {
    "trecento": ("Trecento Masters", 1300, 1415, "Medieval/Renaissance", True),
    "ciconia": ("Johannes Ciconia", 1370, 1412, "Medieval/Renaissance", True),
    "luca": ("Zacara da Teramo", 1350, 1416, "Medieval/Renaissance", True),
    "josquin": ("Josquin des Prez", 1450, 1521, "Medieval/Renaissance", True),
    "lusitano": ("Vicente Lusitano", 1520, 1561, "Medieval/Renaissance", True),
    "palestrina": ("Giovanni Pierluigi da Palestrina", 1525, 1594, "Medieval/Renaissance", True),
    "Goudimel,_Claude": ("Claude Goudimel", 1514, 1572, "Medieval/Renaissance", True),
    "Monteverdi,_Claudio": ("Claudio Monteverdi", 1567, 1643, "Baroque", True),
    "monteverdi": ("Claudio Monteverdi", 1567, 1643, "Baroque", True),
    "Corelli,_Arcangelo": ("Arcangelo Corelli", 1653, 1713, "Baroque", True),
    "corelli": ("Arcangelo Corelli", 1653, 1713, "Baroque", True),
    "Purcell,_Henry": ("Henry Purcell", 1659, 1695, "Baroque", True),
    "Bach,_Johann_Sebastian": ("Johann Sebastian Bach", 1685, 1750, "Baroque", True),
    "bach": ("Johann Sebastian Bach", 1685, 1750, "Baroque", True),
    "handel": ("George Frideric Handel", 1685, 1759, "Baroque", True),
    "cpebach": ("Carl Philipp Emanuel Bach", 1714, 1788, "Classical", True),
    "Haydn,_Franz_Joseph": ("Franz Joseph Haydn", 1732, 1809, "Classical", True),
    "haydn": ("Franz Joseph Haydn", 1732, 1809, "Classical", True),
    "Mozart,_Wolfgang_Amadeus": ("Wolfgang Amadeus Mozart", 1756, 1791, "Classical", True),
    "mozart": ("Wolfgang Amadeus Mozart", 1756, 1791, "Classical", True),
    "Paradis,_Maria_Theresia_von": ("Maria Theresia von Paradis", 1759, 1824, "Classical", True),
    "Zumsteeg,_Emilie": ("Emilie Zumsteeg", 1796, 1857, "Romantic", True),
    "Beethoven,_Ludwig_van": ("Ludwig van Beethoven", 1770, 1827, "Classical", True),
    "beethoven": ("Ludwig van Beethoven", 1770, 1827, "Classical", True),
    "Reichardt,_Louise": ("Louise Reichardt", 1779, 1826, "Romantic", True),
    "weber": ("Carl Maria von Weber", 1786, 1826, "Romantic", True),
    "Schubert,_Franz": ("Franz Schubert", 1797, 1828, "Romantic", True),
    "schubert": ("Franz Schubert", 1797, 1828, "Romantic", True),
    "Hensel,_Fanny_(Mendelssohn)": ("Fanny Hensel", 1805, 1847, "Romantic", True),
    "Chopin,_Frédéric": ("Frédéric Chopin", 1810, 1849, "Romantic", True),
    "chopin": ("Frédéric Chopin", 1810, 1849, "Romantic", True),
    "Schumann,_Robert": ("Robert Schumann", 1810, 1856, "Romantic", True),
    "schumann_robert": ("Robert Schumann", 1810, 1856, "Romantic", True),
    "Liszt,_Franz": ("Franz Liszt", 1811, 1886, "Romantic", True),
    "Mayer,_Emilie": ("Emilie Mayer", 1812, 1883, "Romantic", True),
    "verdi": ("Giuseppe Verdi", 1813, 1901, "Romantic", True),
    "Franz,_Robert": ("Robert Franz", 1815, 1892, "Romantic", True),
    "Lang,_Josephine": ("Josephine Lang", 1815, 1880, "Romantic", True),
    "Schumann,_Clara": ("Clara Schumann", 1819, 1896, "Romantic", True),
    "schumann_clara": ("Clara Schumann", 1819, 1896, "Romantic", True),
    "Viardot,_Pauline": ("Pauline Viardot", 1821, 1910, "Romantic", True),
    "Kinkel,_Johanna": ("Johanna Kinkel", 1810, 1858, "Romantic", True),
    "Brahms,_Johannes": ("Johannes Brahms", 1833, 1897, "Romantic", True),
    "Tchaikovsky,_Pyotr": ("Pyotr Ilyich Tchaikovsky", 1840, 1893, "Romantic", True),
    "Tchaikovsky,_Pyotr_Ilyich": ("Pyotr Ilyich Tchaikovsky", 1840, 1893, "Romantic", True),
    "Dvořák,_Antonín": ("Antonín Dvořák", 1841, 1904, "Romantic", True),
    "Grieg,_Edvard": ("Edvard Grieg", 1843, 1907, "Romantic", True),
    "Holmès,_Augusta_Mary_Anne": ("Augusta Holmès", 1847, 1903, "Romantic", True),
    "Jaëll,_Marie": ("Marie Jaëll", 1846, 1925, "Romantic", False),
    "White,_Maude_Valérie": ("Maude Valérie White", 1855, 1937, "Romantic", False),
    "Chaminade,_Cécile": ("Cécile Chaminade", 1857, 1944, "Early Modern", False),
    "Bonis,_Mel": ("Mel Bonis", 1858, 1937, "Early Modern", False),
    "Wolf,_Hugo": ("Hugo Wolf", 1860, 1903, "Romantic", True),
    "Mahler,_Gustav": ("Gustav Mahler", 1860, 1911, "Romantic", True),
    "Debussy,_Claude": ("Claude Debussy", 1862, 1918, "Early Modern", True),
    "Burleigh,_Harry_Thacker": ("Harry Thacker Burleigh", 1866, 1949, "Early Modern", False),
    "joplin": ("Scott Joplin", 1868, 1917, "Early Modern", True),
    "johnson_j_r": ("J. Rosamond Johnson", 1873, 1954, "Early Modern", False),
    "Coleridge-Taylor,_Samuel": ("Samuel Coleridge-Taylor", 1875, 1912, "Romantic", True),
    "Kralik,_Mathilde": ("Mathilde Kralik", 1857, 1944, "Early Modern", False),
    "Medtner,_Nikolai": ("Nikolai Medtner", 1880, 1951, "Early Modern", False),
    "beach": ("Amy Beach", 1867, 1944, "Romantic", False),
}

# Circle of fifths positions for key pitch classes (C=0)
FIFTHS_ORDER = {"C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "Gb": -6,
                "Db": -5, "C#": 7, "Ab": -4, "Eb": -3, "Bb": -2, "F": -1,
                "G#": 8, "D#": 9, "A#": 10, "Cb": -7, "Fb": -8}

TONAL_PITCH_PC = {
    "C": 0, "B#": 0, "D--": 0,
    "C#": 1, "Db": 1, "D-": 1,
    "D": 2, "C##": 2, "E--": 2,
    "D#": 3, "Eb": 3, "E-": 3,
    "E": 4, "Fb": 4, "F-": 4, "D##": 4,
    "F": 5, "E#": 5, "G--": 5,
    "F#": 6, "Gb": 6, "G-": 6,
    "G": 7, "F##": 7, "A--": 7,
    "G#": 8, "Ab": 8, "A-": 8,
    "A": 9, "G##": 9, "B--": 9,
    "A#": 10, "Bb": 10, "B-": 10,
    "B": 11, "Cb": 11, "C-": 11,
}

# Krumhansl-Schmuckler major & minor key profiles (Krumhansl 1990)
KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

FIGURE_PALETTE = {
    "bg": "#FAF7F2",
    "ink": "#181C24",
    "muted": "#5C6473",
    "grid": "#E2DDD3",
    "Medieval/Renaissance": "#7A5C3E",
    "Baroque": "#1E5F74",
    "Classical": "#B84A27",
    "Romantic": "#6B3FA0",
    "Early Modern": "#2A7B5B",
}


def ensure_dirs() -> None:
    for d in (DATA_RAW_DIR, DATA_PROCESSED_DIR, DATASETS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def canonicalize_roman_figure(raw_fig: str) -> dict:
    """Normalize a music21 RomanNumeral figure into canonical chord token & structural flags."""
    fig = raw_fig.strip()
    is_applied = "/" in fig
    is_aug6 = any(tag in fig for tag in ("It", "Ger", "Fr"))
    # Strip bracketed editorial alterations/no-root tags like [no3], (b5), etc. for root extraction
    clean = re.sub(r"\[.*?\]|\(.*?\)", "", fig).strip()
    primary = clean.split("/")[0] if is_applied else clean
    secondary = clean.split("/")[1] if is_applied else ""

    # Check seventh/ninth/sixth extensions & inversions
    is_seventh = bool(re.search(r"(7|6/5|65|4/3|43|4/2|42|2)(?!\d)", primary))
    is_inversion = bool(re.search(r"(6|6/4|64|6/5|65|4/3|43|4/2|42|2)(?!\d)", primary))

    # Map to compact canonical Roman numeral token preserving quality & applied target (e.g. V7, V/V, ii6, Ger+6)
    # Strip inversion figures but retain 7th quality and applied/aug6 markers for clean sequence modeling
    base = primary
    # Normalize inversions into root-position triad or 7th
    if is_aug6:
        if "Ger" in primary:
            canon = "Ger+6"
        elif "Fr" in primary:
            canon = "Fr+6"
        else:
            canon = "It+6"
    else:
        # Remove inversion digits, keep 7 if any seventh figure present
        stem = re.sub(r"(6/5|65|4/3|43|4/2|42|6/4|64|6|2)$", "", primary)
        # Handle cadential 6/4 explicitly as Cad64 if I64/i64
        if re.match(r"^[Ii]6/?4$", primary):
            canon = "Cad64"
        else:
            # Extract Roman base + accidental + diminished/augmented/half-dim markers
            m = re.match(r"^([b#n+-]*(?:VII|VI|IV|III|II|I|V|vii|vi|iv|iii|ii|i)[oø+]?)", stem)
            core = m.group(1) if m else stem
            # Normalize 'o' vs '°'
            core = core.replace("°", "o")
            if is_seventh and not core.endswith("7"):
                canon = f"{core}7"
            else:
                canon = core
            if is_applied and secondary:
                m2 = re.match(r"^([b#n+-]*(?:VII|VI|IV|III|II|I|V|vii|vi|iv|iii|ii|i))", secondary)
                sec_core = m2.group(1) if m2 else secondary
                # Keep simplified V/x or viio/x
                prefix = "viio" if ("o" in core or "ø" in core or "vii" in core.lower()) else "V"
                if is_seventh:
                    prefix = f"{prefix}7"
                canon = f"{prefix}/{sec_core}"

    # Determine tonal function
    low = canon.lower()
    if canon == "Cad64":
        func = "Dominant"
    elif is_aug6 or low.startswith(("bii", "n6", "n")):
        func = "Chromatic"
    elif is_applied:
        func = "Applied"
    elif re.match(r"^(i|vi|iii)(7)?$", low):
        func = "Tonic"
    elif re.match(r"^(ii|iv)(o|ø)?(7)?$", low):
        func = "Predominant"
    elif re.match(r"^(v|viio|viiø|vii)(7)?$", low):
        func = "Dominant"
    else:
        func = "Chromatic"

    is_chromatic = (
        is_applied
        or is_aug6
        or bool(re.match(r"^[b#+-]", canon))
    )

    return {
        "canonical": canon or fig,
        "function": func,
        "is_applied": int(is_applied),
        "is_aug6": int(is_aug6),
        "is_seventh": int(is_seventh),
        "is_inversion": int(is_inversion),
        "is_chromatic": int(is_chromatic),
    }


def composer_info(key: str) -> tuple[str, int, int, str, bool]:
    if key in COMPOSER_META:
        return COMPOSER_META[key]
    clean = key.replace("_", " ").replace(",", "")
    return (clean, 1800, 1870, "Romantic", False)


def key_to_fifths(tonic_str: str) -> int:
    t = tonic_str.strip()
    if not t:
        return 0
    # Normalize uppercase root letter, keep #/b (music21 uses '-' for flat!)
    t_norm = t[0].upper() + t[1:].replace("-", "b")
    return FIFTHS_ORDER.get(t_norm, 0)
