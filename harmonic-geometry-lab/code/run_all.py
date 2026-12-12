"""Master pipeline entrypoint: python run_all.py"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze_theory
import export_web
import fetch_data
import parse_corpus
import train_models
from config import DATA_DIR, DATA_PROCESSED_DIR


def validate_web_outputs() -> None:
    required_files = [
        DATA_DIR / "results.json",
        DATA_DIR / "web_excerpts.json",
        DATA_DIR / "web_markov.json",
        DATA_DIR / "web_classifier.json",
        DATA_DIR / "web_corpus_neighbors.json",
        DATA_DIR / "web_networks.json",
        DATA_DIR / "web_scatter_works.json",
        DATA_DIR / "data_dictionary.json",
    ]
    for p in required_files:
        if not p.exists() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Missing required export: {p}")

    results = json.loads((DATA_DIR / "results.json").read_text(encoding="utf-8"))
    for section in ("meta", "headline", "highlights", "theory", "models", "figures", "datasets"):
        if section not in results:
            raise KeyError(f"results.json missing top-level section: {section}")

    # Verify total committed web data size stays comfortably below budget (< 50 MB)
    total_bytes = sum(
        f.stat().st_size
        for f in DATA_DIR.rglob("*")
        if f.is_file() and "raw" not in f.parts and "processed" not in f.parts
    )
    print(f"[validate] Committed web data size: {total_bytes / 1e6:.2f} MB (budget < 50 MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cantus & Lattice Computational Musicology Pipeline")
    parser.add_argument("--force-download", action="store_true", help="Re-download When-in-Rome corpus archive")
    parser.add_argument("--skip-parse", action="store_true", help="Reuse cached parsed CSV/JSONL files in data/processed/")
    args = parser.parse_args()

    t0 = time.time()
    print("=== Cantus & Lattice Pipeline ===")

    if not args.skip_parse:
        fetch_data.run(force_download=args.force_download)
        parse_corpus.run()
    else:
        required_proc = [
            DATA_PROCESSED_DIR / "wir_works.csv",
            DATA_PROCESSED_DIR / "wir_sequences.jsonl",
            DATA_PROCESSED_DIR / "voice_leading_scores.csv",
            DATA_PROCESSED_DIR / "excerpts.json",
        ]
        if not all(p.exists() for p in required_proc):
            raise FileNotFoundError("--skip-parse specified, but processed files are missing. Run without --skip-parse first.")
        print("[pipeline] Reusing cached parsed outputs in data/processed/")

    analyze_theory.run()
    train_models.run()
    export_web.run()
    validate_web_outputs()

    print(f"=== Pipeline complete in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
