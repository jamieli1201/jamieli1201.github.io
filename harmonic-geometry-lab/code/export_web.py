"""Step 5: Export results.json, compact web JSONs, downloadable CSV/JSON datasets, and SVG/PNG figures."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    DATA_DIR,
    DATA_PROCESSED_DIR,
    DATASETS_DIR,
    ERA_ORDER,
    FIGURE_PALETTE,
    FIGURES_DIR,
    ensure_dirs,
)


def _setup_mpl() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": FIGURE_PALETTE["bg"],
            "axes.facecolor": "#FFFDF9",
            "axes.edgecolor": "#C8BFB0",
            "axes.labelcolor": FIGURE_PALETTE["ink"],
            "xtick.color": FIGURE_PALETTE["muted"],
            "ytick.color": FIGURE_PALETTE["muted"],
            "text.color": FIGURE_PALETTE["ink"],
            "axes.grid": True,
            "grid.color": FIGURE_PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save_fig(fig: plt.Figure, stem: str) -> dict[str, str]:
    svg_path = FIGURES_DIR / f"{stem}.svg"
    png_path = FIGURES_DIR / f"{stem}.png"
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return {"svg": f"data/figures/{stem}.svg", "png": f"data/figures/{stem}.png"}


def generate_figures(theory: dict[str, Any], models: dict[str, Any]) -> dict[str, dict[str, str]]:
    _setup_mpl()
    figs: dict[str, dict[str, str]] = {}

    # --- Figure 1: Five Centuries of Functional Harmony (4-panel) ---
    wir_eras = theory["wir_era_summary"]
    labels = [r["era"].replace("Medieval/Renaissance", "Renaissance\n(Goudimel)") for r in wir_eras]
    colors = [FIGURE_PALETTE.get(r["era"], "#333333") for r in wir_eras]
    x = np.arange(len(wir_eras))

    panels = [
        ("chromatic_rate", "Chromatic & Applied Chord Share", 100, "% of chords"),
        ("seventh_rate", "Seventh-Chord Prevalence", 100, "% of chords"),
        ("bigram_entropy_rate", "Conditional Chord Entropy H(Ct | Ct-1)", 1, "bits / transition"),
        ("retrogression_per_100", "Dominant → Predominant Retrogression", 1, "per 100 transitions"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=150)
    fig.suptitle(
        "Figure 1. Evolution of Functional Harmony Across 1,283 Analyzed Works (195,089 Chords)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    for ax, (metric, title, mult, ylabel) in zip(axes.flat, panels):
        means = [r[metric]["mean"] * mult for r in wir_eras]
        lo = [(r[metric]["mean"] - r[metric]["ci_low"]) * mult for r in wir_eras]
        hi = [(r[metric]["ci_high"] - r[metric]["mean"]) * mult for r in wir_eras]
        ax.bar(x, means, color=colors, alpha=0.88, width=0.58, edgecolor="#181C24", linewidth=0.6)
        ax.errorbar(x, means, yerr=[lo, hi], fmt="none", ecolor="#181C24", elinewidth=1.4, capsize=4)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.3)
        for xi, val in zip(x, means):
            ax.text(xi, val + (max(hi) * 0.15 + 0.02 * max(means)), f"{val:.1f}" if mult == 100 else f"{val:.2f}",
                    ha="center", va="bottom", fontsize=8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    figs["fig1"] = _save_fig(fig, "fig1_harmonic_evolution")

    # --- Figure 2: Voice-Leading Physics Across 1,956 Polyphonic Scores ---
    vl_comp = theory["vl_composer_summary"]
    # Select key historical composers with >= 9 scores for crisp trajectory
    sel = [c for c in vl_comp if c["n_works"] >= 9 or c["composer"] in ("Clara Schumann", "Robert Schumann")]
    c_names = [c["composer"].replace("Giovanni Pierluigi da ", "").replace("Johann Sebastian ", "J.S. ").replace("Wolfgang Amadeus ", "W.A. ").replace("Ludwig van ", "").replace("Franz Joseph ", "") for c in sel]
    y_pos = np.arange(len(sel))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.4), dpi=150)
    fig.suptitle(
        "Figure 2. Counterpoint & Voice-Leading Physics Across 1,956 Polyphonic Scores (1.70M Voice Pairs)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    p5 = [c["parallel_fifths_per_100"]["mean"] for c in sel]
    p8 = [c["parallel_octaves_per_100"]["mean"] for c in sel]
    ax1.barh(y_pos - 0.18, p5, height=0.35, color="#B84A27", label="Parallel 5ths / 100")
    ax1.barh(y_pos + 0.18, p8, height=0.35, color="#1E5F74", label="Parallel 8ves / 100")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(c_names, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Incidence per 100 moving voice pairs", fontsize=9)
    ax1.set_title("Parallel 5ths vs. Orchestral Octave Doublings", fontsize=10.5, fontweight="bold")
    ax1.legend(frameon=True, fontsize=8.5, loc="lower right")

    contrary = [c["contrary_rate"]["mean"] * 100 for c in sel]
    diss = [c["dissonance_slice_rate"]["mean"] * 100 for c in sel]
    ax2.barh(y_pos - 0.18, contrary, height=0.35, color="#2A7B5B", label="Contrary Motion (%)")
    ax2.barh(y_pos + 0.18, diss, height=0.35, color="#6B3FA0", label="Dissonant Slices (%)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(c_names, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Percentage (%)", fontsize=9)
    ax2.set_title("Voice Independence vs. Vertical Dissonance", fontsize=10.5, fontweight="bold")
    ax2.legend(frameon=True, fontsize=8.5, loc="lower right")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    figs["fig2"] = _save_fig(fig, "fig2_counterpoint_physics")

    # --- Figure 3: Tonal Syntax Transition Heatmaps (Baroque vs Classical vs Romantic) ---
    states = ["Tonic", "Predominant", "Dominant", "Applied", "Chromatic"]
    short = ["T", "P", "D", "App", "Chr"]
    eras_show = ["Baroque", "Classical", "Romantic"]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.3), dpi=150)
    fig.suptitle(
        "Figure 3. Functional Harmonic Syntax Matrices P(Next Function | Current Function)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    f_mats = theory["networks"]["func_matrices"]
    for ax, era in zip(axes, eras_show):
        mat = np.array([[f_mats[era][s1][s2] for s2 in states] for s1 in states])
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=0.75)
        ax.set_xticks(range(len(short)))
        ax.set_xticklabels(short, fontsize=9)
        ax.set_yticks(range(len(short)))
        ax.set_yticklabels(short, fontsize=9)
        ax.set_title(era, fontsize=11, fontweight="bold")
        ax.set_xlabel("To Function", fontsize=8.5)
        if era == eras_show[0]:
            ax.set_ylabel("From Function", fontsize=8.5)
        for i in range(len(short)):
            for j in range(len(short)):
                val = mat[i, j]
                txt_color = "#FFFFFF" if val > 0.42 else "#181C24"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    figs["fig3"] = _save_fig(fig, "fig3_tonal_function_flows")

    # --- Figure 4: Modeling Benchmarks vs Baselines ---
    seq_models = [m for m in models["sequence_modeling"]["models"] if "Majority" not in m["model"]]
    era_models = models["era_harmonic_attribution"]["models"]
    comp_models = models["composer_harmonic_attribution"]["models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.2), dpi=150)
    fig.suptitle(
        "Figure 4. Leakage-Free Model Benchmarks vs. Baselines",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    m_names = [m["model"].replace(" (Context Features)", "").replace(" (scikit-learn MLP (CPU))", "") for m in seq_models]
    ce_vals = [m["cross_entropy_bits"] for m in seq_models]
    bar_cols = ["#9C6A1F" if m["family"] == "Baseline" else "#1E5F74" if m["family"] == "Markov N-gram" else "#B84A27" for m in seq_models]
    y1 = np.arange(len(m_names))
    ax1.barh(y1, ce_vals, color=bar_cols, alpha=0.9, height=0.6)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(m_names, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Held-out Cross-Entropy (bits/chord — lower is better)", fontsize=8.8)
    ax1.set_title("Next-Chord Sequence Prediction (48 Chords)", fontsize=10.5, fontweight="bold")
    for yi, v in zip(y1, ce_vals):
        ax1.text(v + 0.06, yi, f"{v:.2f}", va="center", fontsize=8.2, fontweight="bold")
    ax1.set_xlim(0, max(ce_vals) * 1.15)

    c_labels = [m["model"].replace("Standardized L2 ", "L2 ").replace(" (300 trees)", "") for m in comp_models]
    bacc_comp = [m["balanced_accuracy"] * 100 for m in comp_models]
    bacc_era = [m["balanced_accuracy"] * 100 for m in era_models]
    y2 = np.arange(len(c_labels))
    ax2.barh(y2 - 0.18, bacc_era, height=0.34, color="#1E5F74", label="4-Era Balanced Acc (%)")
    ax2.barh(y2 + 0.18, bacc_comp, height=0.34, color="#6B3FA0", label="7-Composer Balanced Acc (%)")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(c_labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("5-Fold Work-Grouped Balanced Accuracy (%)", fontsize=8.8)
    ax2.set_title("Style Attribution (Grouped by Opus / Work Set)", fontsize=10.5, fontweight="bold")
    ax2.set_xlim(0, 102)
    ax2.legend(frameon=True, fontsize=8.3, loc="lower right")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    figs["fig4"] = _save_fig(fig, "fig4_model_benchmarks")

    return figs


def build_data_dictionary() -> list[dict[str, str]]:
    return [
        # harmony_works_summary
        {"dataset": "harmony_works_summary", "column": "work_id", "type": "string", "unit": "identifier", "description": "Unique movement/work path identifier within When-in-Rome."},
        {"dataset": "harmony_works_summary", "column": "work_group_id", "type": "string", "unit": "identifier", "description": "Opus/sonata/cycle grouping key used to prevent train-test leakage across movements."},
        {"dataset": "harmony_works_summary", "column": "composer", "type": "string", "unit": "category", "description": "Normalized composer name."},
        {"dataset": "harmony_works_summary", "column": "era", "type": "string", "unit": "category", "description": "Historical style era (Medieval/Renaissance, Baroque, Classical, Romantic, Early Modern)."},
        {"dataset": "harmony_works_summary", "column": "genre", "type": "string", "unit": "category", "description": "When-in-Rome repertoire category (Early_Choral, Quartets, Piano_Sonatas, OpenScore-LiederCorpus, etc.)."},
        {"dataset": "harmony_works_summary", "column": "chord_count", "type": "integer", "unit": "chords", "description": "Total annotated Roman-numeral harmonic events in the work."},
        {"dataset": "harmony_works_summary", "column": "chord_entropy_bits", "type": "float", "unit": "bits", "description": "Shannon entropy H(C) over canonical Roman-numeral chord frequencies."},
        {"dataset": "harmony_works_summary", "column": "bigram_entropy_rate", "type": "float", "unit": "bits", "description": "Empirical conditional entropy H(C_t | C_{t-1}) measuring local chord transition unpredictability."},
        {"dataset": "harmony_works_summary", "column": "pc_entropy_bits", "type": "float", "unit": "bits", "description": "Shannon entropy across the 12 key-normalized pitch classes (max log2(12) = 3.585 bits)."},
        {"dataset": "harmony_works_summary", "column": "ks_key_clarity", "type": "float", "unit": "Pearson r [0,1]", "description": "Maximum Krumhansl-Schmuckler pitch-class profile correlation across 24 major/minor keys."},
        {"dataset": "harmony_works_summary", "column": "modulation_per_100", "type": "float", "unit": "per 100 chords", "description": "Local key-center changes per 100 annotated chord events."},
        {"dataset": "harmony_works_summary", "column": "applied_rate", "type": "float", "unit": "proportion [0,1]", "description": "Share of chords that are secondary dominants or leading-tone chords (e.g., V/V, viio7/vi)."},
        {"dataset": "harmony_works_summary", "column": "chromatic_rate", "type": "float", "unit": "proportion [0,1]", "description": "Share of chords involving secondary tonicizations, mode mixture, Neapolitan, or augmented sixths."},
        {"dataset": "harmony_works_summary", "column": "seventh_rate", "type": "float", "unit": "proportion [0,1]", "description": "Share of chords containing a chordal seventh."},
        {"dataset": "harmony_works_summary", "column": "inversion_rate", "type": "float", "unit": "proportion [0,1]", "description": "Share of chords appearing in inverted bass positions (6, 6/4, 6/5, 4/3, 4/2)."},
        {"dataset": "harmony_works_summary", "column": "fifths_motion_rate", "type": "float", "unit": "proportion [0,1]", "description": "Share of transitions where chord roots move by perfect fourth or fifth (±5 or ±7 semitones)."},
        {"dataset": "harmony_works_summary", "column": "mediant_motion_rate", "type": "float", "unit": "proportion [0,1]", "description": "Share of transitions where chord roots move by major or minor third (±3 or ±4 semitones)."},
        {"dataset": "harmony_works_summary", "column": "retrogression_per_100", "type": "float", "unit": "per 100 transitions", "description": "Frequency of Dominant -> Predominant transitions per 100 chord transitions."},
        {"dataset": "harmony_works_summary", "column": "rel_pc_0..rel_pc_11", "type": "float", "unit": "proportion [0,1]", "description": "Duration-weighted pitch-class share relative to local tonic (0 = tonic, 7 = dominant, 11 = leading tone)."},
        # voice_leading_scores_summary
        {"dataset": "voice_leading_scores_summary", "column": "score_id", "type": "string", "unit": "identifier", "description": "Source score identifier across music21 and When-in-Rome public-domain MXL scores."},
        {"dataset": "voice_leading_scores_summary", "column": "source_corpus", "type": "string", "unit": "category", "description": "Originating corpus (music21 or When-in-Rome MXL)."},
        {"dataset": "voice_leading_scores_summary", "column": "n_voices", "type": "integer", "unit": "voices", "description": "Number of simultaneous polyphonic part streams analyzed (2 to 6)."},
        {"dataset": "voice_leading_scores_summary", "column": "contrary_rate", "type": "float", "unit": "proportion [0,1]", "description": "Fraction of changing voice-pair transitions moving in opposite pitch directions."},
        {"dataset": "voice_leading_scores_summary", "column": "parallel_fifths_per_100", "type": "float", "unit": "per 100 moving pairs", "description": "Strict parallel fifths (same-direction motion from P5 to P5) per 100 simultaneously moving voice pairs."},
        {"dataset": "voice_leading_scores_summary", "column": "parallel_octaves_per_100", "type": "float", "unit": "per 100 moving pairs", "description": "Parallel octaves/unisons (same-direction motion from P8/P1 to P8/P1) per 100 simultaneously moving voice pairs."},
        {"dataset": "voice_leading_scores_summary", "column": "mean_vl_l1_semitones", "type": "float", "unit": "semitones", "description": "Mean voice-leading L1 semitone displacement per active voice across consecutive onset slices."},
        {"dataset": "voice_leading_scores_summary", "column": "dissonance_slice_rate", "type": "float", "unit": "proportion [0,1]", "description": "Fraction of vertical onset slices containing interval classes 1, 2, or 6 (seconds, sevenths, or tritones)."},
    ]


def run() -> dict[str, Any]:
    ensure_dirs()
    manifest = json.loads((DATA_PROCESSED_DIR / "fetch_manifest.json").read_text(encoding="utf-8"))
    theory = json.loads((DATA_PROCESSED_DIR / "theory_analysis.json").read_text(encoding="utf-8"))
    models = json.loads((DATA_PROCESSED_DIR / "model_results.json").read_text(encoding="utf-8"))

    wir_df = pd.read_csv(DATA_PROCESSED_DIR / "wir_works.csv")
    vl_df = pd.read_csv(DATA_PROCESSED_DIR / "voice_leading_scores.csv")

    # 1. Copy / compact browser JSON assets into data/
    for fname in ("web_classifier.json", "web_markov.json", "web_corpus_neighbors.json"):
        shutil.copy2(DATA_PROCESSED_DIR / fname, DATA_DIR / fname)

    excerpts = json.loads((DATA_PROCESSED_DIR / "excerpts.json").read_text(encoding="utf-8"))
    (DATA_DIR / "web_excerpts.json").write_text(json.dumps(excerpts), encoding="utf-8")

    # Compact network & Zipf data
    (DATA_DIR / "web_networks.json").write_text(json.dumps(theory["networks"]), encoding="utf-8")

    # Compact quantized scatter works JSON for interactive D3 exploration
    scatter_wir = []
    for _, r in wir_df.iterrows():
        scatter_wir.append(
            {
                "id": r["work_id"],
                "composer": r["composer"],
                "era": r["era"],
                "genre": r["genre"],
                "mode": r["primary_mode"],
                "chords": int(r["chord_count"]),
                "H1": round(float(r["chord_entropy_bits"]), 3),
                "H2": round(float(r["bigram_entropy_rate"]), 3),
                "chrom": round(float(r["chromatic_rate"]), 3),
                "app": round(float(r["applied_rate"]), 3),
                "sev": round(float(r["seventh_rate"]), 3),
                "mod": round(float(r["modulation_per_100"]), 2),
                "med": round(float(r["mediant_motion_rate"]), 3),
                "fifths": round(float(r["fifths_motion_rate"]), 3),
            }
        )
    scatter_vl = []
    for _, r in vl_df.iterrows():
        scatter_vl.append(
            {
                "id": r["score_id"],
                "composer": r["composer"],
                "era": r["era"],
                "voices": int(r["n_voices"]),
                "contrary": round(float(r["contrary_rate"]), 3),
                "p5": round(float(r["parallel_fifths_per_100"]), 2),
                "p8": round(float(r["parallel_octaves_per_100"]), 2),
                "l1": round(float(r["mean_vl_l1_semitones"]), 3),
                "diss": round(float(r["dissonance_slice_rate"]), 3),
                "pcH": round(float(r["pc_entropy_bits"]), 3),
            }
        )
    (DATA_DIR / "web_scatter_works.json").write_text(
        json.dumps({"harmony_works": scatter_wir, "voice_leading_scores": scatter_vl}), encoding="utf-8"
    )

    # 2. Export cleaned downloadable CSVs & JSONs in data/datasets/
    wir_export = wir_df.drop(columns=["entry_path"], errors="ignore")
    wir_export.to_csv(DATASETS_DIR / "harmony_works_summary.csv", index=False)
    wir_export.to_json(DATASETS_DIR / "harmony_works_summary.json", orient="records", indent=2)

    vl_df.to_csv(DATASETS_DIR / "voice_leading_scores_summary.csv", index=False)
    vl_df.to_json(DATASETS_DIR / "voice_leading_scores_summary.json", orient="records", indent=2)

    # Era flat summary CSVs
    def flatten_summary(rows: list[dict[str, Any]], group_col: str) -> pd.DataFrame:
        flat = []
        for r in rows:
            item = {group_col: r[group_col], "n_works": r["n_works"], "n_groups": r["n_groups"], "total_events": r["total_events"]}
            for k, v in r.items():
                if isinstance(v, dict) and "mean" in v:
                    item[f"{k}_mean"] = v["mean"]
                    item[f"{k}_median"] = v["median"]
                    item[f"{k}_ci_low"] = v["ci_low"]
                    item[f"{k}_ci_high"] = v["ci_high"]
            flat.append(item)
        return pd.DataFrame(flat)

    flatten_summary(theory["wir_era_summary"], "era").to_csv(DATASETS_DIR / "era_harmony_summary.csv", index=False)
    flatten_summary(theory["vl_era_summary"], "era").to_csv(DATASETS_DIR / "era_voice_leading_summary.csv", index=False)

    # Chord transitions CSV
    trans_rows = []
    for era, graph in theory["networks"]["era_graphs"].items():
        for e in graph["edges"]:
            trans_rows.append({"era": era, "from_chord": e["source"], "to_chord": e["target"], "count": e["weight"], "transition_prob": e["prob"]})
    pd.DataFrame(trans_rows).to_csv(DATASETS_DIR / "chord_transitions_by_era.csv", index=False)

    data_dict = build_data_dictionary()
    (DATA_DIR / "data_dictionary.json").write_text(json.dumps(data_dict, indent=2), encoding="utf-8")

    # 3. Generate SVG + PNG figures
    figs = generate_figures(theory, models)

    # 4. Build unified results.json (single source of truth for all web pages!)
    # Helper lookup by era
    wir_by_era = {r["era"]: r for r in theory["wir_era_summary"]}
    vl_by_era = {r["era"]: r for r in theory["vl_era_summary"]}
    vl_4plus_by_era = {r["era"]: r for r in theory["vl_4plus_summary"]}
    vl_by_comp = {r["composer"]: r for r in theory["vl_composer_summary"]}
    wir_by_comp = {r["composer"]: r for r in theory["wir_composer_summary"]}

    seq_m = models["sequence_modeling"]["models"]
    seq_by_name = {m["model"]: m for m in seq_m}
    era_m = models["era_harmonic_attribution"]["models"]
    comp_m = models["composer_harmonic_attribution"]["models"]
    vl_m = models["era_voice_leading_attribution"]["models"]

    best_seq = min(seq_m, key=lambda x: x["cross_entropy_bits"])
    best_era = max(era_m, key=lambda x: x["balanced_accuracy"])
    best_comp = max(comp_m, key=lambda x: x["balanced_accuracy"])
    best_vl_era = max(vl_m, key=lambda x: x["balanced_accuracy"])

    # Dataset metadata for Downloads page
    dataset_files = []
    for fpath in sorted(DATASETS_DIR.iterdir()):
        if fpath.is_file():
            dataset_files.append(
                {
                    "filename": fpath.name,
                    "path": f"data/datasets/{fpath.name}",
                    "bytes": fpath.stat().st_size,
                    "size_kb": round(fpath.stat().st_size / 1024, 1),
                }
            )

    results = {
        "meta": {
            "project_name": "Cantus & Lattice",
            "subtitle": "Harmonic Geometry, Voice-Leading Physics, and Statistical Grammar Across Five Centuries",
            "generated_at_utc": manifest["fetched_at_utc"],
            "when_in_rome_sha256_short": manifest["when_in_rome_sha256"][:12],
            "music21_version": manifest["music21_version"],
            "music21_core_files": manifest["music21_core_files"],
        },
        "headline": {
            "total_harmony_works": theory["totals"]["wir_works"],
            "total_harmony_work_groups": theory["totals"]["wir_work_groups"],
            "total_chord_events": theory["totals"]["wir_total_chords"],
            "total_harmony_composers": theory["totals"]["wir_composers"],
            "total_vl_scores": theory["totals"]["vl_scores"],
            "total_vl_transitions": theory["totals"]["vl_total_transitions"],
            "total_vl_slices": theory["totals"]["vl_total_slices"],
            "total_vl_composers": theory["totals"]["vl_composers"],
            "combined_analyzed_works": theory["totals"]["wir_works"] + theory["totals"]["vl_scores"],
            "playable_excerpts": len(excerpts),
            "best_seq_model_name": best_seq["model"],
            "best_seq_ce_bits": best_seq["cross_entropy_bits"],
            "best_seq_perplexity": best_seq["perplexity"],
            "best_seq_top1_pct": round(best_seq["top1_acc"] * 100, 1),
            "best_seq_top3_pct": round(best_seq["top3_acc"] * 100, 1),
            "uniform_ce_bits": seq_by_name["Uniform Random Baseline"]["cross_entropy_bits"],
            "unigram_ce_bits": seq_by_name["Corpus Unigram Prior"]["cross_entropy_bits"],
            "trigram_ce_bits": seq_by_name["Interpolated Trigram Markov"]["cross_entropy_bits"],
            "best_era_model_name": best_era["model"],
            "best_era_bacc_pct": round(best_era["balanced_accuracy"] * 100, 1),
            "best_era_acc_pct": round(best_era["accuracy"] * 100, 1),
            "best_comp_model_name": best_comp["model"],
            "best_comp_bacc_pct": round(best_comp["balanced_accuracy"] * 100, 1),
            "best_comp_top2_pct": round(best_comp["top2_accuracy"] * 100, 1),
            "n_comp_classes": len(models["composer_harmonic_attribution"]["classes"]),
            "best_vl_era_model_name": best_vl_era["model"],
            "best_vl_era_bacc_pct": round(best_vl_era["balanced_accuracy"] * 100, 1),
            "best_vl_era_acc_pct": round(best_vl_era["accuracy"] * 100, 1),
        },
        "highlights": {
            "palestrina_n": vl_by_comp.get("Giovanni Pierluigi da Palestrina", {}).get("n_works", 0),
            "palestrina_p5": vl_by_comp.get("Giovanni Pierluigi da Palestrina", {}).get("parallel_fifths_per_100", {}).get("mean", 0),
            "palestrina_p8": vl_by_comp.get("Giovanni Pierluigi da Palestrina", {}).get("parallel_octaves_per_100", {}).get("mean", 0),
            "trecento_n": vl_by_comp.get("Trecento Masters", {}).get("n_works", 0),
            "trecento_p5": vl_by_comp.get("Trecento Masters", {}).get("parallel_fifths_per_100", {}).get("mean", 0),
            "bach_vl_n": vl_by_comp.get("Johann Sebastian Bach", {}).get("n_works", 0),
            "bach_p5": vl_by_comp.get("Johann Sebastian Bach", {}).get("parallel_fifths_per_100", {}).get("mean", 0),
            "bach_diss_pct": round(vl_by_comp.get("Johann Sebastian Bach", {}).get("dissonance_slice_rate", {}).get("mean", 0) * 100, 1),
            "bach_contrary_pct": round(vl_by_comp.get("Johann Sebastian Bach", {}).get("contrary_rate", {}).get("mean", 0) * 100, 1),
            "beethoven_p8": vl_by_comp.get("Ludwig van Beethoven", {}).get("parallel_octaves_per_100", {}).get("mean", 0),
            "classical_p8": vl_by_era.get("Classical", {}).get("parallel_octaves_per_100", {}).get("mean", 0),
            "ren_seventh_pct": round(wir_by_era.get("Medieval/Renaissance", {}).get("seventh_rate", {}).get("mean", 0) * 100, 1),
            "baroque_seventh_pct": round(wir_by_era.get("Baroque", {}).get("seventh_rate", {}).get("mean", 0) * 100, 1),
            "classical_seventh_pct": round(wir_by_era.get("Classical", {}).get("seventh_rate", {}).get("mean", 0) * 100, 1),
            "romantic_seventh_pct": round(wir_by_era.get("Romantic", {}).get("seventh_rate", {}).get("mean", 0) * 100, 1),
            "early_mod_seventh_pct": round(wir_by_era.get("Early Modern", {}).get("seventh_rate", {}).get("mean", 0) * 100, 1),
            "baroque_chrom_pct": round(wir_by_era.get("Baroque", {}).get("chromatic_rate", {}).get("mean", 0) * 100, 1),
            "classical_chrom_pct": round(wir_by_era.get("Classical", {}).get("chromatic_rate", {}).get("mean", 0) * 100, 1),
            "romantic_chrom_pct": round(wir_by_era.get("Romantic", {}).get("chromatic_rate", {}).get("mean", 0) * 100, 1),
            "early_mod_chrom_pct": round(wir_by_era.get("Early Modern", {}).get("chromatic_rate", {}).get("mean", 0) * 100, 1),
            "baroque_mod100": wir_by_era.get("Baroque", {}).get("modulation_per_100", {}).get("mean", 0),
            "classical_mod100": wir_by_era.get("Classical", {}).get("modulation_per_100", {}).get("mean", 0),
            "romantic_mod100": wir_by_era.get("Romantic", {}).get("modulation_per_100", {}).get("mean", 0),
            "classical_retro": wir_by_era.get("Classical", {}).get("retrogression_per_100", {}).get("mean", 0),
            "baroque_retro": wir_by_era.get("Baroque", {}).get("retrogression_per_100", {}).get("mean", 0),
            "romantic_retro": wir_by_era.get("Romantic", {}).get("retrogression_per_100", {}).get("mean", 0),
            "baroque_h2": wir_by_era.get("Baroque", {}).get("bigram_entropy_rate", {}).get("mean", 0),
            "classical_h2": wir_by_era.get("Classical", {}).get("bigram_entropy_rate", {}).get("mean", 0),
            "romantic_h2": wir_by_era.get("Romantic", {}).get("bigram_entropy_rate", {}).get("mean", 0),
            "baroque_recip": theory["networks"]["network_summaries"]["Baroque"]["weighted_reciprocity"],
            "ren_recip": theory["networks"]["network_summaries"]["Medieval/Renaissance"]["weighted_reciprocity"],
            "classical_recip": theory["networks"]["network_summaries"]["Classical"]["weighted_reciprocity"],
            "romantic_recip": theory["networks"]["network_summaries"]["Romantic"]["weighted_reciprocity"],
        },
        "theory": {
            "wir_era_summary": theory["wir_era_summary"],
            "vl_era_summary": theory["vl_era_summary"],
            "vl_4plus_summary": theory["vl_4plus_summary"],
            "wir_composer_summary": theory["wir_composer_summary"],
            "vl_composer_summary": theory["vl_composer_summary"],
            "tests": theory["tests"],
            "network_summaries": theory["networks"]["network_summaries"],
            "func_matrices": theory["networks"]["func_matrices"],
        },
        "models": models,
        "figures": figs,
        "datasets": dataset_files,
    }

    (DATA_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[export] Wrote results.json + {len(dataset_files)} downloadable dataset files + {len(figs)} SVG/PNG figure pairs")
    return results


if __name__ == "__main__":
    run()
