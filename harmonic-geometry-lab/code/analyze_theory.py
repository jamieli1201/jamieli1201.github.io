"""Step 3: Statistical musicology analysis, hypothesis tests, and chord network topology."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_PROCESSED_DIR, ERA_ORDER, ensure_dirs

RNG = np.random.default_rng(42)

FUNC_STATES = ["Tonic", "Predominant", "Dominant", "Applied", "Chromatic"]


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(arr))
    if len(arr) < 3:
        return mean, mean, mean
    idx = RNG.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def kruskal_summary(df: pd.DataFrame, group_col: str, groups: list[str], metric: str) -> dict[str, Any]:
    samples = []
    used_groups = []
    for g in groups:
        vals = df.loc[df[group_col] == g, metric].dropna().to_numpy(dtype=float)
        if len(vals) >= 5:
            samples.append(vals)
            used_groups.append(g)
    if len(samples) < 2:
        return {"metric": metric, "H": 0.0, "p_value": 1.0, "groups": used_groups}
    h_stat, p_val = stats.kruskal(*samples)
    return {
        "metric": metric,
        "H": round(float(h_stat), 3),
        "p_value": float(p_val),
        "groups": used_groups,
    }


def mann_whitney_pair(df: pd.DataFrame, group_col: str, g1: str, g2: str, metric: str) -> dict[str, Any]:
    a = df.loc[df[group_col] == g1, metric].dropna().to_numpy(dtype=float)
    b = df.loc[df[group_col] == g2, metric].dropna().to_numpy(dtype=float)
    if len(a) < 5 or len(b) < 5:
        return {"g1": g1, "g2": g2, "metric": metric, "U": 0.0, "p_value": 1.0, "diff_mean": 0.0}
    u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
    # Rank-biserial correlation
    rbc = 1.0 - (2.0 * u_stat) / (len(a) * len(b))
    return {
        "g1": g1,
        "g2": g2,
        "metric": metric,
        "n1": int(len(a)),
        "n2": int(len(b)),
        "mean1": round(float(np.mean(a)), 4),
        "mean2": round(float(np.mean(b)), 4),
        "diff_mean": round(float(np.mean(b) - np.mean(a)), 4),
        "U": round(float(u_stat), 1),
        "rank_biserial": round(float(rbc), 4),
        "p_value": float(p_val),
    }


def analyze_chord_networks(sequences: list[dict[str, Any]]) -> dict[str, Any]:
    by_era_trans: dict[str, Counter] = defaultdict(Counter)
    by_era_unigrams: dict[str, Counter] = defaultdict(Counter)
    by_era_func_trans: dict[str, Counter] = defaultdict(Counter)

    overall_trans: Counter = Counter()
    overall_unigrams: Counter = Counter()

    for item in sequences:
        era = item["era"]
        ev = item["events"]
        for i, e in enumerate(ev):
            c = e["canon"]
            by_era_unigrams[era][c] += 1
            overall_unigrams[c] += 1
            if i > 0:
                prev_c = ev[i - 1]["canon"]
                if prev_c != c:
                    by_era_trans[era][(prev_c, c)] += 1
                    overall_trans[(prev_c, c)] += 1
                by_era_func_trans[era][(ev[i - 1]["func"], e["func"])] += 1

    network_summaries = {}
    era_graphs_web = {}
    zipf_curves = {}
    func_matrices = {}

    for era in ERA_ORDER + ["All Eras"]:
        uni = overall_unigrams if era == "All Eras" else by_era_unigrams[era]
        trans = overall_trans if era == "All Eras" else by_era_trans[era]
        if sum(uni.values()) < 50:
            continue

        # Zipf curve (top 40 ranks, normalized probability)
        total_u = sum(uni.values())
        zipf_curves[era] = [
            {"rank": r + 1, "chord": ch, "prob": round(cnt / total_u, 5), "count": int(cnt)}
            for r, (ch, cnt) in enumerate(uni.most_common(40))
        ]

        # Build directed graph over chords appearing >= 5 times
        G = nx.DiGraph()
        vocab = {c for c, cnt in uni.items() if cnt >= 5}
        for c in vocab:
            G.add_node(c, count=int(uni[c]))
        for (a, b), w in trans.items():
            if a in vocab and b in vocab and w >= 2:
                G.add_edge(a, b, weight=int(w))

        if G.number_of_nodes() >= 5 and G.number_of_edges() >= 5:
            pr = nx.pagerank(G, weight="weight")
            top_pr = sorted(pr.items(), key=lambda x: x[1], reverse=True)[:10]
            recip = nx.reciprocity(G)
            # Weighted reciprocity: fraction of transition weight matched in reverse direction
            total_w = sum(d["weight"] for _, _, d in G.edges(data=True))
            sym_w = 0.0
            for u, v, d in G.edges(data=True):
                if G.has_edge(v, u):
                    sym_w += min(d["weight"], G[v][u]["weight"])
            weighted_recip = sym_w / max(1.0, total_w)
            clust = nx.average_clustering(G.to_undirected(), weight="weight")

            network_summaries[era] = {
                "nodes": G.number_of_nodes(),
                "edges": G.number_of_edges(),
                "density": round(nx.density(G), 4),
                "unweighted_reciprocity": round(float(recip), 4),
                "weighted_reciprocity": round(float(weighted_recip), 4),
                "weighted_clustering": round(float(clust), 4),
                "vocab_size_ge5": len(vocab),
                "top_pagerank": [{"chord": k, "score": round(float(v), 4)} for k, v in top_pr],
            }

            # Compact subgraph of top 16 chords for interactive Tonnetz / Markov Explorer
            top_nodes = [c for c, _ in uni.most_common(16)]
            nodes_out = []
            for c in top_nodes:
                nodes_out.append({"id": c, "count": int(uni[c]), "share": round(uni[c] / total_u, 4)})
            edges_out = []
            for u in top_nodes:
                out_sum = sum(trans[(u, v)] for v in top_nodes if (u, v) in trans)
                if out_sum <= 0:
                    continue
                for v in top_nodes:
                    w = trans.get((u, v), 0)
                    if w > 0 and w / out_sum >= 0.03:
                        edges_out.append({"source": u, "target": v, "weight": int(w), "prob": round(w / out_sum, 4)})
            era_graphs_web[era] = {"nodes": nodes_out, "edges": edges_out}

        # Functional transition matrix
        if era != "All Eras":
            ft = by_era_func_trans[era]
            mat = {}
            for s1 in FUNC_STATES:
                row_sum = sum(ft[(s1, s2)] for s2 in FUNC_STATES)
                mat[s1] = {
                    s2: round(ft[(s1, s2)] / row_sum, 4) if row_sum > 0 else 0.0
                    for s2 in FUNC_STATES
                }
            func_matrices[era] = mat

    return {
        "network_summaries": network_summaries,
        "era_graphs": era_graphs_web,
        "zipf_curves": zipf_curves,
        "func_matrices": func_matrices,
    }


def summarize_group(df: pd.DataFrame, group_col: str, groups: list[str], metrics: list[str]) -> list[dict[str, Any]]:
    rows = []
    for g in groups:
        sub = df[df[group_col] == g]
        if len(sub) < 3:
            continue
        rec: dict[str, Any] = {
            group_col: g,
            "n_works": int(len(sub)),
            "n_groups": int(sub["work_group_id"].nunique()) if "work_group_id" in sub else int(len(sub)),
        }
        if "chord_count" in sub:
            rec["total_events"] = int(sub["chord_count"].sum())
        if "voice_pair_transitions" in sub:
            rec["total_events"] = int(sub["voice_pair_transitions"].sum())
        for m in metrics:
            vals = sub[m].to_numpy(dtype=float)
            mean, lo, hi = bootstrap_ci(vals)
            rec[m] = {
                "mean": round(mean, 4),
                "median": round(float(np.nanmedian(vals)), 4),
                "ci_low": round(lo, 4),
                "ci_high": round(hi, 4),
            }
        # Also include mean rel_pc profile if present
        if "rel_pc_0" in sub.columns:
            rec["rel_pc_profile"] = [round(float(sub[f"rel_pc_{i}"].mean()), 5) for i in range(12)]
        rows.append(rec)
    return rows


def run() -> dict[str, Any]:
    ensure_dirs()
    wir_df = pd.read_csv(DATA_PROCESSED_DIR / "wir_works.csv")
    vl_df = pd.read_csv(DATA_PROCESSED_DIR / "voice_leading_scores.csv")

    sequences = []
    with (DATA_PROCESSED_DIR / "wir_sequences.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            sequences.append(json.loads(line))

    wir_metrics = [
        "chord_entropy_bits",
        "bigram_entropy_rate",
        "pc_entropy_bits",
        "ks_key_clarity",
        "modulation_per_100",
        "applied_rate",
        "chromatic_rate",
        "seventh_rate",
        "inversion_rate",
        "aug6_rate",
        "tonic_share",
        "predom_share",
        "dom_share",
        "fifths_motion_rate",
        "mediant_motion_rate",
        "auth_cadence_per_100",
        "retrogression_per_100",
    ]
    vl_metrics = [
        "n_voices",
        "contrary_rate",
        "oblique_rate",
        "similar_rate",
        "parallel_rate",
        "parallel_fifths_per_100",
        "parallel_octaves_per_100",
        "voice_crossing_rate",
        "mean_vl_l1_semitones",
        "leap_gt5_rate",
        "dissonance_slice_rate",
        "pc_entropy_bits",
        "ks_key_clarity",
    ]

    wir_era_summary = summarize_group(wir_df, "era", ERA_ORDER, wir_metrics)
    vl_era_summary = summarize_group(vl_df, "era", ERA_ORDER, vl_metrics)

    # Robustness check: strict >= 4 voice polyphonic subset (excludes 2-staff keyboard reductions)
    vl_4plus = vl_df[vl_df["n_voices"] >= 4].copy()
    vl_4plus_summary = summarize_group(vl_4plus, "era", ERA_ORDER, vl_metrics)

    # Composer summaries (top composers with >= 10 works in WiR, >= 5 in VL)
    wir_comp_counts = wir_df["composer"].value_counts()
    wir_top_composers = wir_comp_counts[wir_comp_counts >= 10].index.tolist()
    wir_comp_summary = summarize_group(wir_df, "composer", wir_top_composers, wir_metrics)
    # Sort chronologically by median birth_year
    comp_birth = wir_df.groupby("composer")["birth_year"].first().to_dict()
    wir_comp_summary.sort(key=lambda r: comp_birth.get(r["composer"], 1800))

    vl_comp_counts = vl_df["composer"].value_counts()
    vl_top_composers = vl_comp_counts[vl_comp_counts >= 5].index.tolist()
    vl_comp_summary = summarize_group(vl_df, "composer", vl_top_composers, vl_metrics)
    vl_birth = vl_df.groupby("composer")["birth_year"].first().to_dict()
    vl_comp_summary.sort(key=lambda r: vl_birth.get(r["composer"], 1800))

    # Statistical hypothesis tests across eras
    kw_wir = [
        kruskal_summary(wir_df, "era", ERA_ORDER, m)
        for m in ("chord_entropy_bits", "bigram_entropy_rate", "chromatic_rate", "applied_rate", "modulation_per_100", "fifths_motion_rate", "mediant_motion_rate")
    ]
    kw_vl = [
        kruskal_summary(vl_df, "era", ERA_ORDER, m)
        for m in ("contrary_rate", "parallel_fifths_per_100", "parallel_octaves_per_100", "mean_vl_l1_semitones", "dissonance_slice_rate", "pc_entropy_bits")
    ]
    mw_pairs = [
        mann_whitney_pair(wir_df, "era", "Baroque", "Classical", "chord_entropy_bits"),
        mann_whitney_pair(wir_df, "era", "Baroque", "Classical", "bigram_entropy_rate"),
        mann_whitney_pair(wir_df, "era", "Classical", "Romantic", "chromatic_rate"),
        mann_whitney_pair(wir_df, "era", "Classical", "Romantic", "mediant_motion_rate"),
        mann_whitney_pair(vl_df, "era", "Medieval/Renaissance", "Baroque", "dissonance_slice_rate"),
        mann_whitney_pair(vl_df, "era", "Baroque", "Classical", "contrary_rate"),
        mann_whitney_pair(vl_df, "era", "Baroque", "Romantic", "parallel_fifths_per_100"),
        mann_whitney_pair(vl_df, "era", "Baroque", "Romantic", "dissonance_slice_rate"),
    ]

    net_results = analyze_chord_networks(sequences)

    # Also test genre differences within a single era (e.g. Bach Chorales vs Beethoven Quartets vs Beethoven Sonatas)
    genre_summary = summarize_group(wir_df, "genre", sorted(wir_df["genre"].unique()), wir_metrics)

    output = {
        "totals": {
            "wir_works": int(len(wir_df)),
            "wir_work_groups": int(wir_df["work_group_id"].nunique()),
            "wir_total_chords": int(wir_df["chord_count"].sum()),
            "wir_composers": int(wir_df["composer"].nunique()),
            "vl_scores": int(len(vl_df)),
            "vl_4plus_scores": int(len(vl_4plus)),
            "vl_total_transitions": int(vl_df["voice_pair_transitions"].sum()),
            "vl_total_slices": int(vl_df["slice_count"].sum()),
            "vl_composers": int(vl_df["composer"].nunique()),
        },
        "wir_era_summary": wir_era_summary,
        "vl_era_summary": vl_era_summary,
        "vl_4plus_summary": vl_4plus_summary,
        "wir_composer_summary": wir_comp_summary,
        "vl_composer_summary": vl_comp_summary,
        "wir_genre_summary": genre_summary,
        "tests": {
            "kruskal_wir": kw_wir,
            "kruskal_vl": kw_vl,
            "mann_whitney_pairs": mw_pairs,
        },
        "networks": net_results,
    }

    out_path = DATA_PROCESSED_DIR / "theory_analysis.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"[analyze] Saved theory analysis -> {out_path}")
    return output


if __name__ == "__main__":
    run()
