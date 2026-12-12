"""Step 2: Parallel parsing of When-in-Rome RomanText corpus and music21/OpenScore polyphonic scores."""
from __future__ import annotations

import json
import math
import re
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import music21
import numpy as np
import pandas as pd

from config import (
    DATA_PROCESSED_DIR,
    KS_MAJOR,
    KS_MINOR,
    WHEN_IN_ROME_ZIP,
    canonicalize_roman_figure,
    composer_info,
    ensure_dirs,
    key_to_fifths,
)

# Silence noisy music21 warnings in worker processes
music21.environment.UserSettings()["warnings"] = 0


def shannon_entropy(counts: list[int] | dict[Any, int]) -> float:
    vals = list(counts.values()) if isinstance(counts, dict) else list(counts)
    total = sum(vals)
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in vals:
        if c > 0:
            p = c / total
            ent -= p * math.log2(p)
    return ent


def bigram_entropy_rate(seq: list[str]) -> float:
    if len(seq) < 2:
        return 0.0
    unigrams = Counter(seq[:-1])
    bigrams = Counter(zip(seq[:-1], seq[1:]))
    total = len(seq) - 1
    ent = 0.0
    for (a, b), cnt in bigrams.items():
        p_ab = cnt / total
        p_b_given_a = cnt / unigrams[a]
        ent -= p_ab * math.log2(p_b_given_a)
    return ent


def ks_key_clarity(pc_weights: list[float]) -> tuple[float, str]:
    arr = np.asarray(pc_weights, dtype=float)
    if arr.sum() <= 0:
        return 0.0, "C major"
    best_r = -1.0
    best_label = "C major"
    names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    maj = np.asarray(KS_MAJOR, dtype=float)
    min_ = np.asarray(KS_MINOR, dtype=float)
    for shift in range(12):
        rotated = np.roll(arr, -shift)
        if np.std(rotated) == 0:
            continue
        r_maj = float(np.corrcoef(rotated, maj)[0, 1])
        r_min = float(np.corrcoef(rotated, min_)[0, 1])
        if r_maj > best_r:
            best_r = r_maj
            best_label = f"{names[shift]} major"
        if r_min > best_r:
            best_r = r_min
            best_label = f"{names[shift]} minor"
    return max(0.0, best_r), best_label


def _parse_single_wir_entry(args: tuple[str, str]) -> dict[str, Any] | None:
    """Parse one RomanText analysis.txt file from When-in-Rome."""
    zip_path_str, entry_name = args
    parts = entry_name.split("/")
    # Format: When-in-Rome-master/Corpus/<genre>/<composer>/<set>/<movement>/analysis.txt
    if len(parts) < 6:
        return None
    genre = parts[2]
    if genre in ("Textbooks", "Resources"):
        return None
    composer_raw = parts[3]
    work_set = parts[4]
    movement = "/".join(parts[5:-1])
    comp_name, birth_yr, death_yr, era, pd_ok = composer_info(composer_raw)

    try:
        with zipfile.ZipFile(zip_path_str) as zf:
            raw_text = zf.read(entry_name).decode("utf-8", errors="replace")
        score = music21.converter.parse(raw_text, format="romanText")
        rns = list(score.recurse().getElementsByClass(music21.roman.RomanNumeral))
        if len(rns) < 6:
            return None
    except Exception:
        return None

    events = []
    rel_pc_counts = [0.0] * 12
    raw_pc_counts = [0.0] * 12
    prev_key = None
    prev_fifths = None
    modulations = 0
    mod_dists = []

    for rn in rns:
        try:
            fig = rn.figure or ""
            if not fig:
                continue
            cinfo = canonicalize_roman_figure(fig)
            k = rn.key
            tonic_str = k.tonic.name if k is not None else "C"
            tonic_pc = k.tonic.pitchClass if k is not None else 0
            mode = k.mode if k is not None else "major"
            k_str = f"{tonic_str}:{mode}"
            k_fifths = key_to_fifths(tonic_str)

            if prev_key is not None and k_str != prev_key:
                modulations += 1
                if prev_fifths is not None:
                    mod_dists.append(abs(k_fifths - prev_fifths))
            prev_key = k_str
            prev_fifths = k_fifths

            pcs = [int(p.pitchClass) for p in rn.pitches] if rn.pitches else []
            root_pc = int(rn.root().pitchClass) if rn.root() is not None else (pcs[0] if pcs else 0)
            bass_pc = int(rn.bass().pitchClass) if rn.bass() is not None else (pcs[0] if pcs else 0)
            dur = float(rn.quarterLength or 1.0)
            if dur <= 0:
                dur = 0.5
            beat_str = float(getattr(rn, "beatStrength", 0.5) or 0.5)
            measure_num = int(getattr(rn, "measureNumber", 0) or 0)
            beat_num = float(getattr(rn, "beat", 1.0) or 1.0)

            for pc in pcs:
                raw_pc_counts[pc] += dur
                rel_pc_counts[(pc - tonic_pc) % 12] += dur

            events.append(
                {
                    "raw": fig,
                    "canon": cinfo["canonical"],
                    "func": cinfo["function"],
                    "is_applied": cinfo["is_applied"],
                    "is_aug6": cinfo["is_aug6"],
                    "is_seventh": cinfo["is_seventh"],
                    "is_inversion": cinfo["is_inversion"],
                    "is_chromatic": cinfo["is_chromatic"],
                    "key": k_str,
                    "mode": 1 if mode == "minor" else 0,
                    "tonic_pc": tonic_pc,
                    "fifths": k_fifths,
                    "root_pc": root_pc,
                    "bass_pc": bass_pc,
                    "pcs": sorted(set(pcs)),
                    "measure": measure_num,
                    "beat": round(beat_num, 3),
                    "beat_strength": round(beat_str, 3),
                    "dur": round(dur, 3),
                }
            )
        except Exception:
            continue

    if len(events) < 6:
        return None

    canon_seq = [e["canon"] for e in events]
    raw_seq = [e["raw"] for e in events]
    func_seq = [e["func"] for e in events]
    n = len(events)
    total_dur = sum(e["dur"] for e in events)

    # Root motion & tonal syntax transitions
    n_trans = max(1, n - 1)
    fifths_moves = 0
    step_moves = 0
    mediant_moves = 0
    auth_cad_proxy = 0
    retrogressions = 0

    for idx in range(1, n):
        e0, e1 = events[idx - 1], events[idx]
        diff = (e1["root_pc"] - e0["root_pc"]) % 12
        if diff in (5, 7):
            fifths_moves += 1
        elif diff in (1, 2, 10, 11):
            step_moves += 1
        elif diff in (3, 4, 8, 9):
            mediant_moves += 1

        if e0["func"] == "Dominant" and e1["func"] == "Tonic" and e1["beat_strength"] >= 0.5:
            auth_cad_proxy += 1
        if e0["func"] == "Dominant" and e1["func"] == "Predominant":
            retrogressions += 1

    func_counts = Counter(func_seq)
    rel_sum = sum(rel_pc_counts) or 1.0
    rel_pc_norm = [round(x / rel_sum, 5) for x in rel_pc_counts]
    raw_sum = sum(raw_pc_counts) or 1.0
    raw_pc_norm = [x / raw_sum for x in raw_pc_counts]
    ks_r, _ = ks_key_clarity(raw_pc_norm)

    # Unique group id for leakage-free CV (same opus / sonata / song cycle stays together,
    # while standalone anthologies like Bach Chorales or Goudimel Psalms group by individual work)
    anthology_sets = {"Chorales", "Psalmes", "Mazurkas", "The_Well-Tempered_Clavier_I", "Lyric_Pieces", "_"}
    if work_set in anthology_sets or work_set.startswith("Madrigals_Book_"):
        m_sub = re.match(r"^(Op\d+|BI\d+)", movement)
        sub_key = m_sub.group(1) if m_sub else movement
        work_group_id = f"{composer_raw}::{genre}::{work_set}::{sub_key}"
    else:
        work_group_id = f"{composer_raw}::{genre}::{work_set}"
    work_id = f"{composer_raw}::{genre}::{work_set}::{movement}"

    summary = {
        "work_id": work_id,
        "work_group_id": work_group_id,
        "entry_path": entry_name,
        "genre": genre,
        "composer_raw": composer_raw,
        "composer": comp_name,
        "birth_year": birth_yr,
        "death_year": death_yr,
        "era": era,
        "public_domain_ok": int(pd_ok),
        "primary_mode": "minor" if events[0]["mode"] == 1 else "major",
        "minor_share": round(sum(e["mode"] for e in events) / n, 4),
        "chord_count": n,
        "duration_quarters": round(total_dur, 2),
        "unique_raw_chords": len(set(raw_seq)),
        "unique_canon_chords": len(set(canon_seq)),
        "type_token_ratio": round(len(set(canon_seq)) / n, 4),
        "chord_entropy_bits": round(shannon_entropy(Counter(canon_seq)), 4),
        "bigram_entropy_rate": round(bigram_entropy_rate(canon_seq), 4),
        "pc_entropy_bits": round(shannon_entropy({i: int(v * 100) for i, v in enumerate(rel_pc_norm)}), 4),
        "ks_key_clarity": round(ks_r, 4),
        "modulation_count": modulations,
        "modulation_per_100": round(100.0 * modulations / n, 3),
        "mean_mod_fifths_dist": round(float(np.mean(mod_dists)) if mod_dists else 0.0, 3),
        "applied_rate": round(sum(e["is_applied"] for e in events) / n, 4),
        "chromatic_rate": round(sum(e["is_chromatic"] for e in events) / n, 4),
        "seventh_rate": round(sum(e["is_seventh"] for e in events) / n, 4),
        "inversion_rate": round(sum(e["is_inversion"] for e in events) / n, 4),
        "aug6_rate": round(sum(e["is_aug6"] for e in events) / n, 4),
        "tonic_share": round(func_counts["Tonic"] / n, 4),
        "predom_share": round(func_counts["Predominant"] / n, 4),
        "dom_share": round(func_counts["Dominant"] / n, 4),
        "applied_share": round(func_counts["Applied"] / n, 4),
        "chromatic_share": round(func_counts["Chromatic"] / n, 4),
        "fifths_motion_rate": round(fifths_moves / n_trans, 4),
        "step_motion_rate": round(step_moves / n_trans, 4),
        "mediant_motion_rate": round(mediant_moves / n_trans, 4),
        "auth_cadence_per_100": round(100.0 * auth_cad_proxy / n_trans, 3),
        "retrogression_per_100": round(100.0 * retrogressions / n_trans, 3),
    }
    for i, val in enumerate(rel_pc_norm):
        summary[f"rel_pc_{i}"] = val

    return {"summary": summary, "events": events}


def _extract_polyphonic_voice_leading(score: music21.stream.Score) -> dict[str, Any] | None:
    """Extract exact note-onset voice-leading physics directly from Part streams."""
    parts = list(score.parts)
    if len(parts) < 2:
        return None

    # Cap at 6 polyphonic voices for speed & clean pairwise comparison
    if len(parts) > 6:
        parts = parts[:6]

    voice_tracks: list[list[tuple[float, float, int]]] = []
    voice_medians: list[float] = []

    for part in parts:
        flat_notes = part.flatten().notes
        events: list[tuple[float, float, int]] = []
        for elem in flat_notes:
            start = float(elem.offset)
            dur = float(elem.quarterLength or 0.25)
            if dur <= 0:
                continue
            if elem.isNote:
                midi = int(elem.pitch.midi)
                events.append((start, start + dur, midi))
            elif elem.isChord and elem.pitches:
                # For keyboard staves with internal chords, track top line (or split later if 2 parts)
                midi = max(p.midi for p in elem.pitches)
                events.append((start, start + dur, int(midi)))
        if len(events) >= 8:
            events.sort(key=lambda x: x[0])
            voice_tracks.append(events)
            voice_medians.append(float(np.median([e[2] for e in events])))

    if len(voice_tracks) < 2:
        return None

    # Order voices from lowest median register to highest (v0=bass ... vK-1=soprano)
    order = sorted(range(len(voice_tracks)), key=lambda idx: voice_medians[idx])
    voice_tracks = [voice_tracks[i] for i in order]
    n_voices = len(voice_tracks)

    # Collect unique onset timestamps across all voices (quantized to 1/48th quarter-note)
    onset_set = set()
    for tr in voice_tracks:
        for s, _, _ in tr:
            onset_set.add(round(s * 48) / 48.0)
    onsets = sorted(onset_set)
    if len(onsets) < 8:
        return None

    # Sweep pointer per voice to get active MIDI pitch at each onset
    ptrs = [0] * n_voices
    slices: list[list[int | None]] = []
    pc_counts = [0.0] * 12

    for t in onsets:
        row: list[int | None] = []
        active = 0
        for v_idx, tr in enumerate(voice_tracks):
            p = ptrs[v_idx]
            while p + 1 < len(tr) and tr[p + 1][0] <= t + 1e-4:
                p += 1
            ptrs[v_idx] = p
            s0, e0, midi = tr[p]
            if s0 <= t + 1e-4 < e0 - 1e-4:
                row.append(midi)
                pc_counts[midi % 12] += 1.0
                active += 1
            else:
                row.append(None)
        if active >= 2:
            slices.append(row)

    if len(slices) < 6:
        return None

    # Pairwise motion & voice-leading metrics across adjacent slices
    contrary = oblique = similar = parallel = 0
    total_pairs = 0
    p5_violations = 0
    p8_violations = 0
    moving_pairs = 0
    voice_crossings = 0
    total_voice_checks = 0
    l1_disps = []
    leap_gt5 = 0
    mel_steps = 0
    dissonant_slices = 0

    for row in slices:
        active_pcs = sorted({m % 12 for m in row if m is not None})
        has_diss = False
        for a_idx in range(len(active_pcs)):
            for b_idx in range(a_idx + 1, len(active_pcs)):
                ic = min((active_pcs[b_idx] - active_pcs[a_idx]) % 12, (active_pcs[a_idx] - active_pcs[b_idx]) % 12)
                if ic in (1, 2, 6):
                    has_diss = True
                    break
            if has_diss:
                break
        if has_diss:
            dissonant_slices += 1

        # Voice crossings (lower-register voice sounds strictly higher than upper-register voice)
        for v1 in range(n_voices):
            for v2 in range(v1 + 1, n_voices):
                if row[v1] is not None and row[v2] is not None:
                    total_voice_checks += 1
                    if row[v1] > row[v2]:
                        voice_crossings += 1

    for s_idx in range(1, len(slices)):
        prev_row, curr_row = slices[s_idx - 1], slices[s_idx]
        step_disp = []
        for v in range(n_voices):
            if prev_row[v] is not None and curr_row[v] is not None:
                d = abs(curr_row[v] - prev_row[v])
                step_disp.append(d)
                if d > 0:
                    mel_steps += 1
                    if d > 5:
                        leap_gt5 += 1
        if step_disp:
            l1_disps.append(float(np.mean(step_disp)))

        for v1 in range(n_voices):
            for v2 in range(v1 + 1, n_voices):
                p1, p2 = prev_row[v1], prev_row[v2]
                q1, q2 = curr_row[v1], curr_row[v2]
                if p1 is None or p2 is None or q1 is None or q2 is None:
                    continue
                d1 = q1 - p1
                d2 = q2 - p2
                if d1 == 0 and d2 == 0:
                    continue
                total_pairs += 1
                if d1 == 0 or d2 == 0:
                    oblique += 1
                elif (d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0):
                    contrary += 1
                else:
                    # Same direction
                    moving_pairs += 1
                    iv1 = abs(p2 - p1)
                    iv2 = abs(q2 - q1)
                    if iv1 == iv2:
                        parallel += 1
                    else:
                        similar += 1
                    # Strict parallel 5th or octave (distinct pitches, same direction, mod-12 P5 or P8)
                    if (iv1 % 12 == 7) and (iv2 % 12 == 7) and (iv1 > 0 and iv2 > 0):
                        p5_violations += 1
                    elif (iv1 % 12 == 0) and (iv2 % 12 == 0):
                        p8_violations += 1

    if total_pairs < 10:
        return None

    pc_sum = sum(pc_counts) or 1.0
    pc_norm = [x / pc_sum for x in pc_counts]
    pc_ent = shannon_entropy({i: int(v * 1000) for i, v in enumerate(pc_norm)})
    ks_r, ks_key = ks_key_clarity(pc_norm)

    return {
        "n_voices": n_voices,
        "slice_count": len(slices),
        "voice_pair_transitions": total_pairs,
        "contrary_rate": round(contrary / total_pairs, 4),
        "oblique_rate": round(oblique / total_pairs, 4),
        "similar_rate": round(similar / total_pairs, 4),
        "parallel_rate": round(parallel / total_pairs, 4),
        "parallel_fifths_per_100": round(100.0 * p5_violations / max(1, moving_pairs), 3),
        "parallel_octaves_per_100": round(100.0 * p8_violations / max(1, moving_pairs), 3),
        "voice_crossing_rate": round(voice_crossings / max(1, total_voice_checks), 4),
        "mean_vl_l1_semitones": round(float(np.mean(l1_disps)) if l1_disps else 0.0, 4),
        "leap_gt5_rate": round(leap_gt5 / max(1, mel_steps), 4),
        "dissonance_slice_rate": round(dissonant_slices / len(slices), 4),
        "pc_entropy_bits": round(pc_ent, 4),
        "ks_key_clarity": round(ks_r, 4),
        "estimated_key": ks_key,
    }


def _parse_single_m21_score(path_str: str) -> dict[str, Any] | None:
    p = Path(path_str)
    parts = p.parts
    idx = parts.index("corpus") if "corpus" in parts else 0
    rel = parts[idx + 1 :]
    comp_dir = rel[0] if rel else "unknown"
    comp_name, birth_yr, death_yr, era, pd_ok = composer_info(comp_dir)
    if not pd_ok:
        return None
    try:
        score = music21.corpus.parse(p)
        vl = _extract_polyphonic_voice_leading(score)
        if vl is None:
            return None
        work_group = f"m21::{comp_dir}::{rel[1] if len(rel) > 2 else p.stem}"
        return {
            "score_id": f"m21::{'/'.join(rel)}",
            "work_group_id": work_group,
            "source_corpus": "music21",
            "composer_raw": comp_dir,
            "composer": comp_name,
            "birth_year": birth_yr,
            "death_year": death_yr,
            "era": era,
            "title": p.stem,
            **vl,
        }
    except Exception:
        return None


def _parse_single_wir_mxl(args: tuple[str, str]) -> dict[str, Any] | None:
    zip_path_str, entry_name = args
    parts = entry_name.split("/")
    if len(parts) < 6:
        return None
    genre = parts[2]
    if genre in ("Textbooks", "Resources"):
        return None
    comp_raw = parts[3]
    # Avoid duplicating Bach Chorales already represented in music21 SATB corpus
    if comp_raw == "Bach,_Johann_Sebastian" and genre == "Early_Choral":
        return None
    comp_name, birth_yr, death_yr, era, pd_ok = composer_info(comp_raw)
    if not pd_ok:
        return None
    try:
        with zipfile.ZipFile(zip_path_str) as zf:
            raw_bytes = zf.read(entry_name)
        score = music21.converter.parseData(raw_bytes, format="mxl")
        vl = _extract_polyphonic_voice_leading(score)
        if vl is None:
            return None
        work_set = parts[4]
        movement = "/".join(parts[5:-1])
        return {
            "score_id": f"wir::{comp_raw}::{genre}::{work_set}::{movement}",
            "work_group_id": f"{comp_raw}::{genre}::{work_set}",
            "source_corpus": "When-in-Rome (MXL)",
            "composer_raw": comp_raw,
            "composer": comp_name,
            "birth_year": birth_yr,
            "death_year": death_yr,
            "era": era,
            "title": f"{work_set} {movement}".strip("_ "),
            **vl,
        }
    except Exception:
        return None


def extract_playable_excerpts(wir_works_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Extract ~24 real public-domain multi-voice + Roman numeral excerpts for interactive playback."""
    excerpts: list[dict[str, Any]] = []

    # 1. Pick curated music21 public-domain masterpieces across eras
    targets = [
        ("palestrina", "Agnus", "Palestrina — Missa Agnus Dei (c. 1570)", "Medieval/Renaissance", "Giovanni Pierluigi da Palestrina", 76),
        ("monteverdi", "madrigal.3.1.", "Monteverdi — Madrigal Book III No. 1 (1592)", "Baroque", "Claudio Monteverdi", 84),
        ("bach", "bwv269", "J.S. Bach — Chorale BWV 269 'Aus meines Herzens Grunde'", "Baroque", "Johann Sebastian Bach", 88),
        ("bach", "bwv10.7", "J.S. Bach — Chorale BWV 10.7 (c. 1724)", "Baroque", "Johann Sebastian Bach", 90),
        ("bach", "bwv244.3", "J.S. Bach — Chorale BWV 244.3 'Herzliebster Jesu'", "Baroque", "Johann Sebastian Bach", 82),
        ("bach", "bwv347", "J.S. Bach — Chorale BWV 347 'Ich dank dir, lieber Herre'", "Baroque", "Johann Sebastian Bach", 88),
        ("haydn", "opus1no1", "Haydn — String Quartet Op. 1 No. 1, Mvt. 1 (c. 1762)", "Classical", "Franz Joseph Haydn", 108),
        ("mozart", "k458", "Mozart — String Quartet K. 458 'Hunt', Mvt. 1 (1784)", "Classical", "Wolfgang Amadeus Mozart", 116),
        ("beethoven", "opus18no1", "Beethoven — String Quartet Op. 18 No. 1, Mvt. 1 (1799)", "Classical", "Ludwig van Beethoven", 112),
        ("beethoven", "opus59no1", "Beethoven — String Quartet Op. 59 No. 1, Mvt. 1 (1806)", "Classical", "Ludwig van Beethoven", 104),
        ("schumann_clara", "", "Clara Schumann — Romance / Lied Excerpt", "Romantic", "Clara Schumann", 84),
        ("schumann_robert", "", "Robert Schumann — Lied / Piano Excerpt", "Romantic", "Robert Schumann", 88),
        ("chopin", "", "Frédéric Chopin — Mazurka Op. 68 No. 3", "Romantic", "Frédéric Chopin", 108),
        ("joplin", "", "Scott Joplin — The Entertainer (1902)", "Early Modern", "Scott Joplin", 96),
    ]

    all_m21 = music21.corpus.getCorePaths()
    used_paths = set()
    for comp_key, substr, label, era, comp_name, tempo in targets:
        candidates = [
            p
            for p in all_m21
            if comp_key in str(p).lower()
            and p.suffix.lower() in (".mxl", ".xml", ".krn")
            and (not substr or substr.lower() in str(p).lower())
            and str(p) not in used_paths
        ]
        if not candidates:
            continue
        p = candidates[0]
        used_paths.add(str(p))
        try:
            score = music21.corpus.parse(p)
            ch_stream = score.chordify()
            key_est = score.analyze("key")
            tonic_pc = int(key_est.tonic.pitchClass)
            mode = key_est.mode
            steps = []
            elapsed = 0.0
            for ch in ch_stream.recurse().getElementsByClass(music21.chord.Chord):
                dur = float(ch.quarterLength or 0.5)
                if dur <= 0:
                    continue
                midis = sorted({int(pt.midi) for pt in ch.pitches})
                if not midis:
                    continue
                try:
                    rn = music21.roman.romanNumeralFromChord(ch, key_est)
                    rn_fig = canonicalize_roman_figure(rn.figure)["canonical"]
                except Exception:
                    rn_fig = "I"
                steps.append(
                    {
                        "offset": round(elapsed, 3),
                        "dur": round(min(dur, 4.0), 3),
                        "midis": midis[:5],
                        "rn": rn_fig,
                    }
                )
                elapsed += min(dur, 4.0)
                if len(steps) >= 36 or elapsed >= 32.0:
                    break
            if len(steps) >= 8:
                excerpts.append(
                    {
                        "id": f"ex_{len(excerpts)+1}",
                        "title": label,
                        "composer": comp_name,
                        "era": era,
                        "key": f"{key_est.tonic.name} {mode}",
                        "tonic_pc": tonic_pc,
                        "mode": mode,
                        "tempo_bpm": tempo,
                        "source": "music21 Public-Domain Corpus",
                        "steps": steps,
                    }
                )
        except Exception:
            continue

    # 2. Also add 10 rich Roman-numeral harmonic excerpts directly from When-in-Rome (Monteverdi, Corelli, Beethoven, Schubert, Brahms, Grieg)
    wir_targets = [
        ("Monteverdi,_Claudio", "Monteverdi — Madrigal Harmonic Reduction", 86),
        ("Corelli,_Arcangelo", "Corelli — Trio Sonata Op. 1 Harmonic Reduction", 92),
        ("Mozart,_Wolfgang_Amadeus", "Mozart — Piano Sonata Harmonic Reduction", 108),
        ("Beethoven,_Ludwig_van", "Beethoven — Piano Sonata Harmonic Reduction", 104),
        ("Schubert,_Franz", "Schubert — Winterreise / Lieder Harmonic Reduction", 82),
        ("Chopin,_Frédéric", "Chopin — Mazurka Chromatic Progression", 104),
        ("Brahms,_Johannes", "Brahms — Intermezzo / Lied Harmonic Reduction", 84),
        ("Grieg,_Edvard", "Grieg — Lyric Piece Harmonic Reduction", 88),
        ("Hensel,_Fanny_(Mendelssohn)", "Fanny Hensel — Lied Harmonic Reduction", 88),
        ("Dvořák,_Antonín", "Dvořák — Keyboard / Chamber Harmonic Reduction", 96),
    ]
    with zipfile.ZipFile(WHEN_IN_ROME_ZIP) as zf:
        for comp_raw, title, tempo in wir_targets:
            sub = wir_works_df[(wir_works_df["composer_raw"] == comp_raw) & (wir_works_df["public_domain_ok"] == 1)]
            if sub.empty:
                continue
            row = sub.sort_values("chord_count", ascending=False).iloc[len(sub) // 2]
            try:
                raw_txt = zf.read(row["entry_path"]).decode("utf-8", errors="replace")
                rt = music21.converter.parse(raw_txt, format="romanText")
                rns = list(rt.recurse().getElementsByClass(music21.roman.RomanNumeral))
                steps = []
                elapsed = 0.0
                for rn in rns[:36]:
                    dur = min(float(rn.quarterLength or 1.0), 4.0)
                    if dur <= 0:
                        dur = 1.0
                    midis = sorted({int(pt.midi) for pt in rn.pitches})[:4]
                    if not midis:
                        continue
                    cinfo = canonicalize_roman_figure(rn.figure)
                    steps.append(
                        {
                            "offset": round(elapsed, 3),
                            "dur": round(dur, 3),
                            "midis": midis,
                            "rn": cinfo["canonical"],
                        }
                    )
                    elapsed += dur
                if len(steps) >= 8:
                    first_k = rns[0].key
                    excerpts.append(
                        {
                            "id": f"ex_{len(excerpts)+1}",
                            "title": f"{title} ({row['entry_path'].split('/')[-3]})",
                            "composer": row["composer"],
                            "era": row["era"],
                            "key": f"{first_k.tonic.name} {first_k.mode}" if first_k else "C major",
                            "tonic_pc": int(first_k.tonic.pitchClass) if first_k else 0,
                            "mode": first_k.mode if first_k else "major",
                            "tempo_bpm": tempo,
                            "source": "When-in-Rome Functional Harmony Corpus",
                            "steps": steps,
                        }
                    )
            except Exception:
                continue

    return excerpts


def run() -> dict[str, Any]:
    ensure_dirs()
    t0 = time.time()

    # 1. Parse When-in-Rome RomanText corpus
    with zipfile.ZipFile(WHEN_IN_ROME_ZIP) as zf:
        wir_entries = sorted(
            n for n in zf.namelist()
            if n.endswith("analysis.txt") and "/Corpus/" in n
        )
        mxl_entries = sorted(
            n for n in zf.namelist()
            if n.endswith(".mxl") and "/Corpus/" in n
        )

    print(f"[parse] Parsing {len(wir_entries)} When-in-Rome harmonic analyses...")
    wir_rows = []
    wir_sequences = []
    seen_work_ids = set()

    with ProcessPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_parse_single_wir_entry, (str(WHEN_IN_ROME_ZIP), n)) for n in wir_entries]
        for fut in as_completed(futs):
            res = fut.result()
            if res is None:
                continue
            wid = res["summary"]["work_id"]
            if wid in seen_work_ids:
                continue
            seen_work_ids.add(wid)
            wir_rows.append(res["summary"])
            wir_sequences.append(
                {
                    "work_id": wid,
                    "work_group_id": res["summary"]["work_group_id"],
                    "era": res["summary"]["era"],
                    "composer": res["summary"]["composer"],
                    "composer_raw": res["summary"]["composer_raw"],
                    "events": res["events"],
                }
            )

    wir_df = pd.DataFrame(wir_rows).sort_values(["birth_year", "composer", "work_id"]).reset_index(drop=True)
    wir_csv = DATA_PROCESSED_DIR / "wir_works.csv"
    wir_df.to_csv(wir_csv, index=False)

    seq_path = DATA_PROCESSED_DIR / "wir_sequences.jsonl"
    with seq_path.open("w", encoding="utf-8") as f:
        for seq in wir_sequences:
            f.write(json.dumps(seq) + "\n")

    print(f"[parse] Parsed {len(wir_df)} When-in-Rome works ({int(wir_df['chord_count'].sum())} chord events) in {time.time() - t0:.1f}s")

    # 2. Parse polyphonic scores across music21 + When-in-Rome CC0/PD MXL
    t1 = time.time()
    target_m21_composers = {
        "trecento", "ciconia", "luca", "josquin", "lusitano", "palestrina",
        "monteverdi", "bach", "corelli", "handel", "cpebach", "haydn",
        "mozart", "beethoven", "schubert", "schumann_robert", "schumann_clara",
        "chopin", "verdi", "weber", "joplin",
    }
    m21_paths = [
        str(p)
        for p in music21.corpus.getCorePaths()
        if p.suffix.lower() in (".krn", ".mxl", ".xml", ".musicxml")
        and any(c in {pt.lower() for pt in p.parts} for c in target_m21_composers)
    ]

    print(f"[parse] Parsing {len(m21_paths)} music21 scores + {len(mxl_entries)} When-in-Rome PD MXL scores for voice-leading...")
    vl_rows = []
    with ProcessPoolExecutor(max_workers=10) as ex:
        futs_m21 = [ex.submit(_parse_single_m21_score, ps) for ps in m21_paths]
        futs_mxl = [ex.submit(_parse_single_wir_mxl, (str(WHEN_IN_ROME_ZIP), n)) for n in mxl_entries]
        for fut in as_completed(futs_m21 + futs_mxl):
            res = fut.result()
            if res is not None:
                vl_rows.append(res)

    vl_df = pd.DataFrame(vl_rows).sort_values(["birth_year", "composer", "score_id"]).reset_index(drop=True)
    vl_csv = DATA_PROCESSED_DIR / "voice_leading_scores.csv"
    vl_df.to_csv(vl_csv, index=False)
    print(f"[parse] Parsed {len(vl_df)} polyphonic scores ({int(vl_df['voice_pair_transitions'].sum())} voice-pair transitions) in {time.time() - t1:.1f}s")

    # 3. Extract curated public-domain playable excerpts
    excerpts = extract_playable_excerpts(wir_df)
    excerpts_path = DATA_PROCESSED_DIR / "excerpts.json"
    excerpts_path.write_text(json.dumps(excerpts, indent=2), encoding="utf-8")
    print(f"[parse] Saved {len(excerpts)} playable public-domain excerpts -> {excerpts_path}")

    return {
        "wir_works": len(wir_df),
        "wir_chords": int(wir_df["chord_count"].sum()),
        "vl_scores": len(vl_df),
        "vl_transitions": int(vl_df["voice_pair_transitions"].sum()),
        "excerpts": len(excerpts),
    }


if __name__ == "__main__":
    run()
