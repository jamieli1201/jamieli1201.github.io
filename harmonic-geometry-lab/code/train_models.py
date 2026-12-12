"""Step 4: Train & evaluate Next-Chord Sequence Models and Style Attribution ML models."""
from __future__ import annotations

import json
import math
import time
import warnings
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import DATA_PROCESSED_DIR, ERA_ORDER, ensure_dirs

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 42


def _has_torch_gpu() -> tuple[bool, str]:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return True, f"cuda:{torch.cuda.get_device_name(0)}"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return True, "mps"
        return False, "cpu"
    except Exception:
        return False, "cpu"


def _train_torch_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    n_classes: int,
    device_str: str,
    hidden: tuple[int, int] = (128, 64),
    epochs: int = 25,
    batch_size: int = 1024,
) -> np.ndarray:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    device = torch.device(device_str.split(":")[0])
    torch.manual_seed(SEED)
    in_dim = X_train.shape[1]
    model = nn.Sequential(
        nn.Linear(in_dim, hidden[0]),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(hidden[0], hidden[1]),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(hidden[1], n_classes),
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    ds = torch.utils.data.TensorDataset(X_t, y_t)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X_val), 4096):
            xb = torch.tensor(X_val[i : i + 4096], dtype=torch.float32).to(device)
            p = torch.softmax(model(xb), dim=-1).cpu().numpy()
            probs.append(p)
    return np.vstack(probs)


def _eval_probs(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> dict[str, float]:
    probs_c = np.clip(probs, 1e-9, 1.0)
    probs_c = probs_c / probs_c.sum(axis=1, keepdims=True)
    # Cross-entropy in bits (base 2)
    nll_nats = log_loss(y_true, probs_c, labels=list(range(n_classes)))
    ce_bits = nll_nats / math.log(2.0)
    perplexity = 2.0 ** ce_bits
    top1 = float(np.mean(np.argmax(probs_c, axis=1) == y_true))
    top3_idx = np.argsort(probs_c, axis=1)[:, -3:]
    top3 = float(np.mean([yt in row for yt, row in zip(y_true, top3_idx)]))
    return {
        "cross_entropy_bits": round(float(ce_bits), 4),
        "perplexity": round(float(perplexity), 3),
        "top1_acc": round(top1, 4),
        "top3_acc": round(top3, 4),
    }


def run_sequence_modeling(sequences: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Model Family 1: Next-chord prediction with work-group split."""
    print("[models] Running Next-Chord Harmonic Sequence Modeling...")
    # Build work-group stratified split (fold 0 -> 20% test)
    work_meta = []
    for idx, s in enumerate(sequences):
        work_meta.append((idx, s["work_group_id"], s["era"]))
    meta_df = pd.DataFrame(work_meta, columns=["seq_idx", "group", "era"])
    # Merge tiny eras into nearest for split stratification only
    era_counts = meta_df.groupby("era")["group"].nunique()
    strat_era = meta_df["era"].where(meta_df["era"].map(era_counts) >= 5, "Romantic")

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(sgkf.split(meta_df, strat_era, meta_df["group"]))
    train_set = set(train_idx.tolist())
    test_set = set(test_idx.tolist())

    # Vocabulary from training set only (top 47 + <OTHER> = 48 classes)
    train_counts = Counter()
    for i in train_set:
        for e in sequences[i]["events"]:
            train_counts[e["canon"]] += 1
    top_chords = [c for c, _ in train_counts.most_common(47)]
    vocab = top_chords + ["<OTHER>"]
    v_size = len(vocab)
    c2i = {c: idx for idx, c in enumerate(vocab)}

    def map_c(c: str) -> int:
        return c2i.get(c, v_size - 1)

    train_coverage = sum(train_counts[c] for c in top_chords) / max(1, sum(train_counts.values()))

    # Build transition tables & feature rows
    uni = np.zeros(v_size, dtype=float)
    bi = np.zeros((v_size, v_size), dtype=float)
    tri: dict[tuple[int, int], np.ndarray] = defaultdict(lambda: np.zeros(v_size, dtype=float))

    era_uni: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(v_size, dtype=float))
    era_bi: dict[str, np.ndarray] = defaultdict(lambda: np.zeros((v_size, v_size), dtype=float))
    era_tri: dict[str, dict[tuple[int, int], np.ndarray]] = defaultdict(lambda: defaultdict(lambda: np.zeros(v_size, dtype=float)))

    X_train_cat, X_train_num, y_train = [], [], []
    X_test_cat, X_test_num, y_test = [], [], []
    test_prev1, test_prev2, test_eras = [], [], []

    for s_idx, seq in enumerate(sequences):
        era = seq["era"]
        ev = seq["events"]
        is_train = s_idx in train_set
        for t in range(2, len(ev)):
            c2 = map_c(ev[t - 2]["canon"])
            c1 = map_c(ev[t - 1]["canon"])
            c0 = map_c(ev[t]["canon"])
            mode = ev[t - 1]["mode"]
            bstr = ev[t]["beat_strength"]
            is_app = ev[t - 1]["is_applied"]
            is_sev = ev[t - 1]["is_seventh"]
            same_key = int(ev[t]["key"] == ev[t - 1]["key"])
            func_prev = ev[t - 1]["func"]

            if is_train:
                uni[c0] += 1.0
                bi[c1, c0] += 1.0
                tri[(c2, c1)][c0] += 1.0
                era_uni[era][c0] += 1.0
                era_bi[era][c1, c0] += 1.0
                era_tri[era][(c2, c1)][c0] += 1.0
                X_train_cat.append([vocab[c1], vocab[c2], era, func_prev])
                X_train_num.append([mode, bstr, is_app, is_sev, same_key])
                y_train.append(c0)
            else:
                X_test_cat.append([vocab[c1], vocab[c2], era, func_prev])
                X_test_num.append([mode, bstr, is_app, is_sev, same_key])
                y_test.append(c0)
                test_prev1.append(c1)
                test_prev2.append(c2)
                test_eras.append(era)

    y_train_arr = np.asarray(y_train, dtype=int)
    y_test_arr = np.asarray(y_test, dtype=int)
    n_test = len(y_test_arr)

    # Normalize smoothed N-gram probabilities
    alpha_u = 1.0
    p_uni = (uni + alpha_u) / (uni.sum() + alpha_u * v_size)

    alpha_b = 0.5
    p_bi = (bi + alpha_b) / (bi.sum(axis=1, keepdims=True) + alpha_b * v_size)

    era_p_uni = {}
    era_p_bi = {}
    for era in ERA_ORDER:
        eu = era_uni[era]
        eb = era_bi[era]
        era_p_uni[era] = (eu + 1.0) / (eu.sum() + v_size) if eu.sum() > 0 else p_uni
        era_p_bi[era] = (eb + 0.5) / (eb.sum(axis=1, keepdims=True) + 0.5 * v_size)

    def predict_trigram_row(c2: int, c1: int, era: str, era_cond: bool) -> np.ndarray:
        if era_cond and era_uni[era].sum() >= 200:
            t_vec = era_tri[era].get((c2, c1))
            b_vec = era_p_bi[era][c1]
            u_vec = era_p_uni[era]
        else:
            t_vec = tri.get((c2, c1))
            b_vec = p_bi[c1]
            u_vec = p_uni
        if t_vec is not None and t_vec.sum() > 0:
            p3 = (t_vec + 0.25) / (t_vec.sum() + 0.25 * v_size)
            return 0.62 * p3 + 0.28 * b_vec + 0.10 * u_vec
        return 0.80 * b_vec + 0.20 * u_vec

    # 1. Baselines
    uniform_probs = np.full((n_test, v_size), 1.0 / v_size)
    # Analytical expected accuracy for uniform random tie-breaking (avoid argmax always picking index 0)
    uniform_eval = {
        "cross_entropy_bits": round(float(math.log2(v_size)), 4),
        "perplexity": round(float(v_size), 3),
        "top1_acc": round(1.0 / v_size, 4),
        "top3_acc": round(min(1.0, 3.0 / v_size), 4),
    }
    maj_idx = int(np.argmax(uni))
    maj_probs = np.full((n_test, v_size), 1e-4 / (v_size - 1))
    maj_probs[:, maj_idx] = 1.0 - 1e-4
    uni_probs = np.tile(p_uni, (n_test, 1))

    # 2. Bigram & Trigram Markov
    bi_probs = np.vstack([0.90 * p_bi[c1] + 0.10 * p_uni for c1 in test_prev1])
    tri_probs = np.vstack([predict_trigram_row(c2, c1, era, False) for c2, c1, era in zip(test_prev2, test_prev1, test_eras)])
    era_tri_probs = np.vstack([predict_trigram_row(c2, c1, era, True) for c2, c1, era in zip(test_prev2, test_prev1, test_eras)])

    # 3. Feature-based Multinomial Logistic Regression & Neural Net MLP
    ohe = OneHotEncoder(handle_unknown="ignore")
    X_tr_ohe = ohe.fit_transform(X_train_cat)
    X_te_ohe = ohe.transform(X_test_cat)
    X_tr_mat = sparse.hstack([X_tr_ohe, sparse.csr_matrix(np.asarray(X_train_num, dtype=float))]).tocsr()
    X_te_mat = sparse.hstack([X_te_ohe, sparse.csr_matrix(np.asarray(X_test_num, dtype=float))]).tocsr()

    logreg = LogisticRegression(max_iter=500, C=1.0)
    logreg.fit(X_tr_mat, y_train_arr)
    logreg_probs = logreg.predict_proba(X_te_mat)

    has_gpu, device_info = _has_torch_gpu()
    if has_gpu:
        mlp_probs = _train_torch_mlp(
            X_tr_mat.toarray(), y_train_arr, X_te_mat.toarray(), v_size, device_info, hidden=(128, 64), epochs=18
        )
        mlp_backend = f"PyTorch ({device_info})"
    else:
        mlp = MLPClassifier(hidden_layer_sizes=(96, 48), max_iter=45, early_stopping=True, random_state=SEED, batch_size=512)
        mlp.fit(X_tr_mat, y_train_arr)
        mlp_probs = mlp.predict_proba(X_te_mat)
        mlp_backend = "scikit-learn MLP (CPU)"

    models_eval = [
        {"model": "Uniform Random Baseline", "family": "Baseline", **uniform_eval},
        {"model": f"Majority Class ({vocab[maj_idx]})", "family": "Baseline", **_eval_probs(y_test_arr, maj_probs, v_size)},
        {"model": "Corpus Unigram Prior", "family": "Baseline", **_eval_probs(y_test_arr, uni_probs, v_size)},
        {"model": "Smoothed Bigram Markov", "family": "Markov N-gram", **_eval_probs(y_test_arr, bi_probs, v_size)},
        {"model": "Interpolated Trigram Markov", "family": "Markov N-gram", **_eval_probs(y_test_arr, tri_probs, v_size)},
        {"model": "Era-Conditioned Trigram Markov", "family": "Markov N-gram", **_eval_probs(y_test_arr, era_tri_probs, v_size)},
        {"model": "Multinomial Logistic (Context Features)", "family": "Linear ML", **_eval_probs(y_test_arr, logreg_probs, v_size)},
        {"model": f"Context MLP ({mlp_backend})", "family": "Neural Net", **_eval_probs(y_test_arr, mlp_probs, v_size)},
    ]

    # Cross-Era Transfer Matrix (train Era-specific bigram+unigram -> evaluate bits/chord on test Era)
    major_eras = [e for e in ERA_ORDER if era_uni[e].sum() >= 1000]
    cross_era_matrix = []
    for train_e in major_eras:
        p_b_e = era_p_bi[train_e]
        p_u_e = era_p_uni[train_e]
        row = {"train_era": train_e, "scores": {}}
        for test_e in major_eras:
            idx_e = [i for i, e in enumerate(test_eras) if e == test_e]
            if not idx_e:
                continue
            probs_e = np.vstack([0.85 * p_b_e[test_prev1[i]] + 0.15 * p_u_e for i in idx_e])
            yt_e = y_test_arr[idx_e]
            ev_e = _eval_probs(yt_e, probs_e, v_size)
            row["scores"][test_e] = ev_e["cross_entropy_bits"]
        cross_era_matrix.append(row)

    # Export compact Markov transitions per Era & Top Composers for interactive browser Generator & Tonnetz
    web_markov = export_browser_markov(sequences)

    seq_summary = {
        "vocab_size": v_size,
        "top_vocab_coverage": round(float(train_coverage), 4),
        "train_works": len(train_set),
        "test_works": len(test_set),
        "train_transitions": int(len(y_train_arr)),
        "test_transitions": int(n_test),
        "mlp_backend": mlp_backend,
        "models": models_eval,
        "cross_era_transfer_bits": cross_era_matrix,
    }
    return seq_summary, web_markov


def export_browser_markov(sequences: list[dict[str, Any]]) -> dict[str, Any]:
    """Build compact Markov transition tables by era & featured composer for browser tools."""
    styles: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for seq in sequences:
        styles[seq["era"]].append(seq)
        if seq["composer"] in (
            "Johann Sebastian Bach",
            "Wolfgang Amadeus Mozart",
            "Ludwig van Beethoven",
            "Franz Schubert",
            "Frédéric Chopin",
            "Arcangelo Corelli",
            "Claudio Monteverdi",
            "Edvard Grieg",
        ):
            styles[seq["composer"]].append(seq)

    out_styles = {}
    for style_name, seq_list in styles.items():
        if len(seq_list) < 10:
            continue
        for mode_label, mode_flag in (("major", 0), ("minor", 1)):
            uni = Counter()
            bi = defaultdict(Counter)
            tri = defaultdict(Counter)
            starts = Counter()
            cadence_ends = Counter()

            for seq in seq_list:
                ev = [e for e in seq["events"] if e["mode"] == mode_flag]
                if len(ev) < 6:
                    continue
                starts[ev[0]["canon"]] += 1
                if ev[-1]["canon"] in ("I", "i", "V", "V7", "vi", "VI"):
                    cadence_ends[ev[-1]["canon"]] += 1
                for i, e in enumerate(ev):
                    c = e["canon"]
                    uni[c] += 1
                    if i >= 1:
                        bi[ev[i - 1]["canon"]][c] += 1
                    if i >= 2:
                        tri[f"{ev[i - 2]['canon']}|{ev[i - 1]['canon']}"][c] += 1

            total_u = sum(uni.values())
            if total_u < 120:
                continue
            top_k = {c for c, _ in uni.most_common(32)}

            # Keep top 8 outgoing transitions per chord/pair to keep web JSON tiny
            bi_out = {}
            for src, cnts in bi.items():
                if src not in top_k:
                    continue
                filt = [(dst, n) for dst, n in cnts.most_common(10) if dst in top_k]
                s_tot = sum(n for _, n in filt)
                if s_tot > 0:
                    bi_out[src] = [[dst, round(n / s_tot, 4)] for dst, n in filt]

            tri_out = {}
            for pair, cnts in tri.items():
                p1, p2 = pair.split("|")
                if p1 not in top_k or p2 not in top_k:
                    continue
                filt = [(dst, n) for dst, n in cnts.most_common(6) if dst in top_k]
                s_tot = sum(n for _, n in filt)
                if s_tot >= 4:
                    tri_out[pair] = [[dst, round(n / s_tot, 4)] for dst, n in filt]

            st_tot = sum(starts.values()) or 1
            starts_out = [[c, round(n / st_tot, 4)] for c, n in starts.most_common(6) if c in top_k]

            out_styles[f"{style_name}::{mode_label}"] = {
                "style": style_name,
                "mode": mode_label,
                "n_events": int(total_u),
                "unigrams": {c: round(cnt / total_u, 4) for c, cnt in uni.most_common(28)},
                "starts": starts_out,
                "bigrams": bi_out,
                "trigrams": tri_out,
            }

    return {"styles": out_styles}


def _run_grouped_classification(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    group_col: str,
    min_groups_per_class: int = 12,
    length_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Run leakage-free StratifiedGroupKFold classification across baselines and ML models."""
    counts_by_grp = df.groupby(target_col)[group_col].nunique()
    valid_classes = sorted(counts_by_grp[counts_by_grp >= min_groups_per_class].index.tolist())
    sub = df[df[target_col].isin(valid_classes)].copy().reset_index(drop=True)

    classes = sorted(sub[target_col].unique().tolist())
    cls2idx = {c: i for i, c in enumerate(classes)}
    y = sub[target_col].map(cls2idx).to_numpy(dtype=int)
    groups = sub[group_col].to_numpy()
    X = sub[feature_cols].fillna(0.0).to_numpy(dtype=float)

    n_splits = 5
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    splits = list(sgkf.split(X, y, groups))

    def eval_estimator(name: str, family: str, make_fn, X_mat: np.ndarray, scale: bool = True) -> tuple[dict[str, Any], np.ndarray]:
        oof_probs = np.zeros((len(y), len(classes)), dtype=float)
        oof_preds = np.zeros(len(y), dtype=int)
        for tr_i, te_i in splits:
            X_tr, X_te = X_mat[tr_i], X_mat[te_i]
            if scale:
                sc = StandardScaler()
                X_tr = sc.fit_transform(X_tr)
                X_te = sc.transform(X_te)
            clf = make_fn()
            clf.fit(X_tr, y[tr_i])
            probs = clf.predict_proba(X_te)
            oof_probs[te_i] = probs
            oof_preds[te_i] = np.argmax(probs, axis=1)
        acc = accuracy_score(y, oof_preds)
        bacc = balanced_accuracy_score(y, oof_preds)
        mf1 = f1_score(y, oof_preds, average="macro")
        top2_idx = np.argsort(oof_probs, axis=1)[:, -2:]
        top2 = float(np.mean([yt in row for yt, row in zip(y, top2_idx)]))
        cm = confusion_matrix(y, oof_preds, labels=list(range(len(classes)))).tolist()
        return (
            {
                "model": name,
                "family": family,
                "accuracy": round(float(acc), 4),
                "balanced_accuracy": round(float(bacc), 4),
                "macro_f1": round(float(mf1), 4),
                "top2_accuracy": round(top2, 4),
                "confusion_matrix": cm,
            },
            oof_probs,
        )

    results = []
    res_dummy, _ = eval_estimator(
        "Majority Class Baseline",
        "Baseline",
        lambda: DummyClassifier(strategy="most_frequent"),
        X,
        scale=False,
    )
    results.append(res_dummy)

    if length_cols:
        X_len = sub[length_cols].fillna(0.0).to_numpy(dtype=float)
        res_len, _ = eval_estimator(
            "Piece-Length Only Baseline",
            "Baseline",
            lambda: LogisticRegression(max_iter=500, class_weight="balanced", random_state=SEED),
            X_len,
            scale=True,
        )
        results.append(res_len)

    res_lr, _ = eval_estimator(
        "Standardized L2 Logistic Regression",
        "Linear ML",
        lambda: LogisticRegression(max_iter=800, C=1.0, class_weight="balanced", random_state=SEED),
        X,
        scale=True,
    )
    results.append(res_lr)

    res_rf, _ = eval_estimator(
        "Random Forest (300 trees)",
        "Tree Ensemble",
        lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=SEED, n_jobs=-1),
        X,
        scale=False,
    )
    results.append(res_rf)

    res_hgb, _ = eval_estimator(
        "HistGradientBoosting",
        "Gradient Boosting",
        lambda: HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.06, random_state=SEED),
        X,
        scale=False,
    )
    results.append(res_hgb)

    res_mlp, _ = eval_estimator(
        "Neural Net (MLP 64-32)",
        "Neural Net",
        lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=SEED),
        X,
        scale=True,
    )
    results.append(res_mlp)

    # Fit full-data Logistic Regression & Random Forest for interpretability & browser export
    scaler_full = StandardScaler()
    X_scaled = scaler_full.fit_transform(X)
    lr_full = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=SEED)
    lr_full.fit(X_scaled, y)

    rf_full = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=SEED, n_jobs=-1)
    # Use last CV fold for honest permutation importance
    tr_last, te_last = splits[-1]
    rf_fold = RandomForestClassifier(n_estimators=250, min_samples_leaf=3, class_weight="balanced", random_state=SEED, n_jobs=-1)
    rf_fold.fit(X[tr_last], y[tr_last])
    perm = permutation_importance(rf_fold, X[te_last], y[te_last], n_repeats=10, random_state=SEED, scoring="balanced_accuracy")
    feat_imp = sorted(
        [
            {"feature": col, "importance": round(float(imp), 5)}
            for col, imp in zip(feature_cols, perm.importances_mean)
        ],
        key=lambda d: d["importance"],
        reverse=True,
    )

    return {
        "target": target_col,
        "classes": classes,
        "class_counts": {c: int((sub[target_col] == c).sum()) for c in classes},
        "n_works": int(len(sub)),
        "n_work_groups": int(sub[group_col].nunique()),
        "n_folds": n_splits,
        "models": results,
        "feature_importance": feat_imp[:14],
        "exported_linear_model": {
            "classes": classes,
            "features": feature_cols,
            "scaler_mean": [round(float(v), 6) for v in scaler_full.mean_],
            "scaler_scale": [round(float(v), 6) for v in scaler_full.scale_],
            "coef": [[round(float(w), 6) for w in row] for row in lr_full.coef_],
            "intercept": [round(float(b), 6) for b in lr_full.intercept_],
        },
    }


def run() -> dict[str, Any]:
    ensure_dirs()
    t0 = time.time()
    wir_df = pd.read_csv(DATA_PROCESSED_DIR / "wir_works.csv")
    vl_df = pd.read_csv(DATA_PROCESSED_DIR / "voice_leading_scores.csv")
    sequences = []
    with (DATA_PROCESSED_DIR / "wir_sequences.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            sequences.append(json.loads(line))

    seq_summary, web_markov = run_sequence_modeling(sequences)

    print("[models] Running Style Attribution ML models...")
    harmonic_features = [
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
        "step_motion_rate",
        "mediant_motion_rate",
        "retrogression_per_100",
        "minor_share",
    ] + [f"rel_pc_{i}" for i in range(12)]

    era_harmony_cls = _run_grouped_classification(
        wir_df,
        harmonic_features,
        target_col="era",
        group_col="work_group_id",
        min_groups_per_class=10,
        length_cols=["chord_count", "duration_quarters"],
    )

    composer_harmony_cls = _run_grouped_classification(
        wir_df,
        harmonic_features,
        target_col="composer",
        group_col="work_group_id",
        min_groups_per_class=20,
        length_cols=["chord_count", "duration_quarters"],
    )

    vl_features = [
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
    era_vl_cls = _run_grouped_classification(
        vl_df,
        vl_features,
        target_col="era",
        group_col="work_group_id",
        min_groups_per_class=8,
        length_cols=["slice_count", "voice_pair_transitions"],
    )

    # Export browser classifier JSON (without bloating model_results)
    web_classifier = {
        "era_model": era_harmony_cls.pop("exported_linear_model"),
        "composer_model": composer_harmony_cls.pop("exported_linear_model"),
        "voice_leading_era_model": era_vl_cls.pop("exported_linear_model"),
    }
    (DATA_PROCESSED_DIR / "web_classifier.json").write_text(json.dumps(web_classifier), encoding="utf-8")
    (DATA_PROCESSED_DIR / "web_markov.json").write_text(json.dumps(web_markov), encoding="utf-8")

    # Export ~220 public-domain representative works for nearest-neighbor matching in analyzer.html
    pd_wir = wir_df[wir_df["public_domain_ok"] == 1].copy()
    sample_frames = []
    for comp, grp in pd_wir.groupby("composer"):
        sample_frames.append(grp.head(14))
    neighbors_df = pd.concat(sample_frames, ignore_index=True)
    feat_cols_browser = [
        "chord_entropy_bits", "pc_entropy_bits", "ks_key_clarity",
        "chromatic_rate", "applied_rate", "seventh_rate",
        "tonic_share", "predom_share", "dom_share",
        "fifths_motion_rate", "mediant_motion_rate",
    ] + [f"rel_pc_{i}" for i in range(12)]
    neighbors_out = []
    for _, row in neighbors_df.iterrows():
        parts = str(row["entry_path"]).split("/")
        label = f"{row['composer']} — {parts[4].replace('_', ' ')} ({parts[5]})" if len(parts) > 5 else row["composer"]
        neighbors_out.append(
            {
                "label": label,
                "composer": row["composer"],
                "era": row["era"],
                "genre": row["genre"],
                "mode": row["primary_mode"],
                "vec": [round(float(row[c]), 4) for c in feat_cols_browser],
            }
        )
    (DATA_PROCESSED_DIR / "web_corpus_neighbors.json").write_text(
        json.dumps({"features": feat_cols_browser, "works": neighbors_out}), encoding="utf-8"
    )

    model_results = {
        "sequence_modeling": seq_summary,
        "era_harmonic_attribution": era_harmony_cls,
        "composer_harmonic_attribution": composer_harmony_cls,
        "era_voice_leading_attribution": era_vl_cls,
    }
    out_path = DATA_PROCESSED_DIR / "model_results.json"
    out_path.write_text(json.dumps(model_results, indent=2), encoding="utf-8")
    print(f"[models] Complete in {time.time() - t0:.1f}s -> {out_path}")
    return model_results


if __name__ == "__main__":
    run()
