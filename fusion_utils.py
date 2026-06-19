# -*- coding: utf-8 -*-
"""Shared CV eval + multi-seed / branch fusion helpers (strict 5-fold)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from cell_dataset import CLASS_NAMES, NUM_CLASSES
from lora_rag_cache import DEFAULT_CACHE_DIR, cache_path


def normalize_rows(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def fit_predict_sklearn(
    classifier: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    seed: int,
    c: float,
    max_iter: int,
    k: int,
    knn_weights: str,
    knn_metric: str,
) -> np.ndarray:
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_val = scaler.transform(x_val)

    if classifier == "lr":
        clf = LogisticRegression(
            max_iter=max_iter,
            C=c,
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(x_train, y_train)
        return clf.predict(x_val)

    if classifier == "knn":
        clf = KNeighborsClassifier(
            n_neighbors=k,
            weights=knn_weights,
            metric=knn_metric,
        )
        clf.fit(x_train, y_train)
        return clf.predict(x_val)

    raise ValueError(classifier)


def eval_fold_predictions(
    y_val: np.ndarray, pred: np.ndarray, fold: int, n_splits: int, tag: str
) -> dict:
    ba = balanced_accuracy_score(y_val, pred)
    mf1 = f1_score(y_val, pred, average="macro")
    report = (
        f"\n--- {tag} Fold {fold}/{n_splits} ---\n"
        + classification_report(y_val, pred, target_names=CLASS_NAMES, digits=3, zero_division=0)
    )
    return {"ba": ba, "mf1": mf1, "report": report}


def _class_cov(x: np.ndarray, shrink: float, global_cov: np.ndarray) -> np.ndarray:
    if x.shape[0] < 2:
        return global_cov.copy()
    cov = np.cov(x, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=np.float64)
    d = cov.shape[0]
    cov = (1.0 - shrink) * cov + shrink * global_cov
    return cov + 1e-5 * np.eye(d)


def tukey_trim_class(x: np.ndarray, beta: float) -> np.ndarray:
    if x.shape[0] <= 3 or beta <= 0:
        return x
    mu = x.mean(axis=0)
    dists = np.linalg.norm(x - mu, axis=1)
    med = np.median(dists)
    mad = np.median(np.abs(dists - med)) + 1e-12
    keep = dists <= med + beta * mad / 0.6745
    if keep.sum() < 2:
        return x
    return x[keep]


def mahalanobis_predict(
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    test_feats: np.ndarray,
    *,
    shrink: float = 0.0,
    tukey_beta: float = 2.0,
) -> np.ndarray:
    global_cov = np.cov(train_feats, rowvar=False)
    if global_cov.ndim == 0:
        global_cov = np.array([[float(global_cov)]], dtype=np.float64)

    inv_cache: list[np.ndarray | None] = []
    mean_cache: list[np.ndarray | None] = []
    for c in range(NUM_CLASSES):
        xc = train_feats[train_labels == c]
        xc = tukey_trim_class(xc, tukey_beta)
        if xc.shape[0] == 0:
            mean_cache.append(None)
            inv_cache.append(None)
            continue
        mu = xc.mean(axis=0)
        cov = _class_cov(xc, shrink, global_cov)
        try:
            inv = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            inv = np.linalg.pinv(cov)
        mean_cache.append(mu)
        inv_cache.append(inv)

    preds = np.empty(len(test_feats), dtype=np.int64)
    for i, x in enumerate(test_feats):
        best_c, best_d = 0, np.inf
        for c in range(NUM_CLASSES):
            mu, inv = mean_cache[c], inv_cache[c]
            if mu is None or inv is None:
                continue
            diff = x - mu
            dist = float(diff @ inv @ diff)
            if dist < best_d:
                best_d = dist
                best_c = c
        preds[i] = best_c
    return preds


def linear_predict_proba(
    train_feats: np.ndarray, train_labels: np.ndarray, test_feats: np.ndarray
) -> np.ndarray:
    clf = LogisticRegression(max_iter=1000, C=1.0)
    clf.fit(train_feats, train_labels)
    return clf.predict_proba(test_feats)


def linear_predict(
    train_feats: np.ndarray, train_labels: np.ndarray, test_feats: np.ndarray
) -> np.ndarray:
    return linear_predict_proba(train_feats, train_labels, test_feats).argmax(axis=1)


def fusion_majority_vote(predictions: list[np.ndarray]) -> np.ndarray:
    stacked = np.stack(predictions, axis=0)
    result = np.zeros(stacked.shape[1], dtype=np.int64)
    for i in range(stacked.shape[1]):
        counts = np.bincount(stacked[:, i], minlength=NUM_CLASSES)
        result[i] = counts.argmax()
    return result


def fusion_prob_average(prob_list: list[np.ndarray]) -> np.ndarray:
    avg = np.mean(prob_list, axis=0)
    return avg.argmax(axis=1)


def load_fold_features(fold: int, seed: int, cache_dir: Path):
    p = cache_path(fold, seed, cache_dir)
    if not p.is_file():
        raise FileNotFoundError(
            f"Missing {p}. Run: python lora_rag_cache.py --seeds {seed} --epochs 30 --cosine-lr --input-size 518"
        )
    data = np.load(p)
    return (
        normalize_rows(data["x_train"]),
        data["y_train"],
        normalize_rows(data["x_val"]),
        data["y_val"],
    )


def run_linear_fusion(
    seeds: list[int],
    folds: int = 5,
    fusion: str = "vote",
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict:
    ba_list, f1_list = [], []
    mode = f"linear_{'prob_average' if fusion == 'prob_avg' else 'majority_vote'}"

    for fold in range(1, folds + 1):
        seed_preds: list[np.ndarray] = []
        seed_probs: list[np.ndarray] = []
        y_val = None

        for seed in seeds:
            x_train, y_train, x_val, y_val_seed = load_fold_features(fold, seed, cache_dir)
            if y_val is None:
                y_val = y_val_seed

            seed_preds.append(linear_predict(x_train, y_train, x_val))
            seed_probs.append(linear_predict_proba(x_train, y_train, x_val))

        if fusion == "prob_avg":
            fused = fusion_prob_average(seed_probs)
        else:
            fused = fusion_majority_vote(seed_preds)
        ba = balanced_accuracy_score(y_val, fused)
        mf1 = f1_score(y_val, fused, average="macro")
        ba_list.append(ba)
        f1_list.append(mf1)
        print(f"  fold {fold} (seeds={seeds}, {fusion}) BA={ba:.4f} F1={mf1:.4f}")

    return {
        "mode": mode,
        "seeds": seeds,
        "fusion": fusion,
        "cache_dir": str(cache_dir),
        "ba_mean": float(np.mean(ba_list)),
        "ba_std": float(np.std(ba_list)),
        "f1_mean": float(np.mean(f1_list)),
        "per_fold_ba": ba_list,
    }
