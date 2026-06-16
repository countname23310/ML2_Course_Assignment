# -*- coding: utf-8 -*-
"""Strict CV: per-fold LoRA multi-seed fusion (Mahalanobis or Linear).

Uses cached per-fold features from lora_rag_cache.py (seed42/43/44).
Fusion: average predictions or weighted voting across seeds.

Usage:
  python run_strict_maha_fusion.py --seeds 42,43,44 --mode maha --shrink 0.0 --tukey-beta 2.0
  python run_strict_maha_fusion.py --seeds 42,43,44 --mode linear
  python run_strict_maha_fusion.py --seeds 42,43,44 --mode maha --sweep-shrink
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score

from lora_rag_cache import DEFAULT_CACHE_DIR, cache_path, resolve_cache_dir
from run_lora_mahalanobis_cv import _normalize_rows, eval_fold
from run_cv_baseline import CLASS_NAMES

ROOT = Path(__file__).resolve().parent
NUM_CLASSES = len(CLASS_NAMES)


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
    d = train_feats.shape[1]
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


def linear_predict(
    train_feats: np.ndarray, train_labels: np.ndarray, test_feats: np.ndarray
) -> np.ndarray:
    return linear_predict_proba(train_feats, train_labels, test_feats).argmax(axis=1)


def linear_predict_proba(
    train_feats: np.ndarray, train_labels: np.ndarray, test_feats: np.ndarray
) -> np.ndarray:
    clf = LogisticRegression(max_iter=1000, C=1.0)
    clf.fit(train_feats, train_labels)
    return clf.predict_proba(test_feats)


def fusion_majority_vote(
    predictions: list[np.ndarray],
) -> np.ndarray:
    """Simple majority vote across seeds."""
    stacked = np.stack(predictions, axis=0)  # [n_seeds, n_samples]
    # For each sample, find most common class
    result = np.zeros(stacked.shape[1], dtype=np.int64)
    for i in range(stacked.shape[1]):
        counts = np.bincount(stacked[:, i], minlength=NUM_CLASSES)
        result[i] = counts.argmax()
    return result


def fusion_prob_average(
    prob_list: list[np.ndarray],
) -> np.ndarray:
    """Average probabilities and take argmax."""
    avg = np.mean(prob_list, axis=0)
    return avg.argmax(axis=1)


def load_fold_features(fold: int, seed: int, cache_dir: Path):
    """Load cached per-fold features."""
    p = cache_path(fold, seed, cache_dir)
    if not p.is_file():
        raise FileNotFoundError(
            f"Missing {p}. Run: python lora_rag_cache.py --seeds {seed} --epochs 30 --cosine-lr --input-size 518"
        )
    data = np.load(p)
    return (
        _normalize_rows(data["x_train"]),
        data["y_train"],
        _normalize_rows(data["x_val"]),
        data["y_val"],
    )


def run_maha_fusion(
    seeds: list[int],
    shrink: float,
    tukey_beta: float,
    folds: int = 5,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict:
    """Mahalanobis with multi-seed prediction fusion."""
    ba_list, f1_list = [], []

    for fold in range(1, folds + 1):
        # Collect predictions from each seed
        seed_preds = []
        y_val = None

        for seed in seeds:
            x_train, y_train, x_val, y_val_seed = load_fold_features(fold, seed, cache_dir)
            if y_val is None:
                y_val = y_val_seed
            else:
                assert np.array_equal(y_val, y_val_seed), f"Fold {fold} seed {seed} label mismatch"

            pred = mahalanobis_predict(
                x_train, y_train, x_val, shrink=shrink, tukey_beta=tukey_beta
            )
            seed_preds.append(pred)

        # Majority vote fusion
        fused = fusion_majority_vote(seed_preds)
        ba = balanced_accuracy_score(y_val, fused)
        mf1 = f1_score(y_val, fused, average="macro")
        ba_list.append(ba)
        f1_list.append(mf1)
        print(f"  fold {fold} (seeds={seeds}) BA={ba:.4f} F1={mf1:.4f}")

    return {
        "mode": "maha_majority_vote",
        "seeds": seeds,
        "shrink": shrink,
        "tukey_beta": tukey_beta,
        "ba_mean": float(np.mean(ba_list)),
        "ba_std": float(np.std(ba_list)),
        "f1_mean": float(np.mean(f1_list)),
        "per_fold_ba": ba_list,
    }


def run_linear_fusion(
    seeds: list[int],
    folds: int = 5,
    fusion: str = "vote",
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict:
    """Linear classifier with multi-seed prediction fusion."""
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


def main():
    parser = argparse.ArgumentParser(
        description="Strict CV multi-seed fusion (Maha or Linear)"
    )
    parser.add_argument("--seeds", type=str, default="42", help="comma-separated seeds")
    parser.add_argument(
        "--mode", choices=["maha", "linear"], default="maha", help="classifier mode"
    )
    parser.add_argument("--shrink", type=float, default=0.0)
    parser.add_argument("--tukey-beta", type=float, default=2.0)
    parser.add_argument("--sweep-shrink", action="store_true")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--fusion",
        choices=["vote", "prob_avg", "both"],
        default="vote",
        help="linear fusion: majority vote, prob average, or both",
    )
    parser.add_argument(
        "--cache-tag",
        type=str,
        default="",
        help="feature cache tag (default lora_rag_feats; randaug -> lora_rag_feats_randaug)",
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "runs" / "strict_maha_fusion.json"
    )
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    cache_dir = resolve_cache_dir(args.cache_tag.strip() or None)
    print(f"Multi-seed fusion: seeds={seeds}, mode={args.mode}, cache={cache_dir.name}")

    results = []

    if args.mode == "linear":
        fusion_modes = ["vote", "prob_avg"] if args.fusion == "both" else [args.fusion]
        for fusion in fusion_modes:
            print(f"\n=== linear fusion={fusion} ===")
            result = run_linear_fusion(
                seeds, args.folds, fusion=fusion, cache_dir=cache_dir
            )
            results.append(result)
            print(f"Linear fusion ({fusion}) BA={result['ba_mean']:.4f}")
    else:
        shrink_values = [0.0, 0.1, 0.3, 0.5] if args.sweep_shrink else [args.shrink]
        for shrink in shrink_values:
            print(f"\n=== shrink={shrink}, tukey={args.tukey_beta} ===")
            result = run_maha_fusion(
                seeds,
                shrink=shrink,
                tukey_beta=args.tukey_beta,
                folds=args.folds,
                cache_dir=cache_dir,
            )
            results.append(result)
            print(f"Maha fusion shrink={shrink} BA={result['ba_mean']:.4f}")

    best = max(results, key=lambda r: r["ba_mean"])

    payload = {
        "experiment": "strict_cv_multi_seed_fusion",
        "protocol": "per-fold LoRA encoder (strict CV) + multi-seed prediction fusion",
        "comparison_single_seed": {
            "linear_0.668": "single seed 42, linear head",
            "maha_0.604": "single seed 42, Mahalanobis shrink=0 tukey=2",
            "rag_vote_0.632": "multi-seed feature concat + RAG voting",
        },
        "best": best,
        "results": results,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBest: {best['mode']} seeds={best['seeds']} BA={best['ba_mean']:.4f}")
    print(f"Saved: {args.out.resolve()}")


if __name__ == "__main__":
    main()
