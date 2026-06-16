# -*- coding: utf-8 -*-
"""Mahalanobis classifier on cached LoRA features (5-fold CV).

Reference uses shrunk class covariances (maha_shrink) on LoRA backbone features.
Run lora_rag_cache.py first.

  python run_lora_mahalanobis_cv.py --feat-seed 42
  python run_lora_mahalanobis_cv.py --feat-seed 42 --sweep-shrink
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, classification_report, f1_score

from lora_rag_cache import cache_path
from run_cv_baseline import CLASS_NAMES

ROOT = Path(__file__).resolve().parent
NUM_CLASSES = len(CLASS_NAMES)


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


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
    """Keep inliers: drop points with L2 dist to mean above median + beta*MAD."""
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
    num_classes: int = NUM_CLASSES,
    shrink: float = 0.3,
    tukey_beta: float = 0.5,
) -> np.ndarray:
    """Per-class shrunk Mahalanobis; predict argmin distance."""
    d = train_feats.shape[1]
    global_cov = np.cov(train_feats, rowvar=False)
    if global_cov.ndim == 0:
        global_cov = np.array([[float(global_cov)]], dtype=np.float64)

    inv_cache: list[np.ndarray | None] = []
    mean_cache: list[np.ndarray | None] = []
    for c in range(num_classes):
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
        for c in range(num_classes):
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


def eval_fold(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    shrink: float,
    tukey_beta: float,
) -> tuple[float, float, np.ndarray]:
    pred = mahalanobis_predict(
        x_train, y_train, x_val, shrink=shrink, tukey_beta=tukey_beta
    )
    ba = balanced_accuracy_score(y_val, pred)
    mf1 = f1_score(y_val, pred, average="macro")
    return ba, mf1, pred


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--feat-seed", type=int, default=42)
    parser.add_argument("--shrink", type=float, default=0.3, help="cov shrink toward global (ref default 0.3)")
    parser.add_argument("--tukey-beta", type=float, default=2.0, help="robust trim (grid best ~2.0 on our CV)")
    parser.add_argument(
        "--sweep-shrink",
        action="store_true",
        help="also try shrink in {0.0,0.1,0.3,0.5,0.7}",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "lora_mahalanobis.json")
    args = parser.parse_args()

    for fold in range(1, args.folds + 1):
        if not cache_path(fold, args.feat_seed).is_file():
            raise FileNotFoundError(
                f"Missing {cache_path(fold, args.feat_seed)}. Run: python lora_rag_cache.py --seeds {args.feat_seed}"
            )

    shrink_values = [args.shrink]
    if args.sweep_shrink:
        shrink_values = sorted(set(shrink_values + [0.0, 0.1, 0.3, 0.5, 0.7]))

    results: list[dict] = []
    for shrink in shrink_values:
        ba_list, f1_list = [], []
        for fold in range(1, args.folds + 1):
            data = np.load(cache_path(fold, args.feat_seed))
            x_train = _normalize_rows(data["x_train"])
            x_val = _normalize_rows(data["x_val"])
            y_train, y_val = data["y_train"], data["y_val"]
            ba, mf1, _ = eval_fold(
                x_train, y_train, x_val, y_val, shrink=shrink, tukey_beta=args.tukey_beta
            )
            ba_list.append(ba)
            f1_list.append(mf1)
            print(f"  fold {fold} shrink={shrink} BA={ba:.4f} F1={mf1:.4f}", flush=True)

        row = {
            "method": "mahalanobis",
            "feat_seed": args.feat_seed,
            "shrink": shrink,
            "tukey_beta": args.tukey_beta,
            "ba_mean": float(np.mean(ba_list)),
            "ba_std": float(np.std(ba_list)),
            "f1_mean": float(np.mean(f1_list)),
            "f1_std": float(np.std(f1_list)),
            "per_fold_ba": ba_list,
            "per_fold_f1": f1_list,
        }
        results.append(row)
        print(f"shrink={shrink} BA={row['ba_mean']:.4f} +/- {row['ba_std']:.4f}", flush=True)

    best = max(results, key=lambda r: r["ba_mean"])
    payload = {
        "experiment": "lora_mahalanobis_cv",
        "feat_encoder": "LoRA L2 features (cached)",
        "comparison_lora_linear_cv": 0.668,
        "comparison_lora_rag_majority_k20": 0.584,
        "best": best,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBest shrink={best['shrink']} BA={best['ba_mean']:.4f} -> {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
