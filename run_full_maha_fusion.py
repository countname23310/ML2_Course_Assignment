# -*- coding: utf-8 -*-
"""Multi-seed full-data Mahalanobis ensemble.

Usage:
  python run_full_maha_fusion.py --seeds 42,43,44 --shrink 0.3 --tukey-beta 0.5
  python run_full_maha_fusion.py --seeds 42,43,44 --sweep-shrink
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from run_full_maha_cv import mahalanobis_predict, _class_cov, tukey_trim_class
from week15_data import CLASS_NAMES, DATA_ROOT, CellFewShotDataset

ROOT = Path(__file__).resolve().parent
NUM_CLASSES = len(CLASS_NAMES)


def load_full_feats(seed: int):
    feat_file = ROOT / "runs" / "lora_full" / f"feats_seed{seed}.npz"
    if not feat_file.is_file():
        raise FileNotFoundError(f"Missing {feat_file}. Run: python run_lora_full_train.py --seed {seed} --epochs 30 --cosine-lr --input-size 518")
    data = np.load(feat_file)
    return data["feats"], data["labels"]


def maha_fusion_predict(
    feat_list: list[np.ndarray],
    labels: np.ndarray,
    test_idx: np.ndarray,
    *,
    shrink: float,
    tukey_beta: float,
    weights: list[float] | None = None,
) -> np.ndarray:
    """Weighted average of Mahalanobis distances across multiple feature sets."""
    n_models = len(feat_list)
    weights = weights or [1.0 / n_models] * n_models
    
    # For each fold, collect distance matrices from each model
    fold_preds = []
    
    for fold_feats, w in zip(feat_list, weights):
        train_feats, test_feats = fold_feats[train_idx], fold_feats[test_idx]
        y_train = labels[train_idx]
        
        # Compute per-class Mahalanobis distances
        global_cov = np.cov(train_feats, rowvar=False)
        if global_cov.ndim == 0:
            global_cov = np.array([[float(global_cov)]], dtype=np.float64)
        
        # Pre-compute class stats
        mean_cache = []
        inv_cache = []
        for c in range(NUM_CLASSES):
            xc = tukey_trim_class(train_feats[y_train == c], tukey_beta)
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
        
        # Compute distances for test samples
        dists = np.zeros((len(test_feats), NUM_CLASSES))
        for i, x in enumerate(test_feats):
            for c in range(NUM_CLASSES):
                mu, inv = mean_cache[c], inv_cache[c]
                if mu is None or inv is None:
                    dists[i, c] = 1e9
                else:
                    diff = x - mu
                    dists[i, c] = float(diff @ inv @ diff)
        fold_preds.append(dists * w)
    
    # Sum weighted distances, predict min
    total_dists = np.sum(fold_preds, axis=0)
    return total_dists.argmin(axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="42", help="comma-separated seeds")
    parser.add_argument("--shrink", type=float, default=0.0)
    parser.add_argument("--tukey-beta", type=float, default=2.0)
    parser.add_argument("--sweep-shrink", action="store_true", help="try shrink in [0, 0.1, 0.3, 0.5]")
    parser.add_argument("--cv-seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "full_maha_fusion.json")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    print(f"Loading features for seeds: {seeds}")
    
    feat_list = []
    labels = None
    for seed in seeds:
        feats, labs = load_full_feats(seed)
        feat_list.append(feats)
        if labels is None:
            labels = labs
        else:
            assert np.array_equal(labels, labs), f"Seed {seed} label mismatch"
    
    dataset = CellFewShotDataset(DATA_ROOT)
    assert len(dataset) == len(labels)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.cv_seed)
    
    shrink_values = [0.0, 0.1, 0.3, 0.5] if args.sweep_shrink else [args.shrink]
    best_overall = None
    results = []

    for shrink in shrink_values:
        print(f"\n=== shrink={shrink}, tukey={args.tukey_beta} ===")
        ba_list, f1_list = [], []
        
        for fold, (tr, va) in enumerate(skf.split(np.zeros(len(labels)), labels), start=1):
            pred = maha_fusion_predict(
                feat_list, labels, va,
                shrink=shrink, tukey_beta=args.tukey_beta
            )
            ba = balanced_accuracy_score(labels[va], pred)
            mf1 = f1_score(labels[va], pred, average="macro")
            ba_list.append(float(ba))
            f1_list.append(float(mf1))
            print(f"  fold {fold} BA={ba:.4f} F1={mf1:.4f}")
        
        mean_ba = float(np.mean(ba_list))
        result = {
            "seeds": seeds,
            "shrink": shrink,
            "tukey_beta": args.tukey_beta,
            "ba_mean": mean_ba,
            "ba_std": float(np.std(ba_list)),
            "f1_mean": float(np.mean(f1_list)),
            "per_fold_ba": ba_list,
        }
        results.append(result)
        print(f"  Mean BA={mean_ba:.4f}")
        
        if best_overall is None or mean_ba > best_overall["ba_mean"]:
            best_overall = result

    payload = {
        "experiment": "full_maha_multi_seed_fusion",
        "protocol": "single LoRA encoders (full-data, multi-seed) + Mahalanobis fusion",
        "best": best_overall,
        "results": results,
        "comparison_single_seed_42": 0.832,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBest: seeds={best_overall['seeds']} shrink={best_overall['shrink']} BA={best_overall['ba_mean']:.4f}")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
