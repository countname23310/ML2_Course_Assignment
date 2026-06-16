# -*- coding: utf-8 -*-
"""Strict CV using reference transductive.py classifiers on per-fold LoRA features.

Honest protocol:
  - Per-fold LoRA encoder from lora_rag_cache.py (val never seen during training).
  - Classifier: reference SimpleShot / Mahalanobis / PT-MAP with use_combined_mean=False
    (no transductive centering on val/query features).

Transductive note:
  PT-MAP still uses unlabeled query features in soft-EM (reference test protocol);
  flag --allow-transductive-centering to match reference submission centering.

  python run_reference_cv.py --seeds 42,43,44 --methods maha,simpleshot
  python run_reference_cv.py --seeds 42 --methods maha --shrink 0.3 --tukey-beta 0.5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from project_paths import setup_paths  # noqa: E402

setup_paths(include_reference=True)

from transductive import mahalanobis, pt_map, simpleshot  # noqa: E402

from lora_rag_cache import cache_path, resolve_cache_dir
from run_cv_baseline import CLASS_NAMES
from run_lora_mahalanobis_cv import _normalize_rows

NUM_CLASSES = len(CLASS_NAMES)
METHODS = ("simpleshot", "maha", "pt_map")


def load_fold(fold: int, seed: int, cache_dir: Path):
    data = np.load(cache_path(fold, seed, cache_dir))
    return (
        _normalize_rows(data["x_train"]),
        data["y_train"],
        _normalize_rows(data["x_val"]),
        data["y_val"],
    )


def predict_method(
    method: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    *,
    shrink: float,
    tukey_beta: float,
    combined_mean: bool,
    pt_map_iters: int,
    pt_map_lambda: float,
) -> np.ndarray:
    if method == "simpleshot":
        return simpleshot(
            x_train,
            y_train,
            x_val,
            num_classes=NUM_CLASSES,
            tukey_beta=tukey_beta,
            use_combined_mean=combined_mean,
        )
    if method == "maha":
        return mahalanobis(
            x_train,
            y_train,
            x_val,
            num_classes=NUM_CLASSES,
            tukey_beta=tukey_beta,
            use_combined_mean=combined_mean,
            shrink=shrink,
        )
    if method == "pt_map":
        return pt_map(
            x_train,
            y_train,
            x_val,
            num_classes=NUM_CLASSES,
            tukey_beta=tukey_beta,
            n_iter=pt_map_iters,
            lambda_s=pt_map_lambda,
            use_sinkhorn=True,
        )
    raise ValueError(method)


def eval_config(
    method: str,
    seeds: list[int],
    folds: int,
    cache_dir: Path,
    shrink: float,
    tukey_beta: float,
    combined_mean: bool,
    pt_map_iters: int,
    pt_map_lambda: float,
    fusion: str,
) -> dict:
    """fusion: none | vote | prob_avg (multi-seed hard vote only for now)."""
    ba_list, f1_list = [], []
    for fold in range(1, folds + 1):
        seed_preds = []
        y_val = None
        for seed in seeds:
            xt, yt, xv, yv = load_fold(fold, seed, cache_dir)
            if y_val is None:
                y_val = yv
            pred = predict_method(
                method,
                xt,
                yt,
                xv,
                shrink=shrink,
                tukey_beta=tukey_beta,
                combined_mean=combined_mean,
                pt_map_iters=pt_map_iters,
                pt_map_lambda=pt_map_lambda,
            )
            seed_preds.append(pred)

        if len(seed_preds) == 1 or fusion == "none":
            fused = seed_preds[0]
        else:
            stacked = np.stack(seed_preds, axis=0)
            fused = np.zeros(stacked.shape[1], dtype=np.int64)
            for i in range(stacked.shape[1]):
                counts = np.bincount(stacked[:, i], minlength=NUM_CLASSES)
                fused[i] = counts.argmax()

        ba_list.append(float(balanced_accuracy_score(y_val, fused)))
        f1_list.append(float(f1_score(y_val, fused, average="macro")))

    return {
        "method": method,
        "seeds": seeds,
        "fusion": fusion if len(seeds) > 1 else "none",
        "shrink": shrink,
        "tukey_beta": tukey_beta,
        "use_combined_mean": combined_mean,
        "pt_map_iters": pt_map_iters if method == "pt_map" else None,
        "pt_map_lambda": pt_map_lambda if method == "pt_map" else None,
        "ba_mean": float(np.mean(ba_list)),
        "ba_std": float(np.std(ba_list)),
        "f1_mean": float(np.mean(f1_list)),
        "per_fold_ba": ba_list,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reference classifiers on strict per-fold LoRA feats")
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--methods", type=str, default="simpleshot,maha,pt_map")
    parser.add_argument("--shrink", type=float, default=0.3)
    parser.add_argument("--tukey-beta", type=float, default=0.5)
    parser.add_argument(
        "--allow-transductive-centering",
        action="store_true",
        help="use_combined_mean=True (reference test; uses val feats for centering)",
    )
    parser.add_argument("--pt-map-iters", type=int, default=20)
    parser.add_argument("--pt-map-lambda", type=float, default=10.0)
    parser.add_argument("--cache-tag", type=str, default="")
    parser.add_argument(
        "--fusion",
        choices=["vote", "none"],
        default="vote",
        help="multi-seed majority vote",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "reference_strict_cv.json")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    cache_dir = resolve_cache_dir(args.cache_tag.strip() or None)
    combined_mean = args.allow_transductive_centering

    for fold in range(1, args.folds + 1):
        for s in seeds:
            if not cache_path(fold, s, cache_dir).is_file():
                raise FileNotFoundError(
                    f"Missing {cache_path(fold, s, cache_dir)}. Run lora_rag_cache.py first."
                )

    print(
        f"Reference strict CV: methods={methods}, seeds={seeds}, cache={cache_dir.name}, "
        f"combined_mean={combined_mean}",
        flush=True,
    )

    results = []
    for method in methods:
        if method not in METHODS:
            raise ValueError(f"Unknown method {method}; choose from {METHODS}")
        r = eval_config(
            method,
            seeds,
            args.folds,
            cache_dir,
            args.shrink,
            args.tukey_beta,
            combined_mean,
            args.pt_map_iters,
            args.pt_map_lambda,
            args.fusion if len(seeds) > 1 else "none",
        )
        results.append(r)
        print(f"  {method}: BA={r['ba_mean']:.4f} F1={r['f1_mean']:.4f}", flush=True)

    best = max(results, key=lambda x: x["ba_mean"])
    payload = {
        "experiment": "reference_strict_cv",
        "protocol": (
            "per-fold LoRA encoder (strict) + reference transductive.py classifier; "
            "use_combined_mean=False unless --allow-transductive-centering"
        ),
        "comparison_yours": {
            "linear_prob_avg_3seed": 0.688,
            "your_strict_maha_shrink0": 0.604,
            "full_data_maha_transductive": 0.832,
            "reference_submission_maha": 0.835,
        },
        "cache_dir": str(cache_dir),
        "best": best,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBest {best['method']} BA={best['ba_mean']:.4f} -> {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
