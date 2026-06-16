# -*- coding: utf-8 -*-
"""High-priority Linear optimizations on strict CV cached features.

  python run_linear_optimizations.py
  python run_linear_optimizations.py --seeds 42,43,44,45,46
  python run_linear_optimizations.py --skip-c-sweep
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score

from lora_rag_cache import DEFAULT_CACHE_DIR, cache_path, resolve_cache_dir
from run_cv_baseline import CLASS_NAMES
from run_strict_maha_fusion import (
    fusion_prob_average,
    load_fold_features,
    run_linear_fusion,
)

ROOT = Path(__file__).resolve().parent
NUM_CLASSES = len(CLASS_NAMES)


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-8)


def load_fold_concat(fold: int, seeds: list[int], cache_dir: Path):
    arrs = [np.load(cache_path(fold, s, cache_dir)) for s in seeds]
    y_train = arrs[0]["y_train"]
    y_val = arrs[0]["y_val"]
    if len(arrs) == 1:
        xt = _normalize_rows(arrs[0]["x_train"])
        xv = _normalize_rows(arrs[0]["x_val"])
    else:
        xt = np.concatenate([_normalize_rows(a["x_train"]) for a in arrs], axis=1)
        xv = np.concatenate([_normalize_rows(a["x_val"]) for a in arrs], axis=1)
        xt = xt / np.maximum(np.linalg.norm(xt, axis=1, keepdims=True), 1e-8)
        xv = xv / np.maximum(np.linalg.norm(xv, axis=1, keepdims=True), 1e-8)
    return xt, y_train, xv, y_val


def linear_proba(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    *,
    C: float = 1.0,
) -> np.ndarray:
    clf = LogisticRegression(max_iter=2000, C=C)
    clf.fit(x_train, y_train)
    return clf.predict_proba(x_val)


def eval_c_sweep(
    seeds: list[int],
    folds: int,
    cache_dir: Path,
    c_values: list[float],
    fusion: str = "prob_avg",
) -> list[dict]:
    results = []
    for C in c_values:
        ba_list, f1_list = [], []
        for fold in range(1, folds + 1):
            seed_probs: list[np.ndarray] = []
            y_val = None
            for seed in seeds:
                xt, yt, xv, yv = load_fold_features(fold, seed, cache_dir)
                if y_val is None:
                    y_val = yv
                seed_probs.append(linear_proba(xt, yt, xv, C=C))
            if fusion == "prob_avg":
                pred = fusion_prob_average(seed_probs)
            else:
                pred = np.stack([p.argmax(axis=1) for p in seed_probs], axis=0)
                pred = np.apply_along_axis(
                    lambda row: np.bincount(row, minlength=NUM_CLASSES).argmax(), 0, pred
                )
            ba_list.append(float(balanced_accuracy_score(y_val, pred)))
            f1_list.append(float(f1_score(y_val, pred, average="macro")))
        results.append(
            {
                "arm": "linear_c_sweep",
                "C": C,
                "seeds": seeds,
                "fusion": fusion,
                "ba_mean": float(np.mean(ba_list)),
                "ba_std": float(np.std(ba_list)),
                "f1_mean": float(np.mean(f1_list)),
                "per_fold_ba": ba_list,
            }
        )
        print(f"  C={C:g} BA={results[-1]['ba_mean']:.4f}", flush=True)
    return results


def eval_concat_lr(
    seeds: list[int],
    folds: int,
    cache_dir: Path,
    *,
    C: float = 1.0,
) -> dict:
    ba_list, f1_list = [], []
    for fold in range(1, folds + 1):
        xt, yt, xv, yv = load_fold_concat(fold, seeds, cache_dir)
        pred = linear_proba(xt, yt, xv, C=C).argmax(axis=1)
        ba_list.append(float(balanced_accuracy_score(yv, pred)))
        f1_list.append(float(f1_score(yv, pred, average="macro")))
        print(f"  fold {fold} concat LR BA={ba_list[-1]:.4f}", flush=True)
    return {
        "arm": "linear_concat_lr",
        "seeds": seeds,
        "feat_dim": 384 * len(seeds),
        "C": C,
        "ba_mean": float(np.mean(ba_list)),
        "ba_std": float(np.std(ba_list)),
        "f1_mean": float(np.mean(f1_list)),
        "per_fold_ba": ba_list,
    }


def ensure_caches(seeds: list[int], folds: int, cache_dir: Path) -> list[int]:
    missing = []
    for s in seeds:
        for fold in range(1, folds + 1):
            if not cache_path(fold, s, cache_dir).is_file():
                missing.append(s)
                break
    return sorted(set(missing))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="42,43,44,45,46")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--cache-tag", type=str, default="")
    ap.add_argument(
        "--c-values",
        type=str,
        default="0.05,0.1,0.25,0.5,1,2,4,10",
    )
    ap.add_argument("--skip-c-sweep", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "linear_optimizations.json")
    cli = ap.parse_args()

    seeds = [int(s.strip()) for s in cli.seeds.split(",") if s.strip()]
    c_values = [float(x.strip()) for x in cli.c_values.split(",") if x.strip()]
    cache_dir = resolve_cache_dir(cli.cache_tag.strip() or None)

    missing = ensure_caches(seeds, cli.folds, cache_dir)
    if missing:
        print(f"[warn] missing cache for seeds {missing}; those arms will be skipped", flush=True)

    available = [s for s in seeds if s not in missing]
    results: list[dict] = []

    baseline_seeds = [s for s in [42, 43, 44] if s in available]
    if baseline_seeds:
        print(f"\n=== baseline prob_avg seeds={baseline_seeds} ===", flush=True)
        r = run_linear_fusion(baseline_seeds, cli.folds, fusion="prob_avg", cache_dir=cache_dir)
        r["arm"] = "linear_prob_avg_baseline"
        results.append(r)

    if not cli.skip_c_sweep and baseline_seeds:
        print(f"\n=== C sweep (fusion=prob_avg) seeds={baseline_seeds} ===", flush=True)
        sweep = eval_c_sweep(baseline_seeds, cli.folds, cache_dir, c_values)
        results.extend(sweep)
        best_c = max(sweep, key=lambda x: x["ba_mean"])
        print(f"  best C={best_c['C']} BA={best_c['ba_mean']:.4f}", flush=True)

        print(f"\n=== concat LR seeds={baseline_seeds} C=1.0 ===", flush=True)
        results.append(eval_concat_lr(baseline_seeds, cli.folds, cache_dir, C=1.0))
        if sweep:
            best_C = best_c["C"]
            if best_C != 1.0:
                print(f"\n=== concat LR seeds={baseline_seeds} C={best_C} ===", flush=True)
                results.append(
                    eval_concat_lr(baseline_seeds, cli.folds, cache_dir, C=best_C)
                )

    five_seed = [s for s in [42, 43, 44, 45, 46] if s in available]
    if len(five_seed) >= 4:
        print(f"\n=== 5-seed prob_avg seeds={five_seed} ===", flush=True)
        r = run_linear_fusion(five_seed, cli.folds, fusion="prob_avg", cache_dir=cache_dir)
        r["arm"] = f"linear_prob_avg_{len(five_seed)}seed"
        results.append(r)

    payload = {
        "experiment": "linear_high_priority",
        "protocol": "strict CV cached LoRA feats + sklearn LR",
        "cache_dir": str(cache_dir),
        "requested_seeds": seeds,
        "available_seeds": available,
        "missing_seeds": missing,
        "results": results,
        "best": max(results, key=lambda x: x["ba_mean"]) if results else None,
    }
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    cli.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if payload["best"]:
        b = payload["best"]
        print(
            f"\n[ok] best {b.get('arm', b.get('mode'))} BA={b['ba_mean']:.4f} -> {cli.out.resolve()}",
            flush=True,
        )


if __name__ == "__main__":
    main()
