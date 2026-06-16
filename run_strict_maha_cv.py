# -*- coding: utf-8 -*-
"""Strict Mahalanobis CV: per-fold LoRA encoder (no full-data / transductive bias).

Protocol (pessimistic / honest CV):
  - For each fold: train LoRA **only on that fold's train split** (val images never seen).
  - Extract L2-normalized features from that fold's LoRA.
  - Fit class Mahalanobis stats on train feats only; predict val feats.
  - No label leakage; encoder is not shared across folds.

This differs from run_full_maha_cv.py, which uses one LoRA trained on all 250 images
(same encoder for every fold — optimistic / transductive).

Prerequisites (or use --ensure-cache):
  python lora_rag_cache.py --seeds 42 --epochs 30 --cosine-lr --input-size 518

Run:
  python run_strict_maha_cv.py --feat-seed 42
  python run_strict_maha_cv.py --feat-seed 42 --sweep
  python run_strict_maha_cv.py --feat-seed 42 --ensure-cache
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from lora_rag_cache import CACHE_DIR, cache_path
from run_lora_mahalanobis_cv import _normalize_rows, eval_fold

ROOT = Path(__file__).resolve().parent


def ensure_feature_cache(seed: int, folds: int, hf_offline: bool) -> None:
    missing = [f for f in range(1, folds + 1) if not cache_path(f, seed).is_file()]
    if not missing:
        return
    cmd = [
        sys.executable,
        str(ROOT / "lora_rag_cache.py"),
        "--seeds",
        str(seed),
        "--folds",
        str(folds),
        "--epochs",
        "30",
        "--cosine-lr",
        "--input-size",
        "518",
    ]
    if hf_offline:
        cmd.append("--hf-offline")
    else:
        cmd.append("--allow-download")
    print(f"[cache] missing folds {missing}; running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def run_cv(
    *,
    feat_seed: int,
    folds: int,
    shrink: float,
    tukey_beta: float,
    shrink_grid: list[float] | None,
    tukey_grid: list[float] | None,
) -> list[dict]:
    shrink_values = shrink_grid or [shrink]
    tukey_values = tukey_grid or [tukey_beta]
    results: list[dict] = []

    for tk in tukey_values:
        for sh in shrink_values:
            ba_list, f1_list = [], []
            for fold in range(1, folds + 1):
                data = np.load(cache_path(fold, feat_seed))
                x_train = _normalize_rows(data["x_train"])
                x_val = _normalize_rows(data["x_val"])
                ba, mf1, _ = eval_fold(
                    x_train,
                    data["y_train"],
                    x_val,
                    data["y_val"],
                    shrink=sh,
                    tukey_beta=tk,
                )
                ba_list.append(ba)
                f1_list.append(mf1)
                print(f"  fold {fold} shrink={sh} tukey={tk} BA={ba:.4f} F1={mf1:.4f}", flush=True)

            results.append(
                {
                    "method": "mahalanobis_strict",
                    "protocol": "per_fold_lora_encoder + train-only maha stats",
                    "feat_seed": feat_seed,
                    "shrink": sh,
                    "tukey_beta": tk,
                    "ba_mean": float(np.mean(ba_list)),
                    "ba_std": float(np.std(ba_list)),
                    "f1_mean": float(np.mean(f1_list)),
                    "f1_std": float(np.std(f1_list)),
                    "per_fold_ba": ba_list,
                    "per_fold_f1": f1_list,
                }
            )
            print(
                f"shrink={sh} tukey={tk} BA={results[-1]['ba_mean']:.4f} "
                f"+/- {results[-1]['ba_std']:.4f}",
                flush=True,
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict per-fold LoRA + Mahalanobis CV")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--feat-seed", type=int, default=42)
    parser.add_argument("--shrink", type=float, default=0.0)
    parser.add_argument("--tukey-beta", type=float, default=2.0)
    parser.add_argument(
        "--ensure-cache",
        action="store_true",
        help="run lora_rag_cache.py if fold npz missing",
    )
    parser.add_argument(
        "--hf-offline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="require local DINO weights (default on; server has no HF access)",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="grid shrink in {0,0.1,0.3,0.5} x tukey in {0,1,2,3}",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "strict_maha_cv.json")
    args = parser.parse_args()

    if args.ensure_cache:
        ensure_feature_cache(args.feat_seed, args.folds, args.hf_offline)

    for fold in range(1, args.folds + 1):
        if not cache_path(fold, args.feat_seed).is_file():
            raise FileNotFoundError(
                f"Missing {cache_path(fold, args.feat_seed)}.\n"
                "Option A ? upload pre-built cache from local:\n"
                "  runs/lora_rag_feats/fold{1..5}_seed42.npz\n"
                "Option B ? train on server (needs DINO weights offline):\n"
                "  model_store/timm/vit_small_patch14_dinov2.lvd142m/model.safetensors\n"
                "  python lora_rag_cache.py --seeds 42 --epochs 30 --cosine-lr --input-size 518 --hf-offline\n"
                "Or: python run_strict_maha_cv.py --ensure-cache"
            )

    shrink_grid = None
    tukey_grid = None
    if args.sweep:
        shrink_grid = [0.0, 0.1, 0.3, 0.5]
        tukey_grid = [0.0, 1.0, 2.0, 3.0]

    results = run_cv(
        feat_seed=args.feat_seed,
        folds=args.folds,
        shrink=args.shrink,
        tukey_beta=args.tukey_beta,
        shrink_grid=shrink_grid,
        tukey_grid=tukey_grid,
    )
    best = max(results, key=lambda r: r["ba_mean"])

    payload = {
        "experiment": "strict_maha_cv",
        "protocol": (
            "Each fold: train LoRA on train split only -> encode train/val -> "
            "Mahalanobis on train stats -> predict val. No full-data encoder."
        ),
        "feat_cache_dir": str(CACHE_DIR),
        "comparison_full_data_maha_ba": 0.832,
        "comparison_full_data_note": "full_lora encoder sees all images (transductive)",
        "comparison_lora_linear_strict_cv_ba": 0.668,
        "best": best,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\nBest shrink={best['shrink']} tukey={best['tukey_beta']} "
        f"BA={best['ba_mean']:.4f} -> {args.out.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
