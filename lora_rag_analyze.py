# -*- coding: utf-8 -*-
"""Analyze cached LoRA features for RAG: k sweep, voting schemes, multi-seed concat.

Run lora_rag_cache.py first.

  python lora_rag_analyze.py --seeds 42
  python lora_rag_analyze.py --seeds 42,43,44 --concat
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

from run_cv_baseline import CLASS_NAMES
from run_rag_cv import balanced_topk, majority_vote

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "runs" / "lora_rag_feats"
NUM_CLASSES = len(CLASS_NAMES)


def cache_path(fold: int, seed: int) -> Path:
    return CACHE_DIR / f"fold{fold}_seed{seed}.npz"


def load_fold(fold: int, seeds: list[int], concat: bool):
    """Return (x_train, y_train, x_val, y_val). Concat seeds along feature dim if requested."""
    arrs = [np.load(cache_path(fold, s)) for s in seeds]
    y_train = arrs[0]["y_train"]
    y_val = arrs[0]["y_val"]
    if concat and len(arrs) > 1:
        xt = np.concatenate([a["x_train"] for a in arrs], axis=1)
        xv = np.concatenate([a["x_val"] for a in arrs], axis=1)
        xt = xt / np.maximum(np.linalg.norm(xt, axis=1, keepdims=True), 1e-8)
        xv = xv / np.maximum(np.linalg.norm(xv, axis=1, keepdims=True), 1e-8)
        return xt, y_train, xv, y_val
    return arrs[0]["x_train"], y_train, arrs[0]["x_val"], y_val


def vote(nbr_labels, nbr_sims, scheme: str, temp: float) -> int:
    probs = np.zeros(NUM_CLASSES, dtype=np.float64)
    if scheme == "sim_sum":
        for lab, sim in zip(nbr_labels, nbr_sims):
            probs[int(lab)] += max(float(sim), 0.0)
    elif scheme == "softmax":
        w = np.exp(np.asarray(nbr_sims) / temp)
        for lab, ww in zip(nbr_labels, w):
            probs[int(lab)] += float(ww)
    else:
        raise ValueError(scheme)
    if probs.sum() <= 0:
        return int(majority_vote(nbr_labels, nbr_sims))
    return int(probs.argmax())


def eval_config(folds_data, k: int, scheme: str, temp: float) -> dict:
    ba_list, f1_list = [], []
    for xt, yt, xv, yv in folds_data:
        preds = []
        for i in range(len(xv)):
            sims = xt @ xv[i]
            nbr = balanced_topk(sims, yt, k, NUM_CLASSES)
            preds.append(vote(yt[nbr], sims[nbr], scheme, temp))
        ba_list.append(balanced_accuracy_score(yv, preds))
        f1_list.append(f1_score(yv, preds, average="macro"))
    return {
        "k": k,
        "scheme": scheme,
        "temp": temp if scheme == "softmax" else None,
        "ba_mean": float(np.mean(ba_list)),
        "ba_std": float(np.std(ba_list)),
        "f1_mean": float(np.mean(f1_list)),
        "f1_std": float(np.std(f1_list)),
        "per_fold_ba": ba_list,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--concat", action="store_true", help="concat multi-seed features")
    parser.add_argument("--k-values", type=str, default="3,5,7,10,15,20")
    parser.add_argument("--temps", type=str, default="0.05,0.1,0.2")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "lora_rag_sweep.json")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    k_values = [int(x.strip()) for x in args.k_values.split(",") if x.strip()]
    temps = [float(x.strip()) for x in args.temps.split(",") if x.strip()]

    for fold in range(1, args.folds + 1):
        for s in seeds:
            if not cache_path(fold, s).is_file():
                raise FileNotFoundError(f"Missing cache: {cache_path(fold, s)}. Run lora_rag_cache.py")

    folds_data = [load_fold(fold, seeds, args.concat) for fold in range(1, args.folds + 1)]
    feat_dim = folds_data[0][0].shape[1]
    print(f"seeds={seeds} concat={args.concat} feat_dim={feat_dim}", flush=True)

    results = []
    for k in k_values:
        r = eval_config(folds_data, k, "sim_sum", 0.0)
        results.append(r)
        print(f"  k={k:2d} sim_sum     BA={r['ba_mean']:.4f}", flush=True)
        for t in temps:
            r = eval_config(folds_data, k, "softmax", t)
            results.append(r)
            print(f"  k={k:2d} softmax t={t} BA={r['ba_mean']:.4f}", flush=True)

    best = max(results, key=lambda r: r["ba_mean"])
    payload = {
        "experiment": "lora_rag_sweep",
        "pipeline": 3,
        "seeds": seeds,
        "concat": args.concat,
        "feat_dim": feat_dim,
        "best": best,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\nBest: k={best['k']} {best['scheme']} t={best['temp']} BA={best['ba_mean']:.4f}"
        f"  -> {args.out.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
