# -*- coding: utf-8 -*-
"""Strict CV: fuse multi-seed Linear probs with multi-seed RAG probs (cached features).

No retraining ? uses lora_rag_cache npz files.

  python run_strict_linear_rag_fusion.py --seeds 42,43,44 --concat --k 15
  python run_strict_linear_rag_fusion.py --seeds 42,43,44 --linear-weights 0.7,0.8,0.85,0.9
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
from run_lora_mahalanobis_cv import _normalize_rows
from run_rag_cv import balanced_topk, majority_vote

ROOT = Path(__file__).resolve().parent
NUM_CLASSES = len(CLASS_NAMES)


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


def linear_probs_multiseed(
    fold: int, seeds: list[int], cache_dir: Path, fusion: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_val, [n_val, n_classes] prob matrix)."""
    prob_list: list[np.ndarray] = []
    y_val = None
    for seed in seeds:
        data = np.load(cache_path(fold, seed, cache_dir))
        x_train = _normalize_rows(data["x_train"])
        x_val = _normalize_rows(data["x_val"])
        if y_val is None:
            y_val = data["y_val"]
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(x_train, data["y_train"])
        prob_list.append(clf.predict_proba(x_val))

    if fusion == "prob_avg":
        probs = np.mean(prob_list, axis=0)
    else:
        stacked = np.stack([p.argmax(axis=1) for p in prob_list], axis=0)
        votes = np.zeros((stacked.shape[1], NUM_CLASSES), dtype=np.float64)
        for i in range(stacked.shape[1]):
            counts = np.bincount(stacked[:, i], minlength=NUM_CLASSES)
            votes[i] = counts / counts.sum()
        probs = votes
    return y_val, probs


def rag_probs_all(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    k: int,
) -> np.ndarray:
    probs = np.zeros((len(x_val), NUM_CLASSES), dtype=np.float64)
    for i in range(len(x_val)):
        sims = x_train @ x_val[i]
        nbr = balanced_topk(sims, y_train, k, NUM_CLASSES)
        nbr_labels = y_train[nbr]
        nbr_sims = sims[nbr]
        for lab, sim in zip(nbr_labels, nbr_sims):
            probs[i, int(lab)] += max(float(sim), 0.0)
        row_sum = probs[i].sum()
        if row_sum <= 0:
            probs[i, int(majority_vote(nbr_labels, nbr_sims))] = 1.0
        else:
            probs[i] /= row_sum
    return probs


def eval_weight(
    folds: int,
    seeds: list[int],
    cache_dir: Path,
    k: int,
    linear_weight: float,
    linear_fusion: str,
    concat: bool,
) -> dict:
    ba_list, f1_list = [], []
    for fold in range(1, folds + 1):
        y_val, lin_p = linear_probs_multiseed(fold, seeds, cache_dir, linear_fusion)
        if concat and len(seeds) > 1:
            xt, yt, xv, _ = load_fold_concat(fold, seeds, cache_dir)
        else:
            data = np.load(cache_path(fold, seeds[0], cache_dir))
            xt = _normalize_rows(data["x_train"])
            xv = _normalize_rows(data["x_val"])
            yt = data["y_train"]
        rag_p = rag_probs_all(xt, yt, xv, k)
        fused = linear_weight * lin_p + (1.0 - linear_weight) * rag_p
        preds = fused.argmax(axis=1)
        ba_list.append(balanced_accuracy_score(y_val, preds))
        f1_list.append(f1_score(y_val, preds, average="macro"))

    return {
        "linear_weight": linear_weight,
        "rag_weight": 1.0 - linear_weight,
        "k": k,
        "linear_fusion": linear_fusion,
        "concat": concat,
        "ba_mean": float(np.mean(ba_list)),
        "ba_std": float(np.std(ba_list)),
        "f1_mean": float(np.mean(f1_list)),
        "per_fold_ba": ba_list,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--k", type=int, default=15)
    parser.add_argument("--concat", action="store_true", help="concat seed feats for RAG")
    parser.add_argument(
        "--linear-fusion",
        choices=["vote", "prob_avg"],
        default="prob_avg",
        help="how to combine multi-seed linear before RAG blend",
    )
    parser.add_argument(
        "--linear-weights",
        type=str,
        default="0.5,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95",
    )
    parser.add_argument("--cache-tag", type=str, default="")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "strict_linear_rag_fusion.json",
    )
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    weights = [float(x.strip()) for x in args.linear_weights.split(",") if x.strip()]
    cache_dir = resolve_cache_dir(args.cache_tag.strip() or None)
    concat = args.concat or len(seeds) > 1

    for fold in range(1, args.folds + 1):
        for s in seeds:
            p = cache_path(fold, s, cache_dir)
            if not p.is_file():
                raise FileNotFoundError(f"Missing {p}")

    print(
        f"Linear+RAG fusion: seeds={seeds}, k={args.k}, concat={concat}, "
        f"linear_fusion={args.linear_fusion}, cache={cache_dir.name}",
        flush=True,
    )

    results = []
    for w in weights:
        r = eval_weight(
            args.folds, seeds, cache_dir, args.k, w, args.linear_fusion, concat
        )
        results.append(r)
        print(f"  w={w:.2f} BA={r['ba_mean']:.4f} F1={r['f1_mean']:.4f}", flush=True)

    # Also report linear-only and rag-only baselines
    lin_only = eval_weight(
        args.folds, seeds, cache_dir, args.k, 1.0, args.linear_fusion, concat
    )
    rag_only = eval_weight(
        args.folds, seeds, cache_dir, args.k, 0.0, args.linear_fusion, concat
    )
    best = max(results, key=lambda r: r["ba_mean"])

    payload = {
        "experiment": "strict_linear_rag_fusion",
        "protocol": "cached per-fold LoRA feats; linear prob + RAG prob blend",
        "seeds": seeds,
        "cache_dir": str(cache_dir),
        "linear_only": lin_only,
        "rag_only": rag_only,
        "best": best,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\nBest w={best['linear_weight']:.2f} BA={best['ba_mean']:.4f} "
        f"(linear={lin_only['ba_mean']:.4f}, rag={rag_only['ba_mean']:.4f})",
        flush=True,
    )
    print(f"Saved: {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
