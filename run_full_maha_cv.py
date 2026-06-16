# -*- coding: utf-8 -*-
"""Mahalanobis CV using features from full-data LoRA model (reference-like protocol).

Train first: python run_lora_full_train.py --epochs 30 --cosine-lr --input-size 518

  python run_full_maha_cv.py --feat-seed 42
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from week15_data import CLASS_NAMES, DATA_ROOT, CellFewShotDataset

ROOT = Path(__file__).resolve().parent
FEAT_PATH = ROOT / "runs" / "lora_full" / "feats_seed{seed}.npz"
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
    num_classes: int = NUM_CLASSES,
    shrink: float = 0.3,
    tukey_beta: float = 0.5,
) -> np.ndarray:
    global_cov = np.cov(train_feats, rowvar=False)
    if global_cov.ndim == 0:
        global_cov = np.array([[float(global_cov)]], dtype=np.float64)

    inv_cache: list[np.ndarray | None] = []
    mean_cache: list[np.ndarray | None] = []
    for c in range(num_classes):
        xc = tukey_trim_class(train_feats[train_labels == c], tukey_beta)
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feat-seed", type=int, default=42)
    parser.add_argument("--cv-seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--shrink", type=float, default=0.0)
    parser.add_argument("--tukey-beta", type=float, default=2.0)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "full_maha_cv.json")
    args = parser.parse_args()

    feat_file = Path(str(FEAT_PATH).format(seed=args.feat_seed))
    if not feat_file.is_file():
        raise FileNotFoundError(f"Missing {feat_file}. Run run_lora_full_train.py first.")

    data = np.load(feat_file)
    feats, labels = data["feats"], data["labels"]
    dataset = CellFewShotDataset(DATA_ROOT)
    assert len(dataset) == len(labels)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.cv_seed)
    ba_list, f1_list = [], []
    for fold, (tr, va) in enumerate(skf.split(np.zeros(len(labels)), labels), start=1):
        pred = mahalanobis_predict(
            feats[tr], labels[tr], feats[va], shrink=args.shrink, tukey_beta=args.tukey_beta
        )
        ba = balanced_accuracy_score(labels[va], pred)
        mf1 = f1_score(labels[va], pred, average="macro")
        ba_list.append(float(ba))
        f1_list.append(float(mf1))
        print(f"fold {fold} BA={ba:.4f} F1={mf1:.4f}", flush=True)

    payload = {
        "experiment": "full_lora_mahalanobis_cv",
        "protocol": "single full-data LoRA encoder + 5-fold label split",
        "feat_file": str(feat_file),
        "shrink": args.shrink,
        "tukey_beta": args.tukey_beta,
        "ba_mean": float(np.mean(ba_list)),
        "ba_std": float(np.std(ba_list)),
        "f1_mean": float(np.mean(f1_list)),
        "f1_std": float(np.std(f1_list)),
        "per_fold_ba": ba_list,
        "comparison_per_fold_lora_maha": 0.604,
        "comparison_per_fold_lora_linear": 0.668,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Full-model Mahalanobis CV BA={payload['ba_mean']:.4f} -> {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
