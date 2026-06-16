# -*- coding: utf-8 -*-
"""Sweep RAG majority-vote k (fast, no LLM)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import timm
import torch
from model_store_utils import apply_project_cache_env, load_timm_backbone
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from tqdm import tqdm

from run_cv_baseline import (
    DATA_ROOT,
    CellFewShotDataset,
    extract_features_loader,
    freeze_backbone,
    make_collate,
)
from run_rag_cv import balanced_topk, majority_vote

ROOT = Path(__file__).resolve().parent
DEFAULT_ENCODER = "vit_small_patch14_dinov2.lvd142m"


def run_k(
    feats: np.ndarray,
    labels: np.ndarray,
    k: int,
    folds: int,
    seed: int,
) -> dict:
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    ba_list, f1_list = [], []
    for tr, va in skf.split(np.zeros(len(labels)), labels):
        train_feats = feats[tr]
        train_labels = labels[tr]
        preds = []
        for vi in va:
            q = feats[vi : vi + 1]
            sims = (train_feats @ q.T).squeeze(1)
            nbr_idx = balanced_topk(sims, train_labels, k)
            nbr_labels = train_labels[nbr_idx]
            nbr_sims = sims[nbr_idx]
            preds.append(majority_vote(nbr_labels, nbr_sims))
        y_val = labels[va]
        ba_list.append(balanced_accuracy_score(y_val, preds))
        f1_list.append(f1_score(y_val, preds, average="macro"))
    return {
        "mode": "majority",
        "k": k,
        "ba_mean": float(np.mean(ba_list)),
        "ba_std": float(np.std(ba_list)),
        "f1_mean": float(np.mean(f1_list)),
        "f1_std": float(np.std(f1_list)),
        "per_fold_ba": ba_list,
        "per_fold_f1": f1_list,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--encoder", default=DEFAULT_ENCODER)
    parser.add_argument("--k-values", default="3,5,7,10,15,20")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "rag_k_sweep.json")
    args = parser.parse_args()

    apply_project_cache_env()
    device = torch.device(args.device)
    k_values = [int(x.strip()) for x in args.k_values.split(",") if x.strip()]

    backbone = load_timm_backbone(args.encoder, num_classes=0).to(device)
    freeze_backbone(backbone)
    data_config = timm.data.resolve_model_data_config(backbone)
    eval_transform = timm.data.create_transform(**data_config, is_training=False)

    dataset = CellFewShotDataset(args.data_root)
    labels = np.array([dataset.samples[i][1] for i in range(len(dataset))])
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=make_collate(eval_transform, False, None),
        pin_memory=device.type == "cuda",
    )
    print("Extracting embeddings (once) ...", flush=True)
    feats, _ = extract_features_loader(backbone, loader, device)
    del backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()

    results = []
    for k in k_values:
        row = run_k(feats, labels, k, args.folds, args.seed)
        row["encoder"] = args.encoder
        row["pipeline"] = 3
        results.append(row)
        print(f"  k={k:2d}  BA={row['ba_mean']:.4f} +/- {row['ba_std']:.4f}", flush=True)

    best = max(results, key=lambda r: r["ba_mean"])
    payload = {
        "experiment": "rag_k_sweep",
        "encoder": args.encoder,
        "best_k": best["k"],
        "best_ba_mean": best["ba_mean"],
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBest k={best['k']}  BA={best['ba_mean']:.4f}  -> {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
