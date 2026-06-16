# -*- coding: utf-8 -*-
"""Batch feature+LR 5-fold CV for multiple timm backbones."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import timm
import torch

# Mirror-friendly: caller can set HF_ENDPOINT before import
os.environ.pop("HF_HUB_OFFLINE", None)

from run_cv_baseline import (  # noqa: E402
    CellFewShotDataset,
    DATA_ROOT,
    freeze_backbone,
    run_mode_feature,
)

# (model_name, batch_size) ? skip DINOv2-S (already benchmarked)
DEFAULT_MODELS: list[tuple[str, int]] = [
    # EVA-02 (MIM pretrain)
    ("eva02_tiny_patch14_224.mim_in22k", 32),
    ("eva02_small_patch14_224.mim_in22k", 24),
    ("eva02_base_patch14_224.mim_in22k", 16),
    # ViT (ImageNet / DINO / MAE)
    ("vit_tiny_patch16_224.augreg_in21k_ft_in1k", 32),
    ("vit_small_patch16_224.augreg_in21k_ft_in1k", 32),
    ("vit_base_patch16_224.augreg_in21k_ft_in1k", 16),
    ("vit_base_patch16_224.dino", 16),
    ("vit_base_patch16_224.mae", 16),
]


def parse_models(s: str) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            name, bs = part.rsplit(":", 1)
            out.append((name.strip(), int(bs)))
        else:
            out.append((part, 32))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--models", type=str, default="", help="comma list, optional :batch_size")
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "backbone_sweep_results.json")
    parser.add_argument("--hf-offline", action="store_true")
    args = parser.parse_args()

    if args.hf_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)

    model_list = parse_models(args.models) if args.models else DEFAULT_MODELS
    device = torch.device(args.device)

    # minimal namespace for run_mode_feature
    class NS:
        pass

    ns = NS()
    ns.data_root = args.data_root
    ns.folds = args.folds
    ns.batch_size = args.batch_size
    ns.seed = args.seed
    ns.augment = False
    ns.aug_views = 5
    ns.c = args.c
    ns.max_iter = 2000
    ns.k = 5
    ns.knn_weights = "distance"
    ns.knn_metric = "cosine"
    ns.classifier = "lr"

    results: list[dict] = []
    if args.out.exists():
        try:
            results = json.loads(args.out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            results = []

    for model_name, bs in model_list:
        ns.batch_size = bs
        print(f"\n{'='*60}\n>>> {model_name}  batch={bs}\n{'='*60}", flush=True)
        try:
            backbone = timm.create_model(model_name, pretrained=True, num_classes=0).to(device)
        except Exception as e:
            print(f"LOAD FAIL: {e}", file=sys.stderr)
            results.append({"model": model_name, "error": str(e)})
            args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
            continue

        freeze_backbone(backbone)
        data_config = timm.data.resolve_model_data_config(backbone)
        eval_transform = timm.data.create_transform(**data_config, is_training=False)
        dataset = CellFewShotDataset(args.data_root)
        import numpy as np

        labels = np.array([dataset.samples[i][1] for i in range(len(dataset))])
        feat_dim = getattr(backbone, "num_features", None)

        try:
            res_map = run_mode_feature(ns, backbone, eval_transform, dataset, labels, device)
            lr = res_map["lr"]
            row = {
                "model": model_name,
                "feat_dim": int(feat_dim) if feat_dim else None,
                "ba_mean": lr["balanced_accuracy_mean"],
                "ba_std": lr["balanced_accuracy_std"],
                "f1_mean": lr["macro_f1_mean"],
                "f1_std": lr["macro_f1_std"],
                "per_fold_ba": lr["per_fold_balanced_accuracy"],
                "per_fold_f1": lr["per_fold_macro_f1"],
            }
            print(
                f"OK  BA={row['ba_mean']:.4f}?{row['ba_std']:.4f}  "
                f"F1={row['f1_mean']:.4f}?{row['f1_std']:.4f}",
                flush=True,
            )
            results.append(row)
        except Exception as e:
            print(f"CV FAIL: {e}", file=sys.stderr)
            results.append({"model": model_name, "error": str(e)})

        del backbone
        if device.type == "cuda":
            torch.cuda.empty_cache()
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nSaved: {args.out}")
    ranked = sorted(
        [r for r in results if "ba_mean" in r],
        key=lambda x: x["ba_mean"],
        reverse=True,
    )
    print("\n--- Ranking (BA) ---")
    for r in ranked:
        print(f"  {r['ba_mean']:.4f}  {r['model']}")


if __name__ == "__main__":
    main()
