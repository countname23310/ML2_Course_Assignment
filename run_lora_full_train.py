# -*- coding: utf-8 -*-
"""Train LoRA on all 250 labeled images (no test set required).

Uses best_config defaults (r8, e30, cosine, 518px). Saves checkpoint + full feature cache.

  python run_lora_full_train.py --epochs 30 --cosine-lr --input-size 518
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from lora_common import (
    DEFAULT_MODEL,
    LoRAClassifier,
    add_lora_train_args,
    build_lora_backbone,
    compute_class_weights,
    extract_features_loader,
    fold_log_dir,
    make_lora_collate,
    resolve_eval_transform,
    train_config_from_args,
    train_lora_fold,
)
from model_store_utils import apply_hf_offline_env, checkpoint_dir, save_lora_checkpoint, sync_timm_pretrained
from run_cv_baseline import CLASS_NAMES, DATA_ROOT, CellFewShotDataset

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "runs" / "lora_full"
CKPT_DEFAULT = checkpoint_dir("lora_full")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    add_lora_train_args(parser)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--checkpoint-dir", type=Path, default=CKPT_DEFAULT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hf-offline", action="store_true")
    args = parser.parse_args()

    apply_hf_offline_env(args.hf_offline)
    sync_timm_pretrained(args.model)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_cfg = train_config_from_args(args)
    targets = list(train_cfg.target_modules)
    img_size = args.input_size if getattr(args, "input_size", 0) > 0 else None

    eval_transform, data_config = resolve_eval_transform(args.model, img_size)
    dataset = CellFewShotDataset(args.data_root)
    labels = np.array([dataset.samples[i][1] for i in range(len(dataset))])
    n = len(dataset)

    from sklearn.model_selection import StratifiedKFold

    val_loader = None
    train_labels = labels
    if args.val_fraction > 0:
        skf = StratifiedKFold(n_splits=max(2, int(1 / args.val_fraction)), shuffle=True, random_state=args.seed)
        train_idx, val_idx = next(skf.split(np.zeros(n), labels))
        train_set = Subset(dataset, train_idx.tolist())
        val_set = Subset(dataset, val_idx.tolist())
        train_labels = labels[train_idx]
        print(f"Train {len(train_idx)} / internal val {len(val_idx)}", flush=True)
    else:
        train_set = dataset
        val_set = None
        print(f"Train all {n} images", flush=True)

    bb = build_lora_backbone(
        args.model, train_cfg.rank, train_cfg.lora_alpha, train_cfg.lora_dropout, targets, img_size
    ).to(device)
    model = LoRAClassifier(bb, len(CLASS_NAMES)).to(device)

    train_loader = DataLoader(
        train_set,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=make_lora_collate(eval_transform, train_cfg, train=True),
        pin_memory=device.type == "cuda",
    )
    if val_set is not None:
        val_loader = DataLoader(
            val_set,
            batch_size=train_cfg.batch_size,
            shuffle=False,
            collate_fn=make_lora_collate(eval_transform, train_cfg, train=False),
        )
    else:
        val_loader = None

    cfg = replace(
        train_cfg,
        class_weights=compute_class_weights(
            train_labels, len(CLASS_NAMES), getattr(args, "class_weights", "none"), device
        ),
    )
    tb_dir = fold_log_dir(ROOT / "runs", f"lora_full/seed{args.seed}", 1)
    model = train_lora_fold(model, train_loader, val_loader, device, cfg, log_dir=tb_dir)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.checkpoint_dir / f"lora_full_seed{args.seed}.pt"
    save_lora_checkpoint(
        ckpt_path,
        model,
        model_name=args.model,
        train_cfg=train_cfg.__dict__,
        fold=None,
        seed=args.seed,
        extra={"input_size": data_config.get("input_size"), "train_size": n},
    )

    full_loader = DataLoader(
        dataset,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        collate_fn=make_lora_collate(eval_transform, train_cfg, train=False),
    )
    feats, feat_labels = extract_features_loader(model, full_loader, device)
    feat_path = OUT_DIR / f"feats_seed{args.seed}.npz"
    np.savez(feat_path, feats=feats, labels=feat_labels, paths=[str(p) for p, _ in dataset.samples])

    meta = {
        "checkpoint": str(ckpt_path),
        "features": str(feat_path),
        "train_size": n,
        "feat_shape": list(feats.shape),
        "config": train_cfg.__dict__,
        "input_size": data_config.get("input_size"),
    }
    meta_path = OUT_DIR / f"meta_seed{args.seed}.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved ckpt {ckpt_path} feats {feat_path}", flush=True)


if __name__ == "__main__":
    main()
