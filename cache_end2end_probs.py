# -*- coding: utf-8 -*-
"""Cache per-fold val softmax probs from end-to-end LoRA+LN head (strict CV).

Uses fixed cv_seed=42 fold splits (same as lora_rag_cache).

  python cache_end2end_probs.py --seeds 42,43,44 --epochs 30 --cosine-lr
  python run_end2end_seed_fusion.py --seeds 42,43,44
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset

from lora_common import (
    DEFAULT_MODEL,
    LoRAClassifier,
    add_lora_train_args,
    build_lora_backbone,
    compute_class_weights,
    fold_log_dir,
    make_lora_collate,
    resolve_eval_transform,
    train_config_from_args,
    train_lora_fold,
)
from model_store_utils import apply_hf_offline_env, sync_timm_pretrained
from run_cv_baseline import CLASS_NAMES, DATA_ROOT, CellFewShotDataset

ROOT = Path(__file__).resolve().parent
PROB_DIR = ROOT / "runs" / "end2end_probs"


def prob_path(fold: int, seed: int, out_dir: Path) -> Path:
    return out_dir / f"fold{fold}_seed{seed}.npz"


@torch.no_grad()
def predict_proba_loader(model: LoRAClassifier, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        chunks.append(F.softmax(logits, dim=1).float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cv-seed", type=int, default=42)
    parser.add_argument("--seeds", type=str, default="42,43,44")
    add_lora_train_args(parser)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hf-offline", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out-dir", type=Path, default=PROB_DIR)
    args = parser.parse_args()

    apply_hf_offline_env(args.hf_offline)
    sync_timm_pretrained(args.model)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    train_cfg = train_config_from_args(args)
    targets = list(train_cfg.target_modules)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    img_size = args.input_size if getattr(args, "input_size", 0) > 0 else None
    eval_transform, data_config = resolve_eval_transform(args.model, img_size)
    print(f"Input size: {data_config.get('input_size')}", flush=True)

    dataset = CellFewShotDataset(args.data_root)
    labels = np.array([dataset.samples[i][1] for i in range(len(dataset))])
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.cv_seed)
    folds = list(skf.split(np.zeros(len(labels)), labels))

    for seed in seeds:
        for fold, (train_idx, val_idx) in enumerate(folds, start=1):
            out = prob_path(fold, seed, args.out_dir)
            if out.is_file():
                print(f"[skip] {out.name}", flush=True)
                continue

            print(f"\n=== end2end probs fold {fold}/{args.folds} seed {seed} ===", flush=True)
            torch.manual_seed(seed)
            np.random.seed(seed)

            train_set = Subset(dataset, train_idx.tolist())
            val_set = Subset(dataset, val_idx.tolist())
            y_train = labels[train_idx]
            y_val = labels[val_idx]

            bb = build_lora_backbone(
                args.model, train_cfg.rank, train_cfg.lora_alpha, train_cfg.lora_dropout, targets, img_size
            ).to(device)
            clf = LoRAClassifier(bb, len(CLASS_NAMES), head_dropout=train_cfg.head_dropout).to(device)

            train_loader = DataLoader(
                train_set,
                batch_size=train_cfg.batch_size,
                shuffle=True,
                num_workers=0,
                collate_fn=make_lora_collate(eval_transform, train_cfg, train=True),
                pin_memory=device.type == "cuda",
            )
            val_loader = DataLoader(
                val_set,
                batch_size=train_cfg.batch_size,
                shuffle=False,
                collate_fn=make_lora_collate(eval_transform, train_cfg, train=False),
            )
            fold_cfg = replace(
                train_cfg,
                class_weights=compute_class_weights(
                    y_train, len(CLASS_NAMES), args.class_weights, device
                ),
            )
            clf = train_lora_fold(
                clf,
                train_loader,
                val_loader,
                device,
                fold_cfg,
                log_dir=fold_log_dir(args.out_dir.parent, f"end2end_probs_seed{seed}", fold),
            )
            val_proba = predict_proba_loader(clf, val_loader, device)

            np.savez(
                out,
                val_proba=val_proba,
                y_val=y_val,
                train_idx=train_idx,
                val_idx=val_idx,
                seed=seed,
                fold=fold,
            )
            print(f"Saved {out.name} val_proba={val_proba.shape}", flush=True)
            del clf, bb
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print(f"\nDone. -> {args.out_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
