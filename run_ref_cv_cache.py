# -*- coding: utf-8 -*-
"""Cache reference train_lora per-fold backbone features for controlled CV ablation.

Uses refrence/train_lora.py (vits14, offline timm) on the same StratifiedKFold
split as lora_rag_cache.py (cv_seed=42 by default).

  python run_ref_cv_cache.py --seeds 42
  python run_ref_cv_cache.py --lora-r 32 --lora-alpha 64 --image-size 518
"""
from __future__ import annotations

import argparse
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from project_paths import setup_paths  # noqa: E402

setup_paths(include_reference=True)

from data import list_train_samples  # noqa: E402
from model_store_utils import apply_hf_offline_env, apply_project_cache_env  # noqa: E402
from run_reference_pipeline import _patch_offline_timm, extract_backbone_feats  # noqa: E402

import train_lora as tl  # noqa: E402

CACHE_DIR = ROOT / "runs" / "ref_cv_feats"


def cache_path(fold: int, seed: int, cache_dir: Path) -> Path:
    return cache_dir / f"fold{fold}_seed{seed}.npz"


def build_train_args(cli: argparse.Namespace, seed: int) -> Namespace:
    return Namespace(
        seed=seed,
        backbone=cli.backbone,
        image_size=cli.image_size,
        epochs=cli.epochs,
        batch_size=cli.batch_size,
        lr=cli.lr,
        lr_head=cli.lr_head,
        weight_decay=cli.weight_decay,
        label_smoothing=cli.label_smoothing,
        grad_clip=cli.grad_clip,
        lora_r=cli.lora_r,
        lora_alpha=cli.lora_alpha,
        lora_dropout=cli.lora_dropout,
        lora_mlp=cli.lora_mlp,
        dora=cli.dora,
        lora_init=cli.lora_init,
        ema=cli.ema,
        ema_decay=cli.ema_decay,
        hed_aug=cli.hed_aug,
        hed_sigma=cli.hed_sigma,
        hed_bias=cli.hed_bias,
        head_dropout=cli.head_dropout,
        mixup=cli.mixup,
        cutmix=cli.cutmix,
        num_workers=cli.num_workers,
        verbose=cli.verbose,
        init_ckpt=None,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--out-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--cv-seed", type=int, default=42)
    ap.add_argument("--seeds", type=str, default="42")
    ap.add_argument("--backbone", default="vits14")
    ap.add_argument("--image-size", type=int, default=518)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.1)
    ap.add_argument("--lora-mlp", action="store_true", default=True)
    ap.add_argument("--dora", action="store_true", default=False)
    ap.add_argument("--lora-init", default="default")
    ap.add_argument("--ema", action="store_true", default=True)
    ap.add_argument("--ema-decay", type=float, default=0.95)
    ap.add_argument("--hed-aug", action="store_true", default=True)
    ap.add_argument("--hed-sigma", type=float, default=0.02)
    ap.add_argument("--hed-bias", type=float, default=0.01)
    ap.add_argument("--head-dropout", type=float, default=0.1)
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--cutmix", type=float, default=0.0)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--verbose", action="store_true", default=True)
    cli = ap.parse_args()

    apply_project_cache_env()
    apply_hf_offline_env(True)
    _patch_offline_timm()

    out_dir = cli.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = [int(s.strip()) for s in cli.seeds.split(",") if s.strip()]

    paths, labels = list_train_samples(cli.train_dir)
    paths = [str(p) for p in paths]
    labels = np.asarray(labels, dtype=np.int64)
    skf = StratifiedKFold(n_splits=cli.folds, shuffle=True, random_state=cli.cv_seed)
    folds = list(skf.split(np.arange(len(labels)), labels))

    for seed in seeds:
        for fold, (tr_idx, va_idx) in enumerate(folds, start=1):
            out = cache_path(fold, seed, out_dir)
            if out.is_file():
                print(f"[skip] {out.name} exists", flush=True)
                continue

            print(f"\n=== ref cache fold {fold}/{cli.folds} seed {seed} ===", flush=True)
            tl.seed_all(seed)
            args = build_train_args(cli, seed)
            model, _, best_f1 = tl.train_one_run(
                paths, labels, tr_idx, va_idx, args, device, run_id=fold,
            )
            tr_paths = [paths[i] for i in tr_idx]
            va_paths = [paths[i] for i in va_idx]
            tr_labels = labels[tr_idx]
            va_labels = labels[va_idx]

            x_train = extract_backbone_feats(
                model, tr_paths, tr_labels,
                image_size=cli.image_size, batch_size=cli.batch_size,
                device=device, num_workers=cli.num_workers,
            )
            x_val = extract_backbone_feats(
                model, va_paths, va_labels,
                image_size=cli.image_size, batch_size=cli.batch_size,
                device=device, num_workers=cli.num_workers,
            )

            ckpt_path = out_dir / f"fold{fold}_seed{seed}.pt"
            torch.save({
                "state_dict": model.state_dict(),
                "args": vars(cli),
                "best_val_f1": float(best_f1),
            }, ckpt_path)

            np.savez(
                out,
                x_train=x_train,
                y_train=tr_labels,
                x_val=x_val,
                y_val=va_labels,
                train_idx=tr_idx,
                val_idx=va_idx,
                train_paths=np.asarray(tr_paths, dtype=object),
                val_paths=np.asarray(va_paths, dtype=object),
            )
            print(
                f"[ok] {out.name} train={x_train.shape} val={x_val.shape} "
                f"best_f1={best_f1:.4f}",
                flush=True,
            )
            del model
            if device == "cuda":
                torch.cuda.empty_cache()

    print(f"\nDone -> {out_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
