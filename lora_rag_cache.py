# -*- coding: utf-8 -*-
"""Train LoRA per fold/seed and cache L2 features for RAG experiments.

Resumable: skips (fold, seed) whose npz already exists.

  python lora_rag_cache.py --seeds 42
  python lora_rag_cache.py --seeds 42,43,44
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset

from lora_common import (
    DEFAULT_MODEL,
    LoRAClassifier,
    add_lora_train_args,
    build_lora_backbone,
    extract_features_loader,
    fold_log_dir,
    make_lora_collate,
    resolve_eval_transform,
    train_config_from_args,
    train_lora_fold,
)
from model_store_utils import apply_hf_offline_env, sync_timm_pretrained
from run_cv_baseline import CLASS_NAMES, DATA_ROOT, CellFewShotDataset

ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE_DIR = ROOT / "runs" / "lora_rag_feats"
CACHE_DIR = DEFAULT_CACHE_DIR


def resolve_cache_dir(tag: str | None = None) -> Path:
    if not tag:
        return DEFAULT_CACHE_DIR
    return ROOT / "runs" / f"lora_rag_feats_{tag}"


def cache_path(fold: int, seed: int, cache_dir: Path | None = None) -> Path:
    base = cache_dir or CACHE_DIR
    return base / f"fold{fold}_seed{seed}.npz"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cv-seed", type=int, default=42, help="fold split seed (fixed protocol)")
    parser.add_argument("--seeds", type=str, default="42", help="training seeds, comma-separated")
    add_lora_train_args(parser)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--hf-offline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="require local DINO under model_store/timm/ (default on)",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="try downloading timm weights even when --hf-offline",
    )
    parser.add_argument(
        "--cache-tag",
        type=str,
        default="",
        help="subdir tag, e.g. randaug -> runs/lora_rag_feats_randaug",
    )
    args = parser.parse_args()
    global CACHE_DIR
    CACHE_DIR = resolve_cache_dir(args.cache_tag.strip() or None)
    if args.allow_download:
        args.hf_offline = False

    apply_hf_offline_env(args.hf_offline)
    if args.hf_offline:
        print("[offline] HF_HUB_OFFLINE=1; timm weights must exist under model_store/timm/", flush=True)
    sync_timm_pretrained(args.model)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    train_cfg = train_config_from_args(args)
    targets = list(train_cfg.target_modules)
    num_classes = len(CLASS_NAMES)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    eval_transform, _ = resolve_eval_transform(
        args.model,
        args.input_size if getattr(args, "input_size", 0) > 0 else None,
    )
    img_size = args.input_size if getattr(args, "input_size", 0) > 0 else None
    dataset = CellFewShotDataset(args.data_root)
    labels = np.array([dataset.samples[i][1] for i in range(len(dataset))])

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.cv_seed)
    folds = list(skf.split(np.zeros(len(labels)), labels))

    for seed in seeds:
        for fold, (train_idx, val_idx) in enumerate(folds, start=1):
            out = cache_path(fold, seed)
            if out.is_file():
                print(f"[skip] {out.name} exists", flush=True)
                continue

            print(f"\n=== Caching fold {fold}/{args.folds} seed {seed} ===", flush=True)
            torch.manual_seed(seed)
            np.random.seed(seed)

            train_set = Subset(dataset, train_idx.tolist())
            val_set = Subset(dataset, val_idx.tolist())

            bb = build_lora_backbone(
                args.model,
                train_cfg.rank,
                train_cfg.lora_alpha,
                train_cfg.lora_dropout,
                targets,
                img_size,
            ).to(device)
            clf = LoRAClassifier(bb, num_classes, head_dropout=train_cfg.head_dropout).to(device)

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
            train_loader_eval = DataLoader(
                train_set,
                batch_size=train_cfg.batch_size,
                shuffle=False,
                collate_fn=make_lora_collate(eval_transform, train_cfg, train=False),
            )

            clf = train_lora_fold(
                clf,
                train_loader,
                val_loader,
                device,
                train_cfg,
                log_dir=fold_log_dir(CACHE_DIR.parent, f"lora_rag_cache_seed{seed}", fold),
            )

            x_train, y_train = extract_features_loader(clf, train_loader_eval, device)
            x_val, y_val = extract_features_loader(clf, val_loader, device)

            np.savez(
                out,
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                train_idx=train_idx,
                val_idx=val_idx,
            )
            print(f"Saved {out.name}: train={x_train.shape} val={x_val.shape}", flush=True)

            del clf, bb
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print(f"\nDone. Cache dir: {CACHE_DIR.resolve()}", flush=True)


if __name__ == "__main__":
    main()
