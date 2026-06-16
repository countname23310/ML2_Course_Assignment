# -*- coding: utf-8 -*-
"""Train DINOv2+LoRA on full 250 images and write submission.csv.

  python run_lora_submit.py --test-root path/to/test_images --hf-offline
  python run_lora_submit.py --test-root ../final-project/test --checkpoint-dir checkpoints/submit
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

from dataclasses import replace

from lora_common import (
    DEFAULT_MODEL,
    LoRAClassifier,
    add_lora_train_args,
    build_lora_backbone,
    compute_class_weights,
    fold_log_dir,
    forward_with_tta,
    make_lora_collate,
    resolve_eval_transform,
    train_config_from_args,
    train_lora_fold,
)
from model_store_utils import (
    apply_hf_offline_env,
    checkpoint_dir,
    save_lora_checkpoint,
    sync_timm_pretrained,
)
from run_cv_baseline import CLASS_NAMES, DATA_ROOT, CellFewShotDataset

ROOT = Path(__file__).resolve().parent
SUBMIT_DEFAULT = ROOT / "submission.csv"
CKPT_DEFAULT = checkpoint_dir("submit")
RUNS_DEFAULT = ROOT / "runs" / "submit"


class TestImageDataset(Dataset):
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Test directory not found: {self.root}")
        self.paths = sorted(self.root.glob("*.png"))
        if not self.paths:
            self.paths = sorted(self.root.glob("**/*.png"))
        if not self.paths:
            raise RuntimeError(f"No PNG files under {self.root}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        img = Image.open(path).convert("RGB")
        return img, path.name


def collate_test(batch, eval_transform):
    imgs, names = zip(*batch)
    xs = torch.stack([eval_transform(im) for im in imgs])
    return xs, list(names)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--test-root", type=Path, required=True, help="Directory with test_*.png")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    add_lora_train_args(parser)
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.1,
        help="Internal stratified val for checkpoint; 0=use last epoch only",
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=CKPT_DEFAULT)
    parser.add_argument("--submission", type=Path, default=SUBMIT_DEFAULT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hf-offline", action="store_true")
    args = parser.parse_args()

    apply_hf_offline_env(args.hf_offline)
    sync_timm_pretrained(args.model)

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_cfg = train_config_from_args(args)
    targets = list(train_cfg.target_modules)

    eval_transform, data_config = resolve_eval_transform(
        args.model,
        args.input_size if getattr(args, "input_size", 0) > 0 else None,
    )
    print(f"Input size: {data_config.get('input_size')}", flush=True)

    dataset = CellFewShotDataset(args.data_root)
    labels = np.array([dataset.samples[i][1] for i in range(len(dataset))])
    n = len(dataset)

    val_loader = None
    train_indices = np.arange(n)
    if args.val_fraction > 0:
        from torch.utils.data import Subset

        skf = StratifiedKFold(n_splits=max(2, int(1 / args.val_fraction)), shuffle=True, random_state=args.seed)
        train_idx, val_idx = next(skf.split(np.zeros(n), labels))
        train_set = Subset(dataset, train_idx.tolist())
        val_set = Subset(dataset, val_idx.tolist())
        print(f"Full train: {len(train_idx)} train / {len(val_idx)} internal val for checkpoint", flush=True)
    else:
        from torch.utils.data import Subset

        train_set = Subset(dataset, train_indices.tolist())
        val_set = None
        print(f"Full train: all {n} images, last-epoch checkpoint", flush=True)

    img_size = args.input_size if getattr(args, "input_size", 0) > 0 else None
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

    print("Training on full dataset...", flush=True)
    run_name = f"full_seed{args.seed}"
    if getattr(args, "input_size", 0) > 0:
        run_name += f"_s{args.input_size}"
    tb_dir = fold_log_dir(ROOT / "runs", f"submit/{run_name}", 1)
    submit_cfg = replace(
        train_cfg,
        class_weights=compute_class_weights(
            labels[train_idx] if val_set is not None else labels,
            len(CLASS_NAMES),
            getattr(args, "class_weights", "none"),
            device,
        ),
    )
    model = train_lora_fold(model, train_loader, val_loader, device, submit_cfg, log_dir=tb_dir)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.checkpoint_dir / "lora_full.pt"
    save_lora_checkpoint(
        ckpt_path,
        model,
        model_name=args.model,
        train_cfg=train_cfg.__dict__,
        fold=None,
        seed=args.seed,
        extra={"submission": str(args.submission)},
    )
    print(f"Saved checkpoint: {ckpt_path.resolve()}", flush=True)

    test_ds = TestImageDataset(args.test_root)
    test_loader = DataLoader(
        test_ds,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda b: collate_test(b, eval_transform),
    )

    model.eval()
    rows: list[tuple[str, str]] = []
    with torch.inference_mode():
        for images, names in test_loader:
            images = images.to(device, non_blocking=True)
            if train_cfg.tta:
                preds = forward_with_tta(model, images).argmax(dim=1).cpu().numpy()
            else:
                preds = model(images).argmax(dim=1).cpu().numpy()
            for name, pred in zip(names, preds):
                rows.append((name, CLASS_NAMES[int(pred)]))

    rows.sort(key=lambda x: x[0])
    with args.submission.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        writer.writerows(rows)

    meta = {
        "model": args.model,
        "train_size": n,
        "test_size": len(rows),
        "submission": str(args.submission.resolve()),
        "checkpoint": str(ckpt_path.resolve()),
        "config": train_cfg.__dict__,
    }
    meta_path = args.checkpoint_dir / "submit_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(rows)} predictions -> {args.submission.resolve()}", flush=True)


if __name__ == "__main__":
    main()
