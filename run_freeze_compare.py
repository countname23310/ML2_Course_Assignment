# -*- coding: utf-8 -*-
"""Frozen (feature+LR) vs partial-unfreeze end-to-end fine-tune, same backbone & 5-fold."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from run_cv_baseline import (
    CLASS_NAMES,
    DATA_ROOT,
    CellFewShotDataset,
    NUM_CLASSES,
    _forward_embed,
    build_pil_augment,
    eval_fold_predictions,
    fit_predict_sklearn,
    freeze_backbone,
    make_collate,
    run_mode_feature,
)

DEFAULT_MODEL = "vit_small_patch14_dinov2.lvd142m"


def _embed_trainable(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
    emb = backbone(images)
    if isinstance(emb, (list, tuple)):
        emb = emb[0]
    if emb.ndim > 2:
        emb = F.adaptive_avg_pool2d(emb, 1).flatten(1)
    return F.normalize(emb, dim=-1)


class FinetuneClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, num_classes: int) -> None:
        super().__init__()
        self.backbone = backbone
        dim = getattr(backbone, "num_features", 384)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(_embed_trainable(self.backbone, x))


def unfreeze_last_blocks(backbone: nn.Module, n_blocks: int) -> int:
    for p in backbone.parameters():
        p.requires_grad = False
    blocks = getattr(backbone, "blocks", None)
    if blocks is None:
        raise RuntimeError("backbone has no .blocks; use --unfreeze-all")
    n = min(n_blocks, len(blocks))
    for block in blocks[-n:]:
        for p in block.parameters():
            p.requires_grad = True
    if hasattr(backbone, "norm"):
        for p in backbone.norm.parameters():
            p.requires_grad = True
    return sum(p.numel() for p in backbone.parameters() if p.requires_grad)


def unfreeze_all_backbone(backbone: nn.Module) -> int:
    for p in backbone.parameters():
        p.requires_grad = True
    return sum(p.numel() for p in backbone.parameters() if p.requires_grad)


def train_unfreeze_fold(
    model: FinetuneClassifier,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    head_lr: float,
    backbone_lr: float,
    weight_decay: float,
) -> FinetuneClassifier:
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = list(model.head.parameters())
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_lr})
    param_groups.append({"params": head_params, "lr": head_lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    best_state = None
    best_ba = -1.0

    for _ in range(epochs):
        model.train()
        for images, ys in train_loader:
            images = images.to(device, non_blocking=True)
            ys = ys.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), ys)
            loss.backward()
            optimizer.step()

        model.eval()
        preds, labels = [], []
        with torch.inference_mode():
            for images, ys in val_loader:
                images = images.to(device, non_blocking=True)
                pred = model(images).argmax(dim=1).cpu().numpy()
                preds.extend(pred.tolist())
                labels.extend(ys.tolist())
        from sklearn.metrics import balanced_accuracy_score

        ba = balanced_accuracy_score(labels, preds)
        if ba >= best_ba:
            best_ba = ba
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.inference_mode()
def predict_model(model: FinetuneClassifier, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    out: list[int] = []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        out.extend(model(images).argmax(dim=1).cpu().tolist())
    return np.asarray(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=5e-6)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--unfreeze-blocks", type=int, default=2)
    parser.add_argument("--unfreeze-all", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hf-offline", action="store_true")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "freeze_compare_results.json",
    )
    args = parser.parse_args()

    if args.hf_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"Model: {args.model}  |  frozen vs unfreeze compare")
    backbone = timm.create_model(args.model, pretrained=True, num_classes=0).to(device)
    data_config = timm.data.resolve_model_data_config(backbone)
    eval_transform = timm.data.create_transform(**data_config, is_training=False)
    dataset = CellFewShotDataset(args.data_root)
    labels = np.array([dataset.samples[i][1] for i in range(len(dataset))])
    pil_aug = build_pil_augment()

    class NS:
        pass

    ns = NS()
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

    # --- A: frozen feature + LR ---
    bb_frozen = timm.create_model(args.model, pretrained=True, num_classes=0).to(device)
    freeze_backbone(bb_frozen)
    frozen_res = run_mode_feature(ns, bb_frozen, eval_transform, dataset, labels, device)["lr"]
    del bb_frozen
    print(
        f"\n[Frozen feature+LR] BA={frozen_res['balanced_accuracy_mean']:.4f} "
        f"F1={frozen_res['macro_f1_mean']:.4f}"
    )

    # --- B: unfreeze last blocks + end-to-end ---
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_bal, fold_f1, reports = [], [], []

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels), start=1):
        train_set = Subset(dataset, train_idx.tolist())
        val_set = Subset(dataset, val_idx.tolist())
        y_val = labels[val_idx]

        bb = timm.create_model(args.model, pretrained=True, num_classes=0).to(device)
        if args.unfreeze_all:
            n_trainable = unfreeze_all_backbone(bb)
            tag = "unfreeze-all"
        else:
            n_trainable = unfreeze_last_blocks(bb, args.unfreeze_blocks)
            tag = f"unfreeze-last-{args.unfreeze_blocks}-blocks"
        print(f"Fold {fold}: trainable backbone params = {n_trainable:,}")

        clf = FinetuneClassifier(bb, NUM_CLASSES).to(device)
        train_loader = DataLoader(
            train_set,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=make_collate(eval_transform, train=True, pil_augment=pil_aug),
            pin_memory=device.type == "cuda",
        )
        val_loader = DataLoader(
            val_set,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=make_collate(eval_transform, False, None),
        )
        clf = train_unfreeze_fold(
            clf, train_loader, val_loader, device, args.epochs, args.head_lr, args.backbone_lr, args.weight_decay
        )
        pred = predict_model(clf, val_loader, device)
        m = eval_fold_predictions(y_val, pred, fold, args.folds, f"[{tag}]")
        fold_bal.append(m["ba"])
        fold_f1.append(m["mf1"])
        reports.append(m["report"])
        del clf, bb
        if device.type == "cuda":
            torch.cuda.empty_cache()

    unfreeze_res = {
        "balanced_accuracy_mean": float(np.mean(fold_bal)),
        "balanced_accuracy_std": float(np.std(fold_bal)),
        "macro_f1_mean": float(np.mean(fold_f1)),
        "macro_f1_std": float(np.std(fold_f1)),
        "per_fold_balanced_accuracy": fold_bal,
        "per_fold_macro_f1": fold_f1,
        "reports": reports,
    }
    print(
        f"\n[{tag}] BA={unfreeze_res['balanced_accuracy_mean']:.4f} "
        f"+/- {unfreeze_res['balanced_accuracy_std']:.4f}  "
        f"F1={unfreeze_res['macro_f1_mean']:.4f}"
    )

    payload = {
        "model": args.model,
        "frozen_feature_lr": {
            "ba_mean": frozen_res["balanced_accuracy_mean"],
            "ba_std": frozen_res["balanced_accuracy_std"],
            "f1_mean": frozen_res["macro_f1_mean"],
            "f1_std": frozen_res["macro_f1_std"],
            "per_fold_ba": frozen_res["per_fold_balanced_accuracy"],
        },
        "unfreeze_e2e": {
            "strategy": tag,
            "epochs": args.epochs,
            "head_lr": args.head_lr,
            "backbone_lr": args.backbone_lr,
            "ba_mean": unfreeze_res["balanced_accuracy_mean"],
            "ba_std": unfreeze_res["balanced_accuracy_std"],
            "f1_mean": unfreeze_res["macro_f1_mean"],
            "f1_std": unfreeze_res["macro_f1_std"],
            "per_fold_ba": fold_bal,
        },
    }
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
