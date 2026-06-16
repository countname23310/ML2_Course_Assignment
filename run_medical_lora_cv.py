# -*- coding: utf-8 -*-
"""Phikon / Phikon-v2 + LoRA 5-fold CV?HuggingFace PEFT??

  $env:HF_ENDPOINT="https://hf-mirror.com"
  python run_medical_lora_cv.py --model phikon-v2 --epochs 25 --batch-size 8 --hf-offline
  python run_medical_lora_cv.py --model phikon --epochs 25 --batch-size 16 --hf-offline
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from medical_backbone import (
    HFPathologyBackbone,
    get_medical_transform,
    resolve_medical_id,
)
from run_cv_baseline import (
    DATA_ROOT,
    NUM_CLASSES,
    CellFewShotDataset,
    build_pil_augment,
    eval_fold_predictions,
    freeze_backbone,
    make_collate,
    run_mode_feature,
)

OUT_DEFAULT = Path(__file__).resolve().parent / "medical_lora_results.json"
HF_LORA_TARGETS = ["query", "key", "value", "dense"]


class MedicalLoRAClassifier(nn.Module):
    def __init__(self, backbone: HFPathologyBackbone, num_classes: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.num_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self.head(F.normalize(feat, dim=-1))


def build_medical_lora_backbone(
    model_name: str,
    rank: int,
    alpha: int,
    dropout: float,
    target_modules: list[str],
) -> HFPathologyBackbone:
    from medical_backbone import _hf_download_kwargs, _hf_pretrained_source
    from transformers import AutoModel

    hf_id = resolve_medical_id(model_name)
    src = _hf_pretrained_source(hf_id)
    dl_kw = _hf_download_kwargs(hf_id)
    if "pretrained_model_name_or_path" in dl_kw:
        encoder = AutoModel.from_pretrained(
            dl_kw.pop("pretrained_model_name_or_path"), **dl_kw
        )
    else:
        encoder = AutoModel.from_pretrained(src, **dl_kw)
    for p in encoder.parameters():
        p.requires_grad = False
    cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
    )
    encoder = get_peft_model(encoder, cfg)
    wrapper = HFPathologyBackbone.__new__(HFPathologyBackbone)
    nn.Module.__init__(wrapper)
    wrapper.hf_id = hf_id
    wrapper.encoder = encoder
    wrapper.num_features = int(encoder.config.hidden_size)
    return wrapper


def train_lora_fold(
    model: MedicalLoRAClassifier,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    head_lr: float,
    lora_lr: float,
    weight_decay: float,
    *,
    cosine_lr: bool = False,
) -> MedicalLoRAClassifier:
    lora_params = [p for p in model.backbone.encoder.parameters() if p.requires_grad]
    head_params = list(model.head.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": lora_params, "lr": lora_lr}, {"params": head_params, "lr": head_lr}],
        weight_decay=weight_decay,
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if cosine_lr else None
    )
    criterion = nn.CrossEntropyLoss()
    best_state = None
    best_ba = -1.0

    from sklearn.metrics import balanced_accuracy_score

    for _ in tqdm(range(epochs), desc="train", leave=False):
        model.train()
        for images, ys in train_loader:
            images = images.to(device, non_blocking=True)
            ys = ys.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), ys)
            loss.backward()
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        model.eval()
        preds, labels = [], []
        with torch.inference_mode():
            for images, ys in val_loader:
                images = images.to(device, non_blocking=True)
                pred = model(images).argmax(dim=1).cpu().numpy()
                preds.extend(pred.tolist())
                labels.extend(ys.tolist())
        ba = balanced_accuracy_score(labels, preds)
        if ba >= best_ba:
            best_ba = ba
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.inference_mode()
def predict_model(
    model: MedicalLoRAClassifier, loader: DataLoader, device: torch.device
) -> np.ndarray:
    model.eval()
    out: list[int] = []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        out.extend(model(images).argmax(dim=1).cpu().tolist())
    return np.asarray(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--model", type=str, default="phikon-v2", choices=["phikon", "phikon-v2"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        type=str,
        default="query,key,value,dense",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--lora-lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--input-size", type=int, default=0, help="override resize (0=model default, e.g. 518)")
    parser.add_argument("--cosine-lr", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--hp-best",
        action="store_true",
        help="match DINO best_config: r8, e30, cosine, 518px, lora_lr=1e-4, batch=4",
    )
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hf-offline", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()

    if args.hp_best:
        args.rank = 8
        args.lora_alpha = 16
        args.lora_dropout = 0.05
        args.epochs = 30
        args.batch_size = 4
        args.head_lr = 1e-3
        args.lora_lr = 1e-4
        args.weight_decay = 0.01
        args.cosine_lr = True
        args.input_size = 518
        print(
            "[hp-best] r8 e30 cosine 518px lora_lr=1e-4 batch_size="
            f"{args.batch_size} (same protocol as DINO r8_e30_cosine)",
            flush=True,
        )

    if args.hf_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)

    from model_store_utils import apply_project_cache_env, sync_hf_repo

    apply_project_cache_env()
    sync_hf_repo(resolve_medical_id(args.model))

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    targets = [t.strip() for t in args.target_modules.split(",") if t.strip()]
    hf_id = resolve_medical_id(args.model)
    img_sz = args.input_size if args.input_size > 0 else None
    print(
        f"Medical LoRA: {args.model} ({hf_id})  r={args.rank} alpha={args.lora_alpha} "
        f"targets={targets} input_size={img_sz or 'default'} cosine_lr={args.cosine_lr}",
        flush=True,
    )

    bb_probe = build_medical_lora_backbone(
        args.model, args.rank, args.lora_alpha, args.lora_dropout, targets
    )
    probe = MedicalLoRAClassifier(bb_probe, NUM_CLASSES)
    n_train = sum(p.numel() for p in probe.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in probe.parameters())
    print(f"Trainable: {n_train:,} / {n_total:,} ({100 * n_train / max(n_total, 1):.2f}%)", flush=True)
    del probe, bb_probe

    eval_transform = get_medical_transform(args.model, input_size=img_sz)
    dataset = CellFewShotDataset(args.data_root)
    labels = np.array([dataset.samples[i][1] for i in range(len(dataset))])
    pil_aug = build_pil_augment()

    frozen_res = None
    if not args.skip_baseline:
        from medical_backbone import load_medical_backbone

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

        bb = load_medical_backbone(args.model, device)
        freeze_backbone(bb)
        frozen_res = run_mode_feature(ns, bb, eval_transform, dataset, labels, device)["lr"]
        del bb
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"\n[Baseline frozen+LR] BA={frozen_res['balanced_accuracy_mean']:.4f} "
            f"F1={frozen_res['macro_f1_mean']:.4f}",
            flush=True,
        )

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_bal, fold_f1 = [], []

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels), start=1):
        print(f"\n=== Fold {fold}/{args.folds} ===", flush=True)
        train_set = Subset(dataset, train_idx.tolist())
        val_set = Subset(dataset, val_idx.tolist())
        y_val = labels[val_idx]

        bb = build_medical_lora_backbone(
            args.model, args.rank, args.lora_alpha, args.lora_dropout, targets
        ).to(device)
        clf = MedicalLoRAClassifier(bb, NUM_CLASSES).to(device)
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
        clf = train_lora_fold(
            clf,
            train_loader,
            val_loader,
            device,
            args.epochs,
            args.head_lr,
            args.lora_lr,
            args.weight_decay,
            cosine_lr=args.cosine_lr,
        )
        pred = predict_model(clf, val_loader, device)
        m = eval_fold_predictions(y_val, pred, fold, args.folds, f"[{args.model} LoRA]")
        fold_bal.append(m["ba"])
        fold_f1.append(m["mf1"])
        print(f"Fold {fold} BA={m['ba']:.4f} F1={m['mf1']:.4f}", flush=True)
        del clf, bb
        if device.type == "cuda":
            torch.cuda.empty_cache()

    lora_res = {
        "ba_mean": float(np.mean(fold_bal)),
        "ba_std": float(np.std(fold_bal)),
        "f1_mean": float(np.mean(fold_f1)),
        "f1_std": float(np.std(fold_f1)),
        "per_fold_ba": fold_bal,
        "per_fold_f1": fold_f1,
    }
    print(
        f"\n[Medical LoRA] BA={lora_res['ba_mean']:.4f} +/- {lora_res['ba_std']:.4f}  "
        f"F1={lora_res['f1_mean']:.4f}",
        flush=True,
    )

    payload: dict = {
        "model": args.model,
        "hf_id": hf_id,
        "lora": {
            "rank": args.rank,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": targets,
            "trainable_params": n_train,
            "epochs": args.epochs,
            "head_lr": args.head_lr,
            "lora_lr": args.lora_lr,
            "input_size": img_sz or "processor_default",
            "cosine_lr": args.cosine_lr,
            "hp_best_protocol": args.hp_best,
            "comparison_dino_linear_ba": 0.668,
            **lora_res,
        },
    }
    if frozen_res is not None:
        payload["frozen_feature_lr"] = {
            "ba_mean": frozen_res["balanced_accuracy_mean"],
            "f1_mean": frozen_res["macro_f1_mean"],
        }

    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
