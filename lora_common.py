# -*- coding: utf-8 -*-
"""Shared DINOv2 + LoRA training utilities (CV, submit, grid search)."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import json

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision import transforms as T

from run_cv_baseline import CLASS_NAMES, NUM_CLASSES, build_pil_augment, make_collate

from model_store_utils import load_timm_backbone

DEFAULT_MODEL = "vit_small_patch14_dinov2.lvd142m"
DEFAULT_TARGETS = ["qkv", "proj", "fc1", "fc2"]


# Defaults match HP grid best: grid_runs/r8_e30_cosine.json (see best_config.json)
@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 4
    head_lr: float = 1e-3
    lora_lr: float = 1e-4
    weight_decay: float = 0.01
    mixup_alpha: float = 0.0
    cutmix_alpha: float = 0.0
    randaugment: bool = False
    hed_aug: bool = False
    hed_sigma: float = 0.05
    hed_bias: float = 0.02
    ema: bool = False
    ema_decay: float = 0.95
    best_metric: str = "f1"
    head_dropout: float = 0.1
    cosine_lr: bool = True
    rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = tuple(DEFAULT_TARGETS)
    class_weights: torch.Tensor | None = None
    focal_gamma: float = 0.0
    tta: bool = False


class LoRAClassifier(nn.Module):
    def __init__(
        self, backbone: nn.Module, num_classes: int, head_dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.backbone = backbone
        dim = getattr(backbone, "num_features", 384)
        if hasattr(backbone, "base_model") and hasattr(backbone.base_model, "model"):
            dim = getattr(backbone.base_model.model, "num_features", dim)
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(head_dropout),
            nn.Linear(dim, num_classes),
        )

    def _pool_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        if isinstance(feat, (list, tuple)):
            feat = feat[0]
        if feat.ndim > 2:
            feat = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        return feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self._pool_features(x))

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self._pool_features(x), dim=-1)


def build_pil_augment_train(
    randaugment: bool = False,
    hed_aug: bool = False,
    hed_sigma: float = 0.05,
    hed_bias: float = 0.02,
) -> T.Compose:
    ops: list = [
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomRotation(degrees=20),
    ]
    if hed_aug:
        from stain_aug import HEDColorJitter

        ops.append(HEDColorJitter(sigma=hed_sigma, bias=hed_bias, p=0.8))
    else:
        ops.append(T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.03))
        if randaugment:
            ops.append(T.RandAugment(num_ops=2, magnitude=9))
    return T.Compose(ops)


class EMA:
    """Exponential moving average of trainable weights (reference-style warmup decay)."""

    def __init__(self, model: nn.Module, decay: float = 0.95):
        self.decay = decay
        self.step = 0
        self.shadow: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step += 1
        eff = min(self.decay, (1.0 + self.step) / (10.0 + self.step))
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(eff).add_(param.detach(), alpha=1.0 - eff)

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> dict[str, torch.Tensor]:
        backup: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if name in self.shadow:
                backup[name] = param.detach().clone()
                param.data.copy_(self.shadow[name])
        return backup

    @torch.no_grad()
    def restore(self, model: nn.Module, backup: dict[str, torch.Tensor]) -> None:
        for name, param in model.named_parameters():
            if name in backup:
                param.data.copy_(backup[name])


def build_lora_backbone(
    model_name: str,
    rank: int,
    alpha: int,
    dropout: float,
    target_modules: list[str],
    img_size: int | None = None,
) -> nn.Module:
    backbone = load_timm_backbone(model_name, num_classes=0, img_size=img_size)
    for p in backbone.parameters():
        p.requires_grad = False
    cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
    )
    return get_peft_model(backbone, cfg)


def resolve_eval_transform(model_name: str, input_size: int | None = None):
    probe = timm.create_model(model_name, pretrained=False, num_classes=0)
    data_config = timm.data.resolve_model_data_config(probe)
    if input_size is not None and input_size > 0:
        data_config = dict(data_config)
        data_config["input_size"] = (3, input_size, input_size)
    return timm.data.create_transform(**data_config, is_training=False), data_config


def fold_log_dir(tb_root: Path | None, run_name: str, fold: int) -> Path | None:
    if tb_root is None:
        return None
    return tb_root / run_name / f"fold{fold}"


def count_trainable(model: LoRAClassifier) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def _sample_mix_lambda(alpha: float) -> float:
    if alpha <= 0:
        return 1.0
    return float(np.random.beta(alpha, alpha))


def apply_mixup_cutmix(
    images: torch.Tensor,
    labels: torch.Tensor,
    mixup_alpha: float,
    cutmix_alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Returns mixed_images, labels_a, labels_b, lam."""
    if mixup_alpha <= 0 and cutmix_alpha <= 0:
        return images, labels, labels, 1.0

    use_cutmix = cutmix_alpha > 0 and (mixup_alpha <= 0 or np.random.rand() < 0.5)
    lam = _sample_mix_lambda(cutmix_alpha if use_cutmix else mixup_alpha)
    batch_size = images.size(0)
    index = torch.randperm(batch_size, device=images.device)
    labels_b = labels[index]

    if use_cutmix:
        _, _, h, w = images.shape
        cut_rat = np.sqrt(1.0 - lam)
        cut_w = int(w * cut_rat)
        cut_h = int(h * cut_rat)
        cx = np.random.randint(w)
        cy = np.random.randint(h)
        x1 = np.clip(cx - cut_w // 2, 0, w)
        y1 = np.clip(cy - cut_h // 2, 0, h)
        x2 = np.clip(cx + cut_w // 2, 0, w)
        y2 = np.clip(cy + cut_h // 2, 0, h)
        mixed = images.clone()
        mixed[:, :, y1:y2, x1:x2] = images[index, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / (w * h))
        return mixed, labels, labels_b, lam

    mixed = lam * images + (1.0 - lam) * images[index]
    return mixed, labels, labels_b, lam


def mixed_ce_loss(
    logits: torch.Tensor,
    labels_a: torch.Tensor,
    labels_b: torch.Tensor,
    lam: float,
    criterion: nn.Module,
) -> torch.Tensor:
    if lam >= 1.0:
        return criterion(logits, labels_a)
    return lam * criterion(logits, labels_a) + (1.0 - lam) * criterion(logits, labels_b)


def compute_class_weights(
    labels: np.ndarray,
    num_classes: int,
    mode: str,
    device: torch.device,
) -> torch.Tensor | None:
    """Per-fold class weights. 'weak' boosts Class_3/Class_4 (OOF low recall)."""
    if mode == "none":
        return None
    if mode == "weak":
        w = torch.ones(num_classes, dtype=torch.float32)
        for idx in (3, 4):
            if idx < num_classes:
                w[idx] = 1.5
        return w.to(device)
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    if mode == "balanced":
        w = len(labels) / (num_classes * counts)
    elif mode == "invsqrt":
        w = np.sqrt(len(labels) / (num_classes * counts))
    else:
        raise ValueError(f"Unknown class weight mode: {mode}")
    return torch.tensor(w, dtype=torch.float32, device=device)


def focal_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    if weight is not None:
        weight = weight.to(logits.device)
    ce = F.cross_entropy(logits, targets, weight=weight, reduction="none")
    pt = torch.exp(-ce)
    return (((1.0 - pt) ** gamma) * ce).mean()


def mixed_focal_loss(
    logits: torch.Tensor,
    labels_a: torch.Tensor,
    labels_b: torch.Tensor,
    lam: float,
    gamma: float,
    weight: torch.Tensor | None,
) -> torch.Tensor:
    if lam >= 1.0:
        return focal_ce_loss(logits, labels_a, gamma, weight)
    return lam * focal_ce_loss(logits, labels_a, gamma, weight) + (
        1.0 - lam
    ) * focal_ce_loss(logits, labels_b, gamma, weight)


def forward_with_tta(model: LoRAClassifier, images: torch.Tensor) -> torch.Tensor:
    views = (
        images,
        torch.flip(images, (-1,)),
        torch.flip(images, (-2,)),
        torch.flip(images, (-1, -2)),
    )
    return sum(model(v) for v in views) / len(views)


def _tta_logits(model: LoRAClassifier, images: torch.Tensor) -> torch.Tensor:
    return forward_with_tta(model, images)


def train_lora_fold(
    model: LoRAClassifier,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    device: torch.device,
    cfg: TrainConfig,
    log_dir: Path | None = None,
) -> LoRAClassifier:
    from sklearn.metrics import f1_score

    lora_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = list(model.head.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": lora_params, "lr": cfg.lora_lr}, {"params": head_params, "lr": cfg.head_lr}],
        weight_decay=cfg.weight_decay,
    )
    scheduler = None
    if cfg.cosine_lr:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    criterion = nn.CrossEntropyLoss(
        weight=cfg.class_weights.to(device) if cfg.class_weights is not None else None
    )
    use_focal = cfg.focal_gamma > 0
    best_state = None
    best_score = -1.0
    metric_key = "val_macro_f1" if cfg.best_metric == "f1" else "val_ba"
    has_val = val_loader is not None
    history: list[dict] = []
    ema = EMA(model, decay=cfg.ema_decay) if cfg.ema else None

    writer = None
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        try:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(log_dir=str(log_dir))
        except ImportError:
            print("tensorboard not installed; logging history.json only", flush=True)

    for ep in tqdm(range(cfg.epochs), desc="train", leave=False):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for images, ys in train_loader:
            images = images.to(device, non_blocking=True)
            ys = ys.to(device, non_blocking=True)
            images, ya, yb, lam = apply_mixup_cutmix(
                images, ys, cfg.mixup_alpha, cfg.cutmix_alpha
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            if use_focal:
                loss = mixed_focal_loss(
                    logits, ya, yb, lam, cfg.focal_gamma, cfg.class_weights
                )
            else:
                loss = mixed_ce_loss(logits, ya, yb, lam, criterion)
            loss.backward()
            optimizer.step()
            if ema is not None:
                ema.update(model)
            running_loss += float(loss.item())
            n_batches += 1

        epoch_loss = running_loss / max(n_batches, 1)
        lora_lr = optimizer.param_groups[0]["lr"]
        head_lr = optimizer.param_groups[1]["lr"]

        if scheduler is not None:
            scheduler.step()

        ba = acc = mf1 = None
        if has_val:
            ema_backup = ema.apply_to(model) if ema is not None else None
            model.eval()
            preds, labels_list = [], []
            with torch.inference_mode():
                for images, ys in val_loader:
                    images = images.to(device, non_blocking=True)
                    if cfg.tta:
                        pred = _tta_logits(model, images).argmax(dim=1).cpu().numpy()
                    else:
                        pred = model(images).argmax(dim=1).cpu().numpy()
                    preds.extend(pred.tolist())
                    labels_list.extend(ys.tolist())
            ba = float(balanced_accuracy_score(labels_list, preds))
            acc = float(np.mean(np.asarray(preds) == np.asarray(labels_list)))
            mf1 = float(f1_score(labels_list, preds, average="macro"))
            score = mf1 if cfg.best_metric == "f1" else ba
            if score >= best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            if ema is not None:
                ema.restore(model, ema_backup)

        row = {
            "epoch": ep,
            "train_loss": epoch_loss,
            "lora_lr": lora_lr,
            "head_lr": head_lr,
            "val_ba": ba,
            "val_acc": acc,
            "val_macro_f1": mf1,
        }
        history.append(row)

        if writer is not None:
            writer.add_scalar("train/loss", epoch_loss, ep)
            writer.add_scalar("lr/lora", lora_lr, ep)
            writer.add_scalar("lr/head", head_lr, ep)
            if ba is not None:
                writer.add_scalar("val/balanced_accuracy", ba, ep)
                writer.add_scalar("val/accuracy", acc, ep)
                writer.add_scalar("val/macro_f1", mf1, ep)

    if log_dir is not None:
        (log_dir / "history.json").write_text(
            json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    if writer is not None:
        writer.close()

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def make_selftrain_collate(eval_transform, cfg: TrainConfig, train: bool):
    """Collate for SelfTrainPathDataset: img, hard label, weight, soft prob, is_pseudo."""
    pil_aug = None
    if train:
        if cfg.hed_aug or cfg.randaugment:
            pil_aug = build_pil_augment_train(
                randaugment=cfg.randaugment and not cfg.hed_aug,
                hed_aug=cfg.hed_aug,
                hed_sigma=cfg.hed_sigma,
                hed_bias=cfg.hed_bias,
            )
        else:
            pil_aug = build_pil_augment()

    def collate(batch):
        imgs, ys, _, ws, soft, pseudo = zip(*batch)
        xs = []
        for im in imgs:
            if train and pil_aug is not None:
                im = pil_aug(im)
            xs.append(eval_transform(im))
        return (
            torch.stack(xs),
            torch.tensor(ys, dtype=torch.long),
            torch.tensor(ws, dtype=torch.float32),
            torch.tensor(np.stack(soft), dtype=torch.float32),
            torch.tensor(pseudo, dtype=torch.bool),
        )

    return collate


def train_lora_selftrain_fold(
    model: LoRAClassifier,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    device: torch.device,
    cfg: TrainConfig,
    *,
    soft_pseudo: bool = True,
    log_dir: Path | None = None,
) -> LoRAClassifier:
    """Weighted CE on dev + optional KL on soft pseudo targets (no mixup)."""
    from sklearn.metrics import f1_score

    lora_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = list(model.head.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": lora_params, "lr": cfg.lora_lr}, {"params": head_params, "lr": cfg.head_lr}],
        weight_decay=cfg.weight_decay,
    )
    scheduler = None
    if cfg.cosine_lr:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    class_w = cfg.class_weights.to(device) if cfg.class_weights is not None else None
    best_state = None
    best_score = -1.0
    has_val = val_loader is not None
    history: list[dict] = []
    ema = EMA(model, decay=cfg.ema_decay) if cfg.ema else None

    for ep in tqdm(range(cfg.epochs), desc="train", leave=False):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for images, ys, ws, soft_t, is_pseudo in train_loader:
            images = images.to(device, non_blocking=True)
            ys = ys.to(device, non_blocking=True)
            ws = ws.to(device, non_blocking=True)
            soft_t = soft_t.to(device, non_blocking=True)
            is_pseudo = is_pseudo.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            hard_ce = F.cross_entropy(logits, ys, weight=class_w, reduction="none")
            if soft_pseudo:
                log_p = F.log_softmax(logits, dim=-1)
                kl = F.kl_div(log_p, soft_t, reduction="none").sum(dim=-1)
                per_loss = torch.where(is_pseudo, kl, hard_ce)
            else:
                per_loss = hard_ce
            loss = (per_loss * ws).mean()
            loss.backward()
            optimizer.step()
            if ema is not None:
                ema.update(model)
            running_loss += float(loss.item())
            n_batches += 1

        if scheduler is not None:
            scheduler.step()

        ba = acc = mf1 = None
        if has_val:
            ema_backup = ema.apply_to(model) if ema is not None else None
            model.eval()
            preds, labels_list = [], []
            with torch.inference_mode():
                for images, ys in val_loader:
                    images = images.to(device, non_blocking=True)
                    pred = model(images).argmax(dim=1).cpu().numpy()
                    preds.extend(pred.tolist())
                    labels_list.extend(ys.tolist())
            ba = float(balanced_accuracy_score(labels_list, preds))
            acc = float(np.mean(np.asarray(preds) == np.asarray(labels_list)))
            mf1 = float(f1_score(labels_list, preds, average="macro"))
            score = mf1 if cfg.best_metric == "f1" else ba
            if score >= best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            if ema is not None:
                ema.restore(model, ema_backup)

        history.append({
            "epoch": ep,
            "train_loss": running_loss / max(n_batches, 1),
            "val_ba": ba,
            "val_macro_f1": mf1,
        })

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "history.json").write_text(
            json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.inference_mode()
def predict_model(
    model: LoRAClassifier,
    loader: DataLoader,
    device: torch.device,
    tta: bool = False,
) -> np.ndarray:
    model.eval()
    out: list[int] = []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        if tta:
            pred = _tta_logits(model, images).argmax(dim=1).cpu().tolist()
        else:
            pred = model(images).argmax(dim=1).cpu().tolist()
        out.extend(pred)
    return np.asarray(out)


def make_lora_collate(eval_transform, cfg: TrainConfig, train: bool):
    pil_aug = None
    if train:
        if cfg.hed_aug or cfg.randaugment:
            pil_aug = build_pil_augment_train(
                randaugment=cfg.randaugment and not cfg.hed_aug,
                hed_aug=cfg.hed_aug,
                hed_sigma=cfg.hed_sigma,
                hed_bias=cfg.hed_bias,
            )
        else:
            pil_aug = build_pil_augment()
    return make_collate(eval_transform, train=train, pil_augment=pil_aug)


@torch.inference_mode()
def extract_features_loader(
    model: LoRAClassifier, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    feats: list[np.ndarray] = []
    labels: list[int] = []
    for images, ys in loader:
        feats.append(model.extract_features(images.to(device, non_blocking=True)).cpu().numpy())
        labels.extend(ys.tolist())
    return np.concatenate(feats, axis=0), np.asarray(labels)


def train_config_from_args(args) -> TrainConfig:
    targets = tuple(t.strip() for t in args.target_modules.split(",") if t.strip())
    return TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        head_lr=args.head_lr,
        lora_lr=args.lora_lr,
        weight_decay=args.weight_decay,
        mixup_alpha=getattr(args, "mixup_alpha", 0.0),
        cutmix_alpha=getattr(args, "cutmix_alpha", 0.0),
        randaugment=getattr(args, "randaugment", False),
        hed_aug=getattr(args, "hed_aug", False),
        hed_sigma=getattr(args, "hed_sigma", 0.05),
        hed_bias=getattr(args, "hed_bias", 0.02),
        ema=getattr(args, "ema", False),
        ema_decay=getattr(args, "ema_decay", 0.95),
        best_metric=getattr(args, "best_metric", "f1"),
        head_dropout=getattr(args, "head_dropout", 0.1),
        cosine_lr=getattr(args, "cosine_lr", True),
        rank=args.rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=targets or tuple(DEFAULT_TARGETS),
        focal_gamma=getattr(args, "focal_gamma", 0.0),
        tta=getattr(args, "tta", False),
    )


def add_lora_train_args(parser) -> None:
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", type=str, default="qkv,proj,fc1,fc2")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--mixup-alpha", type=float, default=0.0, help="MixUp beta alpha; 0=off")
    parser.add_argument("--cutmix-alpha", type=float, default=0.0, help="CutMix beta alpha; 0=off")
    parser.add_argument("--randaugment", action="store_true", help="Add RandAugment on PIL")
    parser.add_argument(
        "--hed-aug",
        action="store_true",
        help="H&E stain jitter in HED space (pathology-specific; replaces ColorJitter)",
    )
    parser.add_argument("--hed-sigma", type=float, default=0.05)
    parser.add_argument("--hed-bias", type=float, default=0.02)
    parser.add_argument(
        "--ema",
        action="store_true",
        help="EMA of trainable weights; val uses EMA weights (reference-style)",
    )
    parser.add_argument("--ema-decay", type=float, default=0.95)
    parser.add_argument(
        "--best-metric",
        choices=["f1", "ba"],
        default="f1",
        help="checkpoint selection on val macro-F1 or balanced accuracy",
    )
    parser.add_argument(
        "--head-dropout",
        type=float,
        default=0.1,
        help="dropout on classification head (reference-style LN+Dropout+Linear)",
    )
    parser.add_argument(
        "--cosine-lr",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="CosineAnnealingLR per fold (HP grid best: on)",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=0,
        help="Square input side (0 = timm default, e.g. 518 for DINOv2-S)",
    )
    parser.add_argument(
        "--class-weights",
        choices=["none", "balanced", "invsqrt", "weak"],
        default="none",
        help="CE class weights; weak=1.5x for Class_3/Class_4",
    )
    parser.add_argument(
        "--focal-gamma",
        type=float,
        default=0.0,
        help="Focal loss gamma (>0 enables focal instead of plain CE)",
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Test-time aug: avg logits over 4 flip views at eval",
    )
