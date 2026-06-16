# -*- coding: utf-8 -*-
"""Week 15 — 冻结 DINOv2 + 分类头 5-fold CV。

模式:
  feature  — 先提特征，再 sklearn LR / k-NN（可选多视角特征平均）
  finetune — 冻结 backbone，只训练线性头，训练时有数据增强（推荐）

用法:
  python run_cv_baseline.py --mode finetune --classifier both --augment
  python run_cv_baseline.py --mode feature --classifier lr --c 1.0
  python run_cv_baseline.py --mode feature --classifier knn --k 5
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

# 需要下载新骨干时请勿设置 HF_HUB_OFFLINE=1；已缓存的 DINO 可离线运行

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms as T
from tqdm import tqdm

from medical_backbone import get_medical_transform, is_medical_model, load_medical_backbone

from week15_data import (  # noqa: F401 — shared with CLIP/RAG scripts
    CLASS_NAMES,
    DATA_ROOT,
    NUM_CLASSES,
    CellFewShotDataset,
    build_pil_augment,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_BACKBONE = "vit_small_patch14_dinov2.lvd142m"


def freeze_backbone(model: nn.Module) -> int:
    """冻结全部 backbone 参数，返回冻结参数量。"""
    total = sum(p.numel() for p in model.parameters())
    for p in model.parameters():
        p.requires_grad = False
    return total


@torch.inference_mode()
def _forward_embed(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    emb = model(images)
    if isinstance(emb, (list, tuple)):
        emb = emb[0]
    if emb.ndim > 2:
        emb = F.adaptive_avg_pool2d(emb, 1).flatten(1)
    return F.normalize(emb, dim=-1)


class LinearProbeHead(nn.Module):
    """冻结 backbone + 可训练线性分类头。"""

    def __init__(self, backbone: nn.Module, num_classes: int) -> None:
        super().__init__()
        self.backbone = backbone
        feat_dim = getattr(backbone, "num_features", 384)
        self.head = nn.Linear(feat_dim, num_classes)

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            self.backbone.eval()
            feat = _forward_embed(self.backbone, images)
        return feat.detach().clone()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(images))


def make_collate(eval_transform, train: bool, pil_augment: T.Compose | None):
    def collate(batch):
        imgs, ys, _ = zip(*batch)
        xs = []
        for im in imgs:
            if train and pil_augment is not None:
                im = pil_augment(im)
            xs.append(eval_transform(im))
        return torch.stack(xs), torch.tensor(ys, dtype=torch.long)

    return collate


@torch.inference_mode()
def extract_features_loader(
    backbone: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    backbone.eval()
    feats: list[np.ndarray] = []
    labels: list[int] = []
    for images, ys in loader:
        emb = _forward_embed(backbone, images.to(device, non_blocking=True))
        feats.append(emb.cpu().numpy())
        labels.extend(ys.tolist())
    return np.concatenate(feats, axis=0), np.asarray(labels)


@torch.inference_mode()
def extract_features_augmented(
    backbone: nn.Module,
    dataset: CellFewShotDataset,
    indices: np.ndarray,
    eval_transform,
    device: torch.device,
    aug_views: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    backbone.eval()
    n = len(indices)
    dim = None
    feats = np.zeros((n, 1), dtype=np.float32)
    labels = np.zeros(n, dtype=np.int64)
    aug = build_pil_augment()

    for j, data_idx in enumerate(tqdm(indices, desc=f"features aug x{aug_views}", leave=False)):
        i = int(data_idx)
        pil, label, _ = dataset[i]
        labels[j] = label
        views = [eval_transform(pil)]
        for v in range(aug_views - 1):
            random.seed(seed + i * 997 + v)
            torch.manual_seed(seed + i * 997 + v)
            views.append(eval_transform(aug(pil)))
        batch = torch.stack(views).to(device)
        emb = _forward_embed(backbone, batch).mean(dim=0).cpu().numpy()
        if dim is None:
            dim = emb.shape[0]
            feats = np.zeros((n, dim), dtype=np.float32)
        feats[j] = emb
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    return feats / np.maximum(norms, 1e-8), labels


def fit_predict_sklearn(
    classifier: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    seed: int,
    c: float,
    max_iter: int,
    k: int,
    knn_weights: str,
    knn_metric: str,
) -> np.ndarray:
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_val = scaler.transform(x_val)

    if classifier == "lr":
        clf = LogisticRegression(
            max_iter=max_iter,
            C=c,
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(x_train, y_train)
        return clf.predict(x_val)

    if classifier == "knn":
        clf = KNeighborsClassifier(
            n_neighbors=k,
            weights=knn_weights,
            metric=knn_metric,
        )
        clf.fit(x_train, y_train)
        return clf.predict(x_val)

    raise ValueError(classifier)


def train_linear_head_fold(
    probe: LinearProbeHead,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> LinearProbeHead:
    probe.train()
    probe.backbone.eval()
    optimizer = torch.optim.AdamW(probe.head.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    best_state = None
    best_acc = -1.0

    for _ in range(epochs):
        probe.train()
        for images, ys in train_loader:
            images = images.to(device, non_blocking=True)
            ys = ys.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = probe(images)
            loss = criterion(logits, ys)
            loss.backward()
            optimizer.step()

        probe.eval()
        correct = total = 0
        with torch.inference_mode():
            for images, ys in val_loader:
                images = images.to(device, non_blocking=True)
                pred = probe(images).argmax(dim=1).cpu()
                correct += (pred == ys).sum().item()
                total += ys.size(0)
        acc = correct / max(total, 1)
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in probe.head.state_dict().items()}

    if best_state is not None:
        probe.head.load_state_dict(best_state)
    return probe


@torch.inference_mode()
def predict_linear_head(probe: LinearProbeHead, loader: DataLoader, device: torch.device) -> np.ndarray:
    probe.eval()
    preds: list[int] = []
    for images, ys in loader:
        images = images.to(device, non_blocking=True)
        pred = probe(images).argmax(dim=1).cpu().numpy()
        preds.extend(pred.tolist())
    return np.asarray(preds)


def eval_fold_predictions(y_val: np.ndarray, pred: np.ndarray, fold: int, n_splits: int, tag: str) -> dict:
    ba = balanced_accuracy_score(y_val, pred)
    mf1 = f1_score(y_val, pred, average="macro")
    report = (
        f"\n--- {tag} Fold {fold}/{n_splits} ---\n"
        + classification_report(y_val, pred, target_names=CLASS_NAMES, digits=3, zero_division=0)
    )
    return {"ba": ba, "mf1": mf1, "report": report}


def run_mode_feature(args, backbone, eval_transform, dataset, labels, device) -> dict[str, dict]:
    features_clean, _ = extract_features_loader(
        backbone,
        DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=make_collate(eval_transform, train=False, pil_augment=None),
            pin_memory=device.type == "cuda",
        ),
        device,
    )
    print(f"特征维度: {features_clean.shape[1]}")

    features_aug = None
    if args.augment:
        features_aug, _ = extract_features_augmented(
            backbone,
            dataset,
            np.arange(len(dataset)),
            eval_transform,
            device,
            args.aug_views,
            args.seed,
        )

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    classifiers = ["lr", "knn"] if args.classifier == "both" else [args.classifier]
    out: dict[str, dict] = {}

    for clf_name in classifiers:
        fold_bal, fold_f1, reports = [], [], []
        for fold, (train_idx, val_idx) in enumerate(skf.split(features_clean, labels), start=1):
            x_train = (features_aug if args.augment and features_aug is not None else features_clean)[train_idx]
            x_val = features_clean[val_idx]
            y_train, y_val = labels[train_idx], labels[val_idx]
            pred = fit_predict_sklearn(
                clf_name, x_train, y_train, x_val, args.seed, args.c, args.max_iter, args.k, args.knn_weights, args.knn_metric
            )
            m = eval_fold_predictions(y_val, pred, fold, args.folds, f"[{clf_name}] feature aug={args.augment}")
            fold_bal.append(m["ba"])
            fold_f1.append(m["mf1"])
            reports.append(m["report"])

        out[clf_name] = {
            "balanced_accuracy_mean": float(np.mean(fold_bal)),
            "balanced_accuracy_std": float(np.std(fold_bal)),
            "macro_f1_mean": float(np.mean(fold_f1)),
            "macro_f1_std": float(np.std(fold_f1)),
            "per_fold_balanced_accuracy": fold_bal,
            "per_fold_macro_f1": fold_f1,
            "reports": reports,
        }
    return out


def run_mode_finetune(args, backbone, eval_transform, dataset, labels, device) -> dict[str, dict]:
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    pil_aug = build_pil_augment() if args.augment else None
    classifiers = ["lr", "knn", "torch"] if args.classifier == "both" else (
        ["torch"] if args.classifier == "torch" else [args.classifier]
    )
    out: dict[str, dict] = {c: {"reports": [], "per_fold_balanced_accuracy": [], "per_fold_macro_f1": []} for c in classifiers}

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels), start=1):
        train_set = Subset(dataset, train_idx.tolist())
        val_set = Subset(dataset, val_idx.tolist())
        y_val = labels[val_idx]

        train_collate = make_collate(eval_transform, train=args.augment, pil_augment=pil_aug)
        train_loader = DataLoader(
            train_set,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=train_collate,
            pin_memory=device.type == "cuda",
        )
        train_loader_feat = DataLoader(
            train_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=train_collate,
            pin_memory=device.type == "cuda",
        )
        val_loader = DataLoader(
            val_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=make_collate(eval_transform, train=False, pil_augment=None),
            pin_memory=device.type == "cuda",
        )

        # --- PyTorch 线性头（真·训练 + 增强）---
        if "torch" in classifiers:
            probe = LinearProbeHead(backbone, NUM_CLASSES).to(device)
            probe = train_linear_head_fold(
                probe, train_loader, val_loader, device, args.epochs, args.lr, args.weight_decay
            )
            pred = predict_linear_head(probe, val_loader, device)
            m = eval_fold_predictions(y_val, pred, fold, args.folds, "[torch head] finetune aug")
            out["torch"]["per_fold_balanced_accuracy"].append(m["ba"])
            out["torch"]["per_fold_macro_f1"].append(m["mf1"])
            out["torch"]["reports"].append(m["report"])
            del probe

        # --- sklearn：冻结 backbone；增强时用 train_loader 随机增强（比逐图 5 视角快）---
        skl_classifiers = [c for c in classifiers if c != "torch"]
        if skl_classifiers:
            if args.augment:
                feat_sum: np.ndarray | None = None
                y_train = labels[train_idx]
                for pass_i in range(3):
                    random.seed(args.seed + fold * 10 + pass_i)
                    f, _ = extract_features_loader(backbone, train_loader_feat, device)
                    feat_sum = f if feat_sum is None else feat_sum + f
                x_train = feat_sum / 3.0  # type: ignore[operator]
                norms = np.linalg.norm(x_train, axis=1, keepdims=True)
                x_train = x_train / np.maximum(norms, 1e-8)
            else:
                x_train, y_train = extract_features_loader(
                    backbone,
                    DataLoader(
                        train_set,
                        batch_size=args.batch_size,
                        shuffle=False,
                        collate_fn=make_collate(eval_transform, False, None),
                    ),
                    device,
                )
            x_val, _ = extract_features_loader(backbone, val_loader, device)

        for clf_name in skl_classifiers:
            pred = fit_predict_sklearn(
                clf_name, x_train, y_train, x_val, args.seed, args.c, args.max_iter, args.k, args.knn_weights, args.knn_metric
            )
            m = eval_fold_predictions(
                y_val, pred, fold, args.folds, f"[{clf_name}] frozen+features aug={args.augment}"
            )
            out[clf_name]["per_fold_balanced_accuracy"].append(m["ba"])
            out[clf_name]["per_fold_macro_f1"].append(m["mf1"])
            out[clf_name]["reports"].append(m["report"])

    for clf_name in out:
        ba = out[clf_name]["per_fold_balanced_accuracy"]
        f1s = out[clf_name]["per_fold_macro_f1"]
        if ba:
            out[clf_name].update(
                {
                    "balanced_accuracy_mean": float(np.mean(ba)),
                    "balanced_accuracy_std": float(np.std(ba)),
                    "macro_f1_mean": float(np.mean(f1s)),
                    "macro_f1_std": float(np.std(f1s)),
                }
            )
    return out


def _print_results(title: str, results: dict) -> None:
    print(f"\n========== {title} ==========")
    print(
        f"Balanced Accuracy: {results['balanced_accuracy_mean']:.4f} "
        f"± {results['balanced_accuracy_std']:.4f}"
    )
    print(
        f"Macro-F1:          {results['macro_f1_mean']:.4f} "
        f"± {results['macro_f1_std']:.4f}"
    )
    print(f"各折 BA: {[round(x, 4) for x in results['per_fold_balanced_accuracy']]}")
    print(f"各折 F1: {[round(x, 4) for x in results['per_fold_macro_f1']]}")
    for rep in results["reports"]:
        print(rep)


def load_backbone_and_transform(
    model_name: str, device: torch.device
) -> tuple[nn.Module, object]:
    if is_medical_model(model_name):
        backbone = load_medical_backbone(model_name, device)
        eval_transform = get_medical_transform(model_name)
        return backbone, eval_transform

    backbone = timm.create_model(model_name, pretrained=True, num_classes=0).to(device)
    data_config = timm.data.resolve_model_data_config(backbone)
    eval_transform = timm.data.create_transform(**data_config, is_training=False)
    return backbone, eval_transform


def main() -> None:
    parser = argparse.ArgumentParser(description="Week15 frozen DINOv2 + classifier CV")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--model", type=str, default=DEFAULT_BACKBONE)
    parser.add_argument(
        "--mode",
        choices=["feature", "finetune"],
        default="finetune",
        help="feature=只提特征+sklearn; finetune=冻结backbone训练线性头(可+增强)",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment", action="store_true", help="训练阶段启用随机增强")
    parser.add_argument("--aug-views", type=int, default=5, help="feature 模式多视角平均次数")
    # --- 逻辑回归 (sklearn) ---
    parser.add_argument("--c", type=float, default=1.0, help="LR: L2 正则强度，越大越易过拟合")
    parser.add_argument("--max-iter", type=int, default=2000, help="LR: 最大迭代次数")
    # --- k-NN (sklearn) ---
    parser.add_argument("--k", type=int, default=5, help="k-NN: 邻居数")
    parser.add_argument("--knn-weights", choices=["uniform", "distance"], default="distance")
    parser.add_argument("--knn-metric", default="cosine", help="k-NN: cosine / euclidean / minkowski 等")
    # --- PyTorch 线性头 (finetune) ---
    parser.add_argument("--epochs", type=int, default=40, help="线性头训练轮数")
    parser.add_argument("--lr", type=float, default=1e-3, help="线性头学习率")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="线性头权重衰减")
    parser.add_argument(
        "--classifier",
        choices=["lr", "knn", "torch", "both"],
        default="both",
        help="lr/knn=sklearn; torch=可训练线性头; both=三种都跑(finetune模式)",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--hf-offline",
        action="store_true",
        help="仅使用 HuggingFace 本地缓存（新模型如 ConvNeXt 首次需联网下载）",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="将 CV 结果写入 JSON",
    )
    args = parser.parse_args()

    if args.hf_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
    # 国内网络可在外部设置 HF_ENDPOINT=https://hf-mirror.com 后再下载新权重

    if args.classifier == "both" and args.mode == "feature":
        clf_list = ["lr", "knn"]
    elif args.classifier == "both":
        clf_list = ["lr", "knn", "torch"]
    else:
        clf_list = [args.classifier]

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    print(f"数据: {args.data_root.resolve()}")
    print(f"模式: {args.mode}  骨干: {args.model}  设备: {device}")
    print(f"冻结 backbone + 增强: {args.augment}")
    print(
        "LR 参数: "
        f"C={args.c}, max_iter={args.max_iter}, class_weight=balanced | "
        f"k-NN 参数: k={args.k}, weights={args.knn_weights}, metric={args.knn_metric}"
    )
    if args.mode == "finetune":
        print(f"线性头训练: epochs={args.epochs}, lr={args.lr}, weight_decay={args.weight_decay}")

    backbone, eval_transform = load_backbone_and_transform(args.model, device)
    n_backbone = freeze_backbone(backbone)
    kind = "病理预训练" if is_medical_model(args.model) else "timm"
    print(f"backbone 已冻结 ({kind}): {n_backbone:,} 参数，特征维 {getattr(backbone, 'num_features', '?')}")

    dataset = CellFewShotDataset(args.data_root)
    labels = np.array([dataset.samples[i][1] for i in range(len(dataset))])
    print(f"样本: {len(dataset)}  类别: {CLASS_NAMES}")

    if args.mode == "feature":
        if "torch" in clf_list:
            raise SystemExit("feature 模式请用 --classifier lr|knn|both（无 torch）")
        results_map = run_mode_feature(args, backbone, eval_transform, dataset, labels, device)
        tag = f"feature aug={args.augment}"
    else:
        results_map = run_mode_finetune(args, backbone, eval_transform, dataset, labels, device)
        tag = f"finetune aug={args.augment}"

    for name in clf_list:
        if name in results_map and results_map[name].get("per_fold_balanced_accuracy"):
            _print_results(f"5-fold [{name}] ({tag})", results_map[name])

    if args.output_json is not None:
        payload = {
            "model": args.model,
            "mode": args.mode,
            "augment": args.augment,
            "classifiers": {
                name: {
                    k: v
                    for k, v in results_map[name].items()
                    if k != "reports"
                }
                for name in clf_list
                if name in results_map
            },
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("结果 JSON:", args.output_json.resolve())


if __name__ == "__main__":
    main()
