# -*- coding: utf-8 -*-
"""DINOv2 + LoRA 5-fold CV with OOF confusion matrix and optional augmentations.

  python run_lora_cv.py --skip-baseline --hf-offline --save-oof
  python run_lora_cv.py --mixup-alpha 0.2 --randaugment --cosine-lr
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import timm
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset

from lora_common import (
    DEFAULT_MODEL,
    LoRAClassifier,
    add_lora_train_args,
    build_lora_backbone,
    compute_class_weights,
    count_trainable,
    extract_features_loader,
    fold_log_dir,
    make_lora_collate,
    predict_model,
    resolve_eval_transform,
    train_config_from_args,
    train_lora_fold,
)
from model_store_utils import (
    apply_hf_offline_env,
    checkpoint_dir,
    load_timm_backbone,
    save_lora_checkpoint,
    sync_timm_pretrained,
)
from cell_dataset import CLASS_NAMES, DATA_ROOT, CellFewShotDataset
from fusion_utils import eval_fold_predictions, fit_predict_sklearn

OUT_DEFAULT = Path(__file__).resolve().parent / "lora_results.json"
OOF_DIR_DEFAULT = Path(__file__).resolve().parent / "oof_output"
RUNS_DEFAULT = Path(__file__).resolve().parent / "runs"


def save_oof_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_dir: Path,
    tag: str = "lora",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    per_class_recall = {CLASS_NAMES[i]: float(report[CLASS_NAMES[i]]["recall"]) for i in range(len(CLASS_NAMES))}
    payload = {
        "tag": tag,
        "balanced_accuracy": float(np.mean([report[c]["recall"] for c in CLASS_NAMES])),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "confusion_matrix": cm.tolist(),
        "class_names": CLASS_NAMES,
        "per_class_recall": per_class_recall,
        "classification_report": report,
    }
    json_path = out_dir / f"oof_{tag}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        ax.set(
            xticks=range(len(CLASS_NAMES)),
            yticks=range(len(CLASS_NAMES)),
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            ylabel="True",
            xlabel="Predicted",
            title=f"OOF Confusion Matrix ({tag})",
        )
        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
        fig.tight_layout()
        fig.savefig(out_dir / f"oof_confusion_{tag}.png", dpi=150)
        plt.close(fig)
        print(f"Saved: {out_dir / f'oof_confusion_{tag}.png'}", flush=True)
    except ImportError:
        print("matplotlib not installed; skipped confusion matrix PNG", flush=True)

    print("\n=== OOF per-class recall ===", flush=True)
    for name in CLASS_NAMES:
        print(f"  {name}: {per_class_recall[name]:.3f}", flush=True)
    low = sorted(per_class_recall.items(), key=lambda x: x[1])[:2]
    print(f"Lowest recall: {low[0][0]}={low[0][1]:.3f}, {low[1][0]}={low[1][1]:.3f}", flush=True)
    print(f"Saved: {json_path.resolve()}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--c", type=float, default=1.0)
    add_lora_train_args(parser)
    parser.add_argument("--classifier", choices=["linear", "knn", "both"], default="linear")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--knn-weights", choices=["uniform", "distance"], default="distance")
    parser.add_argument("--knn-metric", default="cosine")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--save-oof", action="store_true", help="Save OOF preds + confusion matrix")
    parser.add_argument("--oof-dir", type=Path, default=OOF_DIR_DEFAULT)
    parser.add_argument("--oof-tag", type=str, default="lora")
    parser.add_argument("--save-checkpoints", action="store_true", default=True, help="save each fold .pt (default on)")
    parser.add_argument("--no-save-checkpoints", action="store_false", dest="save_checkpoints")
    parser.add_argument("--checkpoint-tag", type=str, default="lora_cv", help="subdir under model_store/checkpoints/")
    parser.add_argument("--tb-root", type=Path, default=RUNS_DEFAULT, help="TensorBoard log root")
    parser.add_argument("--no-tensorboard", action="store_true", help="disable TB / history.json per fold")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hf-offline", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()

    apply_hf_offline_env(args.hf_offline)
    sync_timm_pretrained(args.model)

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_cfg = train_config_from_args(args)
    targets = list(train_cfg.target_modules)
    aug_note = []
    if train_cfg.mixup_alpha > 0:
        aug_note.append(f"mixup={train_cfg.mixup_alpha}")
    if train_cfg.cutmix_alpha > 0:
        aug_note.append(f"cutmix={train_cfg.cutmix_alpha}")
    if train_cfg.randaugment:
        aug_note.append("randaugment")
    if train_cfg.cosine_lr:
        aug_note.append("cosine_lr")
    if args.class_weights != "none":
        aug_note.append(f"class_weights={args.class_weights}")
    if train_cfg.focal_gamma > 0:
        aug_note.append(f"focal_gamma={train_cfg.focal_gamma}")
    if train_cfg.tta:
        aug_note.append("tta")

    print(
        f"Model: {args.model}  LoRA r={train_cfg.rank} alpha={train_cfg.lora_alpha} "
        f"targets={targets}  aug=[{', '.join(aug_note) or 'default PIL'}]",
        flush=True,
    )

    input_size = getattr(args, "input_size", 0) or None
    eval_transform, data_config = resolve_eval_transform(
        args.model, input_size if input_size and input_size > 0 else None
    )
    print(f"Input size: {data_config.get('input_size')}", flush=True)
    if not args.no_tensorboard:
        print(f"TensorBoard: tensorboard --logdir {args.tb_root.resolve()}", flush=True)

    img_size = input_size if input_size and input_size > 0 else None
    backbone_probe = build_lora_backbone(
        args.model, train_cfg.rank, train_cfg.lora_alpha, train_cfg.lora_dropout, targets, img_size
    )
    n_train, n_total = count_trainable(
        LoRAClassifier(backbone_probe, len(CLASS_NAMES), head_dropout=train_cfg.head_dropout)
    )
    print(f"Trainable: {n_train:,} / {n_total:,} ({100 * n_train / n_total:.2f}%)", flush=True)
    del backbone_probe

    dataset = CellFewShotDataset(args.data_root)
    labels = np.array([dataset.samples[i][1] for i in range(len(dataset))])

    frozen_res = None
    if not args.skip_baseline:
        from run_cv_baseline import freeze_backbone, run_mode_feature

        class NS:
            pass

        ns = NS()
        ns.folds = args.folds
        ns.batch_size = train_cfg.batch_size
        ns.seed = args.seed
        ns.augment = False
        ns.aug_views = 5
        ns.c = args.c
        ns.max_iter = 2000
        ns.k = 5
        ns.knn_weights = "distance"
        ns.knn_metric = "cosine"
        ns.classifier = "lr"

        bb = load_timm_backbone(args.model, num_classes=0, img_size=img_size).to(device)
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
    clf_names = ["linear", "knn"] if args.classifier == "both" else [args.classifier]
    results_map: dict[str, dict] = {
        name: {"per_fold_balanced_accuracy": [], "per_fold_macro_f1": []} for name in clf_names
    }

    oof_pred = np.full(len(labels), -1, dtype=np.int64)
    oof_true = labels.copy()

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels), start=1):
        print(f"\n=== Fold {fold}/{args.folds} ===", flush=True)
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
        train_loader_eval = DataLoader(
            train_set,
            batch_size=train_cfg.batch_size,
            shuffle=False,
            collate_fn=make_lora_collate(eval_transform, train_cfg, train=False),
        )
        run_name = f"{args.oof_tag}_seed{args.seed}"
        if input_size and input_size > 0:
            run_name = f"{run_name}_s{input_size}"
        tb_dir = None if args.no_tensorboard else fold_log_dir(args.tb_root, run_name, fold)
        fold_cfg = replace(
            train_cfg,
            class_weights=compute_class_weights(
                y_train, len(CLASS_NAMES), args.class_weights, device
            ),
        )
        clf = train_lora_fold(clf, train_loader, val_loader, device, fold_cfg, log_dir=tb_dir)

        if args.save_checkpoints:
            ckpt_path = checkpoint_dir(args.checkpoint_tag) / f"fold{fold}_seed{args.seed}.pt"
            save_lora_checkpoint(
                ckpt_path,
                clf,
                model_name=args.model,
                train_cfg=train_cfg.__dict__,
                fold=fold,
                seed=args.seed,
                extra={"classifier": args.classifier, "oof_tag": args.oof_tag},
            )
            print(f"Saved checkpoint: {ckpt_path.resolve()}", flush=True)

        if "linear" in clf_names:
            pred = predict_model(clf, val_loader, device, tta=train_cfg.tta)
            m = eval_fold_predictions(y_val, pred, fold, args.folds, "[LoRA+linear]")
            results_map["linear"]["per_fold_balanced_accuracy"].append(m["ba"])
            results_map["linear"]["per_fold_macro_f1"].append(m["mf1"])
            print(f"Fold {fold} linear BA={m['ba']:.4f} F1={m['mf1']:.4f}", flush=True)
            if args.save_oof:
                oof_pred[val_idx] = pred

        if "knn" in clf_names:
            x_train, _ = extract_features_loader(clf, train_loader_eval, device)
            x_val, _ = extract_features_loader(clf, val_loader, device)
            pred = fit_predict_sklearn(
                "knn", x_train, y_train, x_val, args.seed, args.c, 2000,
                args.k, args.knn_weights, args.knn_metric,
            )
            m = eval_fold_predictions(y_val, pred, fold, args.folds, "[LoRA+kNN]")
            results_map["knn"]["per_fold_balanced_accuracy"].append(m["ba"])
            results_map["knn"]["per_fold_macro_f1"].append(m["mf1"])
            print(f"Fold {fold} kNN BA={m['ba']:.4f} F1={m['mf1']:.4f}", flush=True)

        del clf, bb
        if device.type == "cuda":
            torch.cuda.empty_cache()

    lora_res: dict[str, dict] = {}
    for name in clf_names:
        ba = results_map[name]["per_fold_balanced_accuracy"]
        f1s = results_map[name]["per_fold_macro_f1"]
        lora_res[name] = {
            "balanced_accuracy_mean": float(np.mean(ba)),
            "balanced_accuracy_std": float(np.std(ba)),
            "macro_f1_mean": float(np.mean(f1s)),
            "macro_f1_std": float(np.std(f1s)),
            "per_fold_balanced_accuracy": ba,
            "per_fold_macro_f1": f1s,
        }
        print(
            f"\n[LoRA+{name}] BA={lora_res[name]['balanced_accuracy_mean']:.4f} "
            f"+/- {lora_res[name]['balanced_accuracy_std']:.4f}  "
            f"F1={lora_res[name]['macro_f1_mean']:.4f}",
            flush=True,
        )

    oof_payload = None
    if args.save_oof and np.all(oof_pred >= 0):
        oof_payload = save_oof_report(oof_true, oof_pred, args.oof_dir, args.oof_tag)

    primary = lora_res[clf_names[0]]
    payload: dict = {
        "model": args.model,
        "classifier": args.classifier,
        "augmentation": {
            "mixup_alpha": train_cfg.mixup_alpha,
            "cutmix_alpha": train_cfg.cutmix_alpha,
            "randaugment": train_cfg.randaugment,
            "cosine_lr": train_cfg.cosine_lr,
            "class_weights": args.class_weights,
            "focal_gamma": train_cfg.focal_gamma,
            "tta": train_cfg.tta,
        },
        "input_size": list(data_config.get("input_size", [])),
        "tensorboard_root": str(args.tb_root.resolve()) if not args.no_tensorboard else None,
        "lora": {
            "rank": train_cfg.rank,
            "alpha": train_cfg.lora_alpha,
            "dropout": train_cfg.lora_dropout,
            "target_modules": targets,
            "trainable_params": n_train,
            "epochs": train_cfg.epochs,
            "head_lr": train_cfg.head_lr,
            "lora_lr": train_cfg.lora_lr,
            "results": lora_res,
            "ba_mean": primary["balanced_accuracy_mean"],
            "ba_std": primary["balanced_accuracy_std"],
            "f1_mean": primary["macro_f1_mean"],
            "f1_std": primary["macro_f1_std"],
            "per_fold_ba": primary["per_fold_balanced_accuracy"],
        },
    }
    if oof_payload is not None:
        payload["oof"] = {
            "per_class_recall": oof_payload["per_class_recall"],
            "macro_f1": oof_payload["macro_f1"],
            "confusion_matrix": oof_payload["confusion_matrix"],
        }
    if frozen_res is not None:
        payload["frozen_feature_lr"] = {
            "ba_mean": frozen_res["balanced_accuracy_mean"],
            "f1_mean": frozen_res["macro_f1_mean"],
        }

    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {args.out.resolve()}")


if __name__ == "__main__":
    main()
