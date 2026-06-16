# -*- coding: utf-8 -*-
"""DINOv2 + LoRA + feature RAG ensemble (5-fold CV).

Per fold: train LoRA+linear, then fuse linear softmax with k-NN retrieval vote
on LoRA L2-normalized features (same space as kNN eval).

  python run_lora_rag_cv.py --skip-baseline --hf-offline --save-oof
  python run_lora_rag_cv.py --linear-weight 0.8 --k 10 --hf-offline
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset

from lora_common import (
    DEFAULT_MODEL,
    LoRAClassifier,
    add_lora_train_args,
    build_lora_backbone,
    extract_features_loader,
    make_lora_collate,
    predict_model,
    resolve_eval_transform,
    train_config_from_args,
    train_lora_fold,
    fold_log_dir,
)
from model_store_utils import (
    apply_hf_offline_env,
    checkpoint_dir,
    save_lora_checkpoint,
    sync_timm_pretrained,
)
from run_cv_baseline import CLASS_NAMES, DATA_ROOT, CellFewShotDataset, eval_fold_predictions
from run_lora_cv import save_oof_report
from run_rag_cv import balanced_topk, majority_vote

ROOT = Path(__file__).resolve().parent
OUT_DEFAULT = ROOT / "lora_rag_results.json"
RUNS_DIR = ROOT / "runs" / "lora_rag"


def linear_probs(model: LoRAClassifier, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    probs: list[np.ndarray] = []
    with torch.inference_mode():
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probs.append(F.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def rag_class_probs(
    query_feat: np.ndarray,
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    k: int,
    num_classes: int,
) -> np.ndarray:
    """Weighted vote -> class probability vector."""
    sims = train_feats @ query_feat
    nbr_idx = balanced_topk(sims, train_labels, k, num_classes)
    nbr_labels = train_labels[nbr_idx]
    nbr_sims = sims[nbr_idx]
    probs = np.zeros(num_classes, dtype=np.float64)
    for lab, sim in zip(nbr_labels, nbr_sims):
        probs[int(lab)] += max(float(sim), 0.0)
    if probs.sum() <= 0:
        probs[int(majority_vote(nbr_labels, nbr_sims))] = 1.0
    else:
        probs /= probs.sum()
    return probs


def rag_predict_all(
    val_feats: np.ndarray,
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    k: int,
    num_classes: int,
) -> np.ndarray:
    preds = []
    for i in range(len(val_feats)):
        p = rag_class_probs(val_feats[i], train_feats, train_labels, k, num_classes)
        preds.append(int(p.argmax()))
    return np.asarray(preds)


def ensemble_predict(
    linear_p: np.ndarray,
    val_feats: np.ndarray,
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    k: int,
    linear_weight: float,
    num_classes: int,
) -> np.ndarray:
    rag_w = 1.0 - linear_weight
    preds = []
    for i in range(len(val_feats)):
        rag_p = rag_class_probs(val_feats[i], train_feats, train_labels, k, num_classes)
        fused = linear_weight * linear_p[i] + rag_w * rag_p
        preds.append(int(fused.argmax()))
    return np.asarray(preds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    add_lora_train_args(parser)
    parser.add_argument("--k", type=int, default=10, help="RAG retrieval neighbors")
    parser.add_argument(
        "--linear-weight",
        type=float,
        default=0.75,
        help="ensemble: w*linear + (1-w)*rag (default 0.75)",
    )
    parser.add_argument(
        "--sweep-weights",
        type=str,
        default="",
        help="optional comma weights e.g. 0.6,0.7,0.8,0.9 to pick best on OOF",
    )
    parser.add_argument("--save-oof", action="store_true")
    parser.add_argument("--oof-dir", type=Path, default=ROOT / "oof_output")
    parser.add_argument("--save-checkpoints", action="store_true", default=True)
    parser.add_argument("--no-save-checkpoints", action="store_false", dest="save_checkpoints")
    parser.add_argument("--checkpoint-tag", type=str, default="lora_rag_cv")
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
    num_classes = len(CLASS_NAMES)

    eval_transform, _ = resolve_eval_transform(args.model)
    dataset = CellFewShotDataset(args.data_root)
    labels = np.array([dataset.samples[i][1] for i in range(len(dataset))])

    weight_candidates = [args.linear_weight]
    if args.sweep_weights.strip():
        weight_candidates = [float(x.strip()) for x in args.sweep_weights.split(",") if x.strip()]

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    fold_linear_ba: list[float] = []
    fold_rag_ba: list[float] = []
    fold_ens: dict[float, list[float]] = {w: [] for w in weight_candidates}
    fold_ens_f1: dict[float, list[float]] = {w: [] for w in weight_candidates}

    oof_linear = np.full(len(labels), -1, dtype=np.int64)
    oof_rag = np.full(len(labels), -1, dtype=np.int64)
    oof_ens: dict[float, np.ndarray] = {w: np.full(len(labels), -1, dtype=np.int64) for w in weight_candidates}

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels), start=1):
        print(f"\n=== Fold {fold}/{args.folds} ===", flush=True)
        train_set = Subset(dataset, train_idx.tolist())
        val_set = Subset(dataset, val_idx.tolist())
        y_val = labels[val_idx]
        y_train = labels[train_idx]

        bb = build_lora_backbone(
            args.model, train_cfg.rank, train_cfg.lora_alpha, train_cfg.lora_dropout, targets
        ).to(device)
        clf = LoRAClassifier(bb, num_classes).to(device)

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
            log_dir=fold_log_dir(RUNS_DIR.parent, f"lora_rag_seed{args.seed}", fold),
        )

        if args.save_checkpoints:
            ckpt = checkpoint_dir(args.checkpoint_tag) / f"fold{fold}_seed{args.seed}.pt"
            save_lora_checkpoint(
                ckpt,
                clf,
                model_name=args.model,
                train_cfg=train_cfg.__dict__,
                fold=fold,
                seed=args.seed,
                extra={"k": args.k, "linear_weight": args.linear_weight},
            )
            print(f"Saved checkpoint: {ckpt}", flush=True)

        pred_lin = predict_model(clf, val_loader, device)
        m_lin = eval_fold_predictions(y_val, pred_lin, fold, args.folds, "[LoRA linear]")
        fold_linear_ba.append(m_lin["ba"])
        oof_linear[val_idx] = pred_lin

        x_train, _ = extract_features_loader(clf, train_loader_eval, device)
        x_val, _ = extract_features_loader(clf, val_loader, device)
        pred_rag = rag_predict_all(x_val, x_train, y_train, args.k, num_classes)
        ba_rag = balanced_accuracy_score(y_val, pred_rag)
        fold_rag_ba.append(ba_rag)
        oof_rag[val_idx] = pred_rag
        print(f"Fold {fold} RAG-only BA={ba_rag:.4f}", flush=True)

        lin_probs = linear_probs(clf, val_loader, device)
        for w in weight_candidates:
            pred_e = ensemble_predict(lin_probs, x_val, x_train, y_train, args.k, w, num_classes)
            ba_e = balanced_accuracy_score(y_val, pred_e)
            f1_e = f1_score(y_val, pred_e, average="macro")
            fold_ens[w].append(ba_e)
            fold_ens_f1[w].append(f1_e)
            oof_ens[w][val_idx] = pred_e
            print(f"Fold {fold} ensemble w={w:.2f} BA={ba_e:.4f} F1={f1_e:.4f}", flush=True)

        del clf, bb
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def summarize(name: str, ba_list: list[float], f1_list: list[float] | None = None) -> dict:
        d = {
            "ba_mean": float(np.mean(ba_list)),
            "ba_std": float(np.std(ba_list)),
            "per_fold_ba": ba_list,
        }
        if f1_list is not None:
            d["f1_mean"] = float(np.mean(f1_list))
            d["f1_std"] = float(np.std(f1_list))
            d["per_fold_f1"] = f1_list
        return d

    best_w = max(weight_candidates, key=lambda w: np.mean(fold_ens[w]))
    payload: dict = {
        "model": args.model,
        "lora_config": train_cfg.__dict__,
        "rag": {"k": args.k, "encoder": "LoRA L2 features (per-fold trained)"},
        "linear_only": summarize("linear", fold_linear_ba),
        "rag_only": summarize("rag", fold_rag_ba),
        "ensemble": {
            str(w): {
                **summarize(f"ens_{w}", fold_ens[w], fold_ens_f1[w]),
                "linear_weight": w,
                "rag_weight": 1.0 - w,
            }
            for w in weight_candidates
        },
        "best_linear_weight": best_w,
        "best_ensemble_ba": float(np.mean(fold_ens[best_w])),
        "comparison_baseline_frozen_rag": {
            "note": "run_rag_cv.py frozen DINO + majority K=10",
            "ba_mean": 0.396,
        },
        "comparison_lora_linear_only": {
            "note": "typical LoRA linear CV",
            "ba_mean": 0.656,
        },
    }

    print(f"\n=== Summary ===", flush=True)
    print(f"LoRA linear  BA={payload['linear_only']['ba_mean']:.4f}", flush=True)
    print(f"LoRA RAG     BA={payload['rag_only']['ba_mean']:.4f}", flush=True)
    print(f"Best ensemble w={best_w} BA={payload['best_ensemble_ba']:.4f}", flush=True)

    if args.save_oof and np.all(oof_linear >= 0):
        save_oof_report(labels, oof_linear, args.oof_dir, "lora_linear")
        save_oof_report(labels, oof_rag, args.oof_dir, "lora_rag")
        oof_best = save_oof_report(labels, oof_ens[best_w], args.oof_dir, f"lora_rag_ens_w{best_w}")
        payload["oof"] = {
            "linear": payload["linear_only"]["ba_mean"],
            "rag": payload["rag_only"]["ba_mean"],
            "ensemble": oof_best["balanced_accuracy"],
            "best_weight": best_w,
            "per_class_recall_ensemble": oof_best["per_class_recall"],
        }

    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
