# -*- coding: utf-8 -*-
"""Honest pseudo-label / OOF experiments combining 0.72-style fusion.

Arms (see leakage notes in output JSON):
  A_strict_blend   — replicate fold-honest Linear+End2end blend (val OOS); no pseudo
  C_oof_blend      — OOF blend probs on 250 val slots (each sample predicted once OOS)
  B_dev_frozen     — (legacy) per-round retrain teacher; known issues
  B_dev_frozen_v2  — fixed 3-seed dev 0.72 teacher + accumulate pseudo + warm-start + blend eval
  B_dev_frozen_v3  — v2 + re-select pseudo from student blend each round (local self-train style)

  python run_pseudo_fusion_experiments.py --arms B_dev_frozen_v2 --conf-threshold 0.8 --rounds 2 --input-size 518
  python run_pseudo_fusion_experiments.py --arms B_dev_frozen_v3 --conf-threshold 0.75 --rounds 2 --input-size 518
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(VENDOR))

from cache_end2end_probs import prob_path, PROB_DIR
from lora_rag_cache import DEFAULT_CACHE_DIR, resolve_cache_dir
from lora_common import (
    DEFAULT_MODEL,
    LoRAClassifier,
    add_lora_train_args,
    build_lora_backbone,
    compute_class_weights,
    extract_features_loader,
    make_lora_collate,
    make_selftrain_collate,
    predict_model,
    resolve_eval_transform,
    train_config_from_args,
    train_lora_fold,
    train_lora_selftrain_fold,
)
from make_splits import load_split, make_split
from model_store_utils import apply_hf_offline_env, apply_project_cache_env, sync_timm_pretrained
from run_cv_baseline import CLASS_NAMES, DATA_ROOT, CellFewShotDataset
from week15_data import NUM_CLASSES, PathLabelDataset, SelfTrainPathDataset
from run_strict_maha_fusion import fusion_prob_average, linear_predict_proba, load_fold_features

BLEND_W = 0.72
SEEDS = [42, 43, 44]


def _linear_prob_avg_fold(fold: int, cache_dir: Path, seeds: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probs, y_val = None, None
    for s in seeds:
        xt, yt, xv, yv = load_fold_features(fold, s, cache_dir)
        p = linear_predict_proba(xt, yt, xv)
        probs = p if probs is None else probs + p
        y_val = yv
    assert probs is not None and y_val is not None
    return probs / len(seeds), xt, yt, y_val


def _end2end_prob_avg_fold(fold: int, prob_dir: Path, seeds: list[int]) -> np.ndarray:
    probs = None
    for s in seeds:
        d = np.load(prob_path(fold, s, prob_dir))
        p = d["val_proba"]
        probs = p if probs is None else probs + p
    assert probs is not None
    return probs / len(seeds)


def arm_a_strict_blend(folds: int, seeds: list[int], cache_dir: Path, prob_dir: Path, w: float) -> dict:
    ba_list, f1_list = [], []
    for fold in range(1, folds + 1):
        lin_p, _, _, yv = _linear_prob_avg_fold(fold, cache_dir, seeds)
        e2e_p = _end2end_prob_avg_fold(fold, prob_dir, seeds)
        fused = w * lin_p + (1.0 - w) * e2e_p
        pred = fused.argmax(1)
        ba_list.append(float(balanced_accuracy_score(yv, pred)))
        f1_list.append(float(f1_score(yv, pred, average="macro")))
        print(f"  [A] fold {fold} BA={ba_list[-1]:.4f}", flush=True)
    return {
        "arm": "A_strict_blend",
        "leakage": "none — each val fold predicted by models trained without that val (strict 5-fold)",
        "protocol": "strict 5-fold CV; 3-seed Linear prob_avg + 3-seed End2end prob_avg; blend w",
        "blend_weight": w,
        "ba_mean": float(np.mean(ba_list)),
        "ba_std": float(np.std(ba_list)),
        "f1_mean": float(np.mean(f1_list)),
        "per_fold_ba": ba_list,
        "pseudo_used": False,
    }


def arm_c_oof_blend(folds: int, seeds: list[int], cache_dir: Path, prob_dir: Path, w: float) -> dict:
    oof_probs = []
    oof_y = []
    for fold in range(1, folds + 1):
        lin_p, _, _, yv = _linear_prob_avg_fold(fold, cache_dir, seeds)
        e2e_p = _end2end_prob_avg_fold(fold, prob_dir, seeds)
        fused = w * lin_p + (1.0 - w) * e2e_p
        oof_probs.append(fused)
        oof_y.append(yv)
    oof_probs = np.concatenate(oof_probs, axis=0)
    oof_y = np.concatenate(oof_y, axis=0)
    pred = oof_probs.argmax(1)
    ba = float(balanced_accuracy_score(oof_y, pred))
    f1 = float(f1_score(oof_y, pred, average="macro"))
    print(f"  [C] OOF blend BA={ba:.4f} (n={len(oof_y)})", flush=True)
    return {
        "arm": "C_oof_blend",
        "leakage": "none for OOF metric — each of 250 samples predicted only when in val fold",
        "protocol": "concat 5x50 OOF blend probabilities; BA on all 250 once",
        "blend_weight": w,
        "ba_mean": ba,
        "ba_std": 0.0,
        "f1_mean": f1,
        "n_samples": int(len(oof_y)),
        "note": "OOF BA should match strict 5-fold mean BA; meta-stack on OOF is separate",
        "pseudo_used": False,
    }


@torch.no_grad()
def _predict_proba(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, confs = [], []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p = F.softmax(model(images).float(), dim=-1)
        c, _ = p.max(dim=-1)
        probs.append(p.cpu().numpy())
        confs.append(c.cpu().numpy())
    return np.concatenate(probs), np.concatenate(confs)


def _blend_teacher_proba(
    model: LoRAClassifier,
    train_loader,
    frozen_loader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_tr, y_tr = extract_features_loader(model, train_loader, device)
    x_fr, y_fr_dummy = extract_features_loader(model, frozen_loader, device)
    lr = LogisticRegression(max_iter=2000, C=1.0)
    lr.fit(x_tr, y_tr)
    lin_tr = lr.predict_proba(x_tr)
    lin_fr = lr.predict_proba(x_fr)
    e2e_tr, _ = _predict_proba(model, train_loader, device)
    e2e_fr, conf_fr = _predict_proba(model, frozen_loader, device)
    w = BLEND_W
    blend_fr = w * lin_fr + (1.0 - w) * e2e_fr
    blend_tr = w * lin_tr + (1.0 - w) * e2e_tr
    return blend_tr, blend_fr, conf_fr, y_tr


def _select_pseudo(preds, confs, threshold: float, cap: int = 20) -> tuple[list[int], dict]:
    order = np.argsort(-confs)
    chosen, per_class = [], {c: 0 for c in range(len(CLASS_NAMES))}
    for i in order:
        c = int(preds[i])
        if confs[i] < threshold:
            continue
        if per_class[c] >= cap:
            continue
        chosen.append(int(i))
        per_class[c] += 1
    return chosen, per_class


def _one_hot_labels(labels: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    y = np.zeros((len(labels), num_classes), dtype=np.float32)
    y[np.arange(len(labels)), labels.astype(np.int64)] = 1.0
    return y


def _build_selftrain_arrays(
    base_tr_paths: list[str],
    base_tr_labels: np.ndarray,
    pseudo_paths: list[str],
    pseudo_labels: list[int],
    pseudo_soft: dict[str, np.ndarray],
    pseudo_weights: dict[str, float],
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    paths = list(base_tr_paths) + list(pseudo_paths)
    labels = np.concatenate(
        [base_tr_labels, np.asarray(pseudo_labels, dtype=np.int64)]
    ) if pseudo_paths else base_tr_labels.copy()
    n_dev = len(base_tr_paths)
    weights = np.ones(len(paths), dtype=np.float32)
    is_pseudo = np.array([False] * n_dev + [True] * len(pseudo_paths), dtype=bool)
    soft = _one_hot_labels(base_tr_labels)
    for i, p in enumerate(pseudo_paths):
        row = np.asarray(pseudo_soft[p], dtype=np.float32).reshape(1, -1)
        soft = np.vstack([soft, row])
        weights[n_dev + i] = float(pseudo_weights[p])
    return paths, labels, weights, soft, is_pseudo


def _merge_pseudo_soft(
    paths: list[str],
    labels: list[int],
    soft: dict[str, np.ndarray],
    weights: dict[str, float],
    new_paths: list[str],
    new_labels: list[int],
    new_soft: dict[str, np.ndarray],
    new_weights: dict[str, float],
) -> tuple[list[str], list[int], dict[str, np.ndarray], dict[str, float]]:
    merged_l = dict(zip(paths, labels))
    merged_s = dict(soft)
    merged_w = dict(weights)
    for p, y in zip(new_paths, new_labels):
        merged_l[p] = int(y)
    merged_s.update(new_soft)
    merged_w.update(new_weights)
    keys = list(merged_l.keys())
    return keys, [merged_l[k] for k in keys], merged_s, merged_w


def _select_pseudo_with_soft(
    preds: np.ndarray,
    confs: np.ndarray,
    prob: np.ndarray,
    pool_paths: list[str],
    threshold: float,
    cap: int,
    weight_power: float = 2.0,
) -> tuple[list[int], dict, dict[str, np.ndarray], dict[str, float]]:
    chosen, per_class = _select_pseudo(preds, confs, threshold, cap)
    soft = {pool_paths[i]: prob[i].astype(np.float32) for i in chosen}
    weights = {pool_paths[i]: float(confs[i] ** weight_power) for i in chosen}
    return chosen, per_class, soft, weights


def _norm_path(p: str | Path) -> str:
    return str(Path(p).resolve())


def _glob_image_paths(root: Path, exts: tuple[str, ...] = (".png", ".PNG")) -> list[str]:
    if not root.is_dir():
        raise FileNotFoundError(f"unlabeled-dir not found: {root}")
    seen: set[str] = set()
    out: list[str] = []
    for ext in exts:
        for p in sorted(root.rglob(f"*{ext}")):
            key = _norm_path(p)
            if key not in seen:
                seen.add(key)
                out.append(str(p))
    return out


def _build_pseudo_pool(
    frozen_paths: list[str],
    unlabeled_paths: list[str],
    *,
    include_frozen: bool,
) -> list[str]:
    pool: list[str] = []
    seen: set[str] = set()
    sources = list(frozen_paths) if include_frozen else []
    sources.extend(unlabeled_paths)
    for p in sources:
        key = _norm_path(p)
        if key in seen:
            continue
        seen.add(key)
        pool.append(str(p))
    return pool


def _class_caps_adaptive(per_class_cap: int, dev_labels: np.ndarray, min_cap: int = 1) -> dict[int, int]:
    prior = np.bincount(dev_labels, minlength=NUM_CLASSES).astype(np.float64)
    prior = prior / max(prior.sum(), 1.0)
    total_budget = per_class_cap * NUM_CLASSES
    caps: dict[int, int] = {}
    for c in range(NUM_CLASSES):
        caps[c] = max(min_cap, int(round(total_budget * prior[c])))
    return caps


def _margin_from_prob(prob: np.ndarray) -> np.ndarray:
    top2 = np.partition(prob, -2, axis=1)[:, -2:]
    return top2[:, 1] - top2[:, 0]


def _consensus_agreement(consensus_preds: np.ndarray, majority_pred: np.ndarray) -> np.ndarray:
    return (consensus_preds == majority_pred[:, None]).sum(axis=1)


def _select_pseudo_advanced(
    pool_paths: list[str],
    blend_prob: np.ndarray,
    e2e_prob: np.ndarray,
    *,
    conf_threshold: float,
    margin_threshold: float,
    class_caps: dict[int, int],
    weight_power: float,
    consensus_preds: np.ndarray | None = None,
    consensus_min: int = 1,
    max_total: int | None = None,
    max_weight: float = 0.9,
) -> tuple[list[int], dict, dict[str, np.ndarray], dict[str, float]]:
    preds = blend_prob.argmax(1)
    confs = e2e_prob.max(axis=1)
    margins = _margin_from_prob(blend_prob)
    if consensus_preds is not None:
        agree = _consensus_agreement(consensus_preds, preds)
    else:
        agree = np.full(len(pool_paths), consensus_min, dtype=np.int64)

    order = np.argsort(-confs)
    chosen: list[int] = []
    per_class = {c: 0 for c in range(NUM_CLASSES)}
    for i in order:
        if confs[i] < conf_threshold:
            continue
        if margin_threshold > 0 and margins[i] < margin_threshold:
            continue
        if agree[i] < consensus_min:
            continue
        c = int(preds[i])
        if per_class[c] >= class_caps[c]:
            continue
        chosen.append(int(i))
        per_class[c] += 1
        if max_total is not None and len(chosen) >= max_total:
            break

    soft = {pool_paths[i]: blend_prob[i].astype(np.float32) for i in chosen}
    weights = {
        pool_paths[i]: min(max_weight, float(confs[i] ** weight_power)) for i in chosen
    }
    return chosen, per_class, soft, weights


def _path_loader(
    paths: list[str],
    batch_size: int,
    collate_fn,
    *,
    pin_memory: bool,
) -> DataLoader:
    dummy = np.zeros(len(paths), dtype=np.int64)
    return DataLoader(
        PathLabelDataset(paths, dummy),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
    )


@torch.no_grad()
def _ensemble_blend_on_loader(
    model_states: dict[int, dict],
    seeds: list[int],
    support_loader: DataLoader,
    query_loader: DataLoader,
    device: torch.device,
    blend_w: float,
    args,
    train_cfg,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    blend_chunks: list[np.ndarray] = []
    e2e_chunks: list[np.ndarray] = []
    pred_chunks: list[np.ndarray] = []
    for seed in seeds:
        bb = build_lora_backbone(
            args.model, train_cfg.rank, train_cfg.lora_alpha, train_cfg.lora_dropout,
            list(train_cfg.target_modules), args.input_size or None,
        ).to(device)
        model = LoRAClassifier(bb, len(CLASS_NAMES), head_dropout=train_cfg.head_dropout).to(device)
        model.load_state_dict(model_states[seed])
        model.eval()
        blend_p = _model_blend_proba(model, support_loader, query_loader, device, blend_w)
        e2e_p, _ = _predict_proba(model, query_loader, device)
        blend_chunks.append(blend_p)
        e2e_chunks.append(e2e_p)
        pred_chunks.append(blend_p.argmax(1))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    blend_mean = np.mean(blend_chunks, axis=0)
    e2e_mean = np.mean(e2e_chunks, axis=0)
    consensus = np.stack(pred_chunks, axis=1)
    return blend_mean, e2e_mean, consensus


def _export_pseudo_json(
    out_path: Path,
    *,
    round_idx: int,
    pool_paths: list[str],
    chosen: list[int],
    blend_prob: np.ndarray,
    e2e_prob: np.ndarray,
    source: str,
) -> None:
    rows = []
    margins = _margin_from_prob(blend_prob)
    for i in chosen:
        rows.append({
            "path": pool_paths[i],
            "pred": int(blend_prob[i].argmax()),
            "pred_name": CLASS_NAMES[int(blend_prob[i].argmax())],
            "conf_e2e": float(e2e_prob[i].max()),
            "margin_blend": float(margins[i]),
            "prob_blend": blend_prob[i].tolist(),
            "round": round_idx,
            "source": source,
        })
    out_path.write_text(json.dumps({"n": len(rows), "entries": rows}, indent=2, ensure_ascii=False), encoding="utf-8")


def _merge_pseudo(
    paths: list[str], labels: list[int], new_paths: list[str], new_labels: list[int]
) -> tuple[list[str], list[int]]:
    merged = dict(zip(paths, labels))
    for p, y in zip(new_paths, new_labels):
        merged[p] = int(y)
    keys = list(merged.keys())
    return keys, [merged[k] for k in keys]


@torch.no_grad()
def _model_blend_proba(
    model: LoRAClassifier,
    support_loader: DataLoader,
    query_loader: DataLoader,
    device: torch.device,
    blend_w: float,
) -> np.ndarray:
    """Fit sklearn LR on support features only; blend with end2end probs on query."""
    x_sup, y_sup = extract_features_loader(model, support_loader, device)
    x_q, _ = extract_features_loader(model, query_loader, device)
    lr = LogisticRegression(max_iter=2000, C=1.0)
    lr.fit(x_sup, y_sup)
    lin_q = lr.predict_proba(x_q)
    e2e_q, _ = _predict_proba(model, query_loader, device)
    return blend_w * lin_q + (1.0 - blend_w) * e2e_q


def _train_dev_model(
    seed: int,
    dataset: CellFewShotDataset,
    tr_idx: list[int],
    va_idx: list[int] | None,
    device: torch.device,
    train_cfg,
    args,
    eval_transform,
    collate_tr,
    collate_ev,
) -> LoRAClassifier:
    torch.manual_seed(seed)
    np.random.seed(seed)
    bb = build_lora_backbone(
        args.model, train_cfg.rank, train_cfg.lora_alpha, train_cfg.lora_dropout,
        list(train_cfg.target_modules), args.input_size or None,
    ).to(device)
    model = LoRAClassifier(bb, len(CLASS_NAMES), head_dropout=train_cfg.head_dropout).to(device)
    y_tr = np.array([dataset.samples[i][1] for i in tr_idx], dtype=np.int64)
    train_loader = DataLoader(
        Subset(dataset, tr_idx), batch_size=train_cfg.batch_size, shuffle=True,
        num_workers=0, collate_fn=collate_tr, pin_memory=device.type == "cuda",
    )
    val_loader = None
    if va_idx:
        val_loader = DataLoader(
            Subset(dataset, va_idx), batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
        )
    fold_cfg = replace(
        train_cfg,
        class_weights=compute_class_weights(y_tr, len(CLASS_NAMES), args.class_weights, device),
    )
    return train_lora_fold(model, train_loader, val_loader, device, fold_cfg, log_dir=None)


def _build_fixed_teacher_on_frozen(
    *,
    seeds: list[int],
    dataset: CellFewShotDataset,
    base_tr_idx: list[int],
    val_idx: list[int],
    frozen_idx: list[int],
    device: torch.device,
    train_cfg,
    args,
    eval_transform,
    blend_w: float,
    lr_support_paths: list[str] | None = None,
    lr_support_labels: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, dict, dict[int, dict]]:
    collate_tr = make_lora_collate(eval_transform, train_cfg, train=True)
    collate_ev = make_lora_collate(eval_transform, train_cfg, train=False)
    if lr_support_paths is not None and lr_support_labels is not None:
        support_loader = DataLoader(
            PathLabelDataset(lr_support_paths, lr_support_labels),
            batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
        )
    else:
        support_loader = DataLoader(
            Subset(dataset, base_tr_idx), batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
        )
    frozen_loader = DataLoader(
        Subset(dataset, frozen_idx), batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
    )
    frozen_labels = np.array([dataset.samples[i][1] for i in frozen_idx], dtype=np.int64)

    e2e_chunks: list[np.ndarray] = []
    blend_chunks: list[np.ndarray] = []
    teacher_states: dict[int, dict] = {}
    for seed in seeds:
        print(f"  [teacher] train dev seed={seed} ...", flush=True)
        model = _train_dev_model(
            seed, dataset, base_tr_idx, val_idx, device, train_cfg, args, eval_transform, collate_tr, collate_ev,
        )
        teacher_states[seed] = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        blend_chunks.append(
            _model_blend_proba(model, support_loader, frozen_loader, device, blend_w)
        )
        e2e_q, _ = _predict_proba(model, frozen_loader, device)
        e2e_chunks.append(e2e_q)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    teacher_prob = np.mean(blend_chunks, axis=0)
    teacher_e2e_prob = np.mean(e2e_chunks, axis=0)
    teacher_pred = teacher_prob.argmax(1)
    teacher_conf = teacher_e2e_prob.max(axis=1)
    teacher_ba = float(balanced_accuracy_score(frozen_labels, teacher_pred))
    print(
        f"  [teacher] 3-seed blend frozen BA={teacher_ba:.4f} "
        f"(e2e conf≥0.8: {(teacher_conf >= 0.8).sum()}/50)",
        flush=True,
    )
    return teacher_prob, teacher_conf, teacher_pred, teacher_ba, {
        "seeds": seeds,
        "blend_weight": blend_w,
        "frozen_ba": teacher_ba,
        "pseudo_conf": "e2e max prob (3-seed mean e2e); labels from blend argmax",
        "lr_support_n": len(lr_support_paths) if lr_support_paths is not None else len(base_tr_idx),
    }, teacher_states


def arm_b_dev_frozen_v2(
    *,
    teacher_seeds: list[int],
    student_seed: int,
    conf_threshold: float,
    rounds: int,
    per_class_cap: int,
    blend_w: float,
    device: torch.device,
    train_cfg,
    args,
    eval_transform,
    out_dir: Path,
) -> dict:
    split_path = out_dir / "split_seed42.json"
    if not split_path.is_file():
        make_split(args.data_root, out_dir, seed=42)
    split = load_split(split_path)

    dev_paths = split["dev"]["paths"]
    dev_labels = np.asarray(split["dev"]["labels"], dtype=np.int64)
    frozen_paths = split["frozen_test"]["paths"]
    frozen_labels = np.asarray(split["frozen_test"]["labels"], dtype=np.int64)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
    tr_idx, va_idx = next(sss.split(np.arange(len(dev_labels)), dev_labels))
    base_tr_paths = [dev_paths[i] for i in tr_idx]
    base_tr_labels = dev_labels[tr_idx]
    val_paths = [dev_paths[i] for i in va_idx]

    dataset = CellFewShotDataset(args.data_root)
    path_to_idx = {str(dataset.samples[i][0]): i for i in range(len(dataset))}
    base_tr_idx = [path_to_idx[p] for p in base_tr_paths]
    val_idx_r = [path_to_idx[p] for p in val_paths]
    f_idx = sorted(
        [i for i, (p, _) in enumerate(dataset.samples) if str(p) in set(frozen_paths)],
        key=lambda i: frozen_paths.index(str(dataset.samples[i][0])),
    )

    print("\n[B-v2] Phase 1: fixed 3-seed dev-only 0.72 teacher on frozen50", flush=True)
    teacher_cache = out_dir / "teacher_cache_v2.npz"
    if getattr(args, "skip_teacher", False) and teacher_cache.is_file():
        cache = np.load(teacher_cache)
        teacher_prob = cache["teacher_prob"]
        teacher_conf = cache["teacher_conf"]
        teacher_pred = cache["teacher_pred"]
        teacher_frozen_ba = float(cache["teacher_frozen_ba"])
        teacher_meta = json.loads(str(cache["teacher_meta"]))
        print(f"  [teacher] loaded cache frozen BA={teacher_frozen_ba:.4f}", flush=True)
    else:
        teacher_prob, teacher_conf, teacher_pred, teacher_frozen_ba, teacher_meta, _ = _build_fixed_teacher_on_frozen(
            seeds=teacher_seeds,
            dataset=dataset,
            base_tr_idx=base_tr_idx,
            val_idx=val_idx_r,
            frozen_idx=f_idx,
            device=device,
            train_cfg=train_cfg,
            args=args,
            eval_transform=eval_transform,
            blend_w=blend_w,
        )
        np.savez(
            teacher_cache,
            teacher_prob=teacher_prob,
            teacher_conf=teacher_conf,
            teacher_pred=teacher_pred,
            teacher_frozen_ba=teacher_frozen_ba,
            teacher_meta=json.dumps(teacher_meta),
        )

    collate_tr = make_lora_collate(eval_transform, train_cfg, train=True)
    collate_ev = make_lora_collate(eval_transform, train_cfg, train=False)
    frozen_loader = DataLoader(
        Subset(dataset, f_idx), batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
    )
    dev_support_ds = PathLabelDataset(base_tr_paths, base_tr_labels)
    dev_support_loader = DataLoader(
        dev_support_ds, batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
    )

    pseudo_paths: list[str] = []
    pseudo_labels: list[int] = []
    round_logs: list[dict] = []
    prev_state: dict | None = None

    for rnd in range(rounds + 1):
        if rnd == 0:
            chosen, per_class = _select_pseudo(teacher_pred, teacher_conf, conf_threshold, per_class_cap)
            pseudo_paths, pseudo_labels = _merge_pseudo(
                pseudo_paths,
                pseudo_labels,
                [frozen_paths[i] for i in chosen],
                [int(teacher_pred[i]) for i in chosen],
            )
            oracle = float(np.mean(frozen_labels[chosen] == teacher_pred[chosen])) if chosen else 0.0
            print(
                f"  fixed teacher pseudo: n={len(chosen)} oracle={oracle:.3f} "
                f"mean_conf={float(teacher_conf[chosen].mean()) if chosen else 0:.3f}",
                flush=True,
            )

        tr_paths = base_tr_paths + pseudo_paths
        tr_labels = (
            np.concatenate([base_tr_labels, np.asarray(pseudo_labels, dtype=np.int64)])
            if pseudo_labels
            else base_tr_labels
        )
        print(f"\n[B-v2] Round {rnd}/{rounds} train={len(tr_paths)} pseudo={len(pseudo_paths)}", flush=True)

        torch.manual_seed(student_seed + rnd)
        np.random.seed(student_seed + rnd)
        bb = build_lora_backbone(
            args.model, train_cfg.rank, train_cfg.lora_alpha, train_cfg.lora_dropout,
            list(train_cfg.target_modules), args.input_size or None,
        ).to(device)
        model = LoRAClassifier(bb, len(CLASS_NAMES), head_dropout=train_cfg.head_dropout).to(device)
        if prev_state is not None:
            model.load_state_dict(prev_state)

        train_loader = DataLoader(
            PathLabelDataset(tr_paths, tr_labels),
            batch_size=train_cfg.batch_size, shuffle=True,
            num_workers=0, collate_fn=collate_tr, pin_memory=device.type == "cuda",
        )
        val_loader = DataLoader(
            Subset(dataset, val_idx_r), batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
        )
        fold_cfg = replace(
            train_cfg,
            class_weights=compute_class_weights(tr_labels, len(CLASS_NAMES), args.class_weights, device),
        )
        model = train_lora_fold(model, train_loader, val_loader, device, fold_cfg, log_dir=None)
        prev_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        student_prob = _model_blend_proba(model, dev_support_loader, frozen_loader, device, blend_w)
        pred = student_prob.argmax(1)
        ba = float(balanced_accuracy_score(frozen_labels, pred))
        f1 = float(f1_score(frozen_labels, pred, average="macro"))
        round_logs.append({
            "round": rnd,
            "n_train": len(tr_paths),
            "n_pseudo": len(pseudo_paths),
            "frozen_ba_blend": ba,
            "frozen_f1_blend": f1,
            "frozen_ba_e2e": float(balanced_accuracy_score(
                frozen_labels, predict_model(model, frozen_loader, device)
            )),
        })
        print(f"  frozen BA blend={ba:.4f} e2e={round_logs[-1]['frozen_ba_e2e']:.4f}", flush=True)

    return {
        "arm": "B_dev_frozen_v2",
        "leakage": "teacher trained only on dev 200 (frozen never in teacher); "
                   "student uses explicit pseudo labels; blend LR fit on dev-only support; "
                   "frozen eval is transductive",
        "protocol": "200/50; fixed 3-seed dev 0.72 blend teacher; accumulate pseudo; student warm-start",
        "label_protocol": "PathLabelDataset with pseudo labels for frozen; dev keeps true labels",
        "eval_protocol": "blend LR on dev 180 only, query frozen50",
        "improvements_vs_B_v1": [
            "fixed 3-seed teacher (not retrain each round)",
            "blend argmax labels; e2e max conf for pseudo threshold (blend avg conf too flat at 0.8)",
            "pseudo label union (accumulate)",
            "student warm-start between rounds",
            "eval with student blend (same as 0.72 formula)",
        ],
        "teacher": teacher_meta,
        "teacher_seeds": teacher_seeds,
        "student_seed": student_seed,
        "blend_weight": blend_w,
        "conf_threshold": conf_threshold,
        "per_class_cap": per_class_cap,
        "rounds": rounds,
        "round_logs": round_logs,
        "final_frozen_ba_blend": round_logs[-1]["frozen_ba_blend"] if round_logs else None,
        "compare_to": {
            "strict_5fold_blend": 0.72,
            "local_self_train_final": 0.86,
            "B_v1_final": 0.7,
        },
    }


def arm_b_dev_frozen_v3(
    *,
    teacher_seeds: list[int],
    student_seed: int,
    conf_threshold: float,
    rounds: int,
    per_class_cap: int,
    blend_w: float,
    device: torch.device,
    train_cfg,
    args,
    eval_transform,
    out_dir: Path,
) -> dict:
    """Fixed 3-seed blend teacher + per-round student pseudo re-selection (accumulate) + warm-start."""
    split_path = out_dir / "split_seed42.json"
    if not split_path.is_file():
        make_split(args.data_root, out_dir, seed=42)
    split = load_split(split_path)

    dev_paths = split["dev"]["paths"]
    dev_labels = np.asarray(split["dev"]["labels"], dtype=np.int64)
    frozen_paths = split["frozen_test"]["paths"]
    frozen_labels = np.asarray(split["frozen_test"]["labels"], dtype=np.int64)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
    tr_idx, va_idx = next(sss.split(np.arange(len(dev_labels)), dev_labels))
    base_tr_paths = [dev_paths[i] for i in tr_idx]
    base_tr_labels = dev_labels[tr_idx]
    val_paths = [dev_paths[i] for i in va_idx]

    dataset = CellFewShotDataset(args.data_root)
    path_to_idx = {str(dataset.samples[i][0]): i for i in range(len(dataset))}
    base_tr_idx = [path_to_idx[p] for p in base_tr_paths]
    val_idx_r = [path_to_idx[p] for p in val_paths]
    f_idx = sorted(
        [i for i, (p, _) in enumerate(dataset.samples) if str(p) in set(frozen_paths)],
        key=lambda i: frozen_paths.index(str(dataset.samples[i][0])),
    )

    print("\n[B-v3] Phase 1: fixed 3-seed dev-only blend teacher on frozen50", flush=True)
    teacher_cache = out_dir / "teacher_cache_v3.npz"
    cache_candidates = [
        teacher_cache,
        out_dir.parent / "blend_self_train" / "teacher_cache_v3.npz",
        out_dir.parent / "pseudo_fusion_b_v2" / "teacher_cache_v2.npz",
    ]
    cache_path = next((p for p in cache_candidates if p.is_file()), None)
    if cache_path is not None and not getattr(args, "force_teacher", False):
        cache = np.load(cache_path)
        teacher_prob = cache["teacher_prob"]
        teacher_conf = cache["teacher_conf"]
        teacher_pred = cache["teacher_pred"]
        teacher_frozen_ba = float(cache["teacher_frozen_ba"])
        teacher_meta = json.loads(str(cache["teacher_meta"]))
        print(f"  [teacher] loaded cache ({cache_path}) frozen BA={teacher_frozen_ba:.4f}", flush=True)
    else:
        teacher_prob, teacher_conf, teacher_pred, teacher_frozen_ba, teacher_meta, _ = _build_fixed_teacher_on_frozen(
            seeds=teacher_seeds,
            dataset=dataset,
            base_tr_idx=base_tr_idx,
            val_idx=val_idx_r,
            frozen_idx=f_idx,
            device=device,
            train_cfg=train_cfg,
            args=args,
            eval_transform=eval_transform,
            blend_w=blend_w,
        )
        np.savez(
            teacher_cache,
            teacher_prob=teacher_prob,
            teacher_conf=teacher_conf,
            teacher_pred=teacher_pred,
            teacher_frozen_ba=teacher_frozen_ba,
            teacher_meta=json.dumps(teacher_meta),
        )

    collate_tr = make_lora_collate(eval_transform, train_cfg, train=True)
    collate_ev = make_lora_collate(eval_transform, train_cfg, train=False)
    frozen_loader = DataLoader(
        Subset(dataset, f_idx), batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
    )
    dev_support_ds = PathLabelDataset(base_tr_paths, base_tr_labels)
    dev_support_loader = DataLoader(
        dev_support_ds, batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
    )

    pseudo_paths: list[str] = []
    pseudo_labels: list[int] = []
    round_logs: list[dict] = []
    prev_state: dict | None = None
    best_ba = -1.0
    best_round = -1

    for rnd in range(rounds + 1):
        if rnd == 0:
            chosen, per_class = _select_pseudo(teacher_pred, teacher_conf, conf_threshold, per_class_cap)
            pseudo_paths, pseudo_labels = _merge_pseudo(
                pseudo_paths,
                pseudo_labels,
                [frozen_paths[i] for i in chosen],
                [int(teacher_pred[i]) for i in chosen],
            )
            oracle = float(np.mean(frozen_labels[chosen] == teacher_pred[chosen])) if chosen else 0.0
            print(
                f"  [teacher pseudo] n={len(chosen)} total={len(pseudo_paths)} "
                f"oracle={oracle:.3f} per_class={per_class}",
                flush=True,
            )

        tr_paths = base_tr_paths + pseudo_paths
        tr_labels = (
            np.concatenate([base_tr_labels, np.asarray(pseudo_labels, dtype=np.int64)])
            if pseudo_labels
            else base_tr_labels
        )
        print(f"\n[B-v3] Round {rnd}/{rounds} train={len(tr_paths)} pseudo={len(pseudo_paths)}", flush=True)

        torch.manual_seed(student_seed + rnd)
        np.random.seed(student_seed + rnd)
        bb = build_lora_backbone(
            args.model, train_cfg.rank, train_cfg.lora_alpha, train_cfg.lora_dropout,
            list(train_cfg.target_modules), args.input_size or None,
        ).to(device)
        model = LoRAClassifier(bb, len(CLASS_NAMES), head_dropout=train_cfg.head_dropout).to(device)
        if prev_state is not None:
            model.load_state_dict(prev_state)

        train_loader = DataLoader(
            PathLabelDataset(tr_paths, tr_labels),
            batch_size=train_cfg.batch_size, shuffle=True,
            num_workers=0, collate_fn=collate_tr, pin_memory=device.type == "cuda",
        )
        val_loader = DataLoader(
            Subset(dataset, val_idx_r), batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
        )
        fold_cfg = replace(
            train_cfg,
            class_weights=compute_class_weights(tr_labels, len(CLASS_NAMES), args.class_weights, device),
        )
        model = train_lora_fold(model, train_loader, val_loader, device, fold_cfg, log_dir=None)
        prev_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        ckpt = out_dir / f"round_{rnd}_ckpt.pt"
        torch.save({"state_dict": model.state_dict(), "round": rnd}, ckpt)

        student_prob = _model_blend_proba(model, dev_support_loader, frozen_loader, device, blend_w)
        pred = student_prob.argmax(1)
        ba = float(balanced_accuracy_score(frozen_labels, pred))
        f1 = float(f1_score(frozen_labels, pred, average="macro"))
        e2e_ba = float(balanced_accuracy_score(frozen_labels, predict_model(model, frozen_loader, device)))

        if ba > best_ba:
            best_ba = ba
            best_round = rnd

        pseudo_stats: dict = {}
        if rnd < rounds:
            e2e_fr, _ = _predict_proba(model, frozen_loader, device)
            student_pred = pred
            student_conf = e2e_fr.max(axis=1)
            n_before = len(pseudo_paths)
            chosen, per_class = _select_pseudo(student_pred, student_conf, conf_threshold, per_class_cap)
            pseudo_paths, pseudo_labels = _merge_pseudo(
                pseudo_paths,
                pseudo_labels,
                [frozen_paths[i] for i in chosen],
                [int(student_pred[i]) for i in chosen],
            )
            oracle = float(np.mean(frozen_labels[chosen] == student_pred[chosen])) if chosen else 0.0
            pseudo_stats = {
                "n_selected_this_round": len(chosen),
                "n_added": len(pseudo_paths) - n_before,
                "n_total": len(pseudo_paths),
                "per_class": {f"Class_{c}": per_class[c] for c in per_class},
                "mean_conf": float(student_conf[chosen].mean()) if chosen else 0.0,
                "oracle_acc_selected": oracle,
            }
            print(f"  [student pseudo] {pseudo_stats}", flush=True)

        round_logs.append({
            "round": rnd,
            "n_train": len(tr_paths),
            "n_pseudo": len(pseudo_paths),
            "frozen_ba_blend": ba,
            "frozen_f1_blend": f1,
            "frozen_ba_e2e": e2e_ba,
            "pseudo_stats": pseudo_stats,
        })
        print(f"  frozen BA blend={ba:.4f} e2e={e2e_ba:.4f} (best={best_ba:.4f} @round{best_round})", flush=True)

    return {
        "arm": "B_dev_frozen_v3",
        "leakage": "teacher trained only on dev 200; student uses explicit pseudo labels; "
                   "blend LR fit on dev-only support; frozen eval is transductive (no true-label train leak)",
        "protocol": "v2 + per-round student blend pseudo re-selection (accumulate) + warm-start + blend eval",
        "label_protocol": "PathLabelDataset: frozen trained with pseudo labels only, dev with true labels",
        "eval_protocol": "blend LR on dev 180 only, query frozen50; e2e head on frozen OOS for LR",
        "improvements_vs_B_v2": [
            "re-select pseudo from student blend each round (local self-train style)",
            "accumulate pseudo across rounds (union, labels updated on conflict)",
            "track best round for early-stop reporting",
        ],
        "teacher": teacher_meta,
        "teacher_seeds": teacher_seeds,
        "student_seed": student_seed,
        "blend_weight": blend_w,
        "conf_threshold": conf_threshold,
        "per_class_cap": per_class_cap,
        "rounds": rounds,
        "round_logs": round_logs,
        "best_round": best_round,
        "best_frozen_ba_blend": best_ba,
        "final_frozen_ba_blend": round_logs[-1]["frozen_ba_blend"] if round_logs else None,
        "compare_to": {
            "strict_5fold_blend": 0.72,
            "local_self_train_final": 0.86,
            "B_v2_final": 0.64,
            "B_v2_best_round": 0.70,
        },
    }


def arm_b_dev_frozen_v4(
    *,
    teacher_seeds: list[int],
    student_seeds: list[int],
    conf_threshold: float,
    rounds: int,
    per_class_cap: int,
    blend_w: float,
    weight_power: float,
    soft_pseudo: bool,
    full_dev_train: bool,
    device: torch.device,
    train_cfg,
    args,
    eval_transform,
    out_dir: Path,
) -> dict:
    """v4: full dev200 LR support, 3-seed student blend, soft/conf-weight pseudo."""
    split_path = out_dir / "split_seed42.json"
    if not split_path.is_file():
        make_split(args.data_root, out_dir, seed=42)
    split = load_split(split_path)

    dev_paths = split["dev"]["paths"]
    dev_labels = np.asarray(split["dev"]["labels"], dtype=np.int64)
    frozen_paths = split["frozen_test"]["paths"]
    frozen_labels = np.asarray(split["frozen_test"]["labels"], dtype=np.int64)

    dataset = CellFewShotDataset(args.data_root)
    path_to_idx = {str(dataset.samples[i][0]): i for i in range(len(dataset))}

    if full_dev_train:
        base_tr_paths = list(dev_paths)
        base_tr_labels = dev_labels.copy()
        val_idx_r: list[int] = []
        val_loader = None
        print("[B-v4] LoRA train on full dev200 (no inner val / early-stop)", flush=True)
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
        tr_idx, va_idx = next(sss.split(np.arange(len(dev_labels)), dev_labels))
        base_tr_paths = [dev_paths[i] for i in tr_idx]
        base_tr_labels = dev_labels[tr_idx]
        val_paths = [dev_paths[i] for i in va_idx]
        val_idx_r = [path_to_idx[p] for p in val_paths]
        val_loader = DataLoader(
            Subset(dataset, val_idx_r), batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
        )

    base_tr_idx = [path_to_idx[p] for p in base_tr_paths]
    f_idx = sorted(
        [i for i, (p, _) in enumerate(dataset.samples) if str(p) in set(frozen_paths)],
        key=lambda i: frozen_paths.index(str(dataset.samples[i][0])),
    )

    collate_tr = make_lora_collate(eval_transform, train_cfg, train=True)
    collate_ev = make_lora_collate(eval_transform, train_cfg, train=False)
    collate_st = make_selftrain_collate(eval_transform, train_cfg, train=True)
    frozen_loader = DataLoader(
        Subset(dataset, f_idx), batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
    )
    dev_support_loader = DataLoader(
        PathLabelDataset(dev_paths, dev_labels),
        batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
    )

    tag = "dev200" if full_dev_train else "dev180_val20"
    print(f"\n[B-v4] Phase 1: 3-seed teacher, LR support=full dev200, train={tag}", flush=True)
    teacher_cache = out_dir / ("teacher_cache_v4_dev200.npz" if full_dev_train else "teacher_cache_v4.npz")
    teacher_states: dict[int, dict] = {}
    cache_candidates = [teacher_cache]
    if not full_dev_train:
        cache_candidates.append(out_dir.parent / "blend_self_train_v4" / "teacher_cache_v4.npz")
    cache_path = next((p for p in cache_candidates if p.is_file()), None)
    if cache_path is not None and not getattr(args, "force_teacher", False) and cache_path == teacher_cache:
        cache = np.load(cache_path, allow_pickle=True)
        teacher_prob = cache["teacher_prob"]
        teacher_conf = cache["teacher_conf"]
        teacher_pred = cache["teacher_pred"]
        teacher_frozen_ba = float(cache["teacher_frozen_ba"])
        teacher_meta = json.loads(str(cache["teacher_meta"]))
        if "teacher_states" in cache:
            raw = cache["teacher_states"].item()
            teacher_states = {int(k): v for k, v in raw.items()}
        print(f"  [teacher] loaded v4 cache frozen BA={teacher_frozen_ba:.4f}", flush=True)
    else:
        teacher_prob, teacher_conf, teacher_pred, teacher_frozen_ba, teacher_meta, teacher_states = (
            _build_fixed_teacher_on_frozen(
                seeds=teacher_seeds,
                dataset=dataset,
                base_tr_idx=base_tr_idx,
                val_idx=val_idx_r,
                frozen_idx=f_idx,
                device=device,
                train_cfg=train_cfg,
                args=args,
                eval_transform=eval_transform,
                blend_w=blend_w,
                lr_support_paths=dev_paths,
                lr_support_labels=dev_labels,
            )
        )
        np.savez(
            teacher_cache,
            teacher_prob=teacher_prob,
            teacher_conf=teacher_conf,
            teacher_pred=teacher_pred,
            teacher_frozen_ba=teacher_frozen_ba,
            teacher_meta=json.dumps(teacher_meta),
            teacher_states=np.array([teacher_states], dtype=object),
        )

    pseudo_paths: list[str] = []
    pseudo_labels: list[int] = []
    pseudo_soft: dict[str, np.ndarray] = {}
    pseudo_weights: dict[str, float] = {}
    round_logs: list[dict] = []
    student_states: dict[int, dict] = {}
    best_ba = -1.0
    best_round = -1

    for rnd in range(rounds + 1):
        if rnd == 0:
            chosen, per_class, new_soft, new_w = _select_pseudo_with_soft(
                teacher_pred, teacher_conf, teacher_prob, frozen_paths,
                conf_threshold, per_class_cap, weight_power,
            )
            pseudo_paths, pseudo_labels, pseudo_soft, pseudo_weights = _merge_pseudo_soft(
                pseudo_paths, pseudo_labels, pseudo_soft, pseudo_weights,
                [frozen_paths[i] for i in chosen],
                [int(teacher_pred[i]) for i in chosen],
                new_soft, new_w,
            )
            oracle = float(np.mean(frozen_labels[chosen] == teacher_pred[chosen])) if chosen else 0.0
            print(
                f"  [teacher pseudo] n={len(chosen)} total={len(pseudo_paths)} "
                f"oracle={oracle:.3f} per_class={per_class}",
                flush=True,
            )

        st_paths, st_labels, st_weights, st_soft, st_is_pseudo = _build_selftrain_arrays(
            base_tr_paths, base_tr_labels, pseudo_paths, pseudo_labels, pseudo_soft, pseudo_weights,
        )
        print(
            f"\n[B-v4] Round {rnd}/{rounds} train={len(st_paths)} pseudo={len(pseudo_paths)} "
            f"seeds={student_seeds}",
            flush=True,
        )

        blend_probs: list[np.ndarray] = []
        e2e_probs: list[np.ndarray] = []
        for s in student_seeds:
            torch.manual_seed(s + rnd * 100)
            np.random.seed(s + rnd * 100)
            bb = build_lora_backbone(
                args.model, train_cfg.rank, train_cfg.lora_alpha, train_cfg.lora_dropout,
                list(train_cfg.target_modules), args.input_size or None,
            ).to(device)
            model = LoRAClassifier(bb, len(CLASS_NAMES), head_dropout=train_cfg.head_dropout).to(device)
            if s in student_states:
                model.load_state_dict(student_states[s])
            elif rnd == 0 and s in teacher_states:
                model.load_state_dict(teacher_states[s])

            train_loader = DataLoader(
                SelfTrainPathDataset(
                    st_paths, st_labels, weights=st_weights, soft_probs=st_soft, is_pseudo=st_is_pseudo,
                ),
                batch_size=train_cfg.batch_size, shuffle=True,
                num_workers=0, collate_fn=collate_st, pin_memory=device.type == "cuda",
            )
            fold_cfg = replace(
                train_cfg,
                class_weights=compute_class_weights(st_labels, len(CLASS_NAMES), args.class_weights, device),
            )
            model = train_lora_selftrain_fold(
                model, train_loader, val_loader, device, fold_cfg, soft_pseudo=soft_pseudo, log_dir=None,
            )
            student_states[s] = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            blend_probs.append(_model_blend_proba(model, dev_support_loader, frozen_loader, device, blend_w))
            e2e_p, _ = _predict_proba(model, frozen_loader, device)
            e2e_probs.append(e2e_p)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        student_prob = np.mean(blend_probs, axis=0)
        student_e2e = np.mean(e2e_probs, axis=0)
        pred = student_prob.argmax(1)
        ba = float(balanced_accuracy_score(frozen_labels, pred))
        f1 = float(f1_score(frozen_labels, pred, average="macro"))
        e2e_ba = float(balanced_accuracy_score(frozen_labels, student_e2e.argmax(1)))

        if ba > best_ba:
            best_ba = ba
            best_round = rnd

        pseudo_stats: dict = {}
        if rnd < rounds:
            student_conf = student_e2e.max(axis=1)
            n_before = len(pseudo_paths)
            chosen, per_class, new_soft, new_w = _select_pseudo_with_soft(
                pred, student_conf, student_prob, frozen_paths,
                conf_threshold, per_class_cap, weight_power,
            )
            pseudo_paths, pseudo_labels, pseudo_soft, pseudo_weights = _merge_pseudo_soft(
                pseudo_paths, pseudo_labels, pseudo_soft, pseudo_weights,
                [frozen_paths[i] for i in chosen],
                [int(pred[i]) for i in chosen],
                new_soft, new_w,
            )
            oracle = float(np.mean(frozen_labels[chosen] == pred[chosen])) if chosen else 0.0
            pseudo_stats = {
                "n_selected_this_round": len(chosen),
                "n_added": len(pseudo_paths) - n_before,
                "n_total": len(pseudo_paths),
                "per_class": {f"Class_{c}": per_class[c] for c in per_class},
                "mean_conf": float(student_conf[chosen].mean()) if chosen else 0.0,
                "oracle_acc_selected": oracle,
            }
            print(f"  [student pseudo] {pseudo_stats}", flush=True)

        round_logs.append({
            "round": rnd,
            "n_train": len(st_paths),
            "n_pseudo": len(pseudo_paths),
            "frozen_ba_blend": ba,
            "frozen_f1_blend": f1,
            "frozen_ba_e2e": e2e_ba,
            "pseudo_stats": pseudo_stats,
        })
        print(f"  frozen BA blend={ba:.4f} e2e={e2e_ba:.4f} (best={best_ba:.4f} @round{best_round})", flush=True)

    torch.save({"student_states": student_states, "round": rounds}, out_dir / f"round_{rounds}_student_states.pt")

    return {
        "arm": "B_dev_frozen_v4",
        "protocol": "full dev200 LR + 3-seed student blend + soft/conf-weight pseudo + teacher warm-start",
        "label_protocol": "SelfTrainPathDataset: dev hard CE, frozen soft KL + conf^p weight",
        "eval_protocol": "3-seed mean blend; LR fit on dev200 only",
        "teacher": teacher_meta,
        "teacher_seeds": teacher_seeds,
        "student_seeds": student_seeds,
        "blend_weight": blend_w,
        "conf_threshold": conf_threshold,
        "per_class_cap": per_class_cap,
        "weight_power": weight_power,
        "soft_pseudo": soft_pseudo,
        "full_dev_train": full_dev_train,
        "train_dev_n": len(base_tr_paths),
        "rounds": rounds,
        "round_logs": round_logs,
        "best_round": best_round,
        "best_frozen_ba_blend": best_ba,
        "final_frozen_ba_blend": round_logs[-1]["frozen_ba_blend"] if round_logs else None,
        "compare_to": {
            "strict_5fold_blend": 0.72,
            "B_v3_honest_final": 0.68,
            "teacher_frozen_ba": teacher_frozen_ba,
        },
    }


def arm_b_dev_frozen_v5(
    *,
    teacher_seeds: list[int],
    student_seeds: list[int],
    conf_threshold: float,
    rounds: int,
    per_class_cap: int,
    blend_w: float,
    weight_power: float,
    soft_pseudo: bool,
    full_dev_train: bool,
    unlabeled_dir: Path | None,
    include_frozen_in_pool: bool,
    margin_threshold: float,
    consensus_min: int,
    adaptive_cap: bool,
    max_pseudo_total: int | None,
    max_pseudo_weight: float,
    export_pseudo_only: bool,
    predict_batch_size: int,
    device: torch.device,
    train_cfg,
    args,
    eval_transform,
    out_dir: Path,
) -> dict:
    """v5: v4 + external unlabeled pool, consensus/margin filter, adaptive caps, pseudo export."""
    split_path = out_dir / "split_seed42.json"
    if not split_path.is_file():
        make_split(args.data_root, out_dir, seed=42)
    split = load_split(split_path)

    dev_paths = split["dev"]["paths"]
    dev_labels = np.asarray(split["dev"]["labels"], dtype=np.int64)
    frozen_paths = split["frozen_test"]["paths"]
    frozen_labels = np.asarray(split["frozen_test"]["labels"], dtype=np.int64)

    unlabeled_paths: list[str] = []
    if unlabeled_dir is not None:
        unlabeled_paths = _glob_image_paths(unlabeled_dir)
        print(f"[B-v5] unlabeled pool: {len(unlabeled_paths)} images from {unlabeled_dir}", flush=True)

    pool_paths = _build_pseudo_pool(
        frozen_paths, unlabeled_paths, include_frozen=include_frozen_in_pool,
    )
    class_caps = (
        _class_caps_adaptive(per_class_cap, dev_labels)
        if adaptive_cap
        else {c: per_class_cap for c in range(NUM_CLASSES)}
    )
    print(
        f"[B-v5] pseudo pool={len(pool_paths)} "
        f"(frozen_in_pool={include_frozen_in_pool}, caps={class_caps})",
        flush=True,
    )

    dataset = CellFewShotDataset(args.data_root)
    path_to_idx = {str(dataset.samples[i][0]): i for i in range(len(dataset))}

    collate_tr = make_lora_collate(eval_transform, train_cfg, train=True)
    collate_ev = make_lora_collate(eval_transform, train_cfg, train=False)
    collate_st = make_selftrain_collate(eval_transform, train_cfg, train=True)

    if full_dev_train:
        base_tr_paths = list(dev_paths)
        base_tr_labels = dev_labels.copy()
        val_idx_r: list[int] = []
        val_loader = None
        print("[B-v5] LoRA train on full dev200 (no inner val / early-stop)", flush=True)
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
        tr_idx, va_idx = next(sss.split(np.arange(len(dev_labels)), dev_labels))
        base_tr_paths = [dev_paths[i] for i in tr_idx]
        base_tr_labels = dev_labels[tr_idx]
        val_paths = [dev_paths[i] for i in va_idx]
        val_idx_r = [path_to_idx[p] for p in val_paths]
        val_loader = DataLoader(
            Subset(dataset, val_idx_r), batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
        )

    base_tr_idx = [path_to_idx[p] for p in base_tr_paths]
    f_idx = sorted(
        [i for i, (p, _) in enumerate(dataset.samples) if str(p) in set(frozen_paths)],
        key=lambda i: frozen_paths.index(str(dataset.samples[i][0])),
    )

    pin = device.type == "cuda"
    frozen_loader = DataLoader(
        Subset(dataset, f_idx), batch_size=predict_batch_size, shuffle=False, collate_fn=collate_ev,
    )
    pool_loader = _path_loader(pool_paths, predict_batch_size, collate_ev, pin_memory=pin)
    dev_support_loader = DataLoader(
        PathLabelDataset(dev_paths, dev_labels),
        batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
    )

    tag = "dev200" if full_dev_train else "dev180_val20"
    pool_tag = f"pool{len(pool_paths)}"
    teacher_cache = out_dir / f"teacher_cache_v5_{tag}_{pool_tag}.npz"
    print(f"\n[B-v5] Phase 1: 3-seed teacher, LR support=dev200, train={tag}", flush=True)

    teacher_states: dict[int, dict] = {}
    if teacher_cache.is_file() and not getattr(args, "force_teacher", False):
        cache = np.load(teacher_cache, allow_pickle=True)
        teacher_prob_pool = cache["teacher_prob_pool"]
        teacher_e2e_pool = cache["teacher_e2e_pool"]
        teacher_consensus = cache["teacher_consensus"]
        teacher_frozen_ba = float(cache["teacher_frozen_ba"])
        teacher_meta = json.loads(str(cache["teacher_meta"]))
        if "teacher_states" in cache:
            raw = cache["teacher_states"].item()
            teacher_states = {int(k): v for k, v in raw.items()}
        print(f"  [teacher] loaded v5 cache frozen BA={teacher_frozen_ba:.4f}", flush=True)
    else:
        teacher_prob_fr, teacher_conf_fr, teacher_pred_fr, teacher_frozen_ba, teacher_meta, teacher_states = (
            _build_fixed_teacher_on_frozen(
                seeds=teacher_seeds,
                dataset=dataset,
                base_tr_idx=base_tr_idx,
                val_idx=val_idx_r,
                frozen_idx=f_idx,
                device=device,
                train_cfg=train_cfg,
                args=args,
                eval_transform=eval_transform,
                blend_w=blend_w,
                lr_support_paths=dev_paths,
                lr_support_labels=dev_labels,
            )
        )
        teacher_prob_pool, teacher_e2e_pool, teacher_consensus = _ensemble_blend_on_loader(
            teacher_states, teacher_seeds, dev_support_loader, pool_loader, device, blend_w, args, train_cfg,
        )
        np.savez(
            teacher_cache,
            teacher_prob_pool=teacher_prob_pool,
            teacher_e2e_pool=teacher_e2e_pool,
            teacher_consensus=teacher_consensus,
            teacher_frozen_ba=teacher_frozen_ba,
            teacher_meta=json.dumps(teacher_meta),
            teacher_states=np.array([teacher_states], dtype=object),
        )

    pseudo_paths: list[str] = []
    pseudo_labels: list[int] = []
    pseudo_soft: dict[str, np.ndarray] = {}
    pseudo_weights: dict[str, float] = {}
    round_logs: list[dict] = []
    student_states: dict[int, dict] = {}
    best_ba = -1.0
    best_round = -1

    chosen, per_class, new_soft, new_w = _select_pseudo_advanced(
        pool_paths, teacher_prob_pool, teacher_e2e_pool,
        conf_threshold=conf_threshold,
        margin_threshold=margin_threshold,
        class_caps=class_caps,
        weight_power=weight_power,
        consensus_preds=teacher_consensus,
        consensus_min=consensus_min,
        max_total=max_pseudo_total,
        max_weight=max_pseudo_weight,
    )
    pseudo_paths, pseudo_labels, pseudo_soft, pseudo_weights = _merge_pseudo_soft(
        pseudo_paths, pseudo_labels, pseudo_soft, pseudo_weights,
        [pool_paths[i] for i in chosen],
        [int(teacher_prob_pool[i].argmax()) for i in chosen],
        new_soft, new_w,
    )
    oracle = 0.0
    if chosen and include_frozen_in_pool:
        frozen_set = {_norm_path(p) for p in frozen_paths}
        oracle_pairs = [
            (i, frozen_paths.index(pool_paths[i]))
            for i in chosen
            if _norm_path(pool_paths[i]) in frozen_set
        ]
        if oracle_pairs:
            oracle = float(np.mean([
                frozen_labels[j] == teacher_prob_pool[i].argmax() for i, j in oracle_pairs
            ]))
    print(
        f"  [teacher pseudo] n={len(chosen)} total={len(pseudo_paths)} "
        f"oracle_frozen_subset={oracle:.3f} per_class={per_class}",
        flush=True,
    )
    _export_pseudo_json(
        out_dir / "pseudo_labels_round0_teacher.json",
        round_idx=0,
        pool_paths=pool_paths,
        chosen=chosen,
        blend_prob=teacher_prob_pool,
        e2e_prob=teacher_e2e_pool,
        source="teacher",
    )

    if export_pseudo_only:
        summary = {
            "arm": "B_dev_frozen_v5_export_only",
            "protocol": "teacher pseudo export only (no student rounds)",
            "n_pool": len(pool_paths),
            "n_unlabeled": len(unlabeled_paths),
            "n_pseudo_selected": len(chosen),
            "per_class": {f"Class_{c}": per_class[c] for c in per_class},
            "teacher_frozen_ba": teacher_frozen_ba,
            "conf_threshold": conf_threshold,
            "margin_threshold": margin_threshold,
            "consensus_min": consensus_min,
            "export": str((out_dir / "pseudo_labels_round0_teacher.json").resolve()),
        }
        (out_dir / "pseudo_export_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8",
        )
        return summary

    for rnd in range(rounds + 1):
        st_paths, st_labels, st_weights, st_soft, st_is_pseudo = _build_selftrain_arrays(
            base_tr_paths, base_tr_labels, pseudo_paths, pseudo_labels, pseudo_soft, pseudo_weights,
        )
        print(
            f"\n[B-v5] Round {rnd}/{rounds} train={len(st_paths)} pseudo={len(pseudo_paths)} "
            f"seeds={student_seeds}",
            flush=True,
        )

        blend_probs: list[np.ndarray] = []
        e2e_probs: list[np.ndarray] = []
        for s in student_seeds:
            torch.manual_seed(s + rnd * 100)
            np.random.seed(s + rnd * 100)
            bb = build_lora_backbone(
                args.model, train_cfg.rank, train_cfg.lora_alpha, train_cfg.lora_dropout,
                list(train_cfg.target_modules), args.input_size or None,
            ).to(device)
            model = LoRAClassifier(bb, len(CLASS_NAMES), head_dropout=train_cfg.head_dropout).to(device)
            if s in student_states:
                model.load_state_dict(student_states[s])
            elif rnd == 0 and s in teacher_states:
                model.load_state_dict(teacher_states[s])

            train_loader = DataLoader(
                SelfTrainPathDataset(
                    st_paths, st_labels, weights=st_weights, soft_probs=st_soft, is_pseudo=st_is_pseudo,
                ),
                batch_size=train_cfg.batch_size, shuffle=True,
                num_workers=0, collate_fn=collate_st, pin_memory=pin,
            )
            fold_cfg = replace(
                train_cfg,
                class_weights=compute_class_weights(st_labels, len(CLASS_NAMES), args.class_weights, device),
            )
            model = train_lora_selftrain_fold(
                model, train_loader, val_loader, device, fold_cfg, soft_pseudo=soft_pseudo, log_dir=None,
            )
            student_states[s] = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            blend_probs.append(_model_blend_proba(model, dev_support_loader, frozen_loader, device, blend_w))
            e2e_p, _ = _predict_proba(model, frozen_loader, device)
            e2e_probs.append(e2e_p)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        student_prob_eval = np.mean(blend_probs, axis=0)
        student_e2e_eval = np.mean(e2e_probs, axis=0)
        pred = student_prob_eval.argmax(1)
        ba = float(balanced_accuracy_score(frozen_labels, pred))
        f1 = float(f1_score(frozen_labels, pred, average="macro"))
        e2e_ba = float(balanced_accuracy_score(frozen_labels, student_e2e_eval.argmax(1)))

        if ba > best_ba:
            best_ba = ba
            best_round = rnd

        pseudo_stats: dict = {}
        if rnd < rounds:
            student_prob_pool, student_e2e_pool, student_consensus = _ensemble_blend_on_loader(
                student_states, student_seeds, dev_support_loader, pool_loader, device, blend_w, args, train_cfg,
            )
            n_before = len(pseudo_paths)
            chosen, per_class, new_soft, new_w = _select_pseudo_advanced(
                pool_paths, student_prob_pool, student_e2e_pool,
                conf_threshold=conf_threshold,
                margin_threshold=margin_threshold,
                class_caps=class_caps,
                weight_power=weight_power,
                consensus_preds=student_consensus,
                consensus_min=consensus_min,
                max_total=max_pseudo_total,
                max_weight=max_pseudo_weight,
            )
            pseudo_paths, pseudo_labels, pseudo_soft, pseudo_weights = _merge_pseudo_soft(
                pseudo_paths, pseudo_labels, pseudo_soft, pseudo_weights,
                [pool_paths[i] for i in chosen],
                [int(student_prob_pool[i].argmax()) for i in chosen],
                new_soft, new_w,
            )
            _export_pseudo_json(
                out_dir / f"pseudo_labels_round{rnd + 1}_student.json",
                round_idx=rnd + 1,
                pool_paths=pool_paths,
                chosen=chosen,
                blend_prob=student_prob_pool,
                e2e_prob=student_e2e_pool,
                source="student",
            )
            oracle = 0.0
            if chosen and include_frozen_in_pool:
                frozen_set = {_norm_path(p) for p in frozen_paths}
                oracle_pairs = [
                    (i, frozen_paths.index(pool_paths[i]))
                    for i in chosen
                    if _norm_path(pool_paths[i]) in frozen_set
                ]
                if oracle_pairs:
                    oracle = float(np.mean([
                        frozen_labels[j] == student_prob_pool[i].argmax()
                        for i, j in oracle_pairs
                    ]))
            pseudo_stats = {
                "n_selected_this_round": len(chosen),
                "n_added": len(pseudo_paths) - n_before,
                "n_total": len(pseudo_paths),
                "per_class": {f"Class_{c}": per_class[c] for c in per_class},
                "mean_conf": float(student_e2e_pool[chosen].max(axis=1).mean()) if chosen else 0.0,
                "oracle_acc_frozen_subset": oracle,
            }
            print(f"  [student pseudo] {pseudo_stats}", flush=True)

        round_logs.append({
            "round": rnd,
            "n_train": len(st_paths),
            "n_pseudo": len(pseudo_paths),
            "frozen_ba_blend": ba,
            "frozen_f1_blend": f1,
            "frozen_ba_e2e": e2e_ba,
            "pseudo_stats": pseudo_stats,
        })
        print(f"  frozen BA blend={ba:.4f} e2e={e2e_ba:.4f} (best={best_ba:.4f} @round{best_round})", flush=True)

    torch.save({"student_states": student_states, "round": rounds}, out_dir / f"round_{rounds}_student_states.pt")

    return {
        "arm": "B_dev_frozen_v5",
        "protocol": "v4 + external unlabeled pool + consensus/margin + adaptive caps",
        "label_protocol": "SelfTrainPathDataset: dev hard CE, pseudo soft KL + conf^p weight",
        "eval_protocol": "BA on labeled frozen50 only; 3-seed mean blend; LR fit on dev200",
        "teacher": teacher_meta,
        "teacher_seeds": teacher_seeds,
        "student_seeds": student_seeds,
        "blend_weight": blend_w,
        "conf_threshold": conf_threshold,
        "margin_threshold": margin_threshold,
        "consensus_min": consensus_min,
        "per_class_cap": per_class_cap,
        "adaptive_cap": adaptive_cap,
        "class_caps": {f"Class_{c}": class_caps[c] for c in class_caps},
        "max_pseudo_total": max_pseudo_total,
        "max_pseudo_weight": max_pseudo_weight,
        "weight_power": weight_power,
        "soft_pseudo": soft_pseudo,
        "full_dev_train": full_dev_train,
        "unlabeled_dir": str(unlabeled_dir) if unlabeled_dir else None,
        "n_unlabeled": len(unlabeled_paths),
        "n_pool": len(pool_paths),
        "include_frozen_in_pool": include_frozen_in_pool,
        "train_dev_n": len(base_tr_paths),
        "rounds": rounds,
        "round_logs": round_logs,
        "best_round": best_round,
        "best_frozen_ba_blend": best_ba,
        "final_frozen_ba_blend": round_logs[-1]["frozen_ba_blend"] if round_logs else None,
        "compare_to": {
            "strict_5fold_blend": 0.72,
            "B_v4_dev200": 0.70,
            "teacher_frozen_ba": teacher_frozen_ba,
        },
    }


def arm_b_dev_frozen(
    *,
    conf_threshold: float,
    rounds: int,
    device: torch.device,
    train_cfg,
    args,
    eval_transform,
    out_dir: Path,
) -> dict:
    split_path = out_dir / "split_seed42.json"
    if not split_path.is_file():
        make_split(args.data_root, out_dir, seed=42)
    split = load_split(split_path)

    dev_paths = split["dev"]["paths"]
    dev_labels = np.asarray(split["dev"]["labels"], dtype=np.int64)
    frozen_paths = split["frozen_test"]["paths"]
    frozen_labels = np.asarray(split["frozen_test"]["labels"], dtype=np.int64)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
    tr_idx, va_idx = next(sss.split(np.arange(len(dev_labels)), dev_labels))
    base_tr_paths = [dev_paths[i] for i in tr_idx]
    base_tr_labels = dev_labels[tr_idx]
    val_paths = [dev_paths[i] for i in va_idx]
    val_labels = dev_labels[va_idx]

    dataset = CellFewShotDataset(args.data_root)
    path_to_idx = {str(dataset.samples[i][0]): i for i in range(len(dataset))}
    collate_ev = make_lora_collate(eval_transform, train_cfg, train=False)
    collate_tr = make_lora_collate(eval_transform, train_cfg, train=True)

    pseudo_paths: list[str] = []
    pseudo_labels: list[int] = []
    round_logs: list[dict] = []
    model: LoRAClassifier | None = None

    for rnd in range(rounds + 1):
        tr_paths = base_tr_paths + pseudo_paths
        tr_labels = (
            np.concatenate([base_tr_labels, np.asarray(pseudo_labels, dtype=np.int64)])
            if pseudo_labels
            else base_tr_labels
        )
        print(f"\n[B] Round {rnd}/{rounds} train={len(tr_paths)} pseudo={len(pseudo_paths)}", flush=True)

        tr_idx_r = [path_to_idx[p] for p in tr_paths]
        va_idx_r = [path_to_idx[p] for p in val_paths]
        bb = build_lora_backbone(
            args.model, train_cfg.rank, train_cfg.lora_alpha, train_cfg.lora_dropout,
            list(train_cfg.target_modules), args.input_size or None,
        ).to(device)
        model = LoRAClassifier(bb, len(CLASS_NAMES), head_dropout=train_cfg.head_dropout).to(device)
        train_loader = DataLoader(
            Subset(dataset, tr_idx_r), batch_size=train_cfg.batch_size, shuffle=True,
            num_workers=0, collate_fn=collate_tr, pin_memory=device.type == "cuda",
        )
        val_loader = DataLoader(
            Subset(dataset, va_idx_r), batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
        )
        fold_cfg = replace(
            train_cfg,
            class_weights=compute_class_weights(tr_labels, len(CLASS_NAMES), args.class_weights, device),
        )
        model = train_lora_fold(model, train_loader, val_loader, device, fold_cfg, log_dir=None)

        f_idx = sorted(
            [i for i, (p, _) in enumerate(dataset.samples) if str(p) in set(frozen_paths)],
            key=lambda i: frozen_paths.index(str(dataset.samples[i][0])),
        )
        frozen_loader = DataLoader(
            Subset(dataset, f_idx), batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
        )
        train_loader_eval = DataLoader(
            Subset(dataset, tr_idx_r), batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
        )
        _, blend_fr, conf_fr, _ = _blend_teacher_proba(model, train_loader_eval, frozen_loader, device)

        if rnd < rounds:
            fpred = blend_fr.argmax(1)
            blend_conf = blend_fr.max(axis=1)
            chosen, _ = _select_pseudo(fpred, blend_conf, conf_threshold)
            pseudo_paths = [frozen_paths[i] for i in chosen]
            pseudo_labels = [int(fpred[i]) for i in chosen]
            oracle = float(np.mean(frozen_labels[chosen] == fpred[chosen])) if chosen else 0.0
            print(f"  pseudo n={len(chosen)} oracle={oracle:.3f}", flush=True)
        else:
            chosen = []

        pred = predict_model(model, frozen_loader, device)
        ba = float(balanced_accuracy_score(frozen_labels, pred))
        f1 = float(f1_score(frozen_labels, pred, average="macro"))
        round_logs.append({"round": rnd, "n_train": len(tr_paths), "n_pseudo": len(pseudo_paths), "frozen_ba": ba, "frozen_f1": f1})
        print(f"  frozen BA={ba:.4f}", flush=True)

    return {
        "arm": "B_dev_frozen_blend_teacher",
        "leakage": "teacher labels only from dev 200 (frozen never in teacher train); "
                   "frozen eval is transductive after pseudo enters student train",
        "protocol": "200 dev + blend teacher pseudo on frozen50; not comparable to strict 5-fold 0.72",
        "teacher": f"per-round LoRA + LR + end2end blend w={BLEND_W} on dev train only",
        "conf_threshold": conf_threshold,
        "rounds": rounds,
        "round_logs": round_logs,
        "final_frozen_ba": round_logs[-1]["frozen_ba"] if round_logs else None,
        "compare_to": "local_self_train 0.86 used weak single-head teacher; this uses blend teacher",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", type=str, default="A_strict,C_oof,B_dev_frozen")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--blend-weight", type=float, default=BLEND_W)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--prob-dir", type=Path, default=PROB_DIR)
    ap.add_argument("--conf-threshold", type=float, default=0.8)
    ap.add_argument("--per-class-cap", type=int, default=20)
    ap.add_argument("--student-seed", type=int, default=42)
    ap.add_argument("--skip-teacher", action="store_true", help="B v2: load cached 3-seed teacher")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "pseudo_fusion_experiments.json")
    ap.add_argument("--b-out-dir", type=Path, default=ROOT / "runs" / "pseudo_fusion_b_v2")
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
    add_lora_train_args(ap)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--hf-offline", action="store_true", default=True)
    cli = ap.parse_args()

    arms = [a.strip() for a in cli.arms.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in cli.seeds.split(",") if s.strip()]
    results: list[dict] = []

    if any(a.startswith("A_strict") or a.startswith("C_oof") for a in arms):
        apply_project_cache_env()

    if "A_strict" in arms or "A_strict_blend" in arms:
        print("\n=== A: strict 5-fold blend (replicate 0.72) ===", flush=True)
        results.append(arm_a_strict_blend(cli.folds, seeds, cli.cache_dir, cli.prob_dir, cli.blend_weight))

    if "C_oof" in arms or "C_oof_blend" in arms:
        print("\n=== C: OOF blend on 250 ===", flush=True)
        results.append(arm_c_oof_blend(cli.folds, seeds, cli.cache_dir, cli.prob_dir, cli.blend_weight))

    if "B_dev_frozen" in arms:
        apply_project_cache_env()
        apply_hf_offline_env(cli.hf_offline)
        sync_timm_pretrained(cli.model)
        print("\n=== B v1: dev-only blend teacher + frozen pseudo ===", flush=True)
        device = torch.device(cli.device)
        train_cfg = train_config_from_args(cli)
        img_size = cli.input_size if getattr(cli, "input_size", 0) > 0 else None
        eval_transform, _ = resolve_eval_transform(cli.model, img_size)
        b_dir = ROOT / "runs" / "pseudo_fusion_b"
        b_dir.mkdir(parents=True, exist_ok=True)
        results.append(
            arm_b_dev_frozen(
                conf_threshold=cli.conf_threshold,
                rounds=cli.rounds,
                device=device,
                train_cfg=train_cfg,
                args=cli,
                eval_transform=eval_transform,
                out_dir=b_dir,
            )
        )

    if "B_dev_frozen_v2" in arms:
        apply_project_cache_env()
        apply_hf_offline_env(cli.hf_offline)
        sync_timm_pretrained(cli.model)
        print("\n=== B v2: fixed 3-seed 0.72 teacher + improved pseudo ===", flush=True)
        device = torch.device(cli.device)
        train_cfg = train_config_from_args(cli)
        img_size = cli.input_size if getattr(cli, "input_size", 0) > 0 else None
        eval_transform, _ = resolve_eval_transform(cli.model, img_size)
        cli.b_out_dir.mkdir(parents=True, exist_ok=True)
        results.append(
            arm_b_dev_frozen_v2(
                teacher_seeds=seeds,
                student_seed=cli.student_seed,
                conf_threshold=cli.conf_threshold,
                rounds=cli.rounds,
                per_class_cap=cli.per_class_cap,
                blend_w=cli.blend_weight,
                device=device,
                train_cfg=train_cfg,
                args=cli,
                eval_transform=eval_transform,
                out_dir=cli.b_out_dir,
            )
        )

    if "B_dev_frozen_v3" in arms:
        apply_project_cache_env()
        apply_hf_offline_env(cli.hf_offline)
        sync_timm_pretrained(cli.model)
        print("\n=== B v3: blend teacher + iterative student pseudo ===", flush=True)
        device = torch.device(cli.device)
        train_cfg = train_config_from_args(cli)
        img_size = cli.input_size if getattr(cli, "input_size", 0) > 0 else None
        eval_transform, _ = resolve_eval_transform(cli.model, img_size)
        v3_dir = cli.b_out_dir.parent / "blend_self_train"
        v3_dir.mkdir(parents=True, exist_ok=True)
        results.append(
            arm_b_dev_frozen_v3(
                teacher_seeds=seeds,
                student_seed=cli.student_seed,
                conf_threshold=cli.conf_threshold,
                rounds=cli.rounds,
                per_class_cap=cli.per_class_cap,
                blend_w=cli.blend_weight,
                device=device,
                train_cfg=train_cfg,
                args=cli,
                eval_transform=eval_transform,
                out_dir=v3_dir,
            )
        )

    payload = {
        "experiment": "pseudo_fusion_honest_arms",
        "definitions": {
            "OOS": "Out-of-sample: prediction from a model that did not train on that image (with its label)",
            "OOF": "Out-of-fold: in K-fold CV, each sample's prediction from the fold where it was validation",
            "strict_5fold": "StratifiedKFold(5, seed=42): train 200 / val 50 per fold; val never in train",
        },
        "skipped_arms": {
            "A_inner_masked_pseudo": "Would need LoRA retrain on inner 80% only per fold; not run (heavy). "
                                     "Using full-fold cache to pseudo-label train would leak in-sample signal.",
        },
        "results": results,
    }
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    if cli.out.is_file():
        try:
            prev = json.loads(cli.out.read_text(encoding="utf-8"))
            prev_results = prev.get("results", [])
            seen = {r.get("arm") for r in prev_results}
            for r in results:
                if r.get("arm") not in seen:
                    prev_results.append(r)
                else:
                    prev_results = [r if x.get("arm") == r.get("arm") else x for x in prev_results]
            payload["results"] = prev_results
        except json.JSONDecodeError:
            pass
    cli.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ok] -> {cli.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
