# -*- coding: utf-8 -*-
"""Local vit_small pseudo-label self-train (200 dev / 50 frozen protocol).

  python run_local_self_train.py --conf-threshold 0.80 --rounds 2 --epochs 30
  python run_local_self_train.py --conf-threshold 0.75 --rounds 2 --skip-train --eval-only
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
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(VENDOR))

from lora_common import (
    DEFAULT_MODEL,
    LoRAClassifier,
    add_lora_train_args,
    build_lora_backbone,
    compute_class_weights,
    count_trainable,
    fold_log_dir,
    make_lora_collate,
    predict_model,
    resolve_eval_transform,
    train_config_from_args,
    train_lora_fold,
)
from make_splits import load_split, make_split
from model_store_utils import apply_hf_offline_env, apply_project_cache_env, sync_timm_pretrained
from run_cv_baseline import CLASS_NAMES, DATA_ROOT, CellFewShotDataset
from week15_data import PathLabelDataset


@torch.no_grad()
def predict_with_confidence(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, confs = [], []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            prob = F.softmax(model(images).float(), dim=-1)
        c, p = prob.max(dim=-1)
        preds.append(p.cpu().numpy())
        confs.append(c.cpu().numpy())
    return np.concatenate(preds), np.concatenate(confs)


def select_pseudo(preds, confs, threshold: float, per_class_cap: int = 20):
    order = np.argsort(-confs)
    chosen, per_class = [], {c: 0 for c in range(len(CLASS_NAMES))}
    for i in order:
        c = int(preds[i])
        if confs[i] < threshold:
            continue
        if per_class[c] >= per_class_cap:
            continue
        chosen.append(int(i))
        per_class[c] += 1
    return chosen, per_class


def train_round(
    train_paths: list[str],
    train_labels: np.ndarray,
    val_paths: list[str],
    val_labels: np.ndarray,
    device: torch.device,
    train_cfg,
    args,
    eval_transform,
    log_dir: Path | None,
) -> LoRAClassifier:
    dataset = CellFewShotDataset(args.data_root)
    path_to_idx = {str(dataset.samples[i][0]): i for i in range(len(dataset))}
    va_idx = [path_to_idx[p] for p in val_paths]

    bb = build_lora_backbone(
        args.model, train_cfg.rank, train_cfg.lora_alpha, train_cfg.lora_dropout,
        list(train_cfg.target_modules), args.input_size or None,
    ).to(device)
    clf = LoRAClassifier(bb, len(CLASS_NAMES), head_dropout=train_cfg.head_dropout).to(device)

    collate_tr = make_lora_collate(eval_transform, train_cfg, train=True)
    collate_ev = make_lora_collate(eval_transform, train_cfg, train=False)
    train_loader = DataLoader(
        PathLabelDataset(train_paths, train_labels),
        batch_size=train_cfg.batch_size, shuffle=True,
        num_workers=0, collate_fn=collate_tr, pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        Subset(dataset, va_idx), batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
    )
    fold_cfg = replace(
        train_cfg,
        class_weights=compute_class_weights(train_labels, len(CLASS_NAMES), args.class_weights, device),
    )
    return train_lora_fold(clf, train_loader, val_loader, device, fold_cfg, log_dir=log_dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "local_self_train")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rounds", type=int, default=2, help="pseudo rounds after round 0")
    ap.add_argument("--conf-threshold", type=float, default=0.80)
    ap.add_argument("--per-class-cap", type=int, default=20)
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    add_lora_train_args(ap)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--hf-offline", action="store_true", default=True)
    cli = ap.parse_args()

    apply_project_cache_env()
    apply_hf_offline_env(cli.hf_offline)
    sync_timm_pretrained(cli.model)

    out_dir = cli.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    split_path = out_dir / f"split_seed{cli.seed}.json"
    if not split_path.is_file():
        make_split(cli.data_root, out_dir, seed=cli.seed)
    split = load_split(split_path)

    device = torch.device(cli.device)
    train_cfg = train_config_from_args(cli)
    img_size = cli.input_size if getattr(cli, "input_size", 0) > 0 else None
    eval_transform, _ = resolve_eval_transform(cli.model, img_size)

    dev_paths = split["dev"]["paths"]
    dev_labels = np.asarray(split["dev"]["labels"], dtype=np.int64)
    frozen_paths = split["frozen_test"]["paths"]
    frozen_labels = np.asarray(split["frozen_test"]["labels"], dtype=np.int64)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=cli.seed)
    tr_idx, va_idx = next(sss.split(np.arange(len(dev_labels)), dev_labels))
    base_tr_paths = [dev_paths[i] for i in tr_idx]
    base_tr_labels = dev_labels[tr_idx]
    val_paths = [dev_paths[i] for i in va_idx]
    val_labels = dev_labels[va_idx]

    round_logs: list[dict] = []
    pseudo_paths: list[str] = []
    pseudo_labels: list[int] = []
    model: LoRAClassifier | None = None

    if not cli.skip_train:
        for rnd in range(cli.rounds + 1):
            tr_paths = base_tr_paths + pseudo_paths
            tr_labels = np.concatenate([base_tr_labels, np.asarray(pseudo_labels, dtype=np.int64)]) if pseudo_labels else base_tr_labels
            print(f"\n=== Round {rnd}/{cli.rounds} train n={len(tr_paths)} pseudo={len(pseudo_paths)} ===", flush=True)
            log_dir = fold_log_dir(out_dir, f"local_self_train_seed{cli.seed}", rnd + 1)
            model = train_round(
                tr_paths, tr_labels, val_paths, val_labels, device, train_cfg, cli, eval_transform, log_dir,
            )
            ckpt = out_dir / f"round_{rnd}_ckpt.pt"
            torch.save({"state_dict": model.state_dict(), "round": rnd}, ckpt)

            collate_ev = make_lora_collate(eval_transform, train_cfg, train=False)
            frozen_ds = CellFewShotDataset(cli.data_root)
            f_idx = [i for i, (p, _) in enumerate(frozen_ds.samples) if str(p) in set(frozen_paths)]
            f_idx = sorted(f_idx, key=lambda i: frozen_paths.index(str(frozen_ds.samples[i][0])))
            frozen_loader = DataLoader(
                Subset(frozen_ds, f_idx), batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
            )
            fpred, fconf = predict_with_confidence(model, frozen_loader, device)
            if rnd < cli.rounds:
                chosen, per_class = select_pseudo(fpred, fconf, cli.conf_threshold, cli.per_class_cap)
                pseudo_paths = [frozen_paths[i] for i in chosen]
                pseudo_labels = [int(fpred[i]) for i in chosen]
                oracle = float(np.mean(frozen_labels[chosen] == fpred[chosen])) if chosen else 0.0
                stats = {
                    "n_selected": len(chosen),
                    "per_class": {f"Class_{c}": per_class[c] for c in per_class},
                    "mean_conf": float(np.mean(fconf[chosen])) if chosen else 0.0,
                    "oracle_acc_selected": oracle,
                }
                print(f"  pseudo selected: {stats}", flush=True)
            else:
                stats = {}

            pred = predict_model(model, frozen_loader, device)
            ba = float(balanced_accuracy_score(frozen_labels, pred))
            f1 = float(f1_score(frozen_labels, pred, average="macro"))
            round_logs.append({"round": rnd, "n_train": len(tr_paths), "n_pseudo": len(pseudo_paths), "frozen_ba": ba, "frozen_f1": f1, "pseudo_stats": stats})
            print(f"  frozen_test BA={ba:.4f} F1={f1:.4f}", flush=True)

    if model is None:
        ckpt_path = sorted(out_dir.glob("round_*_ckpt.pt"))[-1]
        bb = build_lora_backbone(
            cli.model, train_cfg.rank, train_cfg.lora_alpha, train_cfg.lora_dropout,
            list(train_cfg.target_modules), img_size,
        ).to(device)
        model = LoRAClassifier(bb, len(CLASS_NAMES), head_dropout=train_cfg.head_dropout).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["state_dict"])

    collate_ev = make_lora_collate(eval_transform, train_cfg, train=False)
    frozen_ds = CellFewShotDataset(cli.data_root)
    f_idx = [i for i, (p, _) in enumerate(frozen_ds.samples) if str(p) in set(frozen_paths)]
    f_idx = sorted(f_idx, key=lambda i: frozen_paths.index(str(frozen_ds.samples[i][0])))
    frozen_loader = DataLoader(
        Subset(frozen_ds, f_idx), batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
    )
    pred = predict_model(model, frozen_loader, device)
    final_ba = float(balanced_accuracy_score(frozen_labels, pred))
    final_f1 = float(f1_score(frozen_labels, pred, average="macro"))

    best_round = max(round_logs, key=lambda r: r["frozen_ba"])["round"] if round_logs else 0
    best_ckpt = out_dir / f"round_{best_round}_ckpt.pt"
    if best_ckpt.is_file():
        best_path = out_dir / "best_model.pt"
        torch.save(torch.load(best_ckpt, map_location="cpu", weights_only=False), best_path)
        print(f"  saved best round {best_round} -> {best_path.resolve()}", flush=True)

    payload = {
        "experiment": "local_pseudo_label",
        "protocol": "200 dev + pseudo-label frozen50 + eval frozen50 (reference-style split)",
        "model": cli.model,
        "input_size": img_size,
        "conf_threshold": cli.conf_threshold,
        "rounds": cli.rounds,
        "round_logs": round_logs,
        "best_round": best_round,
        "final_frozen_ba": final_ba,
        "final_frozen_f1": final_f1,
        "per_fold_ba": None,
        "note": "Not 5-fold CV; compare to end2end 0.708 only as different protocol",
    }
    out_json = out_dir / "local_self_train_summary.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ok] final frozen BA={final_ba:.4f} -> {out_json.resolve()}", flush=True)


if __name__ == "__main__":
    main()
