# -*- coding: utf-8 -*-
"""Predict test set with exported pseudo-label pipeline student -> submission CSV.

Uses best-round student checkpoints from unlabeled pipeline model_export/
(LR on dev200 + end2end blend, 3-seed average). Same CSV format as 24124000.csv.

  python run_submit_pseudo_csv.py \\
    --pipeline-dir runs/unlabeled_224 \\
    --test-root data/unlabeled_cells/test_shuffled \\
    --output results/24124000_pseudo.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(VENDOR))

from lora_common import (
    DEFAULT_MODEL,
    LoRAClassifier,
    add_lora_train_args,
    build_lora_backbone,
    make_lora_collate,
    resolve_eval_transform,
    train_config_from_args,
)
from make_splits import load_split
from model_store_utils import apply_hf_offline_env, apply_project_cache_env, sync_timm_pretrained
from run_cv_baseline import CLASS_NAMES
from run_submit_blend_csv import TestImageDataset, blend_predict, collate_test
from week15_data import PathLabelDataset


def main() -> None:
    ap = argparse.ArgumentParser(description="Pseudo-label pipeline -> test CSV")
    ap.add_argument("--pipeline-dir", type=Path, default=ROOT / "runs" / "unlabeled_224")
    ap.add_argument("--test-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=ROOT / "results" / "24124000_pseudo.csv")
    ap.add_argument("--predict-chunk-size", type=int, default=2000)
    ap.add_argument("--model", type=str, default=None, help="override manifest model name")
    add_lora_train_args(ap)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--hf-offline", action="store_true", default=True)
    cli = ap.parse_args()

    apply_project_cache_env()
    apply_hf_offline_env(cli.hf_offline)

    pipeline_dir = cli.pipeline_dir.resolve()
    export_dir = pipeline_dir / "model_export"
    manifest_path = export_dir / "model_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing {manifest_path}; run unlabeled pipeline export first.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    best_round = int(manifest["best_round"])
    blend_w = float(manifest["blend_weight"])
    seeds = [int(s) for s in manifest["student_seeds"]]
    model_name = cli.model or manifest["model"]
    img_size = int(manifest["input_size"])

    split_path = pipeline_dir / "split_seed42.json"
    if not split_path.is_file():
        raise FileNotFoundError(f"Missing {split_path}")
    split = load_split(split_path)
    dev_paths = split["dev"]["paths"]
    dev_labels = np.asarray(split["dev"]["labels"], dtype=np.int64)

    sync_timm_pretrained(model_name)
    device = torch.device(cli.device)
    train_cfg = train_config_from_args(cli)
    eval_transform, _ = resolve_eval_transform(model_name, img_size)
    collate_ev = make_lora_collate(eval_transform, train_cfg, train=False)

    test_root = cli.test_root.resolve()
    test_paths = sorted(test_root.glob("*.png"))
    if not test_paths:
        test_paths = sorted(test_root.rglob("*.png"))
    if not test_paths:
        raise RuntimeError(f"No PNG under {test_root}")
    n_test = len(test_paths)

    work = pipeline_dir / "submit_pseudo"
    chunk_dir = work / "predict_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    support_loader = DataLoader(
        PathLabelDataset(dev_paths, dev_labels),
        batch_size=train_cfg.batch_size,
        shuffle=False,
        collate_fn=collate_ev,
        pin_memory=device.type == "cuda",
    )

    print(
        f"[pseudo-submit] pipeline={pipeline_dir.name} round={best_round} "
        f"n_pseudo={manifest.get('n_pseudo')} frozen_ba={manifest.get('best_frozen_ba_blend'):.4f}",
        flush=True,
    )
    print(
        f"[pseudo-submit] test={n_test} input_size={img_size} blend_w={blend_w} seeds={seeds}",
        flush=True,
    )

    chunk_size = cli.predict_chunk_size
    n_chunks = (n_test + chunk_size - 1) // chunk_size
    prob_sum = np.zeros((n_test, len(CLASS_NAMES)), dtype=np.float64)

    for seed in seeds:
        ckpt_path = export_dir / f"student_seed{seed}_round{best_round}.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing student checkpoint: {ckpt_path}")

        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        bb = build_lora_backbone(
            model_name,
            train_cfg.rank,
            train_cfg.lora_alpha,
            train_cfg.lora_dropout,
            list(train_cfg.target_modules),
            img_size,
        ).to(device)
        model = LoRAClassifier(bb, len(CLASS_NAMES), head_dropout=train_cfg.head_dropout).to(device)
        model.load_state_dict(payload["state_dict"])
        model.eval()

        for ci in range(n_chunks):
            chunk_file = chunk_dir / f"seed{seed}_chunk_{ci:04d}.npz"
            start = ci * chunk_size
            end = min(start + chunk_size, n_test)
            if chunk_file.is_file():
                d = np.load(chunk_file)
                prob_sum[int(d["start"]) : int(d["start"]) + len(d["prob"])] += d["prob"]
                continue

            paths_chunk = test_paths[start:end]
            names = [p.name for p in paths_chunk]
            loader = DataLoader(
                TestImageDataset(paths_chunk),
                batch_size=train_cfg.batch_size,
                shuffle=False,
                num_workers=0,
                collate_fn=lambda b: collate_test(b, eval_transform),
                pin_memory=device.type == "cuda",
            )
            print(f"[predict] seed={seed} chunk {ci + 1}/{n_chunks} ({len(paths_chunk)} imgs)", flush=True)
            prob = blend_predict(model, support_loader, loader, device, blend_w)
            np.savez(chunk_file, prob=prob, names=names, start=start)
            prob_sum[start:end] += prob

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    prob_avg = prob_sum / len(seeds)
    preds = prob_avg.argmax(axis=1)
    rows = [(test_paths[i].name, CLASS_NAMES[int(preds[i])]) for i in range(n_test)]
    rows.sort(key=lambda x: x[0])

    cli.output.parent.mkdir(parents=True, exist_ok=True)
    with cli.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        writer.writerows(rows)

    meta = {
        "output": str(cli.output.resolve()),
        "pipeline_dir": str(pipeline_dir),
        "best_round": best_round,
        "n_pseudo": manifest.get("n_pseudo"),
        "best_frozen_ba_blend": manifest.get("best_frozen_ba_blend"),
        "n_test": n_test,
        "input_size": img_size,
        "blend_weight": blend_w,
        "seeds": seeds,
        "test_root": str(test_root),
        "support": "dev200 from split_seed42.json",
    }
    (work / "submit_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ok] wrote {n_test} rows -> {cli.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
