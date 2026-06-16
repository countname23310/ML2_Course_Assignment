# -*- coding: utf-8 -*-
"""Train 3-seed LoRA @224 on full 250, blend predict test set -> student_id.csv.

Output format (same as 24124000.csv):
  filename,label
  test_00001.png,Class_3

  python run_submit_blend_csv.py \\
    --test-root data/unlabeled_cells/test_shuffled \\
    --output results/24124000.csv --input-size 224 --seeds 42,43,44

Resume predict: re-run same command (skips trained seeds + saved chunks).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset, Subset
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
    extract_features_loader,
    make_lora_collate,
    resolve_eval_transform,
    train_config_from_args,
    train_lora_fold,
)
from model_store_utils import apply_hf_offline_env, apply_project_cache_env, sync_timm_pretrained
from run_cv_baseline import CLASS_NAMES, DATA_ROOT, CellFewShotDataset
from run_pseudo_fusion_experiments import BLEND_W

BLEND_W_DEFAULT = BLEND_W


class TestImageDataset(Dataset):
    def __init__(self, paths: list[Path]) -> None:
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        return Image.open(path).convert("RGB"), path.name


def collate_test(batch, eval_transform):
    imgs, names = zip(*batch)
    return torch.stack([eval_transform(im) for im in imgs]), list(names)


@torch.no_grad()
def predict_e2e(model, loader, device) -> np.ndarray:
    model.eval()
    probs = []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p = F.softmax(model(images).float(), dim=-1)
        probs.append(p.cpu().numpy())
    return np.concatenate(probs, axis=0)


@torch.no_grad()
def extract_features_only(model: LoRAClassifier, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    feats = []
    for images, _ in loader:
        feats.append(model.extract_features(images.to(device, non_blocking=True)).cpu().numpy())
    return np.concatenate(feats, axis=0)


@torch.no_grad()
def blend_predict(
    model: LoRAClassifier,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    blend_w: float,
) -> np.ndarray:
    x_tr, y_tr = extract_features_loader(model, train_loader, device)
    x_te = extract_features_only(model, test_loader, device)
    lr = LogisticRegression(max_iter=2000, C=1.0)
    lr.fit(x_tr, y_tr)
    lin_te = lr.predict_proba(x_te)
    e2e_te = predict_e2e(model, test_loader, device)
    return blend_w * lin_te + (1.0 - blend_w) * e2e_te


def train_one_seed(
    seed: int,
    dataset: CellFewShotDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    device: torch.device,
    train_cfg,
    args,
    eval_transform,
) -> LoRAClassifier:
    torch.manual_seed(seed)
    np.random.seed(seed)
    labels = np.array([dataset.samples[i][1] for i in range(len(dataset))])
    bb = build_lora_backbone(
        args.model, train_cfg.rank, train_cfg.lora_alpha, train_cfg.lora_dropout,
        list(train_cfg.target_modules), args.input_size or None,
    ).to(device)
    model = LoRAClassifier(bb, len(CLASS_NAMES), head_dropout=train_cfg.head_dropout).to(device)
    collate_tr = make_lora_collate(eval_transform, train_cfg, train=True)
    collate_ev = make_lora_collate(eval_transform, train_cfg, train=False)
    train_loader = DataLoader(
        Subset(dataset, train_idx.tolist()), batch_size=train_cfg.batch_size,
        shuffle=True, num_workers=0, collate_fn=collate_tr, pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        Subset(dataset, val_idx.tolist()), batch_size=train_cfg.batch_size,
        shuffle=False, collate_fn=collate_ev,
    )
    fold_cfg = replace(
        train_cfg,
        class_weights=compute_class_weights(labels[train_idx], len(CLASS_NAMES), args.class_weights, device),
    )
    return train_lora_fold(model, train_loader, val_loader, device, fold_cfg, log_dir=None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    ap.add_argument("--test-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=ROOT / "results" / "24124000.csv")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "runs" / "submit_224")
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--blend-weight", type=float, default=BLEND_W_DEFAULT)
    ap.add_argument("--predict-chunk-size", type=int, default=2000)
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    add_lora_train_args(ap)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--hf-offline", action="store_true", default=True)
    cli = ap.parse_args()

    apply_project_cache_env()
    apply_hf_offline_env(cli.hf_offline)
    sync_timm_pretrained(cli.model)

    device = torch.device(cli.device)
    train_cfg = train_config_from_args(cli)
    img_size = cli.input_size if getattr(cli, "input_size", 0) > 0 else 224
    if getattr(cli, "input_size", 0) <= 0:
        cli.input_size = 224
    eval_transform, data_config = resolve_eval_transform(cli.model, img_size)
    seeds = [int(s.strip()) for s in cli.seeds.split(",") if s.strip()]

    work = cli.work_dir
    work.mkdir(parents=True, exist_ok=True)
    ckpt_dir = work / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    chunk_dir = work / "predict_chunks"
    chunk_dir.mkdir(exist_ok=True)

    test_root = cli.test_root.resolve()
    if not test_root.is_dir():
        raise FileNotFoundError(f"test-root not found: {test_root}")
    test_paths = sorted(test_root.glob("*.png"))
    if not test_paths:
        test_paths = sorted(test_root.rglob("*.png"))
    if not test_paths:
        raise RuntimeError(f"No PNG under {test_root}")
    n_test = len(test_paths)
    print(f"[submit] test images: {n_test} from {test_root}", flush=True)
    print(f"[submit] input_size={data_config.get('input_size')} blend_w={cli.blend_weight} seeds={seeds}", flush=True)

    dataset = CellFewShotDataset(cli.data_root)
    labels = np.array([dataset.samples[i][1] for i in range(len(dataset))])
    n = len(dataset)
    skf = StratifiedKFold(n_splits=max(2, int(1 / cli.val_fraction)), shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(np.zeros(n), labels))

    collate_ev = make_lora_collate(eval_transform, train_cfg, train=False)
    support_loader = DataLoader(
        Subset(dataset, train_idx.tolist()),
        batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
    )

    for seed in seeds:
        ckpt = ckpt_dir / f"seed_{seed}.pt"
        if ckpt.is_file():
            print(f"[train] skip seed={seed} (checkpoint exists)", flush=True)
            continue
        print(f"[train] seed={seed} ...", flush=True)
        model = train_one_seed(seed, dataset, train_idx, val_idx, device, train_cfg, cli, eval_transform)
        torch.save({"seed": seed, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, ckpt)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    chunk_size = cli.predict_chunk_size
    n_chunks = (n_test + chunk_size - 1) // chunk_size
    prob_sum = np.zeros((n_test, len(CLASS_NAMES)), dtype=np.float64)

    for seed in seeds:
        ckpt = ckpt_dir / f"seed_{seed}.pt"
        state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
        bb = build_lora_backbone(
            cli.model, train_cfg.rank, train_cfg.lora_alpha, train_cfg.lora_dropout,
            list(train_cfg.target_modules), img_size,
        ).to(device)
        model = LoRAClassifier(bb, len(CLASS_NAMES), head_dropout=train_cfg.head_dropout).to(device)
        model.load_state_dict(state)
        model.eval()

        for ci in range(n_chunks):
            chunk_file = chunk_dir / f"seed{seed}_chunk_{ci:04d}.npz"
            start = ci * chunk_size
            end = min(start + chunk_size, n_test)
            if chunk_file.is_file():
                d = np.load(chunk_file)
                prob_sum[int(d["start"]): int(d["start"]) + len(d["prob"])] += d["prob"]
                continue
            paths_chunk = test_paths[start:end]
            names = [p.name for p in paths_chunk]
            ds = TestImageDataset(paths_chunk)
            loader = DataLoader(
                ds, batch_size=train_cfg.batch_size, shuffle=False, num_workers=0,
                collate_fn=lambda b: collate_test(b, eval_transform),
                pin_memory=device.type == "cuda",
            )
            print(f"[predict] seed={seed} chunk {ci + 1}/{n_chunks} ({len(paths_chunk)} imgs)", flush=True)
            prob = blend_predict(model, support_loader, loader, device, cli.blend_weight)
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
        "n_test": n_test,
        "input_size": img_size,
        "blend_weight": cli.blend_weight,
        "seeds": seeds,
        "test_root": str(test_root),
    }
    (work / "submit_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ok] wrote {n_test} rows -> {cli.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
