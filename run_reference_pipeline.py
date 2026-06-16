# -*- coding: utf-8 -*-
"""Run refrence/train_lora.py end-to-end (CV + refit) with offline timm weights.

After refit, extract LoRA backbone features and evaluate reference transductive
classifiers (SimpleShot / Mahalanobis / PT-MAP) in 5-fold CV.

  python run_reference_pipeline.py
  python run_reference_pipeline.py --image-size 224 --batch-size 32
  python run_reference_pipeline.py --no-refit --skip-maha
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from project_paths import setup_paths  # noqa: E402

setup_paths(include_reference=True)

from model_store_utils import (  # noqa: E402
    apply_hf_offline_env,
    apply_project_cache_env,
    load_timm_backbone,
)
from data import ImagePathDataset, list_train_samples  # noqa: E402
from transductive import mahalanobis, pt_map, simpleshot  # noqa: E402

import train_lora  # noqa: E402
from features import TIMM_MODEL_NAMES  # noqa: E402


def _patch_offline_timm() -> None:
    """Replace timm pretrained=True with local model_store weights."""
    orig = train_lora._build_backbone

    def patched(backbone_key: str, image_size: int, lora_mlp: bool = False):
        if backbone_key in TIMM_MODEL_NAMES:
            name = TIMM_MODEL_NAMES[backbone_key]
            m = load_timm_backbone(name, num_classes=0, img_size=image_size)
            feat_dim = m.num_features
            if backbone_key.startswith("cnxt"):
                targets = ["mlp.fc1", "mlp.fc2"]
            else:
                targets = ["attn.qkv", "attn.proj"]
                if lora_mlp:
                    targets += ["mlp.fc1", "mlp.fc2"]
            return m, feat_dim, targets
        return orig(backbone_key, image_size, lora_mlp=lora_mlp)

    train_lora._build_backbone = patched


class _BackboneOnly(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone(x)
        return F.normalize(f.float(), dim=-1)


@torch.no_grad()
def extract_backbone_feats(
    model: train_lora.LoRAViTClassifier,
    paths,
    labels: np.ndarray,
    *,
    image_size: int,
    batch_size: int,
    device: str,
    num_workers: int,
) -> np.ndarray:
    model.eval()
    feat_model = _BackboneOnly(model.backbone).to(device)
    tf = train_lora.make_eval_tf(image_size)
    ds = ImagePathDataset(list(paths), labels, tf)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    chunks: list[np.ndarray] = []
    for x, _ in tqdm(loader, desc="extract feats"):
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            f = feat_model(x)
        chunks.append(f.cpu().numpy())
    return np.concatenate(chunks, axis=0)


def find_refit_ckpt(out_dir: Path, args_ns: SimpleNamespace) -> Path | None:
    tag = (
        f"lora_{args_ns.backbone}_r{args_ns.lora_r}_e{args_ns.epochs}"
        f"_lrh{args_ns.lr_head}_lrb{args_ns.lr}"
        f"{'_mix' if args_ns.mixup > 0 else ''}{'_cm' if args_ns.cutmix > 0 else ''}"
    )
    p = out_dir / f"{tag}.pt"
    return p if p.is_file() else None


def eval_transductive_cv(
    feats: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
    shrink: float,
    tukey_beta: float,
    pt_map_iters: int,
    pt_map_lambda: float,
) -> dict:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    methods = ("simpleshot", "maha", "pt_map")
    oof = {m: np.zeros_like(labels) for m in methods}

    for fold, (tr, va) in enumerate(skf.split(np.arange(len(labels)), labels)):
        xt, xv = feats[tr], feats[va]
        yt, yv = labels[tr], labels[va]
        for m in methods:
            if m == "simpleshot":
                pred = simpleshot(
                    xt, yt, xv, num_classes=5,
                    tukey_beta=tukey_beta, use_combined_mean=True,
                )
            elif m == "maha":
                pred = mahalanobis(
                    xt, yt, xv, num_classes=5,
                    tukey_beta=tukey_beta, use_combined_mean=True, shrink=shrink,
                )
            else:
                pred = pt_map(
                    xt, yt, xv, num_classes=5,
                    tukey_beta=tukey_beta, n_iter=pt_map_iters,
                    lambda_s=pt_map_lambda, use_sinkhorn=True,
                )
            oof[m][va] = pred

    out: dict = {}
    for m in methods:
        ba = float(balanced_accuracy_score(labels, oof[m]))
        f1 = float(f1_score(labels, oof[m], average="macro"))
        out[m] = {"oof_bal_acc": ba, "oof_macro_f1": f1}
    return out


def load_refit_model(ckpt_path: Path, device: str) -> train_lora.LoRAViTClassifier:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ckpt["args"]
    model = train_lora.LoRAViTClassifier(
        backbone_key=a["backbone"],
        image_size=a["image_size"],
        lora_r=a["lora_r"],
        lora_alpha=a["lora_alpha"],
        lora_dropout=a["lora_dropout"],
        head_dropout=a["head_dropout"],
        lora_mlp=a.get("lora_mlp", False),
        use_dora=a.get("dora", False),
        lora_init=a.get("lora_init", "default"),
    )
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run reference train_lora + transductive Maha CV")
    ap.add_argument("--train-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "reference_pipeline")
    ap.add_argument("--image-size", type=int, default=518)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--no-refit", action="store_true", help="pass --no_refit to train_lora")
    ap.add_argument("--skip-maha", action="store_true", help="skip post-refit transductive eval")
    ap.add_argument("--shrink", type=float, default=0.3)
    ap.add_argument("--tukey-beta", type=float, default=0.5)
    ap.add_argument("--pt-map-iters", type=int, default=20)
    ap.add_argument("--pt-map-lambda", type=float, default=0.5)
    cli = ap.parse_args()

    apply_project_cache_env()
    apply_hf_offline_env(True)
    _patch_offline_timm()

    out_dir = cli.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_argv = [
        "train_lora.py",
        "--train_dir", str(cli.train_dir),
        "--out_dir", str(out_dir),
        "--mode", "cv",
        "--backbone", "vits14",
        "--image_size", str(cli.image_size),
        "--batch_size", str(cli.batch_size),
        "--epochs", str(cli.epochs),
        "--seed", str(cli.seed),
        "--num_workers", str(cli.num_workers),
        "--hed_aug", "--ema", "--lora_mlp",
    ]
    if cli.no_refit:
        train_argv.append("--no_refit")

    print("[phase 1] reference train_lora CV" + ("" if cli.no_refit else " + refit"))
    sys.argv = train_argv
    train_lora.main()

    summary: dict = {"train_dir": str(cli.train_dir), "out_dir": str(out_dir)}

    results_json = None
    for p in out_dir.glob("lora_*_results.json"):
        results_json = p
    if results_json and results_json.is_file():
        with open(results_json) as f:
            summary["cv_results"] = json.load(f)

    if cli.no_refit or cli.skip_maha:
        out_path = out_dir / "pipeline_summary.json"
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[ok] summary -> {out_path}")
        return

    ckpt = None
    if results_json:
        with open(results_json) as f:
            args_saved = json.load(f).get("args", {})
        ckpt = find_refit_ckpt(out_dir, SimpleNamespace(**args_saved))
    if ckpt is None:
        pts = sorted(out_dir.glob("lora_*.pt"))
        ckpt = pts[-1] if pts else None
    if ckpt is None or not ckpt.is_file():
        print("[warn] no refit checkpoint found; skip transductive eval")
        return

    print(f"\n[phase 2] transductive classifiers on refit features ({ckpt.name})")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_refit_model(ckpt, device)
    paths, labels = list_train_samples(str(cli.train_dir))
    labels = np.asarray(labels, dtype=np.int64)
    img_size = torch.load(ckpt, map_location="cpu", weights_only=False)["args"]["image_size"]
    feats = extract_backbone_feats(
        model, paths, labels,
        image_size=img_size,
        batch_size=max(cli.batch_size, 8),
        device=device,
        num_workers=cli.num_workers,
    )
    np.savez(out_dir / "refit_feats.npz", feats=feats, labels=labels)

    td = eval_transductive_cv(
        feats, labels,
        seed=cli.seed,
        shrink=cli.shrink,
        tukey_beta=cli.tukey_beta,
        pt_map_iters=cli.pt_map_iters,
        pt_map_lambda=cli.pt_map_lambda,
    )
    summary["transductive_cv"] = td
    summary["refit_ckpt"] = str(ckpt)
    summary["maha_params"] = {
        "shrink": cli.shrink,
        "tukey_beta": cli.tukey_beta,
        "use_combined_mean": True,
    }

    out_path = out_dir / "pipeline_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n========== transductive CV (refit encoder) ==========")
    for m, v in td.items():
        print(f"  {m:12s}  OOF BA={v['oof_bal_acc']:.4f}  macro-F1={v['oof_macro_f1']:.4f}")
    print(f"[ok] summary -> {out_path}")


if __name__ == "__main__":
    main()
