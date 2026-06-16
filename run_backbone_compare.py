# -*- coding: utf-8 -*-
"""Compare alternative backbones vs DINOv2-S baseline (strict 5-fold CV).

  # Train feature caches + eval Linear prob_avg (3-seed)
  python run_backbone_compare.py --backbone dinov2_base --phase all --seeds 42,43,44

  # Phikon-v2 end2end LoRA (medical HF path)
  python run_backbone_compare.py --backbone phikon_v2 --phase all --seeds 42,43,44

  # Eval only (after caches exist)
  python run_backbone_compare.py --backbone dinov2_base --phase eval
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

BACKBONES = {
    "dinov2_small": {
        "kind": "timm",
        "model": "vit_small_patch14_dinov2.lvd142m",
        "cache_tag": "",
        "input_size": 518,
        "baseline_ba": 0.688,
    },
    "dinov2_base": {
        "kind": "timm",
        "model": "vit_base_patch14_dinov2.lvd142m",
        "cache_tag": "dinov2_base",
        "input_size": 518,
        "batch_size": 2,
        "baseline_ba": 0.688,
    },
    "phikon_v2": {
        "kind": "medical",
        "model": "phikon-v2",
        "cache_tag": "phikon_v2",
        "input_size": 518,
        "baseline_ba": 0.688,
    },
}


def _run(cmd: list[str], *, cwd: Path = ROOT) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def train_timm(name: str, cfg: dict, seeds: str) -> None:
    tag = cfg["cache_tag"]
    args = [
        PY,
        str(ROOT / "lora_rag_cache.py"),
        "--model",
        cfg["model"],
        "--seeds",
        seeds,
        "--epochs",
        "30",
        "--cosine-lr",
        "--input-size",
        str(cfg["input_size"]),
        "--batch-size",
        str(cfg.get("batch_size", 4)),
        "--hf-offline",
    ]
    if tag:
        args.extend(["--cache-tag", tag])
    _run(args)


def train_medical(name: str, cfg: dict, seeds: str) -> None:
    _run(
        [
            PY,
            str(ROOT / "sync_pretrained_models.py"),
            "--hf",
            "owkin/phikon-v2",
            "--force",
        ]
    )
    for seed in seeds.split(","):
        seed = seed.strip()
        if not seed:
            continue
        out = ROOT / "runs" / f"backbone_{name}_seed{seed}.json"
        _run(
            [
                PY,
                str(ROOT / "run_medical_lora_cv.py"),
                "--model",
                cfg["model"],
                "--hp-best",
                "--seed",
                seed,
                "--hf-offline",
                "--skip-baseline",
                "--out",
                str(out),
            ]
        )


def eval_timm(name: str, cfg: dict, seeds: str) -> dict:
    tag = cfg["cache_tag"]
    out = ROOT / "runs" / f"backbone_{name}_linear.json"
    args = [
        PY,
        str(ROOT / "run_linear_optimizations.py"),
        "--seeds",
        seeds,
        "--skip-c-sweep",
        "--out",
        str(out),
    ]
    if tag:
        args.extend(["--cache-tag", tag])
    _run(args)
    payload = json.loads(out.read_text(encoding="utf-8"))
    best = payload.get("best") or {}
    return {
        "backbone": name,
        "model": cfg["model"],
        "path": "linear_prob_avg",
        "ba_mean": best.get("ba_mean"),
        "ba_std": best.get("ba_std"),
        "per_fold_ba": best.get("per_fold_ba"),
        "detail_json": str(out),
    }


def eval_medical(name: str, cfg: dict, seeds: str) -> dict:
    seed_list = [s.strip() for s in seeds.split(",") if s.strip()]
    per_seed = []
    for seed in seed_list:
        p = ROOT / "runs" / f"backbone_{name}_seed{seed}.json"
        if not p.is_file():
            raise FileNotFoundError(f"Missing {p}; run --phase train first")
        d = json.loads(p.read_text(encoding="utf-8"))
        lora = d["lora"]
        per_seed.append(
            {
                "seed": int(seed),
                "ba_mean": lora["ba_mean"],
                "per_fold_ba": lora["per_fold_ba"],
            }
        )
    import numpy as np

    # average per-fold BA across seeds (same protocol as prob_avg spirit)
    folds = len(per_seed[0]["per_fold_ba"])
    fold_avg = []
    for fi in range(folds):
        fold_avg.append(float(np.mean([s["per_fold_ba"][fi] for s in per_seed])))
    ba_mean = float(np.mean(fold_avg))
    return {
        "backbone": name,
        "model": cfg["model"],
        "path": "medical_lora_end2end",
        "seeds": [s["seed"] for s in per_seed],
        "ba_mean": ba_mean,
        "ba_std": float(np.std(fold_avg)),
        "per_fold_ba": fold_avg,
        "per_seed": per_seed,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--backbone",
        choices=list(BACKBONES),
        required=True,
        help="backbone to train/eval",
    )
    ap.add_argument("--phase", choices=["train", "eval", "all"], default="all")
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "backbone_compare_summary.json",
    )
    cli = ap.parse_args()

    cfg = BACKBONES[cli.backbone]
    if cli.phase in ("train", "all"):
        if cfg["kind"] == "timm":
            train_timm(cli.backbone, cfg, cli.seeds)
        else:
            train_medical(cli.backbone, cfg, cli.seeds)

    result = None
    if cli.phase in ("eval", "all"):
        if cfg["kind"] == "timm":
            result = eval_timm(cli.backbone, cfg, cli.seeds)
        else:
            result = eval_medical(cli.backbone, cfg, cli.seeds)
        result["baseline_dinov2_small_linear"] = cfg["baseline_ba"]
        result["delta_vs_baseline"] = (
            None
            if result["ba_mean"] is None
            else float(result["ba_mean"]) - cfg["baseline_ba"]
        )

    summary: dict = {"backbones": {}}
    if cli.out.is_file():
        try:
            summary = json.loads(cli.out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            summary = {"backbones": {}}
    if result is not None:
        summary.setdefault("backbones", {})[cli.backbone] = result
        summary["protocol"] = "strict 5-fold CV; compare to DINOv2-S Linear 3-seed 0.688"
        cli.out.parent.mkdir(parents=True, exist_ok=True)
        cli.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"\n[ok] {cli.backbone} BA={result['ba_mean']:.4f} "
            f"(delta {result['delta_vs_baseline']:+.4f}) -> {cli.out.resolve()}",
            flush=True,
        )


if __name__ == "__main__":
    main()
