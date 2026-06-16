# -*- coding: utf-8 -*-
"""LoRA hyperparameter + augmentation grid search (5-fold CV each config).

  python run_lora_grid.py --phase hp --hf-offline
  python run_lora_grid.py --phase aug --hf-offline
  python run_lora_grid.py --phase all --hf-offline
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
RUN_CV = ROOT / "run_lora_cv.py"
OUT_DIR = ROOT / "grid_runs"
RUNS_DIR = ROOT / "runs"

HP_GRID = [
    {"tag": "baseline_r8_e25", "rank": 8, "epochs": 25, "cosine_lr": False},
    {"tag": "r4_e25", "rank": 4, "epochs": 25, "cosine_lr": False},
    {"tag": "r16_e25", "rank": 16, "epochs": 25, "cosine_lr": False},
    {"tag": "r8_e30", "rank": 8, "epochs": 30, "cosine_lr": False},
    {"tag": "r8_e20", "rank": 8, "epochs": 20, "cosine_lr": False},
    {"tag": "r8_e25_cosine", "rank": 8, "epochs": 25, "cosine_lr": True},
    {"tag": "r8_e30_cosine", "rank": 8, "epochs": 30, "cosine_lr": True},
]

AUG_GRID = [
    {"tag": "mixup02", "mixup_alpha": 0.2},
    {"tag": "cutmix02", "cutmix_alpha": 0.2},
    {"tag": "randaugment", "randaugment": True},
    {"tag": "mixup02_cutmix02", "mixup_alpha": 0.2, "cutmix_alpha": 0.2},
    {"tag": "mixup02_randaug", "mixup_alpha": 0.2, "randaugment": True},
]


def run_one(cfg: dict, args) -> dict:
    tag = cfg["tag"]
    out = OUT_DIR / f"{tag}.json"
    bs = cfg.get("batch_size", args.batch_size)
    cmd = [
        PY,
        str(RUN_CV),
        "--skip-baseline",
        "--classifier",
        "linear",
        "--save-oof",
        "--oof-tag",
        tag,
        "--checkpoint-tag",
        f"grid_{tag}",
        "--tb-root",
        str(RUNS_DIR / "grid"),
        "--batch-size",
        str(bs),
        "--seed",
        str(args.seed),
        "--rank",
        str(cfg.get("rank", args.rank)),
        "--epochs",
        str(cfg.get("epochs", args.epochs)),
        "--out",
        str(out),
    ]
    if cfg.get("input_size"):
        cmd.extend(["--input-size", str(cfg["input_size"])])
    if cfg.get("cosine_lr", False):
        cmd.append("--cosine-lr")
    else:
        cmd.append("--no-cosine-lr")
    if cfg.get("mixup_alpha", 0) > 0:
        cmd.extend(["--mixup-alpha", str(cfg["mixup_alpha"])])
    if cfg.get("cutmix_alpha", 0) > 0:
        cmd.extend(["--cutmix-alpha", str(cfg["cutmix_alpha"])])
    if cfg.get("randaugment"):
        cmd.append("--randaugment")
    if args.hf_offline:
        cmd.append("--hf-offline")

    print(f"\n>>> Grid run: {tag}", flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)
    payload = json.loads(out.read_text(encoding="utf-8"))
    ba = payload["lora"]["ba_mean"]
    f1 = payload["lora"]["f1_mean"]
    rec = payload.get("oof", {}).get("per_class_recall", {})
    return {
        "tag": tag,
        "ba_mean": ba,
        "f1_mean": f1,
        "per_class_recall": rec,
        "out": out.name,
        "tensorboard": str(RUNS_DIR / "grid" / tag),
        **cfg,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["hp", "aug", "all"], default="hp")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--cosine-lr", action="store_true")
    parser.add_argument("--hf-offline", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    configs: list[dict] = []
    if args.phase in ("hp", "all"):
        configs.extend(HP_GRID)
    if args.phase in ("aug", "all"):
        configs.extend(AUG_GRID)

    results: list[dict] = []
    for cfg in configs:
        results.append(run_one(cfg, args))

    results.sort(key=lambda x: x["ba_mean"], reverse=True)
    summary = {
        "phase": args.phase,
        "runs": results,
        "best": results[0] if results else None,
        "ba_mean_range": [results[-1]["ba_mean"], results[0]["ba_mean"]] if results else [],
        "tensorboard": f"tensorboard --logdir {RUNS_DIR / 'grid'}",
    }
    summary_path = OUT_DIR / f"grid_summary_{args.phase}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== Grid summary ({args.phase}) ===", flush=True)
    for r in results:
        print(f"  {r['tag']:22s} BA={r['ba_mean']:.4f} F1={r['f1_mean']:.4f}", flush=True)
    if results:
        print(f"Best: {results[0]['tag']} BA={results[0]['ba_mean']:.4f}", flush=True)
    print(f"TensorBoard: tensorboard --logdir {(RUNS_DIR / 'grid').resolve()}", flush=True)
    print(f"Saved: {summary_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
