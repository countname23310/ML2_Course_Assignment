# -*- coding: utf-8 -*-
"""Repeat DINO LoRA 5-fold CV with multiple seeds; aggregate BA variance.

  python run_lora_repeats.py --seeds 42,43,44,45,46
  python run_lora_repeats.py --out-dir lora_repeat_runs/hp_best_v2 --hf-offline
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
RUN = ROOT / "run_lora_cv.py"
OUT_DIR_DEFAULT = ROOT / "lora_repeat_runs"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    parser.add_argument("--hf-offline", action="store_true")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    runs: list[dict] = []
    for i, seed in enumerate(seeds, start=1):
        out = args.out_dir / f"lora_seed{seed}_run{i}.json"
        cmd = [
            PY,
            str(RUN),
            "--skip-baseline",
            "--classifier",
            "linear",
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--cosine-lr",
            "--seed",
            str(seed),
            "--out",
            str(out),
        ]
        if args.hf_offline:
            cmd.append("--hf-offline")
        print(f"\n>>> [{i}/{len(seeds)}] seed={seed} -> {out.name}", flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT)
        payload = json.loads(out.read_text(encoding="utf-8"))
        ba = payload["lora"]["ba_mean"]
        std = payload["lora"]["ba_std"]
        folds = payload["lora"]["per_fold_ba"]
        runs.append(
            {
                "seed": seed,
                "run_index": i,
                "out": str(out.name),
                "ba_mean": ba,
                "ba_std": std,
                "f1_mean": payload["lora"]["f1_mean"],
                "per_fold_ba": folds,
            }
        )
        print(f"    BA={ba:.4f} +/- {std:.4f}  folds={[round(x, 3) for x in folds]}", flush=True)

    bas = [r["ba_mean"] for r in runs]
    summary = {
        "config": {
            "script": "run_lora_cv.py",
            "base": "best_config.json (r8_e30_cosine)",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "cosine_lr": True,
            "classifier": "linear",
            "model": "vit_small_patch14_dinov2.lvd142m",
            "lora": "r=8, alpha=16, dropout=0.05, targets=qkv,proj,fc1,fc2",
            "lora_lr": 1e-4,
            "head_lr": 1e-3,
            "weight_decay": 0.01,
        },
        "seeds": seeds,
        "runs": runs,
        "ba_over_runs_mean": float(sum(bas) / len(bas)),
        "ba_over_runs_std": float((sum((x - sum(bas) / len(bas)) ** 2 for x in bas) / len(bas)) ** 0.5),
        "ba_over_runs_min": float(min(bas)),
        "ba_over_runs_max": float(max(bas)),
    }
    summary_path = args.out_dir / "lora_repeats_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Summary over {len(runs)} runs ===", flush=True)
    print(
        f"BA mean={summary['ba_over_runs_mean']:.4f} "
        f"std={summary['ba_over_runs_std']:.4f} "
        f"min={summary['ba_over_runs_min']:.4f} "
        f"max={summary['ba_over_runs_max']:.4f}",
        flush=True,
    )
    print(f"Saved: {summary_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
