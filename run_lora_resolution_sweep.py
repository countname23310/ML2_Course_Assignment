# -*- coding: utf-8 -*-
"""Scan LoRA CV across input resolutions (224 / 336 / 384 / 518).

  python run_lora_resolution_sweep.py --hf-offline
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

# batch_size tuned for ~8GB GPU
RESOLUTION_GRID = [
    {"tag": "res224", "input_size": 224, "batch_size": 16},
    {"tag": "res336", "input_size": 336, "batch_size": 8},
    {"tag": "res384", "input_size": 384, "batch_size": 8},
    {"tag": "res518", "input_size": 518, "batch_size": 4},
]


def run_one(cfg: dict, seed: int, hf_offline: bool) -> dict:
    tag = cfg["tag"]
    out = OUT_DIR / f"{tag}.json"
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
        str(RUNS_DIR / "resolution"),
        "--input-size",
        str(cfg["input_size"]),
        "--batch-size",
        str(cfg["batch_size"]),
        "--seed",
        str(seed),
        "--epochs",
        "30",
        "--rank",
        "8",
        "--cosine-lr",
        "--out",
        str(out),
    ]
    if hf_offline:
        cmd.append("--hf-offline")

    print(f"\n>>> Resolution {cfg['input_size']}x{cfg['input_size']} batch={cfg['batch_size']}", flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)
    payload = json.loads(out.read_text(encoding="utf-8"))
    return {
        "tag": tag,
        "input_size": cfg["input_size"],
        "batch_size": cfg["batch_size"],
        "ba_mean": payload["lora"]["ba_mean"],
        "f1_mean": payload["lora"]["f1_mean"],
        "per_class_recall": payload.get("oof", {}).get("per_class_recall", {}),
        "out": out.name,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hf-offline", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    results = [run_one(cfg, args.seed, args.hf_offline) for cfg in RESOLUTION_GRID]
    results.sort(key=lambda x: x["ba_mean"], reverse=True)

    summary = {
        "sweep": "input_resolution",
        "runs": results,
        "best": results[0],
        "tensorboard": f"tensorboard --logdir {RUNS_DIR / 'resolution'}",
    }
    path = OUT_DIR / "resolution_sweep_summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Resolution sweep ===", flush=True)
    for r in results:
        print(f"  {r['input_size']:4d}px  BA={r['ba_mean']:.4f}  F1={r['f1_mean']:.4f}", flush=True)
    print(f"Best: {results[0]['input_size']}px BA={results[0]['ba_mean']:.4f}", flush=True)
    print(f"TensorBoard: tensorboard --logdir {(RUNS_DIR / 'resolution').resolve()}", flush=True)
    print(f"Saved: {path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
