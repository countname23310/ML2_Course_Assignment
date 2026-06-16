# -*- coding: utf-8 -*-
"""Run high-priority experiments (HP best config base).

  1. Multi-seed repeats (5 seeds, 30ep + cosine)
  2. HP best + RandAugment
  3. HP best + weak class weights (Class_3/4 boost)
  4. HP best + TTA at eval

  python run_priority_experiments.py --hf-offline
  python run_priority_experiments.py --hf-offline --skip-repeats
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from model_store_utils import apply_project_cache_env

apply_project_cache_env()

ROOT = Path(__file__).resolve().parent
PY = sys.executable
RUN_CV = ROOT / "run_lora_cv.py"
RUN_REPEATS = ROOT / "run_lora_repeats.py"
OUT_DIR = ROOT / "priority_runs"
REPEATS_DIR = ROOT / "lora_repeat_runs" / "hp_best_v2"


def run_cv(
    tag: str,
    out_name: str,
    extra: list[str],
    hf_offline: bool,
    seed: int = 42,
) -> dict:
    out = OUT_DIR / out_name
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
        f"priority_{tag}",
        "--tb-root",
        str(ROOT / "runs" / "priority"),
        "--seed",
        str(seed),
        "--out",
        str(out),
        *extra,
    ]
    if hf_offline:
        cmd.append("--hf-offline")
    print(f"\n>>> CV: {tag}  extra={extra}", flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)
    payload = json.loads(out.read_text(encoding="utf-8"))
    return {
        "tag": tag,
        "out": out.name,
        "ba_mean": payload["lora"]["ba_mean"],
        "f1_mean": payload["lora"]["f1_mean"],
        "per_class_recall": payload.get("oof", {}).get("per_class_recall", {}),
        "extra": extra,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-offline", action="store_true")
    parser.add_argument("--skip-repeats", action="store_true")
    parser.add_argument("--skip-randaug", action="store_true")
    parser.add_argument("--skip-weak", action="store_true")
    parser.add_argument("--skip-tta", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []

    if not args.skip_repeats:
        REPEATS_DIR.mkdir(parents=True, exist_ok=True)
        cmd = [
            PY,
            str(RUN_REPEATS),
            "--seeds",
            "42,43,44,45,46",
            "--epochs",
            "30",
            "--out-dir",
            str(REPEATS_DIR),
        ]
        if args.hf_offline:
            cmd.append("--hf-offline")
        print("\n========== Step 1/4: multi-seed repeats (HP best) ==========", flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT)
        summary = json.loads((REPEATS_DIR / "lora_repeats_summary.json").read_text(encoding="utf-8"))
        results.append(
            {
                "tag": "multi_seed_repeats",
                "ba_mean": summary["ba_over_runs_mean"],
                "ba_std": summary["ba_over_runs_std"],
                "out": "lora_repeat_runs/hp_best_v2/lora_repeats_summary.json",
            }
        )

    if not args.skip_randaug:
        print("\n========== Step 2/4: HP best + RandAugment ==========", flush=True)
        results.append(
            run_cv("hp_randaug", "hp_best_randaug.json", ["--randaugment"], args.hf_offline)
        )

    if not args.skip_weak:
        print("\n========== Step 3/4: HP best + weak class weights ==========", flush=True)
        results.append(
            run_cv(
                "hp_weak_weights",
                "hp_best_weak_weights.json",
                ["--class-weights", "weak"],
                args.hf_offline,
            )
        )

    if not args.skip_tta:
        print("\n========== Step 4/4: HP best + TTA ==========", flush=True)
        results.append(
            run_cv("hp_tta", "hp_best_tta.json", ["--tta"], args.hf_offline)
        )

    summary_path = OUT_DIR / "priority_summary.json"
    payload = {
        "base_config": "best_config.json (r8_e30_cosine)",
        "runs": results,
        "best": max(results, key=lambda r: r.get("ba_mean", -1)) if results else None,
    }
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Priority experiments done ===", flush=True)
    for r in results:
        ba = r.get("ba_mean")
        std = r.get("ba_std")
        extra = f" +/- {std:.4f}" if std is not None else ""
        print(f"  {r['tag']}: BA={ba:.4f}{extra}", flush=True)
    print(f"Saved: {summary_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
