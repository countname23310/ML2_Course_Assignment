# -*- coding: utf-8 -*-
"""??????? 5-fold CV??? Phikon-v2????? + LR??

  cd "week 15"
  python run_medical_cv.py
  python run_medical_cv.py --model phikon --batch-size 16

??: ml2_env????????: $env:HF_ENDPOINT="https://hf-mirror.com"
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_JSON = ROOT / "medical_backbone_results.json"


def main() -> None:
    p = argparse.ArgumentParser(description="Week15 medical pathology backbone CV")
    p.add_argument("--model", default="phikon-v2", choices=["phikon", "phikon-v2"])
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--c", type=float, default=1.0)
    p.add_argument("--hf-offline", action="store_true")
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    args = p.parse_args()

    cmd = [
        sys.executable,
        str(ROOT / "run_cv_baseline.py"),
        "--mode",
        "feature",
        "--classifier",
        "lr",
        "--model",
        args.model,
        "--batch-size",
        str(args.batch_size),
        "--c",
        str(args.c),
        "--data-root",
        str(args.data_root),
        "--output-json",
        str(OUT_JSON),
    ]
    if args.hf_offline:
        cmd.append("--hf-offline")

    print("??:", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd, cwd=str(ROOT)))


if __name__ == "__main__":
    main()
