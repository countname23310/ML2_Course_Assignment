# -*- coding: utf-8 -*-
"""Run HP grid + aug grid + resolution sweep sequentially (overnight).

  python run_all_sweeps.py --hf-offline
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-offline", action="store_true")
    parser.add_argument("--skip-hp", action="store_true")
    parser.add_argument("--skip-aug", action="store_true")
    parser.add_argument("--skip-resolution", action="store_true")
    args = parser.parse_args()

    offline = ["--hf-offline"] if args.hf_offline else []
    steps = []
    if not args.skip_hp:
        steps.append([PY, str(ROOT / "run_lora_grid.py"), "--phase", "hp", *offline])
    if not args.skip_aug:
        steps.append([PY, str(ROOT / "run_lora_grid.py"), "--phase", "aug", *offline])
    if not args.skip_resolution:
        steps.append([PY, str(ROOT / "run_lora_resolution_sweep.py"), *offline])

    for i, cmd in enumerate(steps, 1):
        print(f"\n========== Sweep step {i}/{len(steps)}: {' '.join(cmd)} ==========", flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT)

    print("\nAll sweeps done. View curves:", flush=True)
    print(f"  tensorboard --logdir {ROOT / 'runs'}", flush=True)


if __name__ == "__main__":
    main()
