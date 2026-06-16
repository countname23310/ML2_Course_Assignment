# -*- coding: utf-8 -*-
"""Fuse multi-seed end-to-end LoRA head val probabilities (strict CV).

  python cache_end2end_probs.py --seeds 42,43,44
  python run_end2end_seed_fusion.py --seeds 42,43,44
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

from cache_end2end_probs import prob_path
from run_strict_maha_fusion import fusion_majority_vote, fusion_prob_average

ROOT = Path(__file__).resolve().parent
PROB_DIR = ROOT / "runs" / "end2end_probs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--prob-dir", type=Path, default=PROB_DIR)
    ap.add_argument("--fusion", choices=["vote", "prob_avg", "both"], default="both")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "end2end_seed_fusion.json")
    cli = ap.parse_args()

    seeds = [int(s.strip()) for s in cli.seeds.split(",") if s.strip()]
    for fold in range(1, cli.folds + 1):
        for s in seeds:
            if not prob_path(fold, s, cli.prob_dir).is_file():
                raise FileNotFoundError(
                    f"Missing {prob_path(fold, s, cli.prob_dir)}. Run cache_end2end_probs.py first."
                )

    modes = ["vote", "prob_avg"] if cli.fusion == "both" else [cli.fusion]
    results = []
    for fusion in modes:
        ba_list, f1_list = [], []
        for fold in range(1, cli.folds + 1):
            probs, preds, y_val = [], [], None
            for s in seeds:
                d = np.load(prob_path(fold, s, cli.prob_dir))
                if y_val is None:
                    y_val = d["y_val"]
                probs.append(d["val_proba"])
                preds.append(d["val_proba"].argmax(axis=1))
            if fusion == "prob_avg":
                fused = fusion_prob_average(probs)
            else:
                fused = fusion_majority_vote(preds)
            ba_list.append(float(balanced_accuracy_score(y_val, fused)))
            f1_list.append(float(f1_score(y_val, fused, average="macro")))
            print(f"  fold {fold} {fusion} BA={ba_list[-1]:.4f}", flush=True)
        results.append(
            {
                "arm": f"end2end_{fusion}",
                "seeds": seeds,
                "fusion": fusion,
                "prob_dir": str(cli.prob_dir),
                "ba_mean": float(np.mean(ba_list)),
                "ba_std": float(np.std(ba_list)),
                "f1_mean": float(np.mean(f1_list)),
                "per_fold_ba": ba_list,
            }
        )
        print(f"end2end {fusion} BA={results[-1]['ba_mean']:.4f}", flush=True)

    payload = {
        "experiment": "end2end_seed_fusion",
        "protocol": "per-fold end2end LN head, fixed cv_seed=42, multi-seed fusion",
        "results": results,
        "best": max(results, key=lambda r: r["ba_mean"]),
    }
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    cli.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ok] -> {cli.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
