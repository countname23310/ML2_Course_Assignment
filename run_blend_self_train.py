# -*- coding: utf-8 -*-
"""Blend teacher + iterative pseudo self-train (v5).

Modes:
  1) Baseline (no external unlabeled): same as v4 on frozen50 pool
  2) Large unlabeled: --unlabeled-dir with consensus/margin/adaptive caps
  3) Export only: --export-pseudo-only (predict + filter, no student training)

Example (dev200, frozen50 only):
  python run_blend_self_train.py --full-dev-train --rounds 2 --input-size 518

Example (60k unlabeled, export pseudo labels first):
  python run_blend_self_train.py --unlabeled-dir /path/to/unlabeled \\
    --export-pseudo-only --conf-threshold 0.70 --margin-threshold 0.12 \\
    --consensus-min 2 --max-pseudo-total 8000 --out-dir runs/pseudo_export

Example (full pipeline with external data):
  python run_blend_self_train.py --unlabeled-dir /path/to/unlabeled \\
    --full-dev-train --rounds 1 --conf-threshold 0.70 --margin-threshold 0.12 \\
    --consensus-min 2 --adaptive-cap --max-pseudo-total 5000 \\
    --per-class-cap 20 --out-dir runs/blend_self_train_unlabeled
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from lora_common import DEFAULT_MODEL, add_lora_train_args, resolve_eval_transform, train_config_from_args
from model_store_utils import apply_hf_offline_env, apply_project_cache_env, sync_timm_pretrained
from run_cv_baseline import DATA_ROOT
from run_pseudo_fusion_experiments import BLEND_W, arm_b_dev_frozen_v4, arm_b_dev_frozen_v5

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "blend_self_train_v5")
    ap.add_argument("--unlabeled-dir", type=Path, default=None, help="external unlabeled PNG folder (recursive)")
    ap.add_argument("--no-frozen-in-pool", action="store_true", help="pseudo pool = unlabeled only (eval still frozen50)")
    ap.add_argument("--conf-threshold", type=float, default=None)
    ap.add_argument("--margin-threshold", type=float, default=None)
    ap.add_argument("--consensus-min", type=int, default=None, help="min agreeing teacher/student seeds (default 2 if unlabeled)")
    ap.add_argument("--per-class-cap", type=int, default=None)
    ap.add_argument("--max-pseudo-total", type=int, default=None)
    ap.add_argument("--max-pseudo-weight", type=float, default=0.9)
    ap.add_argument("--adaptive-cap", action="store_true", help="scale per-class cap by dev200 prior")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--blend-weight", type=float, default=BLEND_W)
    ap.add_argument("--teacher-seeds", type=str, default="42,43,44")
    ap.add_argument("--student-seeds", type=str, default="42,43,44")
    ap.add_argument("--weight-power", type=float, default=2.0)
    ap.add_argument("--no-soft-pseudo", action="store_true")
    ap.add_argument("--full-dev-train", action="store_true")
    ap.add_argument("--export-pseudo-only", action="store_true", help="teacher predict + filter only")
    ap.add_argument("--predict-batch-size", type=int, default=32)
    ap.add_argument("--use-v4", action="store_true", help="legacy v4 (frozen50 only, no v5 filters)")
    ap.add_argument("--force-teacher", action="store_true")
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
    add_lora_train_args(ap)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--hf-offline", action="store_true", default=True)
    cli = ap.parse_args()

    has_unlabeled = cli.unlabeled_dir is not None
    if cli.use_v4 and has_unlabeled:
        ap.error("--use-v4 cannot be combined with --unlabeled-dir; use v5 instead")

    if cli.conf_threshold is None:
        cli.conf_threshold = 0.70 if has_unlabeled else 0.65
    if cli.margin_threshold is None:
        cli.margin_threshold = 0.12 if has_unlabeled else 0.0
    if cli.consensus_min is None:
        cli.consensus_min = 2 if has_unlabeled else 1
    if cli.per_class_cap is None:
        cli.per_class_cap = 20 if has_unlabeled else 10
    if has_unlabeled and cli.max_pseudo_total is None and not cli.export_pseudo_only:
        cli.max_pseudo_total = 5000
    if has_unlabeled and not cli.adaptive_cap:
        cli.adaptive_cap = True

    apply_project_cache_env()
    apply_hf_offline_env(cli.hf_offline)
    sync_timm_pretrained(cli.model)

    device = torch.device(cli.device)
    train_cfg = train_config_from_args(cli)
    img_size = cli.input_size if getattr(cli, "input_size", 0) > 0 else None
    eval_transform, _ = resolve_eval_transform(cli.model, img_size)
    teacher_seeds = [int(s.strip()) for s in cli.teacher_seeds.split(",") if s.strip()]
    student_seeds = [int(s.strip()) for s in cli.student_seeds.split(",") if s.strip()]

    cli.out_dir.mkdir(parents=True, exist_ok=True)

    if cli.use_v4 or (not has_unlabeled and not cli.export_pseudo_only and cli.margin_threshold == 0.0 and cli.consensus_min == 1):
        if cli.full_dev_train and cli.out_dir == ROOT / "runs" / "blend_self_train_v5":
            cli.out_dir = ROOT / "runs" / "blend_self_train_dev200"
            cli.out_dir.mkdir(parents=True, exist_ok=True)
        result = arm_b_dev_frozen_v4(
            teacher_seeds=teacher_seeds,
            student_seeds=student_seeds,
            conf_threshold=cli.conf_threshold,
            rounds=cli.rounds,
            per_class_cap=cli.per_class_cap,
            blend_w=cli.blend_weight,
            weight_power=cli.weight_power,
            soft_pseudo=not cli.no_soft_pseudo,
            full_dev_train=cli.full_dev_train,
            device=device,
            train_cfg=train_cfg,
            args=cli,
            eval_transform=eval_transform,
            out_dir=cli.out_dir,
        )
        summary_name = "blend_self_train_summary.json"
    else:
        if has_unlabeled and cli.out_dir == ROOT / "runs" / "blend_self_train_v5":
            cli.out_dir = ROOT / "runs" / "blend_self_train_unlabeled"
            cli.out_dir.mkdir(parents=True, exist_ok=True)
        result = arm_b_dev_frozen_v5(
            teacher_seeds=teacher_seeds,
            student_seeds=student_seeds,
            conf_threshold=cli.conf_threshold,
            rounds=cli.rounds,
            per_class_cap=cli.per_class_cap,
            blend_w=cli.blend_weight,
            weight_power=cli.weight_power,
            soft_pseudo=not cli.no_soft_pseudo,
            full_dev_train=cli.full_dev_train,
            unlabeled_dir=cli.unlabeled_dir,
            include_frozen_in_pool=not cli.no_frozen_in_pool,
            margin_threshold=cli.margin_threshold,
            consensus_min=cli.consensus_min,
            adaptive_cap=cli.adaptive_cap,
            max_pseudo_total=cli.max_pseudo_total,
            max_pseudo_weight=cli.max_pseudo_weight,
            export_pseudo_only=cli.export_pseudo_only,
            predict_batch_size=cli.predict_batch_size,
            device=device,
            train_cfg=train_cfg,
            args=cli,
            eval_transform=eval_transform,
            out_dir=cli.out_dir,
        )
        summary_name = "pseudo_export_summary.json" if cli.export_pseudo_only else "blend_self_train_summary.json"

    out_json = cli.out_dir / summary_name
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if cli.export_pseudo_only:
        print(f"\n[ok] exported {result.get('n_pseudo_selected', 0)} pseudo labels -> {out_json.resolve()}", flush=True)
    else:
        print(
            f"\n[ok] best BA={result['best_frozen_ba_blend']:.4f} @round{result['best_round']} "
            f"final={result['final_frozen_ba_blend']:.4f} -> {out_json.resolve()}",
            flush=True,
        )


if __name__ == "__main__":
    main()
