# -*- coding: utf-8 -*-
"""One-click resumable pipeline: 60k pseudo-label -> self-train -> export model.

Progress:
  - Timestamped lines in runs/.../pipeline.log
  - tqdm bars during predict batches and LoRA epochs
  - Stage checkpoints in pipeline_state.json

Resume:
  - Re-run the same command after interrupt; completed stages are skipped.
  - Teacher/student weights saved per seed; pool predict saved per chunk (default 1000 imgs).

Example:
  python run_unlabeled_pipeline.py --unlabeled-dir D:/data/unlabeled_60k

  python run_unlabeled_pipeline.py --unlabeled-dir /data/unlabeled \\
    --out-dir runs/unlabeled_60k --rounds 1 --max-pseudo-total 5000 \\
    --predict-chunk-size 1000 --epochs 30 --input-size 518

Fresh start:
  python run_unlabeled_pipeline.py --unlabeled-dir ... --fresh

Re-run only export after training done:
  python run_unlabeled_pipeline.py --unlabeled-dir ... --from-stage export_model
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(VENDOR))

from lora_common import DEFAULT_MODEL, add_lora_train_args, resolve_eval_transform, train_config_from_args
from model_store_utils import apply_hf_offline_env, apply_project_cache_env, sync_timm_pretrained
from run_cv_baseline import DATA_ROOT
from run_pseudo_fusion_experiments import BLEND_W
from unlabeled_pipeline import STAGES, PipelineConfig, UnlabeledPipeline

import torch


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumable 60k unlabeled pseudo-label + train + export")
    ap.add_argument("--unlabeled-dir", type=Path, required=True, help="folder with unlabeled PNG (recursive)")
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "unlabeled_pipeline")
    ap.add_argument("--conf-threshold", type=float, default=0.70)
    ap.add_argument("--margin-threshold", type=float, default=0.12)
    ap.add_argument("--consensus-min", type=int, default=2)
    ap.add_argument("--per-class-cap", type=int, default=20)
    ap.add_argument("--max-pseudo-total", type=int, default=5000)
    ap.add_argument("--max-pseudo-weight", type=float, default=0.9)
    ap.add_argument("--adaptive-cap", action="store_true", default=True)
    ap.add_argument("--no-adaptive-cap", action="store_true")
    ap.add_argument("--no-frozen-in-pool", action="store_true")
    ap.add_argument("--rounds", type=int, default=1, help="student self-train rounds (1 recommended for 60k)")
    ap.add_argument("--blend-weight", type=float, default=BLEND_W)
    ap.add_argument("--teacher-seeds", type=str, default="42,43,44")
    ap.add_argument("--student-seeds", type=str, default="42,43,44")
    ap.add_argument("--weight-power", type=float, default=2.0)
    ap.add_argument("--no-soft-pseudo", action="store_true")
    ap.add_argument("--predict-batch-size", type=int, default=32)
    ap.add_argument("--predict-chunk-size", type=int, default=1000, help="images per resume checkpoint chunk")
    ap.add_argument("--fresh", action="store_true", help="delete pipeline_state.json and restart")
    ap.add_argument(
        "--from-stage",
        type=str,
        default=None,
        choices=list(STAGES),
        help="invalidate this stage and all later stages, then resume",
    )
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
    add_lora_train_args(ap)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--hf-offline", action="store_true", default=True)
    cli = ap.parse_args()

    if cli.no_adaptive_cap:
        cli.adaptive_cap = False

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
    state_path = cli.out_dir / "pipeline_state.json"

    if cli.from_stage and state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if cli.from_stage in STAGES:
            idx = STAGES.index(cli.from_stage)
            state["completed_stages"] = [s for s in state.get("completed_stages", []) if STAGES.index(s) < idx]
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            print(f"[from-stage] will re-run from {cli.from_stage}", flush=True)

    cfg = PipelineConfig(
        data_root=cli.data_root,
        unlabeled_dir=cli.unlabeled_dir,
        out_dir=cli.out_dir,
        model=cli.model,
        input_size=img_size or 518,
        epochs=cli.epochs,
        batch_size=cli.batch_size,
        predict_batch_size=cli.predict_batch_size,
        predict_chunk_size=cli.predict_chunk_size,
        conf_threshold=cli.conf_threshold,
        margin_threshold=cli.margin_threshold,
        consensus_min=cli.consensus_min,
        per_class_cap=cli.per_class_cap,
        max_pseudo_total=cli.max_pseudo_total,
        max_pseudo_weight=cli.max_pseudo_weight,
        adaptive_cap=cli.adaptive_cap,
        rounds=cli.rounds,
        blend_weight=cli.blend_weight,
        weight_power=cli.weight_power,
        soft_pseudo=not cli.no_soft_pseudo,
        teacher_seeds=teacher_seeds,
        student_seeds=student_seeds,
        include_frozen_in_pool=not cli.no_frozen_in_pool,
        train_cfg=train_cfg,
        device=device,
        eval_transform=eval_transform,
        args=cli,
    )

    print(
        f"\n{'=' * 60}\n"
        f"  Unlabeled pipeline\n"
        f"  unlabeled : {cli.unlabeled_dir}\n"
        f"  out_dir   : {cli.out_dir.resolve()}\n"
        f"  stages    : {' -> '.join(STAGES)}\n"
        f"  chunk     : {cli.predict_chunk_size} imgs/chunk (resume unit)\n"
        f"  log       : {(cli.out_dir / 'pipeline.log').resolve()}\n"
        f"{'=' * 60}\n",
        flush=True,
    )

    pipeline = UnlabeledPipeline(cfg, fresh=cli.fresh)
    summary = pipeline.run()
    print(json.dumps({k: summary[k] for k in summary if k != "round_logs"}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
