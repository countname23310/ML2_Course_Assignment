# -*- coding: utf-8 -*-
"""Resumable 60k unlabeled pseudo-label + self-train + model export pipeline."""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent
_VENDOR = _ROOT / "vendor"
for _p in (_ROOT, _VENDOR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from lora_common import (
    LoRAClassifier,
    build_lora_backbone,
    compute_class_weights,
    extract_features_loader,
    make_lora_collate,
    make_selftrain_collate,
    train_lora_selftrain_fold,
)
from make_splits import load_split, make_split
from run_cv_baseline import CLASS_NAMES, CellFewShotDataset
from run_pseudo_fusion_experiments import (
    BLEND_W,
    _build_selftrain_arrays,
    _build_pseudo_pool,
    _class_caps_adaptive,
    _ensemble_blend_on_loader,
    _export_pseudo_json,
    _glob_image_paths,
    _merge_pseudo_soft,
    _model_blend_proba,
    _norm_path,
    _path_loader,
    _predict_proba,
    _select_pseudo_advanced,
    _train_dev_model,
)
from week15_data import PathLabelDataset, SelfTrainPathDataset

STAGES = (
    "scan",
    "split",
    "teacher",
    "predict_teacher",
    "filter_pseudo",
    "train_student",
    "export_model",
)


@dataclass
class PipelineConfig:
    data_root: Path
    unlabeled_dir: Path
    out_dir: Path
    model: str
    input_size: int
    epochs: int
    batch_size: int
    predict_batch_size: int
    predict_chunk_size: int
    conf_threshold: float
    margin_threshold: float
    consensus_min: int
    per_class_cap: int
    max_pseudo_total: int
    max_pseudo_weight: float
    adaptive_cap: bool
    rounds: int
    blend_weight: float
    weight_power: float
    soft_pseudo: bool
    teacher_seeds: list[int]
    student_seeds: list[int]
    include_frozen_in_pool: bool
    train_cfg: Any
    device: torch.device
    eval_transform: Any
    args: Any


class ProgressLogger:
    def __init__(self, out_dir: Path) -> None:
        self.log_path = out_dir / "pipeline.log"
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def _ts(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    def log(self, msg: str, *, bar: bool = True) -> None:
        line = f"[{self._ts()}] {msg}"
        if bar:
            print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def stage(self, stage: str, msg: str) -> None:
        self.log(f"=== STAGE {stage.upper()} === {msg}")

    def progress(self, label: str, current: int, total: int, extra: str = "") -> None:
        pct = 100.0 * current / max(total, 1)
        suffix = f" | {extra}" if extra else ""
        self.log(f"[{label}] {current}/{total} ({pct:.1f}%){suffix}")


class PipelineState:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, Any] = {
            "version": 1,
            "completed_stages": [],
            "teacher_seeds_done": [],
            "predict_teacher_chunks_done": 0,
            "predict_teacher_total_chunks": 0,
            "student_done": [],
            "best_round": -1,
            "best_ba": -1.0,
            "config_snapshot": {},
        }
        if path.is_file():
            self.data.update(json.loads(path.read_text(encoding="utf-8")))

    def save(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")

    def complete_stage(self, stage: str) -> None:
        if stage not in self.data["completed_stages"]:
            self.data["completed_stages"].append(stage)
        self.save()

    def stage_done(self, stage: str) -> bool:
        return stage in self.data["completed_stages"]

    def student_key_done(self, rnd: int, seed: int) -> bool:
        key = f"r{rnd}_s{seed}"
        return key in self.data["student_done"]

    def mark_student_done(self, rnd: int, seed: int) -> None:
        key = f"r{rnd}_s{seed}"
        if key not in self.data["student_done"]:
            self.data["student_done"].append(key)
        self.save()


@torch.no_grad()
def _predict_proba_progress(
    model: LoRAClassifier,
    loader: DataLoader,
    device: torch.device,
    desc: str,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, confs = [], []
    for images, _ in tqdm(loader, desc=desc, leave=False, unit="batch"):
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p = F.softmax(model(images).float(), dim=-1)
        c, _ = p.max(dim=-1)
        probs.append(p.cpu().numpy())
        confs.append(c.cpu().numpy())
    return np.concatenate(probs), np.concatenate(confs)


@torch.no_grad()
def _model_blend_proba_progress(
    model: LoRAClassifier,
    support_loader: DataLoader,
    query_loader: DataLoader,
    device: torch.device,
    blend_w: float,
    desc: str,
) -> np.ndarray:
    x_sup, y_sup = extract_features_loader(model, support_loader, device)
    x_q, _ = extract_features_loader(model, query_loader, device)
    lr = LogisticRegression(max_iter=2000, C=1.0)
    lr.fit(x_sup, y_sup)
    lin_q = lr.predict_proba(x_q)
    e2e_q, _ = _predict_proba_progress(model, query_loader, device, desc=f"{desc}/e2e")
    return blend_w * lin_q + (1.0 - blend_w) * e2e_q


@torch.no_grad()
def _ensemble_blend_on_paths_chunk(
    model_states: dict[int, dict],
    seeds: list[int],
    support_loader: DataLoader,
    pool_paths: list[str],
    device: torch.device,
    blend_w: float,
    cfg: PipelineConfig,
    collate_ev,
    desc: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    blend_chunks: list[np.ndarray] = []
    e2e_chunks: list[np.ndarray] = []
    pred_chunks: list[np.ndarray] = []
    loader = _path_loader(pool_paths, cfg.predict_batch_size, collate_ev, pin_memory=device.type == "cuda")
    for seed in seeds:
        bb = build_lora_backbone(
            cfg.model, cfg.train_cfg.rank, cfg.train_cfg.lora_alpha, cfg.train_cfg.lora_dropout,
            list(cfg.train_cfg.target_modules), cfg.input_size or None,
        ).to(device)
        model = LoRAClassifier(bb, len(CLASS_NAMES), head_dropout=cfg.train_cfg.head_dropout).to(device)
        model.load_state_dict(model_states[seed])
        model.eval()
        blend_p = _model_blend_proba_progress(
            model, support_loader, loader, device, blend_w, desc=f"{desc}/s{seed}",
        )
        e2e_p, _ = _predict_proba_progress(model, loader, device, desc=f"{desc}/s{seed}/e2e")
        blend_chunks.append(blend_p)
        e2e_chunks.append(e2e_p)
        pred_chunks.append(blend_p.argmax(1))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return np.mean(blend_chunks, axis=0), np.mean(e2e_chunks, axis=0), np.stack(pred_chunks, axis=1)


def predict_pool_resumable(
    *,
    model_states: dict[int, dict],
    seeds: list[int],
    pool_paths: list[str],
    support_loader: DataLoader,
    chunks_dir: Path,
    cfg: PipelineConfig,
    collate_ev,
    prog: ProgressLogger,
    stage_tag: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    chunks_dir.mkdir(parents=True, exist_ok=True)
    n = len(pool_paths)
    chunk_size = cfg.predict_chunk_size
    n_chunks = (n + chunk_size - 1) // chunk_size

    for ci in range(n_chunks):
        chunk_path = chunks_dir / f"chunk_{ci:04d}.npz"
        if chunk_path.is_file():
            continue
        start = ci * chunk_size
        end = min(start + chunk_size, n)
        paths_chunk = pool_paths[start:end]
        prog.progress(
            f"{stage_tag} predict",
            ci + 1,
            n_chunks,
            extra=f"images {start}-{end - 1} ({len(paths_chunk)} imgs)",
        )
        blend, e2e, consensus = _ensemble_blend_on_paths_chunk(
            model_states, seeds, support_loader, paths_chunk, cfg.device, cfg.blend_weight,
            cfg, collate_ev, desc=f"{stage_tag}/chunk{ci}",
        )
        np.savez(
            chunk_path,
            blend=blend,
            e2e=e2e,
            consensus=consensus,
            start=start,
            end=end,
        )

    prog.log(f"Merging {n_chunks} prediction chunks ...")
    blend_all = np.zeros((n, len(CLASS_NAMES)), dtype=np.float32)
    e2e_all = np.zeros((n, len(CLASS_NAMES)), dtype=np.float32)
    consensus_all = np.zeros((n, len(seeds)), dtype=np.int64)
    for ci in range(n_chunks):
        chunk_path = chunks_dir / f"chunk_{ci:04d}.npz"
        d = np.load(chunk_path)
        start, end = int(d["start"]), int(d["end"])
        blend_all[start:end] = d["blend"]
        e2e_all[start:end] = d["e2e"]
        consensus_all[start:end] = d["consensus"]
    return blend_all, e2e_all, consensus_all


def export_model_bundle(
    *,
    out_dir: Path,
    student_states: dict[int, dict],
    best_round: int,
    best_ba: float,
    cfg: PipelineConfig,
    pseudo_paths: list[str],
    pseudo_labels: list[int],
    round_logs: list[dict],
    prog: ProgressLogger,
) -> Path:
    export_dir = out_dir / "model_export"
    export_dir.mkdir(parents=True, exist_ok=True)
    for seed, sd in student_states.items():
        torch.save(
            {
                "state_dict": sd,
                "seed": seed,
                "round": best_round,
                "model": cfg.model,
                "input_size": cfg.input_size,
                "blend_weight": cfg.blend_weight,
                "class_names": CLASS_NAMES,
            },
            export_dir / f"student_seed{seed}_round{best_round}.pt",
        )

    manifest = {
        "model": cfg.model,
        "input_size": cfg.input_size,
        "blend_weight": cfg.blend_weight,
        "class_names": CLASS_NAMES,
        "best_round": best_round,
        "best_frozen_ba_blend": best_ba,
        "student_seeds": cfg.student_seeds,
        "n_pseudo": len(pseudo_paths),
        "round_logs": round_logs,
        "inference_note": (
            "Load all student_seed*.pt, average blend probs (LR on dev200 + end2end), argmax."
        ),
        "pseudo_paths": pseudo_paths,
        "pseudo_labels": pseudo_labels,
    }
    (export_dir / "model_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    prog.log(f"Model export -> {export_dir.resolve()}")
    return export_dir


class UnlabeledPipeline:
    def __init__(self, cfg: PipelineConfig, *, fresh: bool = False) -> None:
        self.cfg = cfg
        self.out_dir = cfg.out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prog = ProgressLogger(self.out_dir)
        state_path = self.out_dir / "pipeline_state.json"
        if fresh and state_path.is_file():
            state_path.unlink()
        self.state = PipelineState(state_path)
        self.state.data["config_snapshot"] = {
            "unlabeled_dir": str(cfg.unlabeled_dir),
            "n_rounds": cfg.rounds,
            "max_pseudo_total": cfg.max_pseudo_total,
        }
        self.state.save()

        self.pool_paths: list[str] = []
        self.unlabeled_paths: list[str] = []
        self.dev_paths: list[str] = []
        self.dev_labels: np.ndarray | None = None
        self.frozen_paths: list[str] = []
        self.frozen_labels: np.ndarray | None = None
        self.class_caps: dict[int, int] = {}
        self.teacher_states: dict[int, dict] = {}
        self.teacher_frozen_ba = 0.0
        self.teacher_prob_pool: np.ndarray | None = None
        self.teacher_e2e_pool: np.ndarray | None = None
        self.teacher_consensus: np.ndarray | None = None
        self.pseudo_paths: list[str] = []
        self.pseudo_labels: list[int] = []
        self.pseudo_soft: dict[str, np.ndarray] = {}
        self.pseudo_weights: dict[str, float] = {}
        self.student_states: dict[int, dict] = {}
        self.round_logs: list[dict] = []
        self.best_ba = -1.0
        self.best_round = -1

    def _should_run(self, stage: str) -> bool:
        return not self.state.stage_done(stage)

    def run(self) -> dict:
        t0 = time.time()
        self.prog.stage("start", f"output={self.out_dir.resolve()}")

        if self._should_run("scan"):
            self._stage_scan()
            self.state.complete_stage("scan")
        else:
            self._load_scan()

        if self._should_run("split"):
            self._stage_split()
            self.state.complete_stage("split")
        self._load_split()

        if self._should_run("teacher"):
            self._stage_teacher()
            self.state.complete_stage("teacher")
        else:
            self._load_teacher_states()

        if self._should_run("predict_teacher"):
            self._stage_predict_teacher()
            self.state.complete_stage("predict_teacher")
        else:
            self._load_teacher_predictions()

        if self._should_run("filter_pseudo"):
            self._stage_filter_pseudo()
            self.state.complete_stage("filter_pseudo")
        else:
            self._load_pseudo_selection()

        if self._should_run("train_student"):
            self._stage_train_student()
            self.state.complete_stage("train_student")
        else:
            self._load_student_summary()

        if self._should_run("export_model"):
            self._stage_export_model()
            self.state.complete_stage("export_model")

        elapsed_h = (time.time() - t0) / 3600.0
        summary = {
            "pipeline": "unlabeled_60k_resumable",
            "out_dir": str(self.out_dir.resolve()),
            "n_pool": len(self.pool_paths),
            "n_unlabeled": len(self.unlabeled_paths),
            "n_pseudo": len(self.pseudo_paths),
            "best_round": self.best_round,
            "best_frozen_ba_blend": self.best_ba,
            "round_logs": self.round_logs,
            "model_export": str((self.out_dir / "model_export").resolve()),
            "elapsed_hours": round(elapsed_h, 2),
        }
        out_json = self.out_dir / "pipeline_summary.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        self.prog.log(
            f"DONE best BA={self.best_ba:.4f} @round{self.best_round} "
            f"elapsed={elapsed_h:.2f}h -> {out_json.resolve()}"
        )
        return summary

    def _stage_scan(self) -> None:
        self.prog.stage("scan", f"scanning {self.cfg.unlabeled_dir}")
        self.unlabeled_paths = _glob_image_paths(self.cfg.unlabeled_dir)
        manifest = {
            "unlabeled_dir": str(self.cfg.unlabeled_dir),
            "n_unlabeled": len(self.unlabeled_paths),
            "paths": self.unlabeled_paths,
        }
        (self.out_dir / "unlabeled_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
        )
        self.prog.log(f"Found {len(self.unlabeled_paths)} unlabeled PNG files")

    def _load_scan(self) -> None:
        manifest_path = self.out_dir / "unlabeled_manifest.json"
        if not manifest_path.is_file():
            self._stage_scan()
            return
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.unlabeled_paths = manifest["paths"]
        self.prog.log(f"[resume] unlabeled manifest n={len(self.unlabeled_paths)}")

    def _stage_split(self) -> None:
        self.prog.stage("split", "create dev200/frozen50 split")
        split_path = self.out_dir / "split_seed42.json"
        if not split_path.is_file():
            make_split(self.cfg.data_root, self.out_dir, seed=42)

    def _load_split(self) -> None:
        split = load_split(self.out_dir / "split_seed42.json")
        self.dev_paths = split["dev"]["paths"]
        self.dev_labels = np.asarray(split["dev"]["labels"], dtype=np.int64)
        self.frozen_paths = split["frozen_test"]["paths"]
        self.frozen_labels = np.asarray(split["frozen_test"]["labels"], dtype=np.int64)
        self.pool_paths = _build_pseudo_pool(
            self.frozen_paths,
            self.unlabeled_paths,
            include_frozen=self.cfg.include_frozen_in_pool,
        )
        self.class_caps = (
            _class_caps_adaptive(self.cfg.per_class_cap, self.dev_labels)
            if self.cfg.adaptive_cap
            else {c: self.cfg.per_class_cap for c in range(len(CLASS_NAMES))}
        )
        self.prog.log(
            f"Split loaded: dev={len(self.dev_paths)} frozen={len(self.frozen_paths)} "
            f"pool={len(self.pool_paths)} caps={self.class_caps}"
        )

    def _teacher_dir(self) -> Path:
        d = self.out_dir / "checkpoints" / "teacher"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _stage_teacher(self) -> None:
        self.prog.stage("teacher", f"train {len(self.cfg.teacher_seeds)} seeds on dev200")
        dataset = CellFewShotDataset(self.cfg.data_root)
        path_to_idx = {str(dataset.samples[i][0]): i for i in range(len(dataset))}
        base_tr_idx = [path_to_idx[p] for p in self.dev_paths]
        collate_tr = make_lora_collate(self.cfg.eval_transform, self.cfg.train_cfg, train=True)
        collate_ev = make_lora_collate(self.cfg.eval_transform, self.cfg.train_cfg, train=False)
        f_idx = sorted(
            [i for i, (p, _) in enumerate(dataset.samples) if str(p) in set(self.frozen_paths)],
            key=lambda i: self.frozen_paths.index(str(dataset.samples[i][0])),
        )
        frozen_loader = DataLoader(
            Subset(dataset, f_idx), batch_size=self.cfg.predict_batch_size, shuffle=False, collate_fn=collate_ev,
        )
        dev_support_loader = DataLoader(
            PathLabelDataset(self.dev_paths, self.dev_labels),
            batch_size=self.cfg.train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
        )
        frozen_labels = np.asarray([dataset.samples[i][1] for i in f_idx], dtype=np.int64)

        self.teacher_states = {}
        blend_eval: list[np.ndarray] = []
        for si, seed in enumerate(self.cfg.teacher_seeds):
            ckpt = self._teacher_dir() / f"seed_{seed}.pt"
            if ckpt.is_file():
                self.prog.log(f"[resume] teacher seed={seed} from {ckpt.name}")
                payload = torch.load(ckpt, map_location="cpu", weights_only=False)
                self.teacher_states[seed] = payload["state_dict"]
            else:
                self.prog.progress("teacher train", si + 1, len(self.cfg.teacher_seeds), extra=f"seed={seed}")
                model = _train_dev_model(
                    seed, dataset, base_tr_idx, [], self.cfg.device, self.cfg.train_cfg,
                    self.cfg.args, self.cfg.eval_transform, collate_tr, collate_ev,
                )
                self.teacher_states[seed] = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                torch.save({"seed": seed, "state_dict": self.teacher_states[seed]}, ckpt)
                del model
                if self.cfg.device.type == "cuda":
                    torch.cuda.empty_cache()

            bb = build_lora_backbone(
                self.cfg.model, self.cfg.train_cfg.rank, self.cfg.train_cfg.lora_alpha,
                self.cfg.train_cfg.lora_dropout, list(self.cfg.train_cfg.target_modules),
                self.cfg.input_size or None,
            ).to(self.cfg.device)
            model = LoRAClassifier(
                bb, len(CLASS_NAMES), head_dropout=self.cfg.train_cfg.head_dropout,
            ).to(self.cfg.device)
            model.load_state_dict(self.teacher_states[seed])
            model.eval()
            blend_eval.append(
                _model_blend_proba(model, dev_support_loader, frozen_loader, self.cfg.device, self.cfg.blend_weight)
            )
            del model
            if self.cfg.device.type == "cuda":
                torch.cuda.empty_cache()

        teacher_prob = np.mean(blend_eval, axis=0)
        self.teacher_frozen_ba = float(balanced_accuracy_score(frozen_labels, teacher_prob.argmax(1)))
        meta = {
            "seeds": self.cfg.teacher_seeds,
            "blend_weight": self.cfg.blend_weight,
            "frozen_ba": self.teacher_frozen_ba,
        }
        (self.out_dir / "teacher_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self.prog.log(f"Teacher frozen BA={self.teacher_frozen_ba:.4f}")

    def _load_teacher_states(self) -> None:
        self.teacher_states = {}
        for seed in self.cfg.teacher_seeds:
            ckpt = self._teacher_dir() / f"seed_{seed}.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(f"Missing teacher checkpoint: {ckpt}")
            payload = torch.load(ckpt, map_location="cpu", weights_only=False)
            self.teacher_states[seed] = payload["state_dict"]
        meta_path = self.out_dir / "teacher_meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.teacher_frozen_ba = float(meta.get("frozen_ba", 0.0))
        self.prog.log(f"[resume] loaded {len(self.teacher_states)} teacher checkpoints")

    def _stage_predict_teacher(self) -> None:
        self.prog.stage("predict_teacher", f"predict pool n={len(self.pool_paths)}")
        collate_ev = make_lora_collate(self.cfg.eval_transform, self.cfg.train_cfg, train=False)
        dev_support_loader = DataLoader(
            PathLabelDataset(self.dev_paths, self.dev_labels),
            batch_size=self.cfg.train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
        )
        chunks_dir = self.out_dir / "predict_teacher"
        blend, e2e, consensus = predict_pool_resumable(
            model_states=self.teacher_states,
            seeds=self.cfg.teacher_seeds,
            pool_paths=self.pool_paths,
            support_loader=dev_support_loader,
            chunks_dir=chunks_dir,
            cfg=self.cfg,
            collate_ev=collate_ev,
            prog=self.prog,
            stage_tag="teacher",
        )
        cache_path = self.out_dir / "teacher_pool_predictions.npz"
        np.savez(cache_path, blend=blend, e2e=e2e, consensus=consensus, frozen_ba=self.teacher_frozen_ba)
        self.teacher_prob_pool, self.teacher_e2e_pool, self.teacher_consensus = blend, e2e, consensus
        self.prog.log(f"Teacher pool predictions saved -> {cache_path.name}")

    def _load_teacher_predictions(self) -> None:
        cache_path = self.out_dir / "teacher_pool_predictions.npz"
        if not cache_path.is_file():
            self._stage_predict_teacher()
            return
        d = np.load(cache_path)
        self.teacher_prob_pool = d["blend"]
        self.teacher_e2e_pool = d["e2e"]
        self.teacher_consensus = d["consensus"]
        self.teacher_frozen_ba = float(d.get("frozen_ba", 0.0))
        self.prog.log(f"[resume] loaded teacher pool predictions n={len(self.teacher_prob_pool)}")

    def _stage_filter_pseudo(self) -> None:
        self.prog.stage("filter_pseudo", "select pseudo labels from teacher predictions")
        assert self.teacher_prob_pool is not None
        chosen, per_class, new_soft, new_w = _select_pseudo_advanced(
            self.pool_paths, self.teacher_prob_pool, self.teacher_e2e_pool,
            conf_threshold=self.cfg.conf_threshold,
            margin_threshold=self.cfg.margin_threshold,
            class_caps=self.class_caps,
            weight_power=self.cfg.weight_power,
            consensus_preds=self.teacher_consensus,
            consensus_min=self.cfg.consensus_min,
            max_total=self.cfg.max_pseudo_total,
            max_weight=self.cfg.max_pseudo_weight,
        )
        self.pseudo_paths, self.pseudo_labels, self.pseudo_soft, self.pseudo_weights = _merge_pseudo_soft(
            [], [], {}, {},
            [self.pool_paths[i] for i in chosen],
            [int(self.teacher_prob_pool[i].argmax()) for i in chosen],
            new_soft, new_w,
        )
        _export_pseudo_json(
            self.out_dir / "pseudo_labels_round0_teacher.json",
            round_idx=0,
            pool_paths=self.pool_paths,
            chosen=chosen,
            blend_prob=self.teacher_prob_pool,
            e2e_prob=self.teacher_e2e_pool,
            source="teacher",
        )
        selection = {
            "n_selected": len(chosen),
            "per_class": {f"Class_{c}": per_class[c] for c in per_class},
            "pseudo_paths": self.pseudo_paths,
            "pseudo_labels": self.pseudo_labels,
        }
        (self.out_dir / "pseudo_selection.json").write_text(
            json.dumps(selection, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self.prog.log(f"Selected {len(chosen)} pseudo labels per_class={per_class}")

    def _load_pseudo_selection(self) -> None:
        sel_path = self.out_dir / "pseudo_selection.json"
        if not sel_path.is_file():
            self._stage_filter_pseudo()
            return
        sel = json.loads(sel_path.read_text(encoding="utf-8"))
        self.pseudo_paths = sel["pseudo_paths"]
        self.pseudo_labels = sel["pseudo_labels"]
        self.pseudo_soft = {}
        self.pseudo_weights = {}
        if self.teacher_prob_pool is None:
            self._load_teacher_predictions()
        assert self.teacher_prob_pool is not None and self.teacher_e2e_pool is not None
        path_to_idx = {_norm_path(p): i for i, p in enumerate(self.pool_paths)}
        for p in self.pseudo_paths:
            idx = path_to_idx[_norm_path(p)]
            self.pseudo_soft[p] = self.teacher_prob_pool[idx].astype(np.float32)
            self.pseudo_weights[p] = min(
                self.cfg.max_pseudo_weight,
                float(self.teacher_e2e_pool[idx].max() ** self.cfg.weight_power),
            )
        self.prog.log(f"[resume] pseudo selection n={len(self.pseudo_paths)}")

    def _student_ckpt(self, rnd: int, seed: int) -> Path:
        d = self.out_dir / "checkpoints" / "student"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"round{rnd}_seed{seed}.pt"

    def _stage_train_student(self) -> None:
        self.prog.stage("train_student", f"rounds={self.cfg.rounds}")
        collate_ev = make_lora_collate(self.cfg.eval_transform, self.cfg.train_cfg, train=False)
        collate_st = make_selftrain_collate(self.cfg.eval_transform, self.cfg.train_cfg, train=True)
        pin = self.cfg.device.type == "cuda"

        dataset = CellFewShotDataset(self.cfg.data_root)
        f_idx = sorted(
            [i for i, (p, _) in enumerate(dataset.samples) if str(p) in set(self.frozen_paths)],
            key=lambda i: self.frozen_paths.index(str(dataset.samples[i][0])),
        )
        frozen_loader = DataLoader(
            Subset(dataset, f_idx), batch_size=self.cfg.predict_batch_size, shuffle=False, collate_fn=collate_ev,
        )
        dev_support_loader = DataLoader(
            PathLabelDataset(self.dev_paths, self.dev_labels),
            batch_size=self.cfg.train_cfg.batch_size, shuffle=False, collate_fn=collate_ev,
        )
        base_tr_paths = list(self.dev_paths)
        base_tr_labels = self.dev_labels.copy()
        val_loader = None

        round_summary_path = self.out_dir / "student_round_logs.json"
        if round_summary_path.is_file():
            self.round_logs = json.loads(round_summary_path.read_text(encoding="utf-8"))
            if self.round_logs:
                self.best_ba = max(r["frozen_ba_blend"] for r in self.round_logs)
                self.best_round = max(self.round_logs, key=lambda r: r["frozen_ba_blend"])["round"]

        for rnd in range(self.cfg.rounds + 1):
            round_ckpt = self.out_dir / "checkpoints" / f"round_{rnd}_complete.json"
            if round_ckpt.is_file():
                self.prog.log(f"[resume] skip completed student round {rnd}")
                payload = json.loads(round_ckpt.read_text(encoding="utf-8"))
                for s in self.cfg.student_seeds:
                    ck = self._student_ckpt(rnd, s)
                    if ck.is_file():
                        self.student_states[s] = torch.load(ck, map_location="cpu", weights_only=False)["state_dict"]
                continue

            st_paths, st_labels, st_weights, st_soft, st_is_pseudo = _build_selftrain_arrays(
                base_tr_paths, base_tr_labels,
                self.pseudo_paths, self.pseudo_labels, self.pseudo_soft, self.pseudo_weights,
            )
            self.prog.log(
                f"Student round {rnd}/{self.cfg.rounds}: train={len(st_paths)} pseudo={len(self.pseudo_paths)}"
            )

            blend_probs: list[np.ndarray] = []
            e2e_probs: list[np.ndarray] = []
            for si, s in enumerate(self.cfg.student_seeds):
                ckpt = self._student_ckpt(rnd, s)
                if ckpt.is_file() and self.state.student_key_done(rnd, s):
                    self.prog.log(f"  [resume] student r{rnd} seed={s}")
                    self.student_states[s] = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
                else:
                    self.prog.progress(
                        f"student r{rnd} train", si + 1, len(self.cfg.student_seeds), extra=f"seed={s}",
                    )
                    torch.manual_seed(s + rnd * 100)
                    np.random.seed(s + rnd * 100)
                    bb = build_lora_backbone(
                        self.cfg.model, self.cfg.train_cfg.rank, self.cfg.train_cfg.lora_alpha,
                        self.cfg.train_cfg.lora_dropout, list(self.cfg.train_cfg.target_modules),
                        self.cfg.input_size or None,
                    ).to(self.cfg.device)
                    model = LoRAClassifier(
                        bb, len(CLASS_NAMES), head_dropout=self.cfg.train_cfg.head_dropout,
                    ).to(self.cfg.device)
                    if s in self.student_states:
                        model.load_state_dict(self.student_states[s])
                    elif rnd == 0 and s in self.teacher_states:
                        model.load_state_dict(self.teacher_states[s])

                    train_loader = DataLoader(
                        SelfTrainPathDataset(
                            st_paths, st_labels, weights=st_weights, soft_probs=st_soft, is_pseudo=st_is_pseudo,
                        ),
                        batch_size=self.cfg.train_cfg.batch_size, shuffle=True,
                        num_workers=0, collate_fn=collate_st, pin_memory=pin,
                    )
                    fold_cfg = replace(
                        self.cfg.train_cfg,
                        class_weights=compute_class_weights(
                            st_labels, len(CLASS_NAMES), self.cfg.args.class_weights, self.cfg.device,
                        ),
                    )
                    model = train_lora_selftrain_fold(
                        model, train_loader, val_loader, self.cfg.device, fold_cfg,
                        soft_pseudo=self.cfg.soft_pseudo, log_dir=None,
                    )
                    self.student_states[s] = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    torch.save({"round": rnd, "seed": s, "state_dict": self.student_states[s]}, ckpt)
                    self.state.mark_student_done(rnd, s)
                    del model
                    if self.cfg.device.type == "cuda":
                        torch.cuda.empty_cache()

                bb = build_lora_backbone(
                    self.cfg.model, self.cfg.train_cfg.rank, self.cfg.train_cfg.lora_alpha,
                    self.cfg.train_cfg.lora_dropout, list(self.cfg.train_cfg.target_modules),
                    self.cfg.input_size or None,
                ).to(self.cfg.device)
                model = LoRAClassifier(
                    bb, len(CLASS_NAMES), head_dropout=self.cfg.train_cfg.head_dropout,
                ).to(self.cfg.device)
                model.load_state_dict(self.student_states[s])
                model.eval()
                blend_probs.append(
                    _model_blend_proba(model, dev_support_loader, frozen_loader, self.cfg.device, self.cfg.blend_weight)
                )
                e2e_p, _ = _predict_proba(model, frozen_loader, self.cfg.device)
                e2e_probs.append(e2e_p)
                del model
                if self.cfg.device.type == "cuda":
                    torch.cuda.empty_cache()

            student_prob_eval = np.mean(blend_probs, axis=0)
            student_e2e_eval = np.mean(e2e_probs, axis=0)
            pred = student_prob_eval.argmax(1)
            ba = float(balanced_accuracy_score(self.frozen_labels, pred))
            f1 = float(f1_score(self.frozen_labels, pred, average="macro"))
            e2e_ba = float(balanced_accuracy_score(self.frozen_labels, student_e2e_eval.argmax(1)))

            if ba > self.best_ba:
                self.best_ba = ba
                self.best_round = rnd

            pseudo_stats: dict = {}
            if rnd < self.cfg.rounds:
                chunks_dir = self.out_dir / f"predict_student_round{rnd + 1}"
                student_prob_pool, student_e2e_pool, student_consensus = predict_pool_resumable(
                    model_states=self.student_states,
                    seeds=self.cfg.student_seeds,
                    pool_paths=self.pool_paths,
                    support_loader=dev_support_loader,
                    chunks_dir=chunks_dir,
                    cfg=self.cfg,
                    collate_ev=collate_ev,
                    prog=self.prog,
                    stage_tag=f"student_r{rnd + 1}",
                )
                n_before = len(self.pseudo_paths)
                chosen, per_class, new_soft, new_w = _select_pseudo_advanced(
                    self.pool_paths, student_prob_pool, student_e2e_pool,
                    conf_threshold=self.cfg.conf_threshold,
                    margin_threshold=self.cfg.margin_threshold,
                    class_caps=self.class_caps,
                    weight_power=self.cfg.weight_power,
                    consensus_preds=student_consensus,
                    consensus_min=self.cfg.consensus_min,
                    max_total=self.cfg.max_pseudo_total,
                    max_weight=self.cfg.max_pseudo_weight,
                )
                self.pseudo_paths, self.pseudo_labels, self.pseudo_soft, self.pseudo_weights = _merge_pseudo_soft(
                    self.pseudo_paths, self.pseudo_labels, self.pseudo_soft, self.pseudo_weights,
                    [self.pool_paths[i] for i in chosen],
                    [int(student_prob_pool[i].argmax()) for i in chosen],
                    new_soft, new_w,
                )
                _export_pseudo_json(
                    self.out_dir / f"pseudo_labels_round{rnd + 1}_student.json",
                    round_idx=rnd + 1,
                    pool_paths=self.pool_paths,
                    chosen=chosen,
                    blend_prob=student_prob_pool,
                    e2e_prob=student_e2e_pool,
                    source="student",
                )
                pseudo_stats = {
                    "n_selected_this_round": len(chosen),
                    "n_added": len(self.pseudo_paths) - n_before,
                    "n_total": len(self.pseudo_paths),
                    "per_class": {f"Class_{c}": per_class[c] for c in per_class},
                }
                sel = {
                    "round": rnd + 1,
                    "pseudo_paths": self.pseudo_paths,
                    "pseudo_labels": self.pseudo_labels,
                }
                (self.out_dir / "pseudo_selection.json").write_text(
                    json.dumps(sel, indent=2, ensure_ascii=False), encoding="utf-8"
                )

            log_entry = {
                "round": rnd,
                "n_train": len(st_paths),
                "n_pseudo": len(self.pseudo_paths),
                "frozen_ba_blend": ba,
                "frozen_f1_blend": f1,
                "frozen_ba_e2e": e2e_ba,
                "pseudo_stats": pseudo_stats,
            }
            if rnd < len(self.round_logs):
                self.round_logs[rnd] = log_entry
            else:
                self.round_logs.append(log_entry)
            round_summary_path.write_text(
                json.dumps(self.round_logs, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            round_ckpt.write_text(json.dumps({"round": rnd, "ba": ba}), encoding="utf-8")
            self.prog.log(f"  round {rnd} frozen BA={ba:.4f} (best={self.best_ba:.4f} @round{self.best_round})")

        self.state.data["best_round"] = self.best_round
        self.state.data["best_ba"] = self.best_ba
        self.state.save()

    def _load_student_summary(self) -> None:
        path = self.out_dir / "student_round_logs.json"
        if path.is_file():
            self.round_logs = json.loads(path.read_text(encoding="utf-8"))
            self.best_ba = float(self.state.data.get("best_ba", -1.0))
            self.best_round = int(self.state.data.get("best_round", -1))
        last_round = self.cfg.rounds
        for s in self.cfg.student_seeds:
            ck = self._student_ckpt(last_round, s)
            if ck.is_file():
                self.student_states[s] = torch.load(ck, map_location="cpu", weights_only=False)["state_dict"]
        self._load_pseudo_selection()
        self.prog.log(f"[resume] student summary best BA={self.best_ba:.4f}")

    def _stage_export_model(self) -> None:
        self.prog.stage("export_model", f"best round={self.best_round} BA={self.best_ba:.4f}")
        if not self.student_states:
            self._load_student_summary()
        export_model_bundle(
            out_dir=self.out_dir,
            student_states=self.student_states,
            best_round=self.best_round,
            best_ba=self.best_ba,
            cfg=self.cfg,
            pseudo_paths=self.pseudo_paths,
            pseudo_labels=self.pseudo_labels,
            round_logs=self.round_logs,
            prog=self.prog,
        )
