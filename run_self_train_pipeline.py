# -*- coding: utf-8 -*-
"""Pseudo-label self-train, then Mahalanobis + VLM-RAG eval (reference protocol).

Phases:
  1. make_splits (200 dev / 50 frozen)
  2. self_train.py (round 0..R pseudo-label)
  3. frozen_test eval ? support=dev, query=frozen:
       - Mahalanobis (transductive.py)
       - VLM+RAG (vlm_rag_predict style, Qwen2.5-VL)

  python run_self_train_pipeline.py
  python run_self_train_pipeline.py --rounds 3 --epochs 30 --refit-all
  python run_self_train_pipeline.py --skip-vlm --rounds 1 --epochs 1   # smoke
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from project_paths import setup_paths  # noqa: E402

setup_paths(include_reference=True)

from model_store_utils import (  # noqa: E402
    apply_hf_offline_env,
    apply_project_cache_env,
    resolve_vl_dir,
)
from run_reference_pipeline import (  # noqa: E402
    _patch_offline_timm,
    extract_backbone_feats,
    load_refit_model,
)

from data import CLASS_NAMES  # noqa: E402
from make_splits import load_split, make_split  # noqa: E402
from transductive import mahalanobis, simpleshot  # noqa: E402


def _write_status(out_dir: Path, **fields) -> None:
    from datetime import datetime, timezone

    path = out_dir / "status.json"
    payload = {**fields, "updated_at": datetime.now(timezone.utc).isoformat()}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[status] {fields.get('message', fields.get('phase', 'update'))}", flush=True)


def eval_frozen_maha(
    ckpt_path: Path,
    split: dict,
    *,
    out_dir: Path | None,
    batch_size: int,
    num_workers: int,
    shrink: float,
    tukey_beta: float,
    combined_mean: bool,
) -> dict:
    if out_dir:
        _write_status(out_dir, phase="eval_maha", message="Mahalanobis on frozen_test (50)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_refit_model(ckpt_path, device)
    cfg = torch.load(ckpt_path, map_location="cpu", weights_only=False)["args"]
    img_size = cfg["image_size"]

    dev_paths = split["dev"]["paths"]
    dev_labels = np.asarray(split["dev"]["labels"], dtype=np.int64)
    frozen_paths = split["frozen_test"]["paths"]
    frozen_labels = np.asarray(split["frozen_test"]["labels"], dtype=np.int64)

    sup_feats = extract_backbone_feats(
        model, dev_paths, dev_labels,
        image_size=img_size, batch_size=batch_size, device=device, num_workers=num_workers,
    )
    q_feats = extract_backbone_feats(
        model, frozen_paths, frozen_labels,
        image_size=img_size, batch_size=batch_size, device=device, num_workers=num_workers,
    )

    maha_pred = mahalanobis(
        sup_feats, dev_labels, q_feats, num_classes=5,
        tukey_beta=tukey_beta, shrink=shrink, use_combined_mean=combined_mean,
    )
    ss_pred = simpleshot(
        sup_feats, dev_labels, q_feats, num_classes=5,
        tukey_beta=tukey_beta, use_combined_mean=combined_mean,
    )

    out = {}
    for name, pred in [("mahalanobis", maha_pred), ("simpleshot", ss_pred)]:
        ba = float(balanced_accuracy_score(frozen_labels, pred))
        f1 = float(f1_score(frozen_labels, pred, average="macro"))
        out[name] = {"bal_acc": ba, "macro_f1": f1}
    out["protocol"] = "support=dev(200) query=frozen_test(50)"
    out["maha_params"] = {
        "shrink": shrink, "tukey_beta": tukey_beta, "use_combined_mean": combined_mean,
    }
    print(f"\n[frozen Maha] BA={out['mahalanobis']['bal_acc']:.4f}  "
          f"SimpleShot BA={out['simpleshot']['bal_acc']:.4f}", flush=True)
    del model
    torch.cuda.empty_cache()
    return out


def _parse_vlm_pred(vlm_out: str) -> int:
    head = vlm_out.split("REASONING")[0]
    for i, c in enumerate(CLASS_NAMES):
        if c in head:
            return i
    for i, c in enumerate(CLASS_NAMES):
        if c in vlm_out:
            return i
    return 0


def eval_frozen_vlm(
    ckpt_path: Path,
    split: dict,
    *,
    out_dir: Path | None,
    vl_path: Path,
    topk: int,
    batch_size: int,
    num_workers: int,
    load_4bit: bool,
) -> dict:
    from vlm_rag_qualitative import build_prompt, call_qwen_vl, cosine_topk

    if out_dir:
        _write_status(out_dir, phase="eval_vlm", message=f"VLM+RAG on frozen_test (50), topk={topk}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_refit_model(ckpt_path, device)
    cfg = torch.load(ckpt_path, map_location="cpu", weights_only=False)["args"]
    img_size = cfg["image_size"]

    dev_paths = split["dev"]["paths"]
    dev_labels = np.asarray(split["dev"]["labels"], dtype=np.int64)
    frozen_paths = split["frozen_test"]["paths"]
    frozen_labels = np.asarray(split["frozen_test"]["labels"], dtype=np.int64)

    sup_feats = extract_backbone_feats(
        model, dev_paths, dev_labels,
        image_size=img_size, batch_size=batch_size, device=device, num_workers=num_workers,
    )
    q_feats = extract_backbone_feats(
        model, frozen_paths, frozen_labels,
        image_size=img_size, batch_size=batch_size, device=device, num_workers=num_workers,
    )
    q_names = [Path(p).name for p in frozen_paths]
    topk_idx, topk_sim = cosine_topk(q_feats, sup_feats, topk)

    print(f"[VLM] loading {vl_path} (4bit={load_4bit})...", flush=True)
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    kwargs = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
    if load_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
    processor = AutoProcessor.from_pretrained(str(vl_path), trust_remote_code=True)
    vlm = AutoModelForImageTextToText.from_pretrained(str(vl_path), trust_remote_code=True, **kwargs)
    vlm.eval()

    preds = []
    for i, qname in enumerate(tqdm(q_names, desc="VLM classify", unit="img")):
        qpath = Path(frozen_paths[i])
        nb_local = topk_idx[i]
        nb_sims = topk_sim[i]
        nb_paths = [dev_paths[j] for j in nb_local]
        nb_classes = [CLASS_NAMES[dev_labels[j]] for j in nb_local]
        prompt = build_prompt(qname, list(zip(nb_paths, nb_classes, nb_sims)))
        query_img = Image.open(qpath).convert("RGB").resize((224, 224))
        nb_imgs = [Image.open(p).convert("RGB").resize((224, 224)) for p in nb_paths]
        try:
            vlm_out = call_qwen_vl(processor, vlm, query_img, nb_imgs, prompt, device)
        except Exception as e:
            print(f"[warn] VLM fail {qname}: {e}", flush=True)
            vlm_out = ""
        preds.append(_parse_vlm_pred(vlm_out))
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  VLM [{i+1}/{len(q_names)}] -> {CLASS_NAMES[preds[-1]]}", flush=True)

    preds = np.asarray(preds, dtype=np.int64)
    ba = float(balanced_accuracy_score(frozen_labels, preds))
    f1 = float(f1_score(frozen_labels, preds, average="macro"))
    print(f"\n[frozen VLM+RAG top-{topk}] BA={ba:.4f} F1={f1:.4f}", flush=True)

    del model, vlm
    torch.cuda.empty_cache()
    return {
        "method": "vlm_rag",
        "vl_model": str(vl_path),
        "topk": topk,
        "bal_acc": ba,
        "macro_f1": f1,
        "protocol": "support=dev(200) query=frozen_test(50)",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "self_train")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--image-size", type=int, default=518)
    ap.add_argument("--conf-threshold", type=float, default=0.90)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--refit-all", action="store_true",
                    help="final refit on all 250 true labels (submission ckpt; leaky for frozen eval)")
    ap.add_argument("--strict", action="store_true",
                    help="no refit-all; eval uses last round ckpt; Maha use_combined_mean=False")
    ap.add_argument("--skip-train", action="store_true", help="only eval existing ckpt")
    ap.add_argument("--skip-vlm", action="store_true")
    ap.add_argument("--ckpt", type=Path, default=None, help="override final ckpt for eval")
    ap.add_argument("--vl-model", type=Path, default=None)
    ap.add_argument("--vl-4bit", action="store_true", default=True)
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--shrink", type=float, default=0.3)
    ap.add_argument("--tukey-beta", type=float, default=0.5)
    ap.add_argument("--combined-mean", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--no-progress", action="store_true", help="disable tqdm bars")
    ap.add_argument("--verbose", action="store_true")
    cli = ap.parse_args()

    apply_project_cache_env()
    apply_hf_offline_env(True)
    _patch_offline_timm()

    out_dir = cli.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    split_path = out_dir / f"split_seed{cli.seed}.json"
    show_progress = not cli.no_progress
    strict = cli.strict
    if strict and cli.refit_all:
        raise SystemExit("--strict and --refit-all are mutually exclusive")
    _write_status(out_dir, phase="init", message="pipeline started",
                    show_progress=show_progress, strict=strict)

    if not cli.skip_train:
        import self_train as st  # noqa: E402

        st_cli = argparse.Namespace(
            train_dir=str(cli.train_dir),
            out_dir=str(out_dir),
            split=str(split_path) if split_path.is_file() else None,
            test_size=0.2,
            val_ratio=0.1,
            rounds=cli.rounds,
            conf_threshold=cli.conf_threshold,
            per_class_cap=20,
            refit_all=cli.refit_all and not strict,
            backbone="vits14",
            image_size=cli.image_size,
            batch_size=cli.batch_size,
            epochs=cli.epochs,
            lr=5e-4,
            lr_head=1e-3,
            weight_decay=0.05,
            label_smoothing=0.1,
            grad_clip=1.0,
            lora_r=cli.lora_r,
            lora_alpha=cli.lora_alpha,
            lora_dropout=0.1,
            lora_mlp=True,
            lora_init="default",
            ema=True,
            ema_decay=0.95,
            hed_aug=True,
            hed_sigma=0.02,
            hed_bias=0.01,
            head_dropout=0.1,
            num_workers=cli.num_workers,
            seed=cli.seed,
            verbose=cli.verbose or show_progress,
            show_progress=show_progress,
        )
        if not split_path.is_file():
            make_split(cli.train_dir, out_dir, seed=cli.seed)
        print("[phase 1] pseudo-label self-training", flush=True)
        _write_status(out_dir, phase="phase1", message="pseudo-label self-training")
        st.run_self_train(st_cli)
    elif not split_path.is_file():
        make_split(cli.train_dir, out_dir, seed=cli.seed)

    split = load_split(split_path)
    summary_path = out_dir / "self_train_summary.json"
    if cli.ckpt:
        ckpt_path = cli.ckpt
    elif strict:
        last_round = out_dir / f"round_{cli.rounds}" / "ckpt.pt"
        if not last_round.is_file():
            rounds = sorted(out_dir.glob("round_*/ckpt.pt"))
            if not rounds:
                raise FileNotFoundError("No round checkpoint found; run training first.")
            last_round = rounds[-1]
        ckpt_path = last_round
    elif summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        ckpt_path = Path(summary["final_ckpt"])
    else:
        rounds = sorted(out_dir.glob("round_*/ckpt.pt"))
        if not rounds:
            raise FileNotFoundError("No checkpoint found; run training first.")
        ckpt_path = rounds[-1]

    combined_mean = cli.combined_mean and not strict
    if strict:
        print("[strict] eval ckpt=last round (no refit-all); Maha use_combined_mean=False", flush=True)

    print(f"\n[phase 2] eval ckpt={ckpt_path}", flush=True)
    results = {
        "ckpt": str(ckpt_path),
        "split": str(split_path),
        "strict": strict,
        "frozen_eval": {},
    }

    results["frozen_eval"]["maha"] = eval_frozen_maha(
        ckpt_path, split,
        out_dir=out_dir,
        batch_size=cli.batch_size,
        num_workers=cli.num_workers,
        shrink=cli.shrink,
        tukey_beta=cli.tukey_beta,
        combined_mean=combined_mean,
    )

    if not cli.skip_vlm:
        vl_path = cli.vl_model
        if vl_path is None:
            try:
                vl_path = resolve_vl_dir(None)
            except FileNotFoundError:
                vl_path = Path(
                    ROOT / "model_store" / "huggingface"
                    / "Qwen--Qwen2.5-VL-7B-Instruct" / "Qwen" / "Qwen2___5-VL-7B-Instruct"
                )
        if not vl_path.is_dir():
            print(f"[warn] VL model missing at {vl_path}; skip VLM eval", flush=True)
        else:
            print("[phase 3] VLM+RAG frozen_test eval", flush=True)
            results["frozen_eval"]["vlm_rag"] = eval_frozen_vlm(
                ckpt_path, split,
                out_dir=out_dir,
                vl_path=vl_path,
                topk=cli.topk,
                batch_size=cli.batch_size,
                num_workers=cli.num_workers,
                load_4bit=cli.vl_4bit,
            )

    out_json = out_dir / "pipeline_eval.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    _write_status(out_dir, phase="done", message="pipeline finished", results=str(out_json))
    print(f"\n[ok] results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
