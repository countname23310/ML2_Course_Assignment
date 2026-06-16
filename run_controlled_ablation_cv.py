# -*- coding: utf-8 -*-
"""Controlled-variable 5-fold CV: reference vs local-aligned vs local-baseline.

Phases (run in order):
  1. reference arms on runs/ref_cv_feats (train cache via run_ref_cv_cache.py first)
  2. local-aligned arms: same VL model + reference prompt/retrieval, local encoder
  3. embed existing local text-LLM baseline from runs/lora_rag_llm*.json

Arms (one factor changed at a time):
  ref_retrieval_top4      cosine top-4 sim vote, ref encoder
  ref_maha_strict         Maha shrink=0.3, combined_mean=False
  ref_maha_transductive   Maha combined_mean=True (reference test protocol)
  ref_vlm_rag             Qwen2.5-VL-7B + build_prompt + images (reference)
  local_retrieval_top4    same retrieval, local vit_small encoder
  local_maha_strict       same Maha, local encoder
  local_vl_aligned          reference VLM pipeline, local encoder
  local_text_llm          text Qwen7B (from prior run, no re-inference)

  python run_controlled_ablation_cv.py --phase reference --skip-vlm
  python run_controlled_ablation_cv.py --phase local --skip-vlm
  python run_controlled_ablation_cv.py --phase all --arms ref_vlm_rag,local_vl_aligned
"""
from __future__ import annotations

import argparse
import json
import re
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

from data import CLASS_NAMES  # noqa: E402
from lora_rag_cache import cache_path as local_cache_path, resolve_cache_dir  # noqa: E402
from model_store_utils import apply_hf_offline_env, apply_project_cache_env, resolve_vl_dir  # noqa: E402
from run_ref_cv_cache import cache_path as ref_cache_path, CACHE_DIR as REF_CACHE_DIR  # noqa: E402
from run_reference_pipeline import _patch_offline_timm  # noqa: E402
from transductive import mahalanobis  # noqa: E402
from vlm_rag_qualitative import build_prompt, call_qwen_vl, cosine_topk  # noqa: E402

NUM_CLASSES = len(CLASS_NAMES)
FAST_ARMS = (
    "ref_retrieval_top4",
    "ref_maha_strict",
    "ref_maha_transductive",
    "local_retrieval_top4",
    "local_maha_strict",
)
VLM_ARMS = ("ref_vlm_rag", "local_vl_aligned")


def load_fold_npz(path: Path) -> dict:
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def sim_majority_pred(
    q_feats: np.ndarray,
    sup_feats: np.ndarray,
    sup_labels: np.ndarray,
    topk: int,
) -> np.ndarray:
    idx, sim = cosine_topk(q_feats, sup_feats, topk)
    preds = []
    for i in range(len(q_feats)):
        labs = sup_labels[idx[i]]
        sims = sim[i]
        weights: dict[int, float] = {}
        for lab, s in zip(labs, sims):
            weights[int(lab)] = weights.get(int(lab), 0.0) + float(s)
        preds.append(max(weights, key=weights.get))
    return np.asarray(preds, dtype=np.int64)


def eval_maha(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    shrink: float,
    tukey_beta: float,
    combined_mean: bool,
) -> dict:
    pred = mahalanobis(
        x_train, y_train, x_val,
        num_classes=NUM_CLASSES,
        tukey_beta=tukey_beta,
        use_combined_mean=combined_mean,
        shrink=shrink,
    )
    return _metrics(y_val, pred, {
        "shrink": shrink,
        "tukey_beta": tukey_beta,
        "use_combined_mean": combined_mean,
    })


def _metrics(y_true: np.ndarray, pred: np.ndarray, extra: dict | None = None) -> dict:
    out = {
        "ba_mean": float(balanced_accuracy_score(y_true, pred)),
        "f1_mean": float(f1_score(y_true, pred, average="macro")),
        "per_fold_ba": None,
        "per_fold_f1": None,
    }
    if extra:
        out.update(extra)
    return out


def eval_retrieval_fold(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    topk: int,
) -> dict:
    pred = sim_majority_pred(x_val, x_train, y_train, topk)
    return _metrics(y_val, pred, {"topk": topk, "retrieval": "cosine_sim_majority"})


def run_fast_arm(arm: str, folds: int, seed: int, topk: int, shrink: float, tukey_beta: float) -> dict:
    ba_list, f1_list = [], []
    for fold in range(1, folds + 1):
        if arm.startswith("ref_"):
            path = ref_cache_path(fold, seed, REF_CACHE_DIR)
        else:
            path = local_cache_path(fold, seed, resolve_cache_dir(None))
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}")
        d = load_fold_npz(path)
        xt, yt, xv, yv = d["x_train"], d["y_train"], d["x_val"], d["y_val"]

        if arm.endswith("retrieval_top4"):
            m = eval_retrieval_fold(xt, yt, xv, yv, topk)
        elif arm.endswith("maha_strict"):
            m = eval_maha(xt, yt, xv, yv, shrink=shrink, tukey_beta=tukey_beta, combined_mean=False)
        elif arm.endswith("maha_transductive"):
            m = eval_maha(xt, yt, xv, yv, shrink=shrink, tukey_beta=tukey_beta, combined_mean=True)
        else:
            raise ValueError(arm)

        ba_list.append(m["ba_mean"])
        f1_list.append(m["f1_mean"])
        print(f"  [{arm}] fold {fold} BA={m['ba_mean']:.4f}", flush=True)

    return {
        "arm": arm,
        "ba_mean": float(np.mean(ba_list)),
        "ba_std": float(np.std(ba_list)),
        "f1_mean": float(np.mean(f1_list)),
        "per_fold_ba": ba_list,
        "per_fold_f1": f1_list,
    }


def _parse_vlm_idx(vlm_out: str) -> int:
    head = vlm_out.split("REASONING")[0]
    m = re.search(r"Class[_\s]?([0-4])", head, re.I)
    if m:
        return int(m.group(1))
    for i, c in enumerate(CLASS_NAMES):
        if c in head:
            return i
    for i, c in enumerate(CLASS_NAMES):
        if c in vlm_out:
            return i
    return 0


def eval_vlm_fold(
    d: dict,
    vl_processor,
    vl_model,
    device: str,
    topk: int,
    image_size: int = 224,
    mask_filename: bool = False,
) -> dict:
    xt, yt = d["x_train"], d["y_train"]
    xv, yv = d["x_val"], d["y_val"]
    train_paths = [str(p) for p in d["train_paths"]]
    val_paths = [str(p) for p in d["val_paths"]]

    idx, sim = cosine_topk(xv, xt, topk)
    preds = []
    for i, qpath in enumerate(tqdm(val_paths, desc="VLM", leave=False)):
        qname = "query.png" if mask_filename else Path(qpath).name
        nb_local = idx[i]
        nb_sims = sim[i]
        nb_paths = [train_paths[j] for j in nb_local]
        nb_classes = [CLASS_NAMES[int(yt[j])] for j in nb_local]
        prompt = build_prompt(qname, list(zip(nb_paths, nb_classes, nb_sims)))
        query_img = Image.open(qpath).convert("RGB").resize((image_size, image_size))
        nb_imgs = [Image.open(p).convert("RGB").resize((image_size, image_size)) for p in nb_paths]
        try:
            vlm_out = call_qwen_vl(vl_processor, vl_model, query_img, nb_imgs, prompt, device)
        except Exception as e:
            print(f"[warn] VLM fail {qname}: {e}", flush=True)
            vlm_out = ""
        preds.append(_parse_vlm_idx(vlm_out))

    pred = np.asarray(preds, dtype=np.int64)
    return _metrics(yv, pred, {
        "topk": topk,
        "vl_model": "Qwen2.5-VL-7B-Instruct",
        "prompt": "reference build_prompt + call_qwen_vl",
        "image_size": image_size,
        "mask_filename": mask_filename,
    })


def _load_vlm(vl_path: Path, load_4bit: bool):
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    kwargs: dict = {"torch_dtype": torch.bfloat16, "device_map": "auto", "trust_remote_code": True}
    if load_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
    processor = AutoProcessor.from_pretrained(str(vl_path), trust_remote_code=True)
    vlm = AutoModelForImageTextToText.from_pretrained(str(vl_path), **kwargs)
    vlm.eval()
    return processor, vlm


def run_vlm_arm(
    arm: str,
    folds: int,
    seed: int,
    topk: int,
    vl_path: Path,
    load_4bit: bool,
    *,
    processor=None,
    vlm=None,
    mask_filename: bool = False,
) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    owns_vlm = vlm is None
    if owns_vlm:
        print(f"[{arm}] loading VL {vl_path} 4bit={load_4bit}", flush=True)
        processor, vlm = _load_vlm(vl_path, load_4bit)

    ba_list, f1_list = [], []
    for fold in range(1, folds + 1):
        if arm == "ref_vlm_rag":
            path = ref_cache_path(fold, seed, REF_CACHE_DIR)
        else:
            path = local_cache_path(fold, seed, resolve_cache_dir(None))
        d = load_fold_npz(path)
        if "train_paths" not in d or "val_paths" not in d:
            raise KeyError(f"{path} missing image paths; re-run cache script")
        m = eval_vlm_fold(d, processor, vlm, device, topk, mask_filename=mask_filename)
        ba_list.append(m["ba_mean"])
        f1_list.append(m["f1_mean"])
        print(f"  [{arm}] fold {fold} BA={m['ba_mean']:.4f}", flush=True)

    if owns_vlm:
        del vlm
        if device == "cuda":
            torch.cuda.empty_cache()

    encoder = "reference vits14 LoRA" if arm == "ref_vlm_rag" else "local vit_small LoRA"
    return {
        "arm": f"{arm}_masked" if mask_filename else arm,
        "encoder": encoder,
        "ba_mean": float(np.mean(ba_list)),
        "ba_std": float(np.std(ba_list)),
        "f1_mean": float(np.mean(f1_list)),
        "per_fold_ba": ba_list,
        "per_fold_f1": f1_list,
        "topk": topk,
        "vl_model": str(vl_path),
        "prompt": "reference vlm_rag_qualitative",
        "mask_filename": mask_filename,
    }


def load_text_llm_baseline(path: Path) -> dict | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "arm": "local_text_llm",
        "encoder": "local vit_small LoRA",
        "llm": "Qwen2.5-7B-Instruct (text only)",
        "input": "neighbor labels + sims (no images)",
        "retrieval": "balanced_topk",
        "k": data.get("k"),
        "ba_mean": data["llm"]["ba_mean"],
        "ba_std": data["llm"]["ba_std"],
        "f1_mean": data["llm"]["f1_mean"],
        "per_fold_ba": data["llm"]["per_fold_ba"],
        "source": str(path),
    }


def ensure_caches(arms: list[str], folds: int, seed: int) -> None:
    need_ref = any(a.startswith("ref_") for a in arms)
    need_local = any(a.startswith("local_") and a != "local_text_llm" for a in arms)
    if need_ref:
        for fold in range(1, folds + 1):
            p = ref_cache_path(fold, seed, REF_CACHE_DIR)
            if not p.is_file():
                raise FileNotFoundError(
                    f"Missing {p}. Run: python run_ref_cv_cache.py --seeds {seed}"
                )
    if need_local:
        cache_dir = resolve_cache_dir(None)
        for fold in range(1, folds + 1):
            p = local_cache_path(fold, seed, cache_dir)
            if not p.is_file():
                raise FileNotFoundError(
                    f"Missing {p}. Run: python lora_rag_cache.py --seeds {seed}"
                )
        # local npz lacks paths ? attach from data for VLM arms
        if any(a in VLM_ARMS for a in arms if a == "local_vl_aligned"):
            _ensure_local_paths(cache_dir, folds, seed)


def _ensure_local_paths(cache_dir: Path, folds: int, seed: int) -> None:
    from data import list_train_samples

    paths, labels = list_train_samples(ROOT / "data")
    paths = [str(p) for p in paths]
    labels = np.asarray(labels)
    for fold in range(1, folds + 1):
        p = local_cache_path(fold, seed, cache_dir)
        d = load_fold_npz(p)
        if "train_paths" in d:
            continue
        tr_idx, va_idx = d["train_idx"], d["val_idx"]
        tr_paths = np.asarray([paths[i] for i in tr_idx], dtype=object)
        va_paths = np.asarray([paths[i] for i in va_idx], dtype=object)
        np.savez(
            p,
            x_train=d["x_train"],
            y_train=d["y_train"],
            x_val=d["x_val"],
            y_val=d["y_val"],
            train_idx=tr_idx,
            val_idx=va_idx,
            train_paths=tr_paths,
            val_paths=va_paths,
        )
        print(f"[patch] added paths to {p.name}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("reference", "local", "all"), default="all")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--shrink", type=float, default=0.3)
    ap.add_argument("--tukey-beta", type=float, default=0.5)
    ap.add_argument("--vl-model", type=Path, default=None)
    ap.add_argument("--vl-4bit", action="store_true", default=True)
    ap.add_argument("--skip-vlm", action="store_true")
    ap.add_argument("--mask-filename", action="store_true",
                    help="replace query filename with 'query.png' in prompt (avoid label leak)")
    ap.add_argument("--arms", type=str, default="")
    ap.add_argument("--text-llm-json", type=Path, default=ROOT / "runs" / "lora_rag_llm_k20.json")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "controlled_ablation_cv.json")
    cli = ap.parse_args()

    apply_project_cache_env()
    apply_hf_offline_env(True)
    _patch_offline_timm()

    if cli.arms.strip():
        arms = [a.strip() for a in cli.arms.split(",") if a.strip()]
    elif cli.phase == "reference":
        arms = list(FAST_ARMS[:3])
        if not cli.skip_vlm:
            arms.append("ref_vlm_rag")
    elif cli.phase == "local":
        arms = list(FAST_ARMS[3:])
        if not cli.skip_vlm:
            arms.append("local_vl_aligned")
        arms.append("local_text_llm")
    else:
        arms = list(FAST_ARMS)
        if not cli.skip_vlm:
            arms.extend(VLM_ARMS)
        arms.append("local_text_llm")

    run_arms = [a for a in arms if a != "local_text_llm"]
    ensure_caches(run_arms, cli.folds, cli.seed)

    results: list[dict] = []
    vlm_arms = [a for a in run_arms if a in VLM_ARMS and not cli.skip_vlm]
    shared_processor, shared_vlm, shared_vl_path = None, None, None
    if vlm_arms:
        shared_vl_path = cli.vl_model
        if shared_vl_path is None:
            try:
                shared_vl_path = resolve_vl_dir(None)
            except FileNotFoundError:
                shared_vl_path = Path(
                    ROOT / "model_store" / "huggingface"
                    / "Qwen--Qwen2.5-VL-7B-Instruct" / "Qwen" / "Qwen2___5-VL-7B-Instruct"
                )
        print(f"[VLM] shared load {shared_vl_path}", flush=True)
        shared_processor, shared_vlm = _load_vlm(shared_vl_path, cli.vl_4bit)

    for arm in run_arms:
        print(f"\n=== arm: {arm} ===", flush=True)
        if arm in VLM_ARMS:
            if cli.skip_vlm:
                continue
            results.append(
                run_vlm_arm(
                    arm, cli.folds, cli.seed, cli.topk, shared_vl_path,
                    cli.vl_4bit, processor=shared_processor, vlm=shared_vlm,
                    mask_filename=cli.mask_filename,
                )
            )
        else:
            results.append(
                run_fast_arm(arm, cli.folds, cli.seed, cli.topk, cli.shrink, cli.tukey_beta)
            )

    if shared_vlm is not None:
        del shared_vlm
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "local_text_llm" in arms:
        bl = load_text_llm_baseline(cli.text_llm_json)
        if bl:
            results.append(bl)
            print(f"\n[baseline] local_text_llm BA={bl['ba_mean']:.4f} (from {bl['source']})", flush=True)

    payload = {
        "experiment": "controlled_ablation_cv",
        "cv_seed": 42,
        "feat_seed": cli.seed,
        "folds": cli.folds,
        "protocol": "StratifiedKFold(5, seed=42); per-fold LoRA encoder; honest val",
        "factor_isolation": {
            "ref_vs_local_encoder": "ref_* vs local_* (same classifier/VLM settings)",
            "vlm_vs_text": "ref_vlm_rag vs local_text_llm (VL+images vs text-only)",
            "maha_strict_vs_transductive": "ref_maha_strict vs ref_maha_transductive",
            "retrieval_vs_vlm": "ref_retrieval_top4 vs ref_vlm_rag",
        },
        "results": sorted(results, key=lambda x: x.get("ba_mean", 0), reverse=True),
    }
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    if cli.out.is_file():
        try:
            old = json.loads(cli.out.read_text(encoding="utf-8"))
            by_arm = {r["arm"]: r for r in old.get("results", [])}
            for r in results:
                by_arm[r["arm"]] = r
            payload["results"] = sorted(by_arm.values(), key=lambda x: x.get("ba_mean", 0), reverse=True)
        except json.JSONDecodeError:
            pass
    cli.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n========== summary ==========", flush=True)
    for r in payload["results"]:
        print(f"  {r['arm']:28s} BA={r['ba_mean']:.4f} +/- {r.get('ba_std', 0):.4f}", flush=True)
    print(f"\n[ok] -> {cli.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
