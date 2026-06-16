# -*- coding: utf-8 -*-
"""518px LoRA cache + masked VL + Linear-first-reader hybrid (5-fold strict CV).

Step 1: cache 518px features
  python lora_rag_cache.py --seeds 42 --input-size 518 --epochs 30 --cosine-lr --cache-tag 518

Step 2: run experiments (linear baseline, VL masked, VL+linear hint)
  python run_vl_linear_hybrid.py --cache-tag 518 --input-size 518
  python run_vl_linear_hybrid.py --cache-tag 518 --skip-vlm          # linear only
  python run_vl_linear_hybrid.py --cache-tag "" --input-size 224     # compare default res

Arms:
  linear_518          LogisticRegression on per-fold LoRA feats
  vl_masked           reference build_prompt + images, query.png
  vl_linear_hybrid    same + linear proba hint in prompt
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(VENDOR))

from data import CLASS_NAMES, list_train_samples  # noqa: E402
from lora_rag_cache import cache_path, resolve_cache_dir  # noqa: E402
from model_store_utils import apply_hf_offline_env, apply_project_cache_env, resolve_vl_dir  # noqa: E402
from run_lora_mahalanobis_cv import _normalize_rows  # noqa: E402
from vlm_rag_qualitative import build_prompt, call_qwen_vl, cosine_topk  # noqa: E402

NUM_CLASSES = len(CLASS_NAMES)


def load_fold_npz(fold: int, seed: int, cache_dir: Path) -> dict:
    p = cache_path(fold, seed, cache_dir)
    if not p.is_file():
        raise FileNotFoundError(f"Missing {p}. Run lora_rag_cache.py first.")
    data = np.load(p, allow_pickle=True)
    out = {k: data[k] for k in data.files}
    if "train_paths" not in out or "val_paths" not in out:
        paths, _ = list_train_samples(ROOT / "data")
        paths = [str(p) for p in paths]
        tr_idx, va_idx = out["train_idx"], out["val_idx"]
        out["train_paths"] = np.asarray([paths[i] for i in tr_idx], dtype=object)
        out["val_paths"] = np.asarray([paths[i] for i in va_idx], dtype=object)
    out["x_train"] = _normalize_rows(out["x_train"])
    out["x_val"] = _normalize_rows(out["x_val"])
    return out


def linear_proba_fold(x_train, y_train, x_val) -> tuple[np.ndarray, np.ndarray]:
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(x_train, y_train)
    proba = clf.predict_proba(x_val)
    pred = proba.argmax(axis=1)
    return pred, proba


def _parse_vlm(vlm_out: str) -> int:
    head = vlm_out.split("REASONING")[0]
    m = re.search(r"Class[_\s]?([0-4])", head, re.I)
    if m:
        return int(m.group(1))
    for i, c in enumerate(CLASS_NAMES):
        if c in head:
            return i
    return 0


def augment_prompt_with_linear(prompt: str, proba: np.ndarray) -> str:
    vote = ", ".join(f"{CLASS_NAMES[i]}={proba[i]:.2f}" for i in range(NUM_CLASSES))
    hint = (
        "\nA linear classifier trained on LoRA embedding features gives:\n"
        f"  {vote}\n"
        "Use this as a soft hint; rely primarily on the images and support neighbors.\n"
    )
    return prompt.replace("\nQuery:", hint + "\nQuery:")


def eval_linear_arm(folds: int, seed: int, cache_dir: Path) -> dict:
    ba_list, f1_list, per_fold = [], [], []
    for fold in range(1, folds + 1):
        d = load_fold_npz(fold, seed, cache_dir)
        pred, _ = linear_proba_fold(d["x_train"], d["y_train"], d["x_val"])
        yv = d["y_val"]
        ba = float(balanced_accuracy_score(yv, pred))
        f1 = float(f1_score(yv, pred, average="macro"))
        ba_list.append(ba)
        f1_list.append(f1)
        per_fold.append(ba)
        print(f"  [linear] fold {fold} BA={ba:.4f}", flush=True)
    return {
        "arm": "linear",
        "ba_mean": float(np.mean(ba_list)),
        "ba_std": float(np.std(ba_list)),
        "f1_mean": float(np.mean(f1_list)),
        "per_fold_ba": per_fold,
    }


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


def eval_vlm_arm(
    arm: str,
    folds: int,
    seed: int,
    cache_dir: Path,
    vl_path: Path,
    load_4bit: bool,
    topk: int,
    img_size: int,
    use_linear_hint: bool,
    *,
    processor=None,
    vlm=None,
) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    owns_vlm = vlm is None
    if owns_vlm:
        print(f"[{arm}] loading VL {vl_path}", flush=True)
        processor, vlm = _load_vlm(vl_path, load_4bit)

    ba_list, f1_list = [], []
    for fold in range(1, folds + 1):
        d = load_fold_npz(fold, seed, cache_dir)
        xt, yt, xv, yv = d["x_train"], d["y_train"], d["x_val"], d["y_val"]
        train_paths = [str(p) for p in d["train_paths"]]
        val_paths = [str(p) for p in d["val_paths"]]

        _, val_proba = linear_proba_fold(xt, yt, xv)
        idx, sim = cosine_topk(xv, xt, topk)
        preds = []
        for i, qpath in enumerate(tqdm(val_paths, desc=f"{arm} fold{fold}", leave=False)):
            qname = "query.png"
            nb_local = idx[i]
            nb_sims = sim[i]
            nb_paths = [train_paths[j] for j in nb_local]
            nb_classes = [CLASS_NAMES[int(yt[j])] for j in nb_local]
            prompt = build_prompt(qname, list(zip(nb_paths, nb_classes, nb_sims)))
            if use_linear_hint:
                prompt = augment_prompt_with_linear(prompt, val_proba[i])
            query_img = Image.open(qpath).convert("RGB").resize((img_size, img_size))
            nb_imgs = [Image.open(p).convert("RGB").resize((img_size, img_size)) for p in nb_paths]
            try:
                vlm_out = call_qwen_vl(processor, vlm, query_img, nb_imgs, prompt, device)
            except Exception as e:
                print(f"[warn] VLM fail: {e}", flush=True)
                vlm_out = ""
            preds.append(_parse_vlm(vlm_out))

        pred = np.asarray(preds, dtype=np.int64)
        ba = float(balanced_accuracy_score(yv, pred))
        f1 = float(f1_score(yv, pred, average="macro"))
        ba_list.append(ba)
        f1_list.append(f1)
        print(f"  [{arm}] fold {fold} BA={ba:.4f}", flush=True)

    if owns_vlm:
        del vlm
        if device == "cuda":
            torch.cuda.empty_cache()

    return {
        "arm": arm,
        "ba_mean": float(np.mean(ba_list)),
        "ba_std": float(np.std(ba_list)),
        "f1_mean": float(np.mean(f1_list)),
        "per_fold_ba": ba_list,
        "per_fold_f1": f1_list,
        "topk": topk,
        "img_size": img_size,
        "mask_filename": True,
        "linear_hint": use_linear_hint,
        "vl_model": str(vl_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-tag", type=str, default="518", help='e.g. 518 -> runs/lora_rag_feats_518')
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--input-size", type=int, default=518, help="VL image resize side")
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--vl-model", type=Path, default=None)
    ap.add_argument("--vl-4bit", action="store_true", default=True)
    ap.add_argument("--skip-vlm", action="store_true")
    ap.add_argument("--arms", type=str, default="linear,vl_masked,vl_linear_hybrid")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "vl_linear_hybrid.json")
    cli = ap.parse_args()

    apply_project_cache_env()
    apply_hf_offline_env(True)

    cache_dir = resolve_cache_dir(cli.cache_tag.strip() or None)
    for fold in range(1, cli.folds + 1):
        if not cache_path(fold, cli.seed, cache_dir).is_file():
            raise FileNotFoundError(
                f"Missing fold cache. Run:\n"
                f"  python lora_rag_cache.py --seeds {cli.seed} --input-size {cli.input_size} "
                f"--epochs 30 --cosine-lr --cache-tag {cli.cache_tag or '(empty)'}"
            )

    arms = [a.strip() for a in cli.arms.split(",") if a.strip()]
    results: list[dict] = []

    if "linear" in arms:
        print("\n=== linear on cached feats ===", flush=True)
        r = eval_linear_arm(cli.folds, cli.seed, cache_dir)
        r["cache_tag"] = cli.cache_tag
        r["input_size"] = cli.input_size
        results.append(r)

    vlm_arms = [a for a in arms if a in ("vl_masked", "vl_linear_hybrid")]
    shared_processor, shared_vlm, shared_vl_path = None, None, None
    if not cli.skip_vlm and vlm_arms:
        shared_vl_path = cli.vl_model
        if shared_vl_path is None:
            try:
                shared_vl_path = resolve_vl_dir(None, store=ROOT / "model_store" / "huggingface" / "Qwen--Qwen2.5-VL-7B-Instruct")
            except FileNotFoundError:
                shared_vl_path = Path(
                    ROOT / "model_store" / "huggingface"
                    / "Qwen--Qwen2.5-VL-7B-Instruct" / "Qwen" / "Qwen2___5-VL-7B-Instruct"
                )
        print(f"\n[VLM] shared load {shared_vl_path}", flush=True)
        shared_processor, shared_vlm = _load_vlm(shared_vl_path, cli.vl_4bit)

        if "vl_masked" in arms:
            print("\n=== vl_masked (reference prompt, no filename) ===", flush=True)
            results.append(
                eval_vlm_arm(
                    "vl_masked", cli.folds, cli.seed, cache_dir, shared_vl_path, cli.vl_4bit,
                    cli.topk, cli.input_size, use_linear_hint=False,
                    processor=shared_processor, vlm=shared_vlm,
                )
            )
        if "vl_linear_hybrid" in arms:
            print("\n=== vl_linear_hybrid (linear proba in prompt) ===", flush=True)
            results.append(
                eval_vlm_arm(
                    "vl_linear_hybrid", cli.folds, cli.seed, cache_dir, shared_vl_path, cli.vl_4bit,
                    cli.topk, cli.input_size, use_linear_hint=True,
                    processor=shared_processor, vlm=shared_vlm,
                )
            )

        del shared_vlm
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload = {
        "experiment": "vl_linear_hybrid",
        "cache_dir": str(cache_dir),
        "cache_tag": cli.cache_tag,
        "feat_seed": cli.seed,
        "input_size": cli.input_size,
        "protocol": "5-fold strict CV, mask_filename=True",
        "results": results,
    }
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    if cli.out.is_file():
        try:
            old = json.loads(cli.out.read_text(encoding="utf-8"))
            by_arm = {r["arm"]: r for r in old.get("results", [])}
            for r in results:
                by_arm[r["arm"]] = r
            payload["results"] = list(by_arm.values())
        except json.JSONDecodeError:
            pass
    cli.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n========== summary ==========", flush=True)
    for r in payload["results"]:
        print(f"  {r['arm']:22s} BA={r['ba_mean']:.4f} +/- {r.get('ba_std', 0):.4f}", flush=True)
    print(f"\n[ok] -> {cli.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
