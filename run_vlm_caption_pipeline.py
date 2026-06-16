# -*- coding: utf-8 -*-
"""VLM caption -> classification pipelines (A/B/C), strict 5-fold CV, masked.

Arms:
  A_text_llm       VLM describe (cached) + neighbor RAG -> Qwen7B text classify
  B_caption_lr     TF-IDF(caption) + LogisticRegression per fold
  B_concat_lr      [LoRA feat ; TF-IDF(caption)] + LR per fold
  C_dynamic_llm    VLM dynamic hint (query+neighbors) + RAG -> Qwen7B

Phases:
  python run_vlm_caption_pipeline.py --phase caption --arms all
  python run_vlm_caption_pipeline.py --phase eval --arms all
  python run_vlm_caption_pipeline.py --phase all --arms A_text_llm,B_caption_lr

Time estimate (GPU, 250 imgs, Qwen-VL-7B 4bit @224):
  caption describe (250 unique):  ~45-60 min
  caption dynamic (250 val):      ~60-90 min
  text LLM arms A+C (250 each):   ~20-30 min total
  B LR arms:                      ~2 min
  full pipeline:                  ~2.5-3.5 h
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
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
from run_rag_cv import LocalLLM, balanced_topk, build_retrieval_prompt, majority_vote, parse_class_label  # noqa: E402
from vlm_rag_qualitative import CLASS_DESC, cosine_topk  # noqa: E402

NUM_CLASSES = len(CLASS_NAMES)
CAPTION_ROOT = ROOT / "runs" / "vlm_caption_cache"
DESCRIBE_DIR = CAPTION_ROOT / "describe"
DYNAMIC_DIR = CAPTION_ROOT / "dynamic"


DESCRIBE_PROMPT = (
    "Describe this H&E-stained histopathology thumbnail in 3 short bullet points:\n"
    "- overall color / staining\n"
    "- cell density and nuclear appearance\n"
    "- tissue structure (sparse/dense/mixed)\n"
    "Do NOT guess class names or read any filename."
)


def dynamic_prompt(neighbors: list[tuple[str, float]]) -> str:
    lines = [
        "You see labeled support patches then a query patch.",
        "Compare the query to the supports and write 2-3 sentences on:",
        "- dominant visual traits of the query",
        "- which support class it looks most like and why",
        "- key distinction among confused classes",
        "Do NOT output a final class label.",
        "",
    ]
    for i, (cls, sim) in enumerate(neighbors, 1):
        lines.append(f"Support {i}: {cls} (cosine sim={sim:.3f})")
    lines.append("\nWrite the comparison only.")
    return "\n".join(lines)


def build_text_llm_prompt(
    caption: str,
    nbr_labels: np.ndarray,
    nbr_sims: np.ndarray,
    *,
    dynamic_hint: str = "",
) -> str:
    base = build_retrieval_prompt(nbr_labels, nbr_sims)
    extra = f"\nVisual description of query patch:\n{caption.strip()}\n"
    if dynamic_hint.strip():
        extra += f"\nVisual comparison notes:\n{dynamic_hint.strip()}\n"
    extra += "Use description + neighbors. Reply with ONLY one label like Class_2."
    return base + extra


def _path_key(path: str) -> str:
    return hashlib.md5(str(path).encode()).hexdigest()[:16]


def _caption_file(kind: str, path: str, fold: int | None = None) -> Path:
    if kind == "describe":
        return DESCRIBE_DIR / f"{_path_key(path)}.txt"
    assert fold is not None
    return DYNAMIC_DIR / f"fold{fold}_{_path_key(path)}.txt"


def load_fold_data(fold: int, seed: int, cache_dir: Path) -> dict:
    p = cache_path(fold, seed, cache_dir)
    data = np.load(p, allow_pickle=True)
    out = {k: data[k] for k in data.files}
    if "train_paths" not in out:
        paths, _ = list_train_samples(ROOT / "data")
        paths = [str(x) for x in paths]
        out["train_paths"] = np.asarray([paths[i] for i in out["train_idx"]], dtype=object)
        out["val_paths"] = np.asarray([paths[i] for i in out["val_idx"]], dtype=object)
    out["x_train"] = _normalize_rows(out["x_train"])
    out["x_val"] = _normalize_rows(out["x_val"])
    return out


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


@torch.no_grad()
def call_vlm_text_images(
    processor, vlm, images: list[Image.Image], prompt: str, device: str, max_new_tokens: int = 180
) -> str:
    content = [{"type": "image", "image": img} for img in images]
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images, return_tensors="pt", padding=True).to(device)
    out = vlm.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen = out[:, inputs.input_ids.shape[1] :]
    return processor.batch_decode(gen, skip_special_tokens=True)[0].strip()


def get_or_make_describe(
    processor, vlm, path: str, img_size: int, device: str, *, refresh: bool = False
) -> str:
    fp = _caption_file("describe", path)
    if fp.is_file() and not refresh:
        return fp.read_text(encoding="utf-8")
    img = Image.open(path).convert("RGB").resize((img_size, img_size))
    cap = call_vlm_text_images(processor, vlm, [img], DESCRIBE_PROMPT, device)
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(cap, encoding="utf-8")
    return cap


def get_or_make_dynamic(
    processor,
    vlm,
    fold: int,
    qpath: str,
    nb_paths: list[str],
    nb_classes: list[str],
    nb_sims: np.ndarray,
    img_size: int,
    device: str,
    *,
    refresh: bool = False,
) -> str:
    fp = _caption_file("dynamic", qpath, fold=fold)
    if fp.is_file() and not refresh:
        return fp.read_text(encoding="utf-8")
    neighbors = list(zip(nb_classes, nb_sims.tolist()))
    prompt = dynamic_prompt(neighbors)
    qimg = Image.open(qpath).convert("RGB").resize((img_size, img_size))
    nb_imgs = [Image.open(p).convert("RGB").resize((img_size, img_size)) for p in nb_paths]
    cap = call_vlm_text_images(processor, vlm, nb_imgs + [qimg], prompt, device, max_new_tokens=200)
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(cap, encoding="utf-8")
    return cap


def phase_caption(
    folds: int,
    seed: int,
    cache_dir: Path,
    vl_path: Path,
    load_4bit: bool,
    img_size: int,
    topk: int,
    need_describe: bool,
    need_dynamic: bool,
    refresh: bool,
) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, vlm = _load_vlm(vl_path, load_4bit)

    paths, _ = list_train_samples(ROOT / "data")
    all_paths = sorted({str(p) for p in paths})
    if need_describe:
        print(f"\n[caption] describe: {len(all_paths)} unique images", flush=True)
        for path in tqdm(all_paths, desc="describe"):
            get_or_make_describe(processor, vlm, path, img_size, device, refresh=refresh)

    if need_dynamic:
        print(f"\n[caption] dynamic hints: val sets across {folds} folds", flush=True)
        for fold in range(1, folds + 1):
            d = load_fold_data(fold, seed, cache_dir)
            xt, yt, xv = d["x_train"], d["y_train"], d["x_val"]
            train_paths = [str(p) for p in d["train_paths"]]
            val_paths = [str(p) for p in d["val_paths"]]
            idx, sim = cosine_topk(xv, xt, topk)
            for i, qpath in enumerate(tqdm(val_paths, desc=f"dynamic fold{fold}", leave=False)):
                nb_local = idx[i]
                nb_paths = [train_paths[j] for j in nb_local]
                nb_classes = [CLASS_NAMES[int(yt[j])] for j in nb_local]
                get_or_make_dynamic(
                    processor, vlm, fold, qpath, nb_paths, nb_classes, sim[i],
                    img_size, device, refresh=refresh,
                )

    del vlm
    if device == "cuda":
        torch.cuda.empty_cache()
    print("[caption] done.", flush=True)


def _parse_vlm_class(text: str) -> int:
    m = re.search(r"Class[_\s]?([0-4])", text, re.I)
    if m:
        return int(m.group(1))
    for i, c in enumerate(CLASS_NAMES):
        if c in text:
            return i
    return 0


def eval_arm_a(
    folds: int, seed: int, cache_dir: Path, k: int, llm: LocalLLM
) -> dict:
    ba_list, f1_list = [], []
    for fold in range(1, folds + 1):
        d = load_fold_data(fold, seed, cache_dir)
        xt, yt, xv, yv = d["x_train"], d["y_train"], d["x_val"], d["y_val"]
        val_paths = [str(p) for p in d["val_paths"]]
        preds = []
        for i, qpath in enumerate(val_paths):
            sims = xt @ xv[i]
            nbr = balanced_topk(sims, yt, k, NUM_CLASSES)
            cap = _caption_file("describe", qpath).read_text(encoding="utf-8")
            prompt = build_text_llm_prompt(cap, yt[nbr], sims[nbr])
            pred = llm.predict_label(prompt)
            preds.append(pred if pred is not None else majority_vote(yt[nbr], sims[nbr]))
        preds = np.asarray(preds, dtype=np.int64)
        ba_list.append(float(balanced_accuracy_score(yv, preds)))
        f1_list.append(float(f1_score(yv, preds, average="macro")))
        print(f"  [A_text_llm] fold {fold} BA={ba_list[-1]:.4f}", flush=True)
    return _result("A_text_llm", ba_list, f1_list, k=k)


def eval_arm_c(
    folds: int, seed: int, cache_dir: Path, k: int, llm: LocalLLM
) -> dict:
    ba_list, f1_list = [], []
    for fold in range(1, folds + 1):
        d = load_fold_data(fold, seed, cache_dir)
        xt, yt, xv, yv = d["x_train"], d["y_train"], d["x_val"], d["y_val"]
        val_paths = [str(p) for p in d["val_paths"]]
        preds = []
        for i, qpath in enumerate(val_paths):
            sims = xt @ xv[i]
            nbr = balanced_topk(sims, yt, k, NUM_CLASSES)
            cap = _caption_file("describe", qpath).read_text(encoding="utf-8")
            dyn = _caption_file("dynamic", qpath, fold=fold).read_text(encoding="utf-8")
            prompt = build_text_llm_prompt(cap, yt[nbr], sims[nbr], dynamic_hint=dyn)
            pred = llm.predict_label(prompt)
            preds.append(pred if pred is not None else majority_vote(yt[nbr], sims[nbr]))
        preds = np.asarray(preds, dtype=np.int64)
        ba_list.append(float(balanced_accuracy_score(yv, preds)))
        f1_list.append(float(f1_score(yv, preds, average="macro")))
        print(f"  [C_dynamic_llm] fold {fold} BA={ba_list[-1]:.4f}", flush=True)
    return _result("C_dynamic_llm", ba_list, f1_list, k=k)


def eval_arm_b(
    folds: int, seed: int, cache_dir: Path, *, concat_lora: bool, tfidf_dim: int = 64
) -> dict:
    ba_list, f1_list = [], []
    arm = "B_concat_lr" if concat_lora else "B_caption_lr"
    for fold in range(1, folds + 1):
        d = load_fold_data(fold, seed, cache_dir)
        train_paths = [str(p) for p in d["train_paths"]]
        val_paths = [str(p) for p in d["val_paths"]]
        y_train, y_val = d["y_train"], d["y_val"]
        train_caps = [_caption_file("describe", p).read_text(encoding="utf-8") for p in train_paths]
        val_caps = [_caption_file("describe", p).read_text(encoding="utf-8") for p in val_paths]
        vec = TfidfVectorizer(max_features=tfidf_dim, ngram_range=(1, 2), min_df=1)
        xtr = vec.fit_transform(train_caps).toarray()
        xva = vec.transform(val_caps).toarray()
        if concat_lora:
            xtr = np.concatenate([d["x_train"], xtr], axis=1)
            xva = np.concatenate([d["x_val"], xva], axis=1)
            xtr = xtr / np.maximum(np.linalg.norm(xtr, axis=1, keepdims=True), 1e-8)
            xva = xva / np.maximum(np.linalg.norm(xva, axis=1, keepdims=True), 1e-8)
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(xtr, y_train)
        pred = clf.predict(xva)
        ba_list.append(float(balanced_accuracy_score(y_val, pred)))
        f1_list.append(float(f1_score(y_val, pred, average="macro")))
        print(f"  [{arm}] fold {fold} BA={ba_list[-1]:.4f}", flush=True)
    return _result(arm, ba_list, f1_list, tfidf_dim=tfidf_dim, concat_lora=concat_lora)


def _result(arm: str, ba_list: list[float], f1_list: list[float], **extra) -> dict:
    return {
        "arm": arm,
        "ba_mean": float(np.mean(ba_list)),
        "ba_std": float(np.std(ba_list)),
        "f1_mean": float(np.mean(f1_list)),
        "per_fold_ba": ba_list,
        **extra,
    }


def find_qwen7b() -> str:
    base = ROOT / "model_store" / "huggingface" / "Qwen--Qwen2.5-7B-Instruct"
    for cfg in base.rglob("config.json"):
        return str(cfg.parent)
    raise FileNotFoundError("Qwen7B not found")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["caption", "eval", "all"], default="all")
    ap.add_argument(
        "--arms",
        type=str,
        default="A_text_llm,B_caption_lr,B_concat_lr,C_dynamic_llm",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--cache-tag", type=str, default="")
    ap.add_argument("--topk", type=int, default=15, help="RAG k for text LLM arms")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--vl-model", type=Path, default=None)
    ap.add_argument("--llm-model", type=str, default=None)
    ap.add_argument("--vl-4bit", action="store_true", default=True)
    ap.add_argument("--refresh-captions", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "vlm_caption_pipeline.json")
    cli = ap.parse_args()

    apply_project_cache_env()
    apply_hf_offline_env(True)

    arms = {a.strip() for a in cli.arms.split(",") if a.strip()}
    all_arms = {"A_text_llm", "B_caption_lr", "B_concat_lr", "C_dynamic_llm"}
    unknown = arms - all_arms
    if unknown:
        raise ValueError(f"Unknown arms: {unknown}")

    cache_dir = resolve_cache_dir(cli.cache_tag.strip() or None)
    for fold in range(1, cli.folds + 1):
        if not cache_path(fold, cli.seed, cache_dir).is_file():
            raise FileNotFoundError(f"Missing {cache_path(fold, cli.seed, cache_dir)}")

    need_describe = bool(arms & {"A_text_llm", "B_caption_lr", "B_concat_lr", "C_dynamic_llm"})
    need_dynamic = "C_dynamic_llm" in arms
    need_text = bool(arms & {"A_text_llm", "C_dynamic_llm"})

    t0 = time.time()
    est_min = 0
    if need_describe:
        est_min += 50
    if need_dynamic:
        est_min += 75
    if need_text:
        est_min += 25
    est_min += 5
    print(
        f"\n[plan] arms={sorted(arms)} phase={cli.phase}\n"
        f"       estimated GPU time: ~{est_min//60}h{est_min%60:02d}m (VL+LLM sequential)\n",
        flush=True,
    )

    vl_path = cli.vl_model
    if vl_path is None:
        try:
            vl_path = resolve_vl_dir(None, store=ROOT / "model_store" / "huggingface" / "Qwen--Qwen2.5-VL-7B-Instruct")
        except FileNotFoundError:
            vl_path = Path(
                ROOT / "model_store" / "huggingface"
                / "Qwen--Qwen2.5-VL-7B-Instruct" / "Qwen" / "Qwen2___5-VL-7B-Instruct"
            )

    if cli.phase in ("caption", "all"):
        phase_caption(
            cli.folds, cli.seed, cache_dir, vl_path, cli.vl_4bit, cli.img_size, cli.topk,
            need_describe, need_dynamic, cli.refresh_captions,
        )

    results: list[dict] = []
    if cli.phase in ("eval", "all"):
        if torch.cuda.is_available():
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        llm = None
        if need_text:
            llm = LocalLLM(cli.llm_model or find_qwen7b(), "cuda" if torch.cuda.is_available() else "cpu", load_4bit=True)
        if "B_caption_lr" in arms:
            print("\n=== B_caption_lr ===", flush=True)
            results.append(eval_arm_b(cli.folds, cli.seed, cache_dir, concat_lora=False))
        if "B_concat_lr" in arms:
            print("\n=== B_concat_lr ===", flush=True)
            results.append(eval_arm_b(cli.folds, cli.seed, cache_dir, concat_lora=True))
        if "A_text_llm" in arms:
            print("\n=== A_text_llm ===", flush=True)
            results.append(eval_arm_a(cli.folds, cli.seed, cache_dir, cli.topk, llm))
        if "C_dynamic_llm" in arms:
            print("\n=== C_dynamic_llm ===", flush=True)
            results.append(eval_arm_c(cli.folds, cli.seed, cache_dir, cli.topk, llm))

    elapsed = time.time() - t0
    payload = {
        "experiment": "vlm_caption_pipeline",
        "protocol": "5-fold strict CV; describe cached per image; dynamic per val+fold; masked (no filename in VLM)",
        "class_descriptors_static": CLASS_DESC,
        "cache_dir": str(cache_dir),
        "feat_seed": cli.seed,
        "img_size": cli.img_size,
        "rag_k": cli.topk,
        "arms_run": sorted(arms),
        "elapsed_sec": elapsed,
        "results": results,
        "best": max(results, key=lambda r: r["ba_mean"]) if results else None,
    }
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    cli.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ok] elapsed {elapsed/60:.1f} min -> {cli.out.resolve()}", flush=True)
    if payload["best"]:
        b = payload["best"]
        print(f"     best {b['arm']} BA={b['ba_mean']:.4f}", flush=True)


if __name__ == "__main__":
    main()
