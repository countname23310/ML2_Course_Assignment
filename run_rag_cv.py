# -*- coding: utf-8 -*-
"""Pipeline 3: RAG retrieval + majority vote / small local LLM (5-fold CV)."""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import timm
import torch
from model_store_utils import apply_project_cache_env, load_timm_backbone
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

from run_cv_baseline import (
    CLASS_NAMES,
    DATA_ROOT,
    CellFewShotDataset,
    _forward_embed,
    freeze_backbone,
    make_collate,
)
from run_cv_baseline import extract_features_loader  # noqa: E402
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
DEFAULT_ENCODER = "vit_small_patch14_dinov2.lvd142m"
DEFAULT_LLM = "Qwen/Qwen2.5-0.5B-Instruct"


def balanced_topk(
    sims: np.ndarray,
    train_labels: np.ndarray,
    k: int,
    num_classes: int = 5,
) -> np.ndarray:
    """Pick up to k neighbors with per-class cap so one class does not dominate."""
    order = np.argsort(-sims)
    per_class_cap = max(1, k // num_classes + 1)
    counts = [0] * num_classes
    picked: list[int] = []
    for idx in order:
        if len(picked) >= k:
            break
        c = int(train_labels[idx])
        if counts[c] >= per_class_cap:
            continue
        picked.append(int(idx))
        counts[c] += 1
    if len(picked) < k:
        for idx in order:
            if idx not in picked:
                picked.append(int(idx))
            if len(picked) >= k:
                break
    return np.asarray(picked[:k], dtype=np.int64)


def majority_vote(neighbor_labels: np.ndarray, neighbor_sims: np.ndarray) -> int:
    weights: dict[int, float] = {}
    for lab, sim in zip(neighbor_labels, neighbor_sims):
        weights[int(lab)] = weights.get(int(lab), 0.0) + float(sim)
    return max(weights, key=weights.get)


def build_retrieval_prompt(neighbor_labels: np.ndarray, neighbor_sims: np.ndarray) -> str:
    vote_w: dict[str, float] = {}
    for lab, sim in zip(neighbor_labels, neighbor_sims):
        name = CLASS_NAMES[int(lab)]
        vote_w[name] = vote_w.get(name, 0.0) + float(sim)
    vote_line = ", ".join(f"{k}={v:.2f}" for k, v in sorted(vote_w.items(), key=lambda x: -x[1]))
    lines = [
        "You classify H&E microscopy cell patches into exactly one label.",
        "Valid labels: Class_0, Class_1, Class_2, Class_3, Class_4.",
        f"Weighted vote from neighbors: {vote_line}",
        "Similar training examples (embedding retrieval):",
    ]
    for i, (lab, sim) in enumerate(zip(neighbor_labels, neighbor_sims), 1):
        lines.append(f"{i}. similarity={sim:.3f} label={CLASS_NAMES[int(lab)]}")
    lines.append("Pick the best label. Reply with ONLY one token like Class_2.")
    return "\n".join(lines)


def parse_class_label(text: str) -> int | None:
    m = re.search(r"Class[_\s]?([0-4])", text, re.I)
    if m:
        return int(m.group(1))
    return None


class LocalLLM:
    def __init__(self, model_id: str, device: str, load_4bit: bool = False) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"Loading LLM: {model_id} (4bit={load_4bit}) ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if load_4bit and device == "cuda":
            from transformers import BitsAndBytesConfig

            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=qcfg,
                device_map="auto",
                trust_remote_code=True,
            )
        else:
            dtype = torch.float16 if device == "cuda" else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=dtype,
                device_map="auto" if device == "cuda" else None,
                trust_remote_code=True,
            )
            if device != "cuda":
                self.model = self.model.to(device)
        self.model.eval()
        self.device = device

    @torch.inference_mode()
    def predict_label(self, prompt: str) -> int | None:
        messages = [
            {"role": "system", "content": "You are a concise medical image classifier."},
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        dev = next(self.model.parameters()).device
        inputs = self.tokenizer([text], return_tensors="pt").to(dev)
        out = self.model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False,
            temperature=None,
        )
        gen = self.tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        return parse_class_label(gen)


def run_fold_rag(
    feats: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    k: int,
    mode: str,
    llm: LocalLLM | None,
) -> tuple[np.ndarray, np.ndarray]:
    train_feats = feats[train_idx]
    train_labels = labels[train_idx]
    preds = []
    for vi in val_idx:
        q = feats[vi : vi + 1]
        sims = (train_feats @ q.T).squeeze(1)
        if train_feats.shape[1] != q.shape[1]:
            sims = np.dot(
                train_feats / np.maximum(np.linalg.norm(train_feats, axis=1, keepdims=True), 1e-8),
                (q / np.maximum(np.linalg.norm(q), 1e-8)).T,
            ).squeeze(1)
        nbr_idx = balanced_topk(sims, train_labels, k)
        nbr_labels = train_labels[nbr_idx]
        nbr_sims = sims[nbr_idx]

        if mode == "majority":
            pred = majority_vote(nbr_labels, nbr_sims)
        elif mode == "llm":
            assert llm is not None
            prompt = build_retrieval_prompt(nbr_labels, nbr_sims)
            pred = llm.predict_label(prompt)
            if pred is None:
                pred = majority_vote(nbr_labels, nbr_sims)
        else:
            raise ValueError(mode)
        preds.append(pred)
    return np.asarray(preds), labels[val_idx]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--encoder", default=DEFAULT_ENCODER)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--modes", default="majority,llm", help="majority,llm")
    parser.add_argument("--llm-model", default=DEFAULT_LLM)
    parser.add_argument(
        "--load-4bit",
        action="store_true",
        help="NF4 ???8GB ???? 7B?? bitsandbytes?",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hf-offline", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "rag_pipeline_results.json")
    args = parser.parse_args()

    if args.hf_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)

    apply_project_cache_env()
    device = torch.device(args.device)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    print(f"Encoder: {args.encoder} | K={args.k} | modes={modes}")
    backbone = load_timm_backbone(args.encoder, num_classes=0).to(device)
    freeze_backbone(backbone)
    data_config = timm.data.resolve_model_data_config(backbone)
    eval_transform = timm.data.create_transform(**data_config, is_training=False)

    dataset = CellFewShotDataset(args.data_root)
    labels = np.array([dataset.samples[i][1] for i in range(len(dataset))])
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=make_collate(eval_transform, False, None),
        pin_memory=device.type == "cuda",
    )
    print("Extracting embeddings ...")
    feats, _ = extract_features_loader(backbone, loader, device)
    del backbone
    torch.cuda.empty_cache()

    llm: LocalLLM | None = None
    if "llm" in modes:
        llm = LocalLLM(args.llm_model, args.device, load_4bit=args.load_4bit)

    results: list[dict] = []
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    for mode in modes:
        if mode == "llm" and llm is None:
            continue
        ba_list, f1_list = [], []
        print(f"\n=== RAG mode: {mode} ===")
        for fold, (tr, va) in enumerate(
            tqdm(list(skf.split(np.zeros(len(labels)), labels)), desc=mode), start=1
        ):
            pred, y_val = run_fold_rag(feats, labels, tr, va, args.k, mode, llm)
            ba_list.append(balanced_accuracy_score(y_val, pred))
            f1_list.append(f1_score(y_val, pred, average="macro"))
        row = {
            "pipeline": 3,
            "encoder": args.encoder,
            "mode": mode,
            "k": args.k,
            "llm_model": args.llm_model if mode == "llm" else None,
            "load_4bit": args.load_4bit if mode == "llm" else None,
            "ba_mean": float(np.mean(ba_list)),
            "ba_std": float(np.std(ba_list)),
            "f1_mean": float(np.mean(f1_list)),
            "f1_std": float(np.std(f1_list)),
            "per_fold_ba": ba_list,
            "per_fold_f1": f1_list,
        }
        print(f"  BA={row['ba_mean']:.4f} +/- {row['ba_std']:.4f}  F1={row['f1_mean']:.4f}")
        results.append(row)

    payload: dict = {"encoder": args.encoder, "k": args.k, "results": results}
    if args.out.exists():
        try:
            old = json.loads(args.out.read_text(encoding="utf-8"))
            seen = {
                (r.get("mode"), r.get("llm_model"), r.get("load_4bit"), r.get("k", old.get("k")))
                for r in old.get("results", [])
            }
            merged = list(old.get("results", []))
            for r in results:
                key = (r.get("mode"), r.get("llm_model"), r.get("load_4bit"), r.get("k", args.k))
                if key not in seen:
                    merged.append(r)
            payload["results"] = merged
        except json.JSONDecodeError:
            pass
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
