# -*- coding: utf-8 -*-
"""Feed LoRA-feature retrieval neighbors to Qwen text LLM (5-fold CV).

Uses cached LoRA features from lora_rag_cache.py (better retrieval than frozen DINO).

  python lora_rag_cache.py --seeds 42        # first
  python run_lora_rag_llm.py --k 15 --llm-model <local Qwen path>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from tqdm import tqdm

from model_store_utils import apply_project_cache_env
from run_cv_baseline import CLASS_NAMES
from run_rag_cv import LocalLLM, balanced_topk, build_retrieval_prompt, majority_vote

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "runs" / "lora_rag_feats"
NUM_CLASSES = len(CLASS_NAMES)


def cache_path(fold: int, seed: int) -> Path:
    return CACHE_DIR / f"fold{fold}_seed{seed}.npz"


def find_qwen7b() -> str | None:
    base = ROOT / "model_store" / "huggingface" / "Qwen--Qwen2.5-7B-Instruct"
    if base.is_dir():
        for cfg in base.rglob("config.json"):
            return str(cfg.parent)
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42, help="which cached feature seed")
    parser.add_argument("--k", type=int, default=15)
    parser.add_argument("--llm-model", default=None, help="local Qwen path; default auto-find 7B")
    parser.add_argument("--load-4bit", action="store_true", default=True)
    parser.add_argument("--no-4bit", action="store_false", dest="load_4bit")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "lora_rag_llm.json")
    args = parser.parse_args()

    apply_project_cache_env()
    llm_path = args.llm_model or find_qwen7b()
    if llm_path is None:
        raise FileNotFoundError("Qwen7B not found. Run download_qwen7b.py or pass --llm-model")

    for fold in range(1, args.folds + 1):
        if not cache_path(fold, args.seed).is_file():
            raise FileNotFoundError(f"Missing {cache_path(fold, args.seed)}. Run lora_rag_cache.py")

    llm = LocalLLM(llm_path, args.device, load_4bit=args.load_4bit)

    ba_list, f1_list, ba_major = [], [], []
    for fold in range(1, args.folds + 1):
        data = np.load(cache_path(fold, args.seed))
        xt, yt, xv, yv = data["x_train"], data["y_train"], data["x_val"], data["y_val"]

        preds, preds_major = [], []
        for i in tqdm(range(len(xv)), desc=f"fold{fold}", leave=False):
            sims = xt @ xv[i]
            nbr = balanced_topk(sims, yt, args.k, NUM_CLASSES)
            nbr_labels, nbr_sims = yt[nbr], sims[nbr]
            mv = majority_vote(nbr_labels, nbr_sims)
            preds_major.append(mv)
            prompt = build_retrieval_prompt(nbr_labels, nbr_sims)
            pred = llm.predict_label(prompt)
            preds.append(pred if pred is not None else mv)

        ba = balanced_accuracy_score(yv, preds)
        mf1 = f1_score(yv, preds, average="macro")
        ba_list.append(ba)
        f1_list.append(mf1)
        ba_major.append(balanced_accuracy_score(yv, preds_major))
        print(f"Fold {fold} LLM BA={ba:.4f} F1={mf1:.4f} (majority {ba_major[-1]:.4f})", flush=True)

    payload = {
        "experiment": "lora_rag_llm",
        "pipeline": 3,
        "encoder": "LoRA L2 features (cached)",
        "feat_seed": args.seed,
        "k": args.k,
        "llm_model": str(llm_path),
        "load_4bit": args.load_4bit,
        "llm": {
            "ba_mean": float(np.mean(ba_list)),
            "ba_std": float(np.std(ba_list)),
            "f1_mean": float(np.mean(f1_list)),
            "f1_std": float(np.std(f1_list)),
            "per_fold_ba": ba_list,
        },
        "majority_on_lora": {
            "ba_mean": float(np.mean(ba_major)),
            "ba_std": float(np.std(ba_major)),
            "per_fold_ba": ba_major,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\nLoRA+LLM BA={payload['llm']['ba_mean']:.4f}  "
        f"majority {payload['majority_on_lora']['ba_mean']:.4f}  -> {args.out.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
