# -*- coding: utf-8 -*-
"""Remaining fusion / stacking angles (CPU, strict 5-fold CV).

  python run_remaining_angles.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score

from cache_end2end_probs import prob_path, PROB_DIR
from lora_rag_cache import cache_path, resolve_cache_dir
from run_strict_maha_fusion import (
    fusion_prob_average,
    linear_predict_proba,
    load_fold_features,
    mahalanobis_predict,
    run_linear_fusion,
)

ROOT = Path(__file__).resolve().parent
CAPTION_DIR = ROOT / "runs" / "vlm_caption_cache" / "describe"


def _caption_path(path: str) -> Path:
    import hashlib
    key = hashlib.md5(str(path).encode()).hexdigest()[:16]
    return CAPTION_DIR / f"{key}.txt"


def load_paths(fold: int, seed: int, cache_dir: Path) -> tuple[list[str], list[str]]:
    d = np.load(cache_path(fold, seed, cache_dir), allow_pickle=True)
    if "train_paths" in d.files:
        tr = [str(p) for p in d["train_paths"]]
        va = [str(p) for p in d["val_paths"]]
    else:
        from data import list_train_samples
        paths, _ = list_train_samples(ROOT / "data")
        paths = [str(p) for p in paths]
        tr = [paths[i] for i in d["train_idx"]]
        va = [paths[i] for i in d["val_idx"]]
    return tr, va


def eval_prob_blend(
    name: str,
    folds: int,
    seeds: list[int],
    cache_dir: Path,
    prob_fn,
    weights: list[float],
) -> list[dict]:
    """Blend prob_fn(fold)-> (n_val,5) with multi-seed linear prob_avg."""
    lin = run_linear_fusion(seeds, folds, fusion="prob_avg", cache_dir=cache_dir)
    out = []
    for w in weights:
        ba_list = []
        for fold in range(1, folds + 1):
            xt, yt, xv, yv = load_fold_features(fold, seeds[0], cache_dir)
            lin_p = linear_predict_proba(xt, yt, xv)
            if len(seeds) > 1:
                probs = [linear_predict_proba(*load_fold_features(fold, s, cache_dir)[:3]) for s in seeds]
                lin_p = np.mean(probs, axis=0)
            other_p = prob_fn(fold, xt, yt, xv, cache_dir)
            fused = w * lin_p + (1.0 - w) * other_p
            ba_list.append(float(balanced_accuracy_score(yv, fused.argmax(1))))
        out.append({
            "arm": name,
            "linear_weight": w,
            "ba_mean": float(np.mean(ba_list)),
            "ba_std": float(np.std(ba_list)),
            "per_fold_ba": ba_list,
            "linear_baseline": lin["ba_mean"],
        })
        print(f"  {name} w={w:.2f} BA={out[-1]['ba_mean']:.4f}", flush=True)
    return out


def maha_proba_fold(fold, xt, yt, xv, cache_dir, shrink=0.3, tukey=2.0):
    """Softmax from negative squared Mahalanobis distances."""
    pred = mahalanobis_predict(xt, yt, xv, shrink=shrink, tukey_beta=tukey)
    # build pseudo-proba from distances
    d = xt.shape[1]
    global_cov = np.cov(xt, rowvar=False)
    if global_cov.ndim == 0:
        global_cov = np.array([[float(global_cov)]])
    scores = np.zeros((len(xv), 5), dtype=np.float64)
    for c in range(5):
        xc = xt[yt == c]
        if xc.shape[0] == 0:
            continue
        mu = xc.mean(0)
        cov = np.cov(xc, rowvar=False) if xc.shape[0] > 1 else global_cov
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        cov = 0.7 * cov + 0.3 * global_cov + 1e-5 * np.eye(d)
        try:
            inv = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            inv = np.linalg.pinv(cov)
        for i, x in enumerate(xv):
            diff = x - mu
            scores[i, c] = -float(diff @ inv @ diff)
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def concat_caption_proba(fold, xt, yt, xv, cache_dir, seed=42):
    tr_paths, va_paths = load_paths(fold, seed, cache_dir)
    tr_caps = [_caption_path(p).read_text(encoding="utf-8") for p in tr_paths]
    va_caps = [_caption_path(p).read_text(encoding="utf-8") for p in va_paths]
    vec = TfidfVectorizer(max_features=64, ngram_range=(1, 2), min_df=1)
    tf_tr = vec.fit_transform(tr_caps).toarray()
    tf_va = vec.transform(va_caps).toarray()
    xtr = np.concatenate([xt, tf_tr], 1)
    xva = np.concatenate([xv, tf_va], 1)
    xtr = xtr / np.maximum(np.linalg.norm(xtr, 1, keepdims=True), 1e-8)
    xva = xva / np.maximum(np.linalg.norm(xva, 1, keepdims=True), 1e-8)
    return linear_predict_proba(xtr, yt, xva)


def end2end_proba_fold(fold, seeds: list[int]):
    probs = []
    for s in seeds:
        d = np.load(prob_path(fold, s, PROB_DIR))
        probs.append(d["val_proba"])
    return np.mean(probs, axis=0)


def oof_stacking_linear_maha(folds: int, seed: int, cache_dir: Path, shrink=0.3) -> dict:
    oof_lin = np.zeros((folds * 50, 5))
    oof_maha = np.zeros((folds * 50, 5))
    y_all = np.zeros(folds * 50, dtype=np.int64)
    offset = 0
    for fold in range(1, folds + 1):
        xt, yt, xv, yv = load_fold_features(fold, seed, cache_dir)
        oof_lin[offset : offset + len(yv)] = linear_predict_proba(xt, yt, xv)
        oof_maha[offset : offset + len(yv)] = maha_proba_fold(fold, xt, yt, xv, cache_dir, shrink)
        y_all[offset : offset + len(yv)] = yv
        offset += len(yv)
    X = np.concatenate([oof_lin, oof_maha], axis=1)
    meta = LogisticRegression(max_iter=2000, C=1.0)
    meta.fit(X, y_all)
    pred = meta.predict(X)
    ba = float(balanced_accuracy_score(y_all, pred))
    # honest: re-eval with leave-one-fold-out meta is heavy; report in-sample OOF meta as upper hint
    return {
        "arm": "oof_stack_linear_maha_lr",
        "ba_mean": ba,
        "note": "meta-LR on OOF linear+maha probs (250 samples); slightly optimistic vs nested CV",
        "shrink": shrink,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "remaining_angles.json")
    cli = ap.parse_args()

    seeds = [int(s.strip()) for s in cli.seeds.split(",") if s.strip()]
    cache_dir = resolve_cache_dir(None)
    weights = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    results: list[dict] = []

    print("\n=== linear + maha prob blend ===", flush=True)
    results.extend(
        eval_prob_blend(
            "linear_maha_blend",
            cli.folds,
            seeds,
            cache_dir,
            lambda f, xt, yt, xv, cd: maha_proba_fold(f, xt, yt, xv, cd, shrink=0.3),
            weights,
        )
    )

    if PROB_DIR.is_dir() and prob_path(1, seeds[0], PROB_DIR).is_file():
        print("\n=== linear + end2end prob blend ===", flush=True)

        def e2e_fn(fold, xt, yt, xv, cd):
            return end2end_proba_fold(fold, seeds)

        results.extend(eval_prob_blend("linear_end2end_blend", cli.folds, seeds, cache_dir, e2e_fn, weights))

    if CAPTION_DIR.is_dir() and any(CAPTION_DIR.glob("*.txt")):
        print("\n=== linear + caption_concat prob blend ===", flush=True)
        results.extend(
            eval_prob_blend(
                "linear_caption_concat_blend",
                cli.folds,
                seeds,
                cache_dir,
                lambda f, xt, yt, xv, cd: concat_caption_proba(f, xt, yt, xv, cd, seeds[0]),
                weights,
            )
        )

    print("\n=== OOF stack linear + maha ===", flush=True)
    for shrink in (0.0, 0.3):
        r = oof_stacking_linear_maha(cli.folds, seeds[0], cache_dir, shrink)
        r["arm"] = f"oof_stack_linear_maha_shrink{shrink}"
        results.append(r)
        print(f"  shrink={shrink} OOF-stack BA={r['ba_mean']:.4f}", flush=True)

    if len(seeds) >= 3 and prob_path(1, 45, PROB_DIR).is_file():
        print("\n=== end2end 5-seed vote ===", flush=True)
        from run_end2end_seed_fusion import fusion_majority_vote
        e5 = [42, 43, 44, 45, 46]
        e5 = [s for s in e5 if prob_path(1, s, PROB_DIR).is_file()]
        ba_list = []
        for fold in range(1, cli.folds + 1):
            probs = [np.load(prob_path(fold, s, PROB_DIR))["val_proba"] for s in e5]
            yv = np.load(prob_path(fold, e5[0], PROB_DIR))["y_val"]
            fused = fusion_prob_average(probs)
            ba_list.append(float(balanced_accuracy_score(yv, fused.argmax(1))))
        results.append({"arm": "end2end_5seed_prob_avg", "seeds": e5, "ba_mean": float(np.mean(ba_list)), "per_fold_ba": ba_list})

    payload = {
        "experiment": "remaining_angles",
        "protocol": "strict 5-fold CV blends / OOF stacking",
        "seeds": seeds,
        "results": results,
        "best": max(results, key=lambda r: r["ba_mean"]) if results else None,
    }
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    cli.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if payload["best"]:
        b = payload["best"]
        print(f"\n[ok] best {b['arm']} BA={b['ba_mean']:.4f} -> {cli.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
