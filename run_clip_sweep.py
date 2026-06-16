# -*- coding: utf-8 -*-
"""Pipeline 2 sweep: prompts x shots x methods x (optional) CLIP/SigLIP backbones."""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Subset

from run_cv_baseline import CLASS_NAMES, DATA_ROOT, CellFewShotDataset, NUM_CLASSES
from run_clip_cv import collate_clip, encode_images, zeroshot_predict

ROOT = Path(__file__).resolve().parent

# ---------- prompt strategies (per Class_X) ----------
PROMPT_STRATEGIES: dict[str, dict[str, list[str]]] = {
    "simple": {
        c: [f"a photo of {c}"] for c in CLASS_NAMES
    },
    "class_id": {
        c: [c, f"image labeled {c}", f"category {c.split('_')[1]}"] for c in CLASS_NAMES
    },
    "microscopy": {
        "Class_0": [
            "H&E stained microscopy patch of cells, morphological type 0",
            "histopathology cell cluster, class zero",
        ],
        "Class_1": [
            "H&E stained microscopy patch of cells, morphological type 1",
            "histopathology cell cluster, class one",
        ],
        "Class_2": [
            "H&E stained microscopy patch of cells, morphological type 2",
            "histopathology cell cluster, class two",
        ],
        "Class_3": [
            "H&E stained microscopy patch of cells, morphological type 3",
            "histopathology cell cluster, class three",
        ],
        "Class_4": [
            "H&E stained microscopy patch of cells, morphological type 4",
            "histopathology cell cluster, class four",
        ],
    },
    "microscopy_short": {
        c: [f"microscopy cells {c}", f"H&E patch {c}"] for c in CLASS_NAMES
    },
    "n/a": {c: [c] for c in CLASS_NAMES},
    "ensemble_desc": {
        c: [
            f"a photo of {c}",
            f"a microscopy image of {c}",
            f"H&E stained cell patch, {c}",
            f"biological cell tissue, {c}",
        ]
        for c in CLASS_NAMES
    },
}

TEMPLATE_SETS: dict[str, list[str]] = {
    "single": ["{}"],
    "clip_std": ["a photo of {}"],
    "multi3": ["a photo of {}", "a microscopy image of {}", "H&E stained {}"],
    "multi5": [
        "a photo of {}",
        "a blurry photo of {}",
        "a cropped photo of {}",
        "a microscopy image of {}",
        "H&E stained {}",
    ],
}


def build_text_features(
    model,
    tokenizer,
    device: torch.device,
    class_prompts: dict[str, list[str]],
    templates: list[str],
) -> torch.Tensor:
    protos = []
    for cname in CLASS_NAMES:
        texts: list[str] = []
        for base in class_prompts.get(cname, [cname]):
            for t in templates:
                texts.append(t.format(base) if "{}" in t else f"{t} {base}")
        tok = tokenizer(texts).to(device)
        with torch.no_grad():
            tf = model.encode_text(tok)
            tf = F.normalize(tf, dim=-1).mean(dim=0)
            protos.append(F.normalize(tf, dim=-1))
    return torch.stack(protos, dim=0)


def subsample_shots(
    train_idx: np.ndarray,
    labels: np.ndarray,
    shots_per_class: int,
    seed: int,
    fold: int,
) -> np.ndarray:
    """Keep at most `shots_per_class` indices per class from train_idx."""
    rng = random.Random(seed + fold * 1000 + shots_per_class)
    picked: list[int] = []
    for c in range(NUM_CLASSES):
        pool = train_idx[labels[train_idx] == c]
        if len(pool) == 0:
            continue
        k = min(shots_per_class, len(pool))
        choice = rng.sample(pool.tolist(), k)
        picked.extend(choice)
    return np.asarray(picked, dtype=np.int64)


def fit_lr(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, c: float, seed: int) -> np.ndarray:
    scaler = StandardScaler()
    xt = scaler.fit_transform(x_train)
    xv = scaler.transform(x_val)
    clf = LogisticRegression(max_iter=2000, C=c, class_weight="balanced", random_state=seed)
    clf.fit(xt, y_train)
    return clf.predict(xv)


def fit_knn(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, k: int) -> np.ndarray:
    clf = KNeighborsClassifier(n_neighbors=k, weights="distance", metric="cosine")
    clf.fit(x_train, y_train)
    return clf.predict(x_val)


def predict_prototype(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray) -> np.ndarray:
    """Class = nearest cosine centroid in CLIP feature space."""
    centroids = []
    for c in range(NUM_CLASSES):
        mask = y_train == c
        if mask.sum() == 0:
            centroids.append(np.zeros(x_train.shape[1], dtype=np.float32))
        else:
            centroids.append(x_train[mask].mean(axis=0))
    C = np.stack(centroids, axis=0)
    C = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-8)
    xn = x_val / np.maximum(np.linalg.norm(x_val, axis=1, keepdims=True), 1e-8)
    sim = xn @ C.T
    return sim.argmax(axis=1)


def parse_models(s: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            m, p = part.split(":", 1)
            out.append((m.strip(), p.strip()))
        else:
            out.append((part, "openai"))
    return out


def run_one_config(
    *,
    model,
    tokenizer,
    preprocess,
    device,
    dataset,
    labels: np.ndarray,
    feats: np.ndarray,
    folds: int,
    seed: int,
    batch_size: int,
    c: float,
    k: int,
    backbone: str,
    pretrained: str,
    prompt_name: str,
    template_name: str,
    mode: str,
    shots: int | None,
) -> dict:
    class_prompts = PROMPT_STRATEGIES.get(prompt_name, PROMPT_STRATEGIES["simple"])
    templates = TEMPLATE_SETS.get(template_name, TEMPLATE_SETS["single"])
    tag = f"{backbone}|{prompt_name}|tpl_{template_name}|{mode}"
    if shots is not None:
        tag += f"|{shots}shot"

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    ba_list, f1_list = [], []

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels), start=1):
        if mode == "zeroshot":
            text_feats = build_text_features(model, tokenizer, device, class_prompts, templates)
            val_set = Subset(dataset, val_idx.tolist())
            loader = DataLoader(
                val_set,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,
                collate_fn=lambda b: collate_clip(b, preprocess, False, False),
            )
            pred = zeroshot_predict(model, text_feats, loader, device)
            y_val = labels[val_idx]
        else:
            assert shots is not None
            sub_tr = subsample_shots(train_idx, labels, shots, seed, fold)
            x_train = feats[sub_tr]
            y_train = labels[sub_tr]
            x_val = feats[val_idx]
            y_val = labels[val_idx]

            if mode == "lr":
                pred = fit_lr(x_train, y_train, x_val, c, seed)
            elif mode == "knn":
                pred = fit_knn(x_train, y_train, x_val, k=min(k, len(sub_tr)))
            elif mode == "prototype":
                pred = predict_prototype(x_train, y_train, x_val)
            else:
                raise ValueError(mode)

            y_val = labels[val_idx]

        ba_list.append(balanced_accuracy_score(y_val, pred))
        f1_list.append(f1_score(y_val, pred, average="macro"))

    return {
        "backbone": backbone,
        "pretrained": pretrained,
        "prompt_strategy": prompt_name,
        "templates": template_name,
        "mode": mode,
        "shots_per_class": shots,
        "tag": tag,
        "ba_mean": float(np.mean(ba_list)),
        "ba_std": float(np.std(ba_list)),
        "f1_mean": float(np.mean(f1_list)),
        "f1_std": float(np.std(f1_list)),
        "per_fold_ba": ba_list,
        "per_fold_f1": f1_list,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--models",
        type=str,
        default="ViT-B-32:openai",
        help="comma: Model:pretrained e.g. ViT-B-32:openai,ViT-B-16-SigLIP:webli",
    )
    parser.add_argument("--prompts", type=str, default="all", help="comma names or all")
    parser.add_argument("--templates", type=str, default="multi3", help="comma names or all")
    parser.add_argument("--shots", type=str, default="5,10,25,50", help="per-class shots; 50=full train fold")
    parser.add_argument("--modes", type=str, default="zeroshot,lr,knn,prototype")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "clip_sweep_results.json")
    args = parser.parse_args()
    os.environ.pop("HF_HUB_OFFLINE", None)

    import open_clip

    if args.prompts == "all":
        prompt_names = [k for k in PROMPT_STRATEGIES if k != "n/a"]
    else:
        prompt_names = [p.strip() for p in args.prompts.split(",") if p.strip() != "n/a"]
    template_names = list(TEMPLATE_SETS) if args.templates == "all" else [t.strip() for t in args.templates.split(",")]
    shot_list = [int(x) for x in args.shots.split(",")]
    modes = [m.strip() for m in args.modes.split(",")]
    model_list = parse_models(args.models)

    device = torch.device(args.device)
    dataset = CellFewShotDataset(args.data_root)
    labels = np.array([dataset.samples[i][1] for i in range(len(dataset))])

    all_rows: list[dict] = []
    if args.out.exists():
        try:
            all_rows = json.loads(args.out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            all_rows = []

    for backbone, pretrained in model_list:
        print(f"\n{'#'*60}\nLoad {backbone} ({pretrained})\n{'#'*60}")
        model, _, preprocess = open_clip.create_model_and_transforms(backbone, pretrained=pretrained)
        tokenizer = open_clip.get_tokenizer(backbone)
        model = model.to(device).eval()

        full_loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=lambda b: collate_clip(b, preprocess, False, False),
        )
        print("Encoding all images once ...")
        feats, _ = encode_images(model, full_loader, device)

        for prompt_name in prompt_names:
            if prompt_name not in PROMPT_STRATEGIES:
                print(f"Skip unknown prompt: {prompt_name}")
                continue
            for template_name in template_names:
                if template_name not in TEMPLATE_SETS:
                    continue

                if "zeroshot" in modes:
                    print(f"\n>> ZS {backbone} | {prompt_name} | {template_name}")
                    row = run_one_config(
                        model=model,
                        tokenizer=tokenizer,
                        preprocess=preprocess,
                        device=device,
                        dataset=dataset,
                        labels=labels,
                        feats=feats,
                        folds=args.folds,
                        seed=args.seed,
                        batch_size=args.batch_size,
                        c=args.c,
                        k=args.k,
                        backbone=backbone,
                        pretrained=pretrained,
                        prompt_name=prompt_name,
                        template_name=template_name,
                        mode="zeroshot",
                        shots=None,
                    )
                    print(f"   BA={row['ba_mean']:.4f}")
                    all_rows.append(row)
                    args.out.write_text(json.dumps(all_rows, indent=2, ensure_ascii=False), encoding="utf-8")

        # Few-shot image methods: prompts/templates N/A (run once per backbone)
        if any(m in modes for m in ("lr", "knn", "prototype")):
            for shots in shot_list:
                for mode in modes:
                    if mode == "zeroshot":
                        continue
                    print(f"\n>> {mode} {shots}shot | {backbone}")
                    row = run_one_config(
                        model=model,
                        tokenizer=tokenizer,
                        preprocess=preprocess,
                        device=device,
                        dataset=dataset,
                        labels=labels,
                        feats=feats,
                        folds=args.folds,
                        seed=args.seed,
                        batch_size=args.batch_size,
                        c=args.c,
                        k=args.k,
                        backbone=backbone,
                        pretrained=pretrained,
                        prompt_name="n/a",
                        template_name="n/a",
                        mode=mode,
                        shots=shots,
                    )
                    print(f"   BA={row['ba_mean']:.4f}")
                    all_rows.append(row)
                    args.out.write_text(
                        json.dumps(all_rows, indent=2, ensure_ascii=False), encoding="utf-8"
                    )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ranked = sorted(all_rows, key=lambda r: r.get("ba_mean", 0), reverse=True)
    print("\n=== Top 10 by BA ===")
    for r in ranked[:10]:
        print(f"  {r['ba_mean']:.4f}  {r['tag']}")
    print(f"\nTotal configs: {len(all_rows)}  ->  {args.out}")


if __name__ == "__main__":
    main()
