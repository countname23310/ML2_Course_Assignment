# -*- coding: utf-8 -*-

"""Pipeline 2: CLIP / OpenCLIP on Week15 cell few-shot (5-fold CV)."""

from __future__ import annotations



import argparse

import json

import os

from pathlib import Path



import numpy as np

import torch

import torch.nn.functional as F

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import balanced_accuracy_score, f1_score

from sklearn.model_selection import StratifiedKFold

from sklearn.preprocessing import StandardScaler

from torch.utils.data import DataLoader, Subset



from week15_data import CLASS_NAMES, DATA_ROOT, CellFewShotDataset, NUM_CLASSES, build_pil_augment



ROOT = Path(__file__).resolve().parent

DEFAULT_CLIP = "ViT-B-32"

DEFAULT_PRETRAINED = "openai"



CLASS_PROMPTS = {

    "Class_0": [

        "a microscopy patch of biological cells, class zero",

        "H&E stained cell image, category 0",

    ],

    "Class_1": [

        "a microscopy patch of biological cells, class one",

        "H&E stained cell image, category 1",

    ],

    "Class_2": [

        "a microscopy patch of biological cells, class two",

        "H&E stained cell image, category 2",

    ],

    "Class_3": [

        "a microscopy patch of biological cells, class three",

        "H&E stained cell image, category 3",

    ],

    "Class_4": [

        "a microscopy patch of biological cells, class four",

        "H&E stained cell image, category 4",

    ],

}



SIMPLE_TEMPLATES = [

    "a photo of {}",

    "a microscopy image of {}",

    "H&E stained {}",

]





def collate_clip(batch, preprocess, train: bool, pil_aug):

    aug = build_pil_augment() if train and pil_aug else None

    xs, ys = [], []

    for pil, y, _ in batch:

        if aug is not None:

            import random

            random.seed(y + len(xs))

            pil = aug(pil)

        xs.append(preprocess(pil))

        ys.append(y)

    return torch.stack(xs), torch.tensor(ys, dtype=torch.long)





@torch.inference_mode()

def encode_images(model, loader, device) -> tuple[np.ndarray, np.ndarray]:

    feats, labels = [], []

    for images, ys in loader:

        images = images.to(device, non_blocking=True)

        f = F.normalize(model.encode_image(images), dim=-1)

        feats.append(f.cpu().numpy())

        labels.extend(ys.tolist())

    return np.concatenate(feats, axis=0), np.asarray(labels)





def build_text_features(model, tokenizer, device, templates: list[str]) -> torch.Tensor:

    protos = []

    for cname in CLASS_NAMES:

        prompts = CLASS_PROMPTS.get(cname, [f"a photo of {cname}"])

        texts = []

        for t in templates:

            for p in prompts:

                texts.append(t.format(p) if "{}" in t else f"{t} {p}")

        tok = tokenizer(texts).to(device)

        tf = model.encode_text(tok)

        tf = F.normalize(tf, dim=-1).mean(dim=0)

        protos.append(F.normalize(tf, dim=-1))

    return torch.stack(protos, dim=0)





@torch.inference_mode()

def zeroshot_predict(model, text_feats: torch.Tensor, loader, device) -> np.ndarray:

    preds = []

    for images, _ in loader:

        images = images.to(device, non_blocking=True)

        imf = F.normalize(model.encode_image(images), dim=-1)

        sim = imf @ text_feats.T

        preds.extend(sim.argmax(dim=1).cpu().tolist())

    return np.asarray(preds)





def fit_lr_probe(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, c: float, seed: int) -> np.ndarray:

    scaler = StandardScaler()

    x_train = scaler.fit_transform(x_train)

    x_val = scaler.transform(x_val)

    clf = LogisticRegression(max_iter=2000, C=c, class_weight="balanced", random_state=seed)

    clf.fit(x_train, y_train)

    return clf.predict(x_val)





def run_cv_method(

    name: str,

    dataset: CellFewShotDataset,

    labels: np.ndarray,

    folds: int,

    seed: int,

    fold_fn,

) -> dict:

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    ba_list, f1_list = [], []

    for fold, (tr, va) in enumerate(skf.split(np.zeros(len(labels)), labels), start=1):

        pred, y_val = fold_fn(fold, tr, va)

        ba_list.append(balanced_accuracy_score(y_val, pred))

        f1_list.append(f1_score(y_val, pred, average="macro"))

        print(f"  [{name}] fold {fold} BA={ba_list[-1]:.3f} F1={f1_list[-1]:.3f}")

    return {

        "method": name,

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

    parser.add_argument("--clip-model", default=DEFAULT_CLIP)

    parser.add_argument("--pretrained", default=DEFAULT_PRETRAINED)

    parser.add_argument("--folds", type=int, default=5)

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--batch-size", type=int, default=32)

    parser.add_argument("--c", type=float, default=1.0)

    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--skip-zeroshot", action="store_true")

    parser.add_argument("--skip-probe", action="store_true")

    parser.add_argument("--out", type=Path, default=ROOT / "clip_pipeline_results.json")

    args = parser.parse_args()

    os.environ.pop("HF_HUB_OFFLINE", None)



    import open_clip
    from model_store_utils import enable_hub_progress
    from tqdm import tqdm

    device = torch.device(args.device)
    enable_hub_progress()
    with tqdm(total=3, desc=f"CLIP {args.clip_model}", unit="step") as bar:
        bar.set_postfix_str("download/load")
        model, _, preprocess = open_clip.create_model_and_transforms(args.clip_model, pretrained=args.pretrained)
        bar.update(1)
        bar.set_postfix_str("tokenizer")
        tokenizer = open_clip.get_tokenizer(args.clip_model)
        bar.update(1)
        bar.set_postfix_str(str(device))
        model = model.to(device).eval()
        bar.update(1)



    dataset = CellFewShotDataset(args.data_root)

    labels = np.array([dataset.samples[i][1] for i in range(len(dataset))])

    results: list[dict] = []



    if not args.skip_zeroshot:

        text_feats = build_text_features(model, tokenizer, device, SIMPLE_TEMPLATES)



        def zs_fold(fold, tr, va):

            val_set = Subset(dataset, va.tolist())

            loader = DataLoader(

                val_set,

                batch_size=args.batch_size,

                shuffle=False,

                num_workers=0,

                collate_fn=lambda b: collate_clip(b, preprocess, False, False),

            )

            pred = zeroshot_predict(model, text_feats, loader, device)

            return pred, labels[va]



        print("\n=== CLIP zero-shot (text prompts) ===")

        results.append(run_cv_method("clip_zeroshot", dataset, labels, args.folds, args.seed, zs_fold))



    if not args.skip_probe:

        def probe_fold(fold, tr, va):

            train_set = Subset(dataset, tr.tolist())

            val_set = Subset(dataset, va.tolist())

            tr_loader = DataLoader(

                train_set,

                batch_size=args.batch_size,

                shuffle=False,

                num_workers=0,

                collate_fn=lambda b: collate_clip(b, preprocess, False, False),

            )

            va_loader = DataLoader(

                val_set,

                batch_size=args.batch_size,

                shuffle=False,

                collate_fn=lambda b: collate_clip(b, preprocess, False, False),

            )

            x_train, y_train = encode_images(model, tr_loader, device)

            x_val, _ = encode_images(model, va_loader, device)

            pred = fit_lr_probe(x_train, y_train, x_val, args.c, args.seed)

            return pred, labels[va]



        print("\n=== CLIP image features + LR (frozen CLIP) ===")

        results.append(run_cv_method("clip_feature_lr", dataset, labels, args.folds, args.seed, probe_fold))



    payload = {

        "pipeline": 2,

        "clip_model": args.clip_model,

        "pretrained": args.pretrained,

        "results": results,

    }

    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nSaved: {args.out}")

    for r in results:

        print(f"  {r['method']}: BA={r['ba_mean']:.4f} +/- {r['ba_std']:.4f}")





if __name__ == "__main__":

    main()

