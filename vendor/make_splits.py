# -*- coding: utf-8 -*-
"""Stratified dev / frozen_test split (200 / 50)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from data import CLASS_NAMES, list_train_samples


def make_split(
    train_dir: str | Path,
    out_dir: str | Path,
    *,
    test_size: float = 0.2,
    seed: int = 42,
) -> dict:
    paths, labels = list_train_samples(train_dir)
    paths = [str(p) for p in paths]
    labels = labels.tolist()

    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    (dev_idx, frozen_idx), = sss.split(np.arange(len(labels)), labels)

    payload = {
        "seed": seed,
        "test_size": test_size,
        "n_total": len(labels),
        "n_dev": len(dev_idx),
        "n_frozen": len(frozen_idx),
        "class_names": CLASS_NAMES,
        "dev": {
            "paths": [paths[i] for i in dev_idx],
            "labels": [labels[i] for i in dev_idx],
        },
        "frozen_test": {
            "paths": [paths[i] for i in frozen_idx],
            "labels": [labels[i] for i in frozen_idx],
        },
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    split_path = out / f"split_seed{seed}.json"
    split_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[ok] dev={payload['n_dev']} frozen={payload['n_frozen']} -> {split_path}")
    return payload


def load_split(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", default="../data")
    ap.add_argument("--out_dir", default="../runs/self_train")
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    make_split(args.train_dir, args.out_dir, test_size=args.test_size, seed=args.seed)


if __name__ == "__main__":
    main()
