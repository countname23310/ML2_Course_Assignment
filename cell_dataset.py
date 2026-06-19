# -*- coding: utf-8 -*-
"""Dataset classes and data paths for cell-nuclei classification."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data"
CLASS_NAMES = [f"Class_{i}" for i in range(5)]
NUM_CLASSES = len(CLASS_NAMES)


def build_pil_augment() -> T.Compose:
    return T.Compose(
        [
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.RandomRotation(degrees=20),
            T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.03),
        ]
    )


def make_collate(eval_transform, train: bool, pil_augment: T.Compose | None):
    def collate(batch):
        imgs, ys, _ = zip(*batch)
        xs = []
        for im in imgs:
            if train and pil_augment is not None:
                im = pil_augment(im)
            xs.append(eval_transform(im))
        return torch.stack(xs), torch.tensor(ys, dtype=torch.long)

    return collate


class PathLabelDataset(Dataset):
    """Explicit path + label pairs (pseudo-label training must use this, not folder labels)."""

    def __init__(self, paths: list[str] | list[Path], labels: np.ndarray | list[int]) -> None:
        self.paths = [Path(p) for p in paths]
        self.labels = np.asarray(labels, dtype=np.int64)
        if len(self.paths) != len(self.labels):
            raise ValueError(
                f"paths/labels length mismatch: {len(self.paths)} vs {len(self.labels)}"
            )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        img = Image.open(path).convert("RGB")
        return img, int(self.labels[index]), path.name


class SelfTrainPathDataset(Dataset):
    """Dev (hard labels) + frozen pseudo (soft probs + confidence weights)."""

    def __init__(
        self,
        paths: list[str] | list[Path],
        labels: np.ndarray | list[int],
        *,
        weights: np.ndarray | list[float] | None = None,
        soft_probs: np.ndarray | None = None,
        is_pseudo: np.ndarray | list[bool] | None = None,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        self.paths = [Path(p) for p in paths]
        self.labels = np.asarray(labels, dtype=np.int64)
        n = len(self.paths)
        if len(self.labels) != n:
            raise ValueError("paths/labels length mismatch")
        self.weights = np.ones(n, dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32)
        self.is_pseudo = np.zeros(n, dtype=bool) if is_pseudo is None else np.asarray(is_pseudo, dtype=bool)
        if soft_probs is None:
            sp = np.zeros((n, num_classes), dtype=np.float32)
            sp[np.arange(n), self.labels] = 1.0
            self.soft_probs = sp
        else:
            self.soft_probs = np.asarray(soft_probs, dtype=np.float32)
        if len(self.weights) != n or len(self.is_pseudo) != n or self.soft_probs.shape[0] != n:
            raise ValueError("SelfTrainPathDataset field length mismatch")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        img = Image.open(path).convert("RGB")
        return (
            img,
            int(self.labels[index]),
            path.name,
            float(self.weights[index]),
            self.soft_probs[index].astype(np.float32),
            bool(self.is_pseudo[index]),
        )


class CellFewShotDataset(Dataset):
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.samples: list[tuple[Path, int]] = []
        for label_idx, class_name in enumerate(CLASS_NAMES):
            class_dir = self.root / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Missing class dir: {class_dir}")
            for path in sorted(class_dir.glob("*.png")):
                self.samples.append((path, label_idx))
        if not self.samples:
            raise RuntimeError(f"No png under {root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        return Image.open(path).convert("RGB"), label, path.name
