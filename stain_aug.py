# -*- coding: utf-8 -*-
"""HED color augmentation for H&E histopathology patches (from reference pipeline)."""
from __future__ import annotations

import numpy as np
from PIL import Image

HE_STAIN_MATRIX = np.array(
    [
        [0.65, 0.70, 0.29],
        [0.07, 0.99, 0.11],
        [0.27, 0.57, 0.78],
    ],
    dtype=np.float32,
)
HE_STAIN_INV = np.linalg.inv(HE_STAIN_MATRIX).astype(np.float32)


class HEDColorJitter:
    """PIL in/out HED-space stain jitter for H&E thumbnails."""

    def __init__(self, sigma: float = 0.05, bias: float = 0.02, p: float = 0.8):
        self.sigma = sigma
        self.bias = bias
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if np.random.rand() > self.p:
            return img
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
        h, w, _ = arr.shape
        eps = 1.0
        od = -np.log10((arr + eps) / 256.0)
        od_flat = od.reshape(-1, 3)
        stains = od_flat @ HE_STAIN_INV
        alpha = np.random.uniform(1.0 - self.sigma, 1.0 + self.sigma, size=(1, 3)).astype(
            np.float32
        )
        beta = np.random.uniform(-self.bias, self.bias, size=(1, 3)).astype(np.float32)
        stains = stains * alpha + beta
        od_new = (stains @ HE_STAIN_MATRIX).reshape(h, w, 3)
        intensity = np.power(10.0, -od_new) * 256.0 - eps
        intensity = np.clip(intensity, 0, 255).astype(np.uint8)
        return Image.fromarray(intensity)
