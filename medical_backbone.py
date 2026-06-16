# -*- coding: utf-8 -*-
"""????????HuggingFace??Phikon / Phikon-v2?"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms as T

from model_store_utils import hf_local_dir, sync_hf_repo

# ?? -> HuggingFace repo id
MEDICAL_MODELS: dict[str, str] = {
    "phikon": "owkin/phikon",
    "phikon-v2": "owkin/phikon-v2",
    "owkin/phikon": "owkin/phikon",
    "owkin/phikon-v2": "owkin/phikon-v2",
}


def is_medical_model(name: str) -> bool:
    return name in MEDICAL_MODELS


def resolve_medical_id(name: str) -> str:
    if name not in MEDICAL_MODELS:
        raise ValueError(f"??????: {name}???: {list(MEDICAL_MODELS)}")
    return MEDICAL_MODELS[name]


def _hf_pretrained_source(hf_id: str) -> str:
    local = hf_local_dir(hf_id)
    if local.is_dir() and any(local.iterdir()):
        return str(local)
    sync_hf_repo(hf_id)
    local = hf_local_dir(hf_id)
    if local.is_dir() and any(local.iterdir()):
        return str(local)
    return hf_id


def _hf_download_kwargs(hf_id: str) -> dict:
    kw: dict = {}
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        kw["local_files_only"] = True
    local = hf_local_dir(hf_id)
    if local.is_dir() and any(local.iterdir()):
        return {"pretrained_model_name_or_path": str(local), **kw}
    return kw


class HFPathologyBackbone(nn.Module):
    """HuggingFace ?? ViT??? CLS token ?????"""

    def __init__(self, hf_id: str) -> None:
        super().__init__()
        from transformers import AutoModel

        self.hf_id = hf_id
        src = _hf_pretrained_source(hf_id)
        dl = _hf_download_kwargs(hf_id)
        if "pretrained_model_name_or_path" in dl:
            self.encoder = AutoModel.from_pretrained(dl.pop("pretrained_model_name_or_path"), **dl)
        else:
            self.encoder = AutoModel.from_pretrained(src, **dl)
        self.num_features = int(self.encoder.config.hidden_size)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        out = self.encoder(pixel_values=images)
        return out.last_hidden_state[:, 0]


def get_medical_transform(name: str, input_size: int | None = None) -> Callable[[Image.Image], torch.Tensor]:
    """Phikon AutoImageProcessor stats; optional square resize override (e.g. 518)."""
    from transformers import AutoImageProcessor

    hf_id = resolve_medical_id(name)
    dl = _hf_download_kwargs(hf_id)
    src = dl.get("pretrained_model_name_or_path") or _hf_pretrained_source(hf_id)
    processor = AutoImageProcessor.from_pretrained(
        src, **{k: v for k, v in dl.items() if k != "pretrained_model_name_or_path"}
    )
    mean = tuple(processor.image_mean)
    std = tuple(processor.image_std)
    if input_size is not None and input_size > 0:
        h = w = int(input_size)
    else:
        size = processor.size
        if isinstance(size, dict):
            h = size.get("height") or size.get("shortest_edge") or 224
            w = size.get("width") or size.get("shortest_edge") or 224
        else:
            h = w = int(size)

    return T.Compose(
        [
            T.Resize((h, w)),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )


def load_medical_backbone(name: str, device: torch.device) -> HFPathologyBackbone:
    hf_id = resolve_medical_id(name)
    model = HFPathologyBackbone(hf_id).to(device)
    model.eval()
    return model
