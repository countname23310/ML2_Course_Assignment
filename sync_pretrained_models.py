# -*- coding: utf-8 -*-
"""Sync pretrained weights from HF/timm cache into week 15/model_store/.

  python sync_pretrained_models.py
  python sync_pretrained_models.py --timm vit_small_patch14_dinov2.lvd142m
  python sync_pretrained_models.py --hf owkin/phikon-v2 --force
"""
from __future__ import annotations

import argparse

from model_store_utils import (
    DEFAULT_HF_MODELS,
    DEFAULT_TIMM_MODELS,
    MODEL_STORE,
    sync_hf_repo,
    sync_project_models,
    sync_timm_pretrained,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--timm",
        action="append",
        default=[],
        help="timm model name (repeatable); default: project list",
    )
    parser.add_argument("--hf", action="append", default=[], help="HF repo id (repeatable)")
    parser.add_argument("--all", action="store_true", help="sync all default timm+hf models")
    parser.add_argument("--force", action="store_true", help="overwrite existing local copies")
    args = parser.parse_args()

    if args.all or (not args.timm and not args.hf):
        sync_project_models(force=args.force)
    else:
        for name in args.timm:
            sync_timm_pretrained(name, force=args.force)
        for hf_id in args.hf:
            sync_hf_repo(hf_id, force=args.force)

    print(f"\nLocal model store: {MODEL_STORE.resolve()}")


if __name__ == "__main__":
    main()
