# -*- coding: utf-8 -*-
"""Download Qwen2.5-7B-Instruct via ModelScope (works when HF mirror fails)."""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_DEST = ROOT / "model_store" / "huggingface" / "Qwen--Qwen2.5-7B-Instruct"


def download(dest: Path) -> Path:
    from modelscope import snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
    local = snapshot_download("Qwen/Qwen2.5-7B-Instruct", cache_dir=str(dest))
    model_dir = Path(local)
    print(f"Downloaded -> {model_dir.resolve()}")
    return model_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    args = parser.parse_args()
    download(args.dest)


if __name__ == "__main__":
    main()
