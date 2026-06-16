# -*- coding: utf-8 -*-
"""Run RAG with local Qwen2.5-7B (4bit) after ModelScope download."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable

QWEN_DIRS = [
    ROOT / "model_store" / "huggingface" / "Qwen--Qwen2.5-7B-Instruct" / "Qwen" / "Qwen2.5-7B-Instruct",
    ROOT / "model_store" / "huggingface" / "Qwen--Qwen2.5-7B-Instruct",
]


def find_qwen_dir() -> Path | None:
    base = ROOT / "model_store" / "huggingface" / "Qwen--Qwen2.5-7B-Instruct"
    candidates = list(base.rglob("config.json")) if base.is_dir() else []
    for cfg in candidates:
        return cfg.parent
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=15)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "rag_qwen7b_k15.json")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()

    model_dir = find_qwen_dir()
    if model_dir is None:
        print("Qwen not found locally. Run: python download_qwen7b.py")
        sys.exit(1)

    if args.download_only:
        print(f"Model ready: {model_dir}")
        return

    cmd = [
        PYTHON,
        str(ROOT / "run_rag_cv.py"),
        "--modes", "llm",
        "--llm-model", str(model_dir),
        "--load-4bit",
        "--k", str(args.k),
        "--out", str(args.out),
    ]
    print(">>>", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
