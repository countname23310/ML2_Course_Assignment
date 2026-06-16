# -*- coding: utf-8 -*-
"""Wait for Qwen2.5-VL-7B download, then run preprocess + 4 modes."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STORE = ROOT / "model_store" / "huggingface" / "Qwen--Qwen2.5-VL-7B-Instruct"
PYTHON = sys.executable


def weights_ready() -> Path | None:
    if not STORE.is_dir():
        return None
    for cfg in STORE.rglob("config.json"):
        d = cfg.parent
        index = d / "model.safetensors.index.json"
        if index.is_file():
            import json

            meta = json.loads(index.read_text(encoding="utf-8"))
            shards = sorted(set(meta.get("weight_map", {}).values()))
            if shards and all((d / s).is_file() and (d / s).stat().st_size > 1_000_000 for s in shards):
                return d
    return None


def main() -> None:
    print("Waiting for Qwen2.5-VL-7B weights ...", flush=True)
    for _ in range(360):
        p = weights_ready()
        if p is not None:
            print(f"Found: {p}", flush=True)
            cmd = [
                PYTHON,
                str(ROOT / "run_rag_vl_cv.py"),
                "--vl-model", str(p),
                "--preprocess",
                "--modes", "zeroshot,rag,rag_image,fewshot",
                "--max-neighbor-images", "6",
                "--k", "15",
                "--out", str(ROOT / "runs" / "rag_vl_7b_v2.json"),
            ]
            print(">>>", " ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)
            return
        time.sleep(30)
    raise TimeoutError("7B download not ready after 3 hours")


if __name__ == "__main__":
    main()
