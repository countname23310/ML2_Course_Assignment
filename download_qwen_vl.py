# -*- coding: utf-8 -*-
"""Download Qwen2.5-VL (3B or 7B) via ModelScope or Hugging Face.

  python download_qwen_vl.py --size 7b
  python download_qwen_vl.py --size 7b --source huggingface
  python download_qwen_vl.py --size 7b --source huggingface --hf-endpoint https://hf-mirror.com
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from model_store_utils import (
    apply_project_cache_env,
    find_vl_model_dir,
    verify_vl_weights,
)

ROOT = Path(__file__).resolve().parent

MODELS = {
    "3b": "Qwen/Qwen2.5-VL-3B-Instruct",
    "7b": "Qwen/Qwen2.5-VL-7B-Instruct",
}


def download_modelscope(model_id: str, dest: Path, *, missing: list[str] | None = None) -> Path:
    from modelscope import snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
    if missing:
        for shard in missing:
            print(f"[ModelScope] downloading {shard} ...", flush=True)
            snapshot_download(model_id, cache_dir=str(dest), allow_file_pattern=shard)
    else:
        print(f"[ModelScope] downloading {model_id} ...", flush=True)
        snapshot_download(model_id, cache_dir=str(dest))
    d = find_vl_model_dir(model_id)
    if d is None:
        raise FileNotFoundError(f"ModelScope finished but no model dir for {model_id}")
    print(f"[ModelScope] Downloaded -> {d.resolve()}", flush=True)
    return d


def download_huggingface(model_id: str, *, force: bool = False) -> Path:
    from model_store_utils import (
        apply_project_cache_env,
        download_missing_shards,
        hf_local_dir,
        sync_hf_repo,
    )

    apply_project_cache_env()
    dest = hf_local_dir(model_id)
    dest.mkdir(parents=True, exist_ok=True)

    # Prefer mirror when huggingface.co is unreachable (common on CN clusters).
    if not os.environ.get("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print("[HF] HF_ENDPOINT not set; using https://hf-mirror.com", flush=True)

    try:
        sync_hf_repo(model_id, force=force)
    except Exception as e:
        print(f"[HF] sync failed ({e}); shard resume ...", flush=True)

    d = find_vl_model_dir(model_id)
    if d is None:
        raise FileNotFoundError(
            f"HuggingFace download failed for {model_id} (no local weights). "
            "This cluster cannot reach huggingface.co / hf-mirror.com. "
            "Use: python download_qwen_vl.py --size 7b --source modelscope"
        )

    ok, bad = verify_vl_weights(d)
    if not ok:
        print(f"[HF] missing shards {bad}; downloading individually ...", flush=True)
        download_missing_shards(model_id, d, force=force)
        ok, bad = verify_vl_weights(d)
        if not ok:
            raise RuntimeError(f"Still incomplete after shard download: {bad}")

    print(f"[HuggingFace] Downloaded -> {d.resolve()}", flush=True)
    return d


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Qwen2.5-VL weights")
    parser.add_argument("--size", choices=["3b", "7b"], default="3b")
    parser.add_argument("--model-id", default=None, help="override HF repo id")
    parser.add_argument(
        "--source",
        choices=["modelscope", "huggingface", "hf", "auto"],
        default="modelscope",
        help="download backend (default modelscope; auto = HF then ModelScope)",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="ModelScope cache dir only (HF uses model_store/huggingface/)",
    )
    parser.add_argument("--force", action="store_true", help="re-download (HF only)")
    parser.add_argument("--verify", action="store_true", help="only check local shards")
    parser.add_argument(
        "--hf-endpoint",
        default=None,
        help="e.g. https://hf-mirror.com when huggingface.co is slow",
    )
    args = parser.parse_args()

    model_id = args.model_id or MODELS[args.size]
    source = "huggingface" if args.source == "hf" else args.source

    if source == "huggingface" and not os.environ.get("HF_ENDPOINT"):
        print(
            "[warn] --source huggingface on isolated clusters often fails. "
            "Prefer: --source modelscope",
            flush=True,
        )
    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint

    if args.verify:
        slug = ROOT / "model_store" / "huggingface" / model_id.replace("/", "--")
        d = find_vl_model_dir(model_id)
        print(f"[verify] store={slug}", flush=True)
        if slug.is_dir():
            for cfg in sorted(slug.rglob("config.json")):
                sub = cfg.parent
                ok, bad = verify_vl_weights(sub)
                tag = "OK" if ok else f"missing {bad}"
                print(f"  {sub}: {tag}", flush=True)
        if d is None:
            print(f"[verify] no complete model dir for {model_id}", flush=True)
            raise SystemExit(1)
        ok, bad = verify_vl_weights(d)
        print(f"[verify] using {d}", flush=True)
        if ok:
            print("[verify] all shards OK", flush=True)
        else:
            print(f"[verify] still missing/incomplete: {bad}", flush=True)
            raise SystemExit(1)
        return

    if source == "modelscope":
        default_dest = (
            ROOT
            / "model_store"
            / "huggingface"
            / model_id.replace("/", "--")
        )
        dest = args.dest or default_dest
        download_modelscope(model_id, dest)
    elif source == "auto":
        default_dest = ROOT / "model_store" / "huggingface" / model_id.replace("/", "--")
        try:
            download_huggingface(model_id, force=args.force)
        except Exception as e:
            print(f"[auto] HF failed ({e}); falling back to ModelScope ...", flush=True)
            download_modelscope(model_id, default_dest)
    else:
        download_huggingface(model_id, force=args.force)

    d = find_vl_model_dir(model_id)
    if d is None:
        slug = ROOT / "model_store" / "huggingface" / model_id.replace("/", "--")
        print(f"[verify] no model dir under {slug}", flush=True)
        raise SystemExit(1)
    ok, bad = verify_vl_weights(d)
    if ok:
        print(f"[verify] all shards OK under {d}", flush=True)
    else:
        print(f"[verify] still missing/incomplete: {bad}", flush=True)
        if source in ("modelscope", "auto"):
            print("[verify] retrying missing shards via ModelScope ...", flush=True)
            slug = ROOT / "model_store" / "huggingface" / model_id.replace("/", "--")
            download_modelscope(model_id, slug, missing=bad)
            ok, bad = verify_vl_weights(find_vl_model_dir(model_id) or d)
        if ok:
            print(f"[verify] all shards OK under {find_vl_model_dir(model_id)}", flush=True)
        else:
            print(
                "Retry:\n"
                "  pip install modelscope\n"
                "  python download_qwen_vl.py --size 7b --source modelscope",
                flush=True,
            )
            raise SystemExit(1)


if __name__ == "__main__":
    main()
