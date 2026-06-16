# -*- coding: utf-8 -*-
"""Local model store: sync HF/timm cache -> week 15/model_store, load offline."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import timm
import torch
import torch.nn as nn
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
MODEL_STORE = ROOT / "model_store"
TIMM_STORE = MODEL_STORE / "timm"
HF_STORE = MODEL_STORE / "huggingface"
HF_CACHE = MODEL_STORE / "hf_cache"
HF_HUB_DIR = HF_CACHE / "hub"
TORCH_HOME_DIR = MODEL_STORE / "torch"
CHECKPOINT_STORE = MODEL_STORE / "checkpoints"

# timm names used in this project
DEFAULT_TIMM_MODELS = [
    "vit_small_patch14_dinov2.lvd142m",
    "vit_base_patch16_224.dino",
    "vit_base_patch14_dinov2.lvd142m",
]

DEFAULT_HF_MODELS = [
    "owkin/phikon-v2",
    "owkin/phikon",
]


def _timm_dir(model_name: str) -> Path:
    return TIMM_STORE / model_name.replace("/", "_")


def timm_weights_path(model_name: str) -> Path:
    return _timm_dir(model_name) / "model.safetensors"


def find_timm_weights(model_name: str) -> Path | None:
    """Return existing timm weight file under model_store/timm/."""
    d = _timm_dir(model_name)
    if not d.is_dir():
        return None
    for name in ("model.safetensors", "pytorch_model.bin", "model.pth"):
        p = d / name
        if p.is_file() and p.stat().st_size > 1_000_000:
            return p
    for p in sorted(d.glob("*.safetensors")) + sorted(d.glob("*.pth")) + sorted(d.glob("*.bin")):
        if p.is_file() and p.stat().st_size > 1_000_000:
            return p
    return None


def _timm_offline_hint(model_name: str) -> str:
    dest = _timm_dir(model_name)
    return (
        f"Place DINO weights offline at:\n"
        f"  {dest / 'model.safetensors'}\n"
        f"Sync from a machine with internet:\n"
        f"  python sync_pretrained_models.py --timm {model_name}\n"
        f"Then upload model_store/timm/{model_name.replace('/', '_')}/ to the server."
    )


def timm_meta_path(model_name: str) -> Path:
    return _timm_dir(model_name) / "meta.json"


def hf_local_dir(hf_id: str) -> Path:
    return HF_STORE / hf_id.replace("/", "--")


def verify_vl_weights(model_dir: Path, min_shard_mb: float = 100.0) -> tuple[bool, list[str]]:
    """Return (ok, missing_or_tiny_shard_names)."""
    model_dir = Path(model_dir)
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        meta = json.loads(index.read_text(encoding="utf-8"))
        shards = sorted(set(meta.get("weight_map", {}).values()))
    else:
        shards = sorted(p.name for p in model_dir.glob("model-*.safetensors"))
    if not shards:
        return False, ["no .safetensors shards found"]
    bad: list[str] = []
    min_bytes = int(min_shard_mb * 1024 * 1024)
    for s in shards:
        p = model_dir / s
        if not p.is_file() or p.stat().st_size < min_bytes:
            bad.append(s)
    return len(bad) == 0, bad


def find_vl_model_dir(
    hf_id: str | None = None,
    *,
    store: Path | None = None,
    root: Path = ROOT,
) -> Path | None:
    """Find a VL checkpoint dir that has config + weight index/shards."""
    stores: list[Path] = []
    if store is not None:
        stores.append(Path(store))
    elif hf_id:
        stores.append(hf_local_dir(hf_id))
    else:
        return None

    candidates: list[tuple[bool, int, Path]] = []
    for slug in stores:
        if not slug.is_dir():
            continue
        for cfg in slug.rglob("config.json"):
            d = cfg.parent
            if not (d / "model.safetensors.index.json").is_file() and not list(
                d.glob("model-*.safetensors")
            ):
                continue
            ok, bad = verify_vl_weights(d)
            candidates.append((ok, -len(bad), d))

    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    best_ok, _, best = candidates[0]
    return best if best_ok else None


def resolve_vl_dir(hint: str | Path | None = None, *, store: Path | None = None) -> Path:
    """Resolve VL model dir; prefer complete weights over config-only stubs."""
    if hint:
        p = Path(hint)
        if (p / "config.json").is_file():
            ok, bad = verify_vl_weights(p)
            if ok:
                return p
            raise FileNotFoundError(f"VL weights incomplete at {p}: missing {bad}")

    if store is not None and store.is_dir():
        found = find_vl_model_dir(store=store)
        if found is not None:
            return found

    raise FileNotFoundError(
        "VL model not found or weights incomplete. "
        "Run: python download_qwen_vl.py --size 7b && python download_qwen_vl.py --size 7b --verify"
    )


def ensure_model_store() -> None:
    for d in (TIMM_STORE, HF_STORE, HF_CACHE, HF_HUB_DIR, TORCH_HOME_DIR, CHECKPOINT_STORE):
        d.mkdir(parents=True, exist_ok=True)


def enable_hub_progress() -> None:
    """Show HuggingFace download progress bars (unless user disabled globally)."""
    os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)
    os.environ.pop("HF_HUB_DISABLE_TELEMETRY", None)
    try:
        from huggingface_hub.utils import enable_progress_bars

        enable_progress_bars()
    except Exception:
        pass


def _copyfile_with_progress(src: Path, dst: Path, desc: str = "Copy") -> None:
    """Copy large weight files with a byte progress bar."""
    src, dst = Path(src), Path(dst)
    total = src.stat().st_size
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as fsrc, open(dst, "wb") as fdst, tqdm(
        total=total, unit="B", unit_scale=True, unit_divisor=1024, desc=desc, leave=False
    ) as bar:
        while True:
            chunk = fsrc.read(1024 * 1024)
            if not chunk:
                break
            fdst.write(chunk)
            bar.update(len(chunk))


def _hf_download_file(repo_id: str, filename: str) -> Path:
    """Download one HF file with hub progress bar enabled."""
    enable_hub_progress()
    from huggingface_hub import hf_hub_download

    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        cache_dir=str(HF_HUB_DIR),
    )
    return Path(path)


def apply_project_cache_env() -> Path:
    """Route HF / torch hub downloads into week 15/model_store (not C: user cache)."""
    ensure_model_store()
    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_HUB_DIR)
    os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE / "transformers")
    os.environ["TORCH_HOME"] = str(TORCH_HOME_DIR)
    enable_hub_progress()
    return MODEL_STORE


def _hf_hub_roots() -> list[Path]:
    roots = [HF_HUB_DIR]
    legacy = Path.home() / ".cache" / "huggingface" / "hub"
    if legacy != HF_HUB_DIR and legacy.is_dir():
        roots.append(legacy)
    return roots


def _find_hf_cached_file(repo_id: str, filename: str = "model.safetensors") -> Path | None:
    apply_project_cache_env()
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(repo_id, filename, cache_dir=str(HF_HUB_DIR))
        if cached and Path(cached).is_file():
            return Path(cached)
    except Exception:
        pass
    slug = "models--" + repo_id.replace("/", "--")
    for hub in _hf_hub_roots():
        for p in (hub / slug).rglob(filename):
            if p.is_file():
                return p
    return None


def sync_timm_pretrained(model_name: str, force: bool = False) -> Path:
    """Copy or download timm weights into model_store/timm/ (project-local)."""
    apply_project_cache_env()
    ensure_model_store()
    dest = timm_weights_path(model_name)
    meta = timm_meta_path(model_name)
    existing = find_timm_weights(model_name)
    if existing is not None and not force:
        tqdm.write(f"[timm] cached {model_name} -> {existing}")
        return existing

    offline = os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"

    dest.parent.mkdir(parents=True, exist_ok=True)
    cfg = timm.models.get_pretrained_cfg(model_name)
    hf_id = getattr(cfg, "hf_hub_id", None) or f"timm/{model_name}"

    src = _find_hf_cached_file(hf_id, "model.safetensors")
    if src is None:
        pth_name = "pytorch_model.bin"
        src = _find_hf_cached_file(hf_id, pth_name)
        if src is None:
            if offline:
                raise FileNotFoundError(
                    f"[timm] offline and no local weights for {model_name}.\n{_timm_offline_hint(model_name)}"
                )
            tqdm.write(f"[timm] downloading {model_name} ({hf_id}) ...")
            try:
                src = _hf_download_file(hf_id, "model.safetensors")
            except Exception as e:
                if offline:
                    raise FileNotFoundError(
                        f"[timm] offline download blocked for {model_name}: {e}\n{_timm_offline_hint(model_name)}"
                    ) from e
                try:
                    src = _hf_download_file(hf_id, pth_name)
                except Exception as e2:
                    raise FileNotFoundError(
                        f"[timm] cannot download {model_name} ({hf_id}): {e2}\n{_timm_offline_hint(model_name)}"
                    ) from e2
            _copyfile_with_progress(src, dest.parent / src.name, desc=f"Save {model_name}")
            dest = dest.parent / src.name
        else:
            _copyfile_with_progress(src, dest.parent / pth_name, desc=f"Cache {model_name}")
            dest = dest.parent / pth_name
    else:
        _copyfile_with_progress(src, dest, desc=f"Cache {model_name}")

    meta.write_text(
        json.dumps(
            {
                "model_name": model_name,
                "hf_hub_id": hf_id,
                "source": str(src) if src else "download",
                "weights": dest.name,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    tqdm.write(f"[timm] ready {model_name} -> {dest}")
    return dest


def download_missing_shards(
    repo_id: str,
    model_dir: Path,
    *,
    force: bool = False,
) -> list[Path]:
    """Download each safetensors shard listed in index.json (resume-friendly)."""
    apply_project_cache_env()
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        meta = json.loads(index.read_text(encoding="utf-8"))
        shards = sorted(set(meta.get("weight_map", {}).values()))
    else:
        shards = sorted(p.name for p in model_dir.glob("model-*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No shard list under {model_dir}")

    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    print(f"[HF] shard download via {endpoint}", flush=True)
    enable_hub_progress()
    from huggingface_hub import hf_hub_download

    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    downloaded: list[Path] = []
    for name in shards:
        dest = model_dir / name
        if dest.is_file() and dest.stat().st_size > 100 * 1024 * 1024 and not force:
            print(f"[HF] skip existing {name}", flush=True)
            downloaded.append(dest)
            continue
        if dest.is_file() and force:
            dest.unlink()
        print(f"[HF] downloading {name} ...", flush=True)
        hf_hub_download(
            repo_id=repo_id,
            filename=name,
            local_dir=str(model_dir),
            local_dir_use_symlinks=False,
        )
        if not dest.is_file() or dest.stat().st_size < 100 * 1024 * 1024:
            raise RuntimeError(f"Shard download incomplete: {dest}")
        downloaded.append(dest)
    return downloaded


def sync_hf_repo(hf_id: str, force: bool = False) -> Path:
    """Snapshot HuggingFace repo into model_store/huggingface/."""
    apply_project_cache_env()
    ensure_model_store()
    dest = hf_local_dir(hf_id)
    if dest.is_dir() and any(dest.iterdir()) and not force:
        tqdm.write(f"[HF] cached {hf_id} -> {dest}")
        return dest

    dest.mkdir(parents=True, exist_ok=True)
    slug = "models--" + hf_id.replace("/", "--")
    snapshots: list[Path] = []
    for hub in _hf_hub_roots():
        snapshots.extend(hub.glob(f"{slug}/snapshots/*"))
    if snapshots and not force:
        snap = max(snapshots, key=lambda p: p.stat().st_mtime)
        files = [p for p in snap.rglob("*") if p.is_file()]
        for item in tqdm(files, desc=f"Copy {hf_id}", unit="file", leave=False):
            rel = item.relative_to(snap)
            t = dest / rel
            if t.is_file():
                continue
            t.parent.mkdir(parents=True, exist_ok=True)
            if item.stat().st_size > 8 * 1024 * 1024:
                _copyfile_with_progress(item, t, desc=str(rel.name)[:24])
            else:
                shutil.copy2(item, t)
        index = dest / "model.safetensors.index.json"
        if not index.is_file():
            for sub in dest.rglob("model.safetensors.index.json"):
                index = sub
                dest = sub.parent
                break
        if index.is_file():
            try:
                download_missing_shards(hf_id, dest, force=False)
            except Exception as e:
                tqdm.write(f"[HF] cache copy incomplete ({e}); will re-download")
        else:
            tqdm.write(f"[HF] ready {hf_id} -> {dest}")
            return dest
        tqdm.write(f"[HF] ready {hf_id} -> {dest}")
        return dest

    tqdm.write(f"[HF] downloading {hf_id} -> {dest} ...")
    enable_hub_progress()
    from huggingface_hub import snapshot_download

    os.environ.pop("HF_HUB_OFFLINE", None)
    try:
        snapshot_download(
            hf_id,
            cache_dir=str(HF_HUB_DIR),
            local_dir=str(dest),
            local_dir_use_symlinks=False,
        )
    except Exception as e:
        tqdm.write(f"[HF] snapshot_download failed: {e}")

    model_dir = dest
    index = dest / "model.safetensors.index.json"
    if not index.is_file():
        for sub in dest.rglob("model.safetensors.index.json"):
            model_dir = sub.parent
            break
    if (model_dir / "model.safetensors.index.json").is_file():
        tqdm.write("[HF] verifying / resuming shards ...")
        try:
            download_missing_shards(hf_id, model_dir, force=force)
        except Exception as e:
            tqdm.write(f"[HF] shard resume failed: {e}")
            raise
    elif not any(dest.rglob("config.json")):
        raise FileNotFoundError(
            f"[HF] no weights downloaded for {hf_id}. "
            "Hub unreachable — use ModelScope: python download_qwen_vl.py --size 7b --source modelscope"
        )
    tqdm.write(f"[HF] ready {hf_id} -> {dest}")
    return dest


def load_timm_backbone(
    model_name: str,
    num_classes: int = 0,
    img_size: int | None = None,
) -> nn.Module:
    """Load timm backbone from local model_store (sync from cache if needed)."""
    with tqdm(total=2, desc=f"Load {model_name}", unit="step", leave=False) as bar:
        bar.set_postfix_str("weights")
        weights = sync_timm_pretrained(model_name)
        bar.update(1)
        bar.set_postfix_str("init")
        model = timm.create_model(
            model_name,
            pretrained=False,
            num_classes=num_classes,
            checkpoint_path=str(weights),
        )
        bar.update(1)
    if img_size is not None and img_size > 0:
        default = getattr(getattr(model, "patch_embed", None), "img_size", None)
        target = (img_size, img_size)
        if default != target and hasattr(model, "set_input_size"):
            model.set_input_size(target)
    tqdm.write(f"[timm] loaded {model_name}")
    return model


def checkpoint_dir(tag: str) -> Path:
    d = CHECKPOINT_STORE / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_lora_checkpoint(
    path: Path,
    model: nn.Module,
    *,
    model_name: str,
    train_cfg: dict,
    fold: int | None = None,
    seed: int | None = None,
    extra: dict | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "model_name": model_name,
        "train_cfg": train_cfg,
        "fold": fold,
        "seed": seed,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    return path


def load_lora_checkpoint(path: Path, model: nn.Module, device: torch.device) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    return ckpt


def apply_hf_offline_env(offline: bool) -> None:
    apply_project_cache_env()
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)


# Default: keep all hub downloads under week 15/model_store
apply_project_cache_env()


def sync_project_models(
    timm_models: list[str] | None = None,
    hf_models: list[str] | None = None,
    force: bool = False,
) -> None:
    timm_models = timm_models or DEFAULT_TIMM_MODELS
    hf_models = hf_models or DEFAULT_HF_MODELS
    enable_hub_progress()
    print(f"Sync {len(timm_models)} timm + {len(hf_models)} HF models -> {MODEL_STORE}", flush=True)
    for name in tqdm(timm_models, desc="Sync timm", unit="model"):
        sync_timm_pretrained(name, force=force)
    for hf_id in tqdm(hf_models, desc="Sync HF", unit="repo"):
        try:
            sync_hf_repo(hf_id, force=force)
        except Exception as e:
            tqdm.write(f"[HF] skip {hf_id}: {e}")
    print(f"All models synced -> {MODEL_STORE.resolve()}", flush=True)
