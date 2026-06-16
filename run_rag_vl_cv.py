# -*- coding: utf-8 -*-
"""Pipeline 3: Qwen2.5-VL — zero-shot / text-RAG / image-RAG / few-shot CV.

Modes:
  zeroshot        — query image only
  rag             — query image + neighbor labels as text
  rag_image       — neighbor images + labels + query image (legacy prompt)
  rag_image_ref   — same images as rag_image, reference build_prompt (CLASS_DESC)
  fewshot         — 1 exemplar image per class from train fold + query image

  python run_rag_vl_cv.py --feat-encoder lora --modes rag_image,rag_image_ref --k 15
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from model_store_utils import apply_project_cache_env, load_timm_backbone, resolve_vl_dir, verify_vl_weights
from PIL import Image, ImageEnhance
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from tqdm import tqdm

from lora_rag_cache import CACHE_DIR, cache_path
from run_cv_baseline import DATA_ROOT, CellFewShotDataset, extract_features_loader, freeze_backbone, make_collate
from run_rag_cv import CLASS_NAMES, balanced_topk, majority_vote, parse_class_label

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from project_paths import setup_paths  # noqa: E402

setup_paths(include_reference=True)

from vlm_rag_qualitative import build_prompt, cosine_topk  # noqa: E402

DEFAULT_ENCODER = "vit_small_patch14_dinov2.lvd142m"
FEAT_ENCODERS = ("dino", "lora")
VL_STORES = {
    "3b": ROOT / "model_store" / "huggingface" / "Qwen--Qwen2.5-VL-3B-Instruct",
    "7b": ROOT / "model_store" / "huggingface" / "Qwen--Qwen2.5-VL-7B-Instruct",
}


def find_vl_dir(hint: str | None = None) -> Path:
    if hint:
        return resolve_vl_dir(hint)
    for store in VL_STORES.values():
        try:
            return resolve_vl_dir(None, store=store)
        except FileNotFoundError:
            continue
    raise FileNotFoundError(
        "VL model not found or weights incomplete. Run: python download_qwen_vl.py --size 7b --verify"
    )


def preprocess_image(img: Image.Image, size: int = 224, enhance: bool = True) -> Image.Image:
    img = img.resize((size, size), Image.Resampling.LANCZOS)
    if enhance:
        img = ImageEnhance.Contrast(img).enhance(1.35)
        img = ImageEnhance.Sharpness(img).enhance(1.25)
    return img


def load_patch(path: Path, preprocess: bool, img_size: int) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if preprocess:
        img = preprocess_image(img, size=img_size)
    return img


def build_zeroshot_prompt() -> str:
    return (
        "This is an H&E stained microscopy patch of cells. "
        "Classify into exactly one label: Class_0, Class_1, Class_2, Class_3, or Class_4. "
        "Reply with ONLY the label, e.g. Class_2."
    )


def build_rag_prompt(neighbor_labels: np.ndarray, neighbor_sims: np.ndarray) -> str:
    vote_w: dict[str, float] = {}
    for lab, sim in zip(neighbor_labels, neighbor_sims):
        name = CLASS_NAMES[int(lab)]
        vote_w[name] = vote_w.get(name, 0.0) + float(sim)
    vote_line = ", ".join(f"{k}={v:.2f}" for k, v in sorted(vote_w.items(), key=lambda x: -x[1]))
    lines = [
        "Classify this H&E cell patch.",
        "Valid labels: Class_0, Class_1, Class_2, Class_3, Class_4.",
        f"Retrieved neighbor vote: {vote_line}",
    ]
    for i, (lab, sim) in enumerate(zip(neighbor_labels, neighbor_sims), 1):
        lines.append(f"  neighbor {i}: sim={sim:.3f} label={CLASS_NAMES[int(lab)]}")
    lines.append("Reply with ONLY one label like Class_2.")
    return "\n".join(lines)


def build_rag_image_prompt(n_shown: int) -> str:
    return (
        f"The first {n_shown} images are retrieved similar training patches with their labels. "
        "The last image is the query patch to classify. "
        "Valid labels: Class_0, Class_1, Class_2, Class_3, Class_4. "
        "Compare visually and reply with ONLY one label like Class_2."
    )


def build_fewshot_prompt(n_per_class: int) -> str:
    return (
        f"The first {5 * n_per_class} images are labeled training examples (one per class shown). "
        "The last image is the query. Valid labels: Class_0..Class_4. "
        "Reply with ONLY one label like Class_2."
    )


def pick_fewshot_indices(
    train_idx: np.ndarray,
    train_labels: np.ndarray,
    n_per_class: int,
    seed: int,
) -> list[int]:
    rng = np.random.default_rng(seed)
    picked: list[int] = []
    for c in range(len(CLASS_NAMES)):
        pool = train_idx[train_labels == c]
        if len(pool) == 0:
            continue
        n = min(n_per_class, len(pool))
        picked.extend(rng.choice(pool, size=n, replace=False).tolist())
    return picked


def _images_from_content(content: list[dict]) -> list:
    return [item["image"] for item in content if item.get("type") == "image"]


class QwenVLClassifier:
    def __init__(
        self,
        model_path: str | Path,
        device: str,
        load_4bit: bool = True,
        max_new_tokens: int = 32,
        dtype: str = "auto",
    ) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        self.max_new_tokens = max_new_tokens
        self.device = device
        model_path = str(model_path)

        # Prefer dedicated Qwen2.5-VL class (transformers>=4.47); else Reference-style AutoModel.
        self._backend = "auto"
        self._process_vision_info = None
        try:
            from qwen_vl_utils import process_vision_info  # noqa: F401
            from transformers import Qwen2_5_VLForConditionalGeneration

            self._model_cls = Qwen2_5_VLForConditionalGeneration
            self._process_vision_info = process_vision_info
            self._backend = "qwen_vl_utils"
        except ImportError:
            self._model_cls = AutoModelForImageTextToText
            self._backend = "auto_image_text"

        print(
            f"Loading VL: {model_path} backend={self._backend} "
            f"(4bit={load_4bit}, max_tokens={max_new_tokens}, dtype={dtype}) ...",
            flush=True,
        )

        qcfg = None
        if load_4bit and device == "cuda":
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
        kwargs: dict = {"trust_remote_code": True, "device_map": "auto"}
        if qcfg is not None:
            kwargs["quantization_config"] = qcfg
        else:
            if dtype == "bf16":
                kwargs["torch_dtype"] = torch.bfloat16
            elif dtype == "fp16":
                kwargs["torch_dtype"] = torch.float16
            else:
                kwargs["torch_dtype"] = torch.float32

        self.model = self._model_cls.from_pretrained(model_path, **kwargs)
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model.eval()

    @torch.inference_mode()
    def predict_content(self, content: list[dict]) -> int | None:
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        if self._backend == "qwen_vl_utils" and self._process_vision_info is not None:
            image_inputs, video_inputs = self._process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
        else:
            images = _images_from_content(content)
            inputs = self.processor(
                text=[text],
                images=images,
                padding=True,
                return_tensors="pt",
            )

        inputs = inputs.to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        trimmed = [o[len(i) :] for i, o in zip(inputs.input_ids, out)]
        gen = self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        pred = parse_class_label(gen)
        if pred is None:
            pred = parse_class_label(gen.split("\n")[-1])
        if pred is None:
            head = gen.split("REASONING")[0] if "REASONING" in gen else gen
            for name in CLASS_NAMES:
                if name in head:
                    pred = CLASS_NAMES.index(name)
                    break
        return pred


def load_lora_fold_feats(fold: int, feat_seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = cache_path(fold, feat_seed)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run: python lora_rag_cache.py --seeds {feat_seed}"
        )
    data = np.load(path)
    return data["x_train"], data["y_train"], data["x_val"], data["train_idx"], data["val_idx"]


def pick_neighbors(
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    q: np.ndarray,
    k: int,
    max_images: int,
    retrieval: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return local train indices and similarities for one query."""
    k_use = min(k, max_images)
    if retrieval == "cosine":
        q2 = q if q.ndim == 2 else q.reshape(1, -1)
        idx, sim = cosine_topk(q2, train_feats, k_use)
        return idx[0], sim[0]
    sims = (train_feats @ q.T).squeeze(1)
    local = balanced_topk(sims, train_labels, k_use)
    return local, sims[local]


def run_fold(
    dataset: CellFewShotDataset,
    feats: np.ndarray | None,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    k: int,
    mode: str,
    vl: QwenVLClassifier,
    *,
    preprocess: bool,
    img_size: int,
    max_neighbor_images: int,
    fewshot_per_class: int,
    seed: int,
    fold: int,
    train_feats: np.ndarray | None = None,
    val_feats: np.ndarray | None = None,
    retrieval: str = "balanced",
    mask_filename: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    if train_feats is not None:
        train_labels = labels[train_idx]
    else:
        assert feats is not None
        train_feats = feats[train_idx]
        train_labels = labels[train_idx]
    preds = []

    val_iter = enumerate(val_idx) if val_feats is None else zip(range(len(val_idx)), val_idx)
    for val_pos, vi in val_iter:
        query_path, _ = dataset.samples[int(vi)]
        query_img = load_patch(query_path, preprocess, img_size)

        if mode == "zeroshot":
            content: list[dict] = [
                {"type": "image", "image": query_img},
                {"type": "text", "text": build_zeroshot_prompt()},
            ]
            pred = vl.predict_content(content)

        elif mode == "rag":
            q = val_feats[val_pos : val_pos + 1] if val_feats is not None else feats[vi : vi + 1]
            sims = (train_feats @ q.T).squeeze(1)
            nbr_local = balanced_topk(sims, train_labels, k)
            nbr_labels = train_labels[nbr_local]
            nbr_sims = sims[nbr_local]
            content = [
                {"type": "image", "image": query_img},
                {"type": "text", "text": build_rag_prompt(nbr_labels, nbr_sims)},
            ]
            pred = vl.predict_content(content)
            if pred is None:
                pred = majority_vote(nbr_labels, nbr_sims)

        elif mode == "rag_image":
            q = val_feats[val_pos : val_pos + 1] if val_feats is not None else feats[vi : vi + 1]
            nbr_local, nbr_sims = pick_neighbors(
                train_feats, train_labels, q, k, max_neighbor_images, retrieval,
            )
            nbr_global = train_idx[nbr_local]
            nbr_labels = train_labels[nbr_local]
            content = []
            for gi, lab in zip(nbr_global, nbr_labels):
                npath, _ = dataset.samples[int(gi)]
                content.append({"type": "image", "image": load_patch(npath, preprocess, img_size)})
                content.append({"type": "text", "text": f"Training example label: {CLASS_NAMES[int(lab)]}."})
            content.append({"type": "image", "image": query_img})
            content.append({"type": "text", "text": build_rag_image_prompt(len(nbr_global))})
            pred = vl.predict_content(content)
            if pred is None:
                pred = majority_vote(nbr_labels, nbr_sims)

        elif mode == "rag_image_ref":
            q = val_feats[val_pos : val_pos + 1] if val_feats is not None else feats[vi : vi + 1]
            nbr_local, nbr_sims = pick_neighbors(
                train_feats, train_labels, q, k, max_neighbor_images, retrieval,
            )
            nbr_global = train_idx[nbr_local]
            nbr_labels = train_labels[nbr_local]
            qname = "query.png" if mask_filename else Path(query_path).name
            nb_paths = [str(dataset.samples[int(gi)][0]) for gi in nbr_global]
            nb_classes = [CLASS_NAMES[int(lab)] for lab in nbr_labels]
            prompt = build_prompt(qname, list(zip(nb_paths, nb_classes, nbr_sims)))
            content = []
            for gi in nbr_global:
                npath, _ = dataset.samples[int(gi)]
                content.append({"type": "image", "image": load_patch(npath, preprocess, img_size)})
            content.append({"type": "image", "image": query_img})
            content.append({"type": "text", "text": prompt})
            pred = vl.predict_content(content)
            if pred is None:
                pred = majority_vote(nbr_labels, nbr_sims)

        elif mode == "fewshot":
            ex_global = pick_fewshot_indices(
                train_idx, train_labels, fewshot_per_class, seed + fold * 100
            )
            content = []
            for gi in ex_global:
                epath, elab = dataset.samples[int(gi)]
                content.append({"type": "image", "image": load_patch(epath, preprocess, img_size)})
                content.append({"type": "text", "text": f"Example label: {CLASS_NAMES[int(elab)]}."})
            content.append({"type": "image", "image": query_img})
            content.append({"type": "text", "text": build_fewshot_prompt(fewshot_per_class)})
            pred = vl.predict_content(content)

        else:
            raise ValueError(mode)

        if pred is None:
            pred = 0
        preds.append(pred)

    return np.asarray(preds), labels[val_idx]


def load_full_feats(feat_seed: int) -> np.ndarray:
    path = ROOT / "runs" / "lora_full" / f"feats_seed{feat_seed}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run run_lora_full_train.py first.")
    return np.load(path)["feats"]


def result_key(r: dict) -> tuple:
    return (
        r.get("method"),
        r.get("feat_encoder"),
        r.get("feat_seed"),
        r.get("feat_source"),
        r.get("vl_model"),
        r.get("preprocess"),
        r.get("k"),
        r.get("load_4bit"),
        r.get("max_new_tokens"),
        r.get("dtype"),
        r.get("retrieval"),
        r.get("mask_filename"),
    )


def merge_results(out: Path, new_results: list[dict], meta: dict) -> dict:
    payload: dict = {"experiment": "rag_vl_cv", **meta, "results": new_results}
    if out.is_file():
        try:
            old = json.loads(out.read_text(encoding="utf-8"))
            seen = {result_key(r) for r in old.get("results", [])}
            merged = list(old.get("results", []))
            for r in new_results:
                key = result_key(r)
                if key not in seen:
                    merged.append(r)
                else:
                    merged = [x if result_key(x) != key else r for x in merged]
            payload["results"] = merged
        except json.JSONDecodeError:
            pass
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen2.5-VL CV experiments")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--encoder", default=DEFAULT_ENCODER, help="frozen DINO backbone when --feat-encoder dino")
    parser.add_argument(
        "--feat-encoder",
        choices=FEAT_ENCODERS,
        default="lora",
        help="retrieval features: lora (cached per-fold) or frozen dino",
    )
    parser.add_argument(
        "--feat-source",
        choices=("lora_cache", "full"),
        default="lora_cache",
        help="lora_cache=per-fold feats; full=single full-data LoRA encoder",
    )
    parser.add_argument("--feat-seed", type=int, default=42, help="LoRA cache/full feat seed")
    parser.add_argument("--vl-model", default=None, help="local path to VL checkpoint")
    parser.add_argument("--k", type=int, default=15)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument(
        "--dtype",
        choices=("auto", "bf16", "fp16", "fp32"),
        default="auto",
        help="VL weight dtype when not 4bit; ref uses bf16",
    )
    parser.add_argument("--ref-vl", action="store_true", help="ref-aligned: no 4bit, bf16, max_new_tokens=200")
    parser.add_argument("--max-neighbor-images", type=int, default=6, help="cap images in rag_image mode")
    parser.add_argument(
        "--retrieval",
        choices=("balanced", "cosine"),
        default="balanced",
        help="neighbor pick: balanced_topk (legacy) or cosine_topk (reference)",
    )
    parser.add_argument("--mask-filename", action="store_true",
                        help="replace query filename with 'query.png' (avoid label leak)")
    parser.add_argument("--fewshot-per-class", type=int, default=1)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--modes",
        default="zeroshot,rag,rag_image,fewshot",
        help="zeroshot,rag,rag_image,rag_image_ref,fewshot",
    )
    parser.add_argument("--preprocess", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--load-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "rag_vl_lora_feats.json")
    args = parser.parse_args()
    if args.ref_vl:
        args.load_4bit = False
        args.dtype = "bf16"
        args.max_new_tokens = 200

    apply_project_cache_env()
    device = torch.device(args.device)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    vl_path = find_vl_dir(args.vl_model)
    print(f"VL path: {vl_path}", flush=True)
    print(
        f"feat_source={args.feat_source} feat_encoder={args.feat_encoder} feat_seed={args.feat_seed} "
        f"4bit={args.load_4bit} dtype={args.dtype} max_tokens={args.max_new_tokens} "
        f"preprocess={args.preprocess} retrieval={args.retrieval} modes={modes}",
        flush=True,
    )

    dataset = CellFewShotDataset(args.data_root)
    labels = np.array([dataset.samples[i][1] for i in range(len(dataset))])
    feats: np.ndarray | None = None
    full_feats: np.ndarray | None = None

    if args.feat_encoder == "dino":
        backbone = load_timm_backbone(args.encoder, num_classes=0).to(device)
        freeze_backbone(backbone)
        import timm

        data_config = timm.data.resolve_model_data_config(backbone)
        eval_transform = timm.data.create_transform(**data_config, is_training=False)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=make_collate(eval_transform, False, None),
            pin_memory=device.type == "cuda",
        )
        print("Extracting frozen DINO embeddings ...", flush=True)
        feats, _ = extract_features_loader(backbone, loader, device)
        del backbone
        if device.type == "cuda":
            torch.cuda.empty_cache()
    elif args.feat_source == "full":
        full_feats = load_full_feats(args.feat_seed)
        print(f"Using full-data LoRA feats {full_feats.shape} from runs/lora_full/", flush=True)
    else:
        for fold in range(1, args.folds + 1):
            load_lora_fold_feats(fold, args.feat_seed)
        print(f"Using per-fold LoRA cached features seed={args.feat_seed}", flush=True)

    vl = QwenVLClassifier(
        vl_path,
        args.device,
        load_4bit=args.load_4bit,
        max_new_tokens=args.max_new_tokens,
        dtype=args.dtype,
    )
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    results: list[dict] = []

    for mode in modes:
        ba_list, f1_list = [], []
        tokens = args.max_new_tokens
        if mode == "rag_image_ref" and tokens < 128:
            tokens = 200
            print(f"[{mode}] bump max_new_tokens -> {tokens}", flush=True)
        if mode in ("rag_image", "rag_image_ref") and vl.max_new_tokens < tokens:
            vl.max_new_tokens = tokens
        print(f"\n=== VL mode: {mode} ===", flush=True)
        for fold, (tr, va) in enumerate(skf.split(np.zeros(len(labels)), labels), start=1):
            fold_train_feats = None
            fold_val_feats = None
            train_idx, val_idx = tr, va
            if args.feat_encoder == "lora" and args.feat_source == "lora_cache":
                fold_train_feats, _, fold_val_feats, train_idx, val_idx = load_lora_fold_feats(
                    fold, args.feat_seed
                )
            elif args.feat_encoder == "lora" and args.feat_source == "full":
                assert full_feats is not None
                feats = full_feats

            pred, y_val = run_fold(
                dataset,
                feats,
                labels,
                train_idx,
                val_idx,
                args.k,
                mode,
                vl,
                preprocess=args.preprocess,
                img_size=args.img_size,
                max_neighbor_images=args.max_neighbor_images,
                fewshot_per_class=args.fewshot_per_class,
                seed=args.seed,
                fold=fold,
                train_feats=fold_train_feats,
                val_feats=fold_val_feats,
                retrieval=args.retrieval,
                mask_filename=args.mask_filename,
            )
            ba = balanced_accuracy_score(y_val, pred)
            mf1 = f1_score(y_val, pred, average="macro")
            ba_list.append(float(ba))
            f1_list.append(float(mf1))
            print(f"  fold {fold} BA={ba:.4f} F1={mf1:.4f}", flush=True)

        row = {
            "pipeline": 3,
            "method": f"vl_{mode}",
            "feat_encoder": args.feat_encoder,
            "feat_source": args.feat_source if args.feat_encoder == "lora" else None,
            "feat_seed": args.feat_seed if args.feat_encoder == "lora" else None,
            "encoder": args.encoder if args.feat_encoder == "dino" else "LoRA L2 features",
            "vl_model": str(vl_path),
            "preprocess": args.preprocess,
            "img_size": args.img_size,
            "k": args.k if mode in ("rag", "rag_image", "rag_image_ref") else None,
            "retrieval": args.retrieval if mode in ("rag_image", "rag_image_ref") else None,
            "prompt": {
                "rag_image": "legacy interleaved label lines",
                "rag_image_ref": "reference build_prompt + CLASS_DESC",
            }.get(mode),
            "mask_filename": args.mask_filename if mode in ("rag_image", "rag_image_ref") else None,
            "max_neighbor_images": args.max_neighbor_images if mode in ("rag_image", "rag_image_ref") else None,
            "fewshot_per_class": args.fewshot_per_class if mode == "fewshot" else None,
            "load_4bit": args.load_4bit,
            "dtype": args.dtype if not args.load_4bit else "4bit",
            "max_new_tokens": args.max_new_tokens,
            "ba_mean": float(np.mean(ba_list)),
            "ba_std": float(np.std(ba_list)),
            "f1_mean": float(np.mean(f1_list)),
            "f1_std": float(np.std(f1_list)),
            "per_fold_ba": ba_list,
            "per_fold_f1": f1_list,
        }
        results.append(row)
        print(f"  [{mode}] BA={row['ba_mean']:.4f} +/- {row['ba_std']:.4f}", flush=True)

    meta = {
        "vl_model": str(vl_path),
        "feat_encoder": args.feat_encoder,
        "feat_source": args.feat_source,
        "feat_seed": args.feat_seed,
        "load_4bit": args.load_4bit,
        "dtype": args.dtype,
        "max_new_tokens": args.max_new_tokens,
        "retrieval": args.retrieval,
        "preprocess": args.preprocess,
        "img_size": args.img_size,
    }
    payload = merge_results(args.out, results, meta)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
