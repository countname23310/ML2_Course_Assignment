# Week 15 Experiment Registry

**Task:** 5-class cell few-shot (250 train, 32x32 RGB) | **Metrics:** BA, Macro-F1 | **CV:** 5-fold, seed=42

| Pipeline | Route | Status | Best BA |
|----------|-------|--------|---------|
| **1+** | **DINOv2-S + LoRA + linear** | **Done** | **0.649** (5-seed mean); 0.636/0.660 single runs |
| **1** | timm backbone + probe / unfreeze | Done | 0.524 (DINOv2-S unfreeze 2 blocks) |
| **1++** | Phikon-v2 + LoRA | Done | 0.576 |
| **2** | CLIP / SigLIP VLM | Done | 0.512 (ViT-B-32 LR 50-shot) |
| **3** | LLM + RAG | Done | 0.396 (majority); LLM 0.22 |

**Docs:** `MODEL_CONFIG.md` (full config), `REPORT.md` (final report)

**Artifacts:** `lora_results_dino25.json`, `lora_reproduce_seed42.json`, `lora_repeat_runs/`, `backbone_sweep_results.json`, `freeze_compare_results.json`, `medical_lora_phikonv2_results.json`, `clip_sweep_results.json`

---

## Pipeline 1+: DINOv2-S + LoRA (BEST)

Script: `run_lora_cv.py`, `run_lora_repeats.py` | Config: `MODEL_CONFIG.md`

| Run | BA | F1 | File |
|-----|-----|-----|------|
| 5-seed repeat mean | **0.649 +/- 0.015** | ~0.65 | `lora_repeat_runs/lora_repeats_summary.json` |
| seed=42 reproduce | 0.660 +/- 0.025 | 0.656 | `lora_reproduce_seed42.json` |
| first 25ep | 0.636 +/- 0.032 | 0.626 | `lora_results_dino25.json` |
| vs unfreeze 2-block | 0.524 | 0.508 | `freeze_compare_results.json` |
| vs frozen+LR | 0.476 | 0.470 | baseline in `run_lora_cv.py` |
| LoRA + kNN (eval only) | 0.544 | 0.532 | worse than linear head |
| Phikon-v2 + LoRA | 0.576 | 0.564 | `medical_lora_phikonv2_results.json` |

LoRA: r=8, alpha=16, targets=qkv,proj,fc1,fc2, 25ep, batch=4, lora_lr=1e-4, head_lr=1e-3, input 518x518.

---

## Pipeline 1: timm visual backbone

Scripts: `run_cv_baseline.py`, `run_backbone_sweep.py`, `run_freeze_compare.py`

### Leaderboard (feature + LR, C=1, no aug unless noted)

| Rank | Model | Mode | BA | F1 |
|------|-------|------|-----|-----|
| 1 | DINOv2-S unfreeze last-2-block + linear head + aug | e2e | **0.524** | 0.508 |
| 2 | ViT-B/16 DINO v1 | feature+LR | 0.488 | 0.486 |
| 3 | DINOv2-S | feature+LR | 0.476 | 0.470 |
| 4 | ConvNeXt-B finetune torch+aug | finetune | 0.468 | 0.459 |
| 5 | ViT-S/B augreg | feature+LR | 0.460 | ~0.45 |
| 6 | DINOv2-Base | feature+LR | 0.436 | 0.430 |
| 7 | EVA-02-Base / ConvNeXt-S/B feature | feature+LR | 0.432-0.436 | ~0.42 |
| 8 | EVA-02-Small | feature+LR | 0.380 | 0.376 |

### Freeze vs unfreeze (DINOv2-S)

| Setting | BA | F1 |
|---------|-----|-----|
| Frozen + feature + LR | 0.476 | 0.470 |
| Unfreeze 2 blocks (25ep, bb_lr=5e-6) | **0.524** | 0.508 |

File: `freeze_compare_results.json`

### Backbone sweep (EVA + ViT + DINO)

8 models in `backbone_sweep_results.json`. Top: `vit_base_patch16_224.dino` 0.488.

### Other ablations

| Exp | BA |
|-----|-----|
| LR C=0.1/0.01/0.001 (DINOv2-S) | 0.456/0.460/0.424 |
| k-NN k=5 (DINOv2-S feature) | 0.380 |
| Feature 5-view aug avg + LR | 0.424 |
| DINOv2-S finetune LR+aug | 0.404 |
| DINOv2-S finetune torch+aug | 0.456 |

---

## Pipeline 2: CLIP / SigLIP

Scripts: `run_clip_cv.py`, `run_clip_sweep.py` | Summary: `clip_sweep_summary.md`

### Quick run (ViT-B-32)

| Method | BA | F1 |
|--------|-----|-----|
| zero-shot (default prompts) | 0.160 | 0.089 |
| feature + LR (full fold train) | 0.508 | 0.507 |

File: `clip_pipeline_results.json`

### Full sweep (64 configs, ViT-B-32 + SigLIP)

**Zero-shot (5 prompts x 4 templates):** BA ~0.15-0.27; best `microscopy_short` + `multi3` = **0.268**

**Few-shot methods x shots (image features, prompt N/A):**

| Shots | ViT-B-32 LR | ViT-B-32 k-NN | ViT-B-32 prototype |
|-------|-------------|---------------|---------------------|
| 5 | ~0.28 | lower | ~0.30 |
| 10 | ~0.34 | | |
| 25 | 0.492 | 0.404 | 0.340 |
| 50 | **0.512** | 0.384 | 0.392 |

SigLIP LR 50-shot: **0.448**

File: `clip_sweep_results.json`

### Prompt strategies tested

`simple`, `class_id`, `microscopy`, `microscopy_short`, `ensemble_desc`  
Templates: `single`, `clip_std`, `multi3`, `multi5`

---

## Pipeline 3: LLM + RAG

Script: `run_rag_cv.py` | Plan: `PIPELINE3_PLAN.md` | Results: `rag_pipeline_results.json`

| Mode | Encoder | K | LLM | BA | F1 |
|------|---------|---|-----|-----|-----|
| majority vote | DINOv2-S | 10 | ? | **0.396** | 0.391 |
| llm few-shot | DINOv2-S | 10 | Qwen2.5-0.5B-Instruct | 0.220 | 0.115 |
| llm few-shot | DINOv2-S | 10 | Qwen2.5-1.5B-Instruct | 0.340 | 0.303 |
| llm few-shot | DINOv2-S | 10 | Qwen2.5-7B-Instruct **4-bit** | 0.392 | 0.386 |

Below pipeline 1 k-NN (0.38) / LR (0.476) / unfreeze (0.524) as expected for label-only RAG.

```bash
python run_rag_cv.py --modes majority
python run_rag_cv.py --modes llm --llm-model Qwen/Qwen2.5-0.5B-Instruct
# 8GB GPU: 0.5B~1.5B OK; 7B needs 4-bit quant
```

---

## Submission & tuning (new scripts)

| Script | Purpose |
|--------|---------|
| `run_lora_submit.py` | Full 250 train -> `submission.csv` |
| `run_lora_grid.py` | HP + aug grid search |
| `lora_common.py` | Shared train / MixUp / CutMix / RandAugment |
| `TODO.md` | Remaining work checklist |

CV with OOF: `python run_lora_cv.py --skip-baseline --save-oof --hf-offline`

---

## Submission TODO

- [ ] Run `run_lora_submit.py --test-root <course test dir>`
- [x] OOF confusion matrix support (`--save-oof`)
- [x] Grid search scripts (hp + aug)
- [ ] Apply best grid config to final submission

---

*Last updated: LoRA best BA 0.649; report + config docs added.*
