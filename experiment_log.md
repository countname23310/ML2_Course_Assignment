# Week 15 Experiment Log (5 classes x 50, 5-fold CV)

Data: `week 15/data/` ? 32x32 RGB H&E cell patches  
Metrics: **Balanced Accuracy (BA)**, **Macro-F1**  
Fixed: `seed=42`, `folds=5`, LR `class_weight=balanced`

---

## Overall best (CV)

| Backbone | Mode | Classifier | Aug | Hyperparams | BA | Macro-F1 |
|----------|------|------------|-----|-------------|-----|----------|
| **ViT-B/16 DINO** `vit_base_patch16_224.dino` | feature | LR | no | C=1 | **0.488+/-0.065** | **0.486+/-0.067** |
| DINOv2-S | feature | LR | no | C=1 | 0.476+/-0.064 | 0.470+/-0.060 |

```bash
python run_cv_baseline.py --mode feature --classifier lr \
  --model vit_base_patch16_224.dino --c 1.0 --batch-size 16 --hf-offline
```

---

## EVA / ViT sweep (feature + LR, no aug, C=1, 2026-05-23)

Script: `run_backbone_sweep.py` ? `backbone_sweep_results.json`

| Model | Feat | BA | Macro-F1 |
|-------|------|-----|----------|
| **vit_base_patch16_224.dino** | 768 | **0.488?0.065** | **0.486?0.067** |
| vit_small_patch16_224.augreg_in21k_ft_in1k | 384 | 0.460?0.067 | 0.451?0.067 |
| vit_base_patch16_224.augreg_in21k_ft_in1k | 768 | 0.460?0.052 | 0.450?0.056 |
| eva02_base_patch14_224.mim_in22k | 768 | 0.436?0.032 | 0.439?0.033 |
| vit_base_patch16_224.mae | 768 | 0.428?0.060 | 0.423?0.056 |
| eva02_tiny_patch14_224.mim_in22k | 192 | 0.412?0.068 | 0.407?0.069 |
| vit_tiny_patch16_224.augreg_in21k_ft_in1k | 192 | 0.412?0.037 | 0.409?0.043 |
| eva02_small_patch14_224.mim_in22k | 384 | 0.380?0.052 | 0.376?0.052 |

EVA-02 (MIM) underperforms DINOv2 / ViT-DINO on this cell few-shot task.

---

## Backbone comparison (feature + LR, no aug, C=1)

| ID | Backbone | Feat dim | BA | Macro-F1 | Fold BA |
|----|----------|----------|-----|----------|---------|
| B01 | DINOv2-S | 384 | **0.476?0.064** | **0.470?0.060** | 0.46,0.48,0.58,0.48,0.38 |
| B02 | DINOv2-Base | 768 | 0.436?0.057 | 0.430?0.055 | ? |
| B03 | ConvNeXt-S | 768 | 0.432?0.027 | 0.418?0.035 | 0.44,0.44,0.44,0.46,0.38 |
| B04 | ConvNeXt-Base | 1024 | 0.432?0.045 | 0.422?0.044 | 0.42,0.48,0.36,0.48,0.42 |

Note: ConvNeXt-S and ConvNeXt-Base tie on BA (0.432); Base has higher F1 variance, no gain from scaling up.

```bash
# B04
python run_cv_baseline.py --mode feature --classifier lr \
  --model convnext_base.fb_in22k_ft_in1k --c 1.0 --batch-size 16 --hf-offline
```

---

## Frozen backbone + finetune mode (aug on, epochs=40, lr=1e-3)

| ID | Backbone | Classifier | BA | Macro-F1 |
|----|----------|------------|-----|----------|
| F-DINO | DINOv2-S | torch | 0.456?0.051 | 0.443?0.062 |
| F-DINO | DINOv2-S | LR (aug feats) | 0.404?0.039 | 0.389?0.039 |
| F-DINO | DINOv2-S | k-NN | 0.304?0.071 | 0.297?0.068 |
| **F-CNX-B** | **ConvNeXt-Base** | **torch** | **0.468?0.068** | **0.459?0.075** |
| F-CNX-B | ConvNeXt-Base | LR (aug feats) | 0.360?0.046 | 0.359?0.045 |
| F-CNX-B | ConvNeXt-Base | k-NN | 0.284?0.056 | 0.271?0.061 |

```bash
# F-CNX-B
python run_cv_baseline.py --mode finetune --classifier both --augment \
  --model convnext_base.fb_in22k_ft_in1k --batch-size 16 --hf-offline
```

ConvNeXt-Base + torch linear head is the best ConvNeXt setup but still below DINO feature+LR.

---

## LR C sweep (DINOv2-S, feature)

| C | BA | Macro-F1 |
|---|-----|----------|
| 1.0 | **0.476** | **0.470** |
| 0.1 | 0.456 | 0.451 |
| 0.01 | 0.460 | 0.453 |
| 0.001 | 0.424 | 0.411 |

---

## Classifier / augment (DINOv2-S, feature)

| Setting | BA | Macro-F1 |
|---------|-----|----------|
| LR, no aug | **0.476** | **0.470** |
| k-NN, no aug | 0.380 | 0.382 |
| LR, 5-view feat avg | 0.424 | 0.405 |

---

## Download

- Use `HF_ENDPOINT=https://hf-mirror.com` for first download in CN.
- After cache: `--hf-offline`.

---

## TODO

- [x] ConvNeXt-S / Base feature + LR
- [x] ConvNeXt-Base frozen finetune (torch/LR/knn)
- [ ] Full 250 train -> submission.csv (DINO-S feature+LR)
- [ ] Optional: unfreeze last DINO ViT block

*Updated: ConvNeXt-Base runs completed.*
