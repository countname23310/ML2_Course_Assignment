# CLIP Sweep Summary (auto-generated)

Script: `run_clip_sweep.py` | Results: `clip_sweep_results.json` | 64 configs, 2 backbones

## Top few-shot (image features, frozen VLM)

| BA | Config |
|-----|--------|
| **0.512** | ViT-B-32 + LR + **50 shot**/class |
| 0.492 | ViT-B-32 + LR + 25 shot |
| 0.448 | SigLIP ViT-B-16 + LR + 50 shot |
| 0.416 | SigLIP + LR + 25 shot |
| 0.404 | ViT-B-32 + k-NN + 25 shot |

## Top zero-shot (by prompt x template)

Best ZS ~**0.268** BA (still near random for 5 classes): `microscopy_short` + `multi3` on ViT-B-32.

ZS generally 0.15?0.27 ? class names have no semantics.

## Shot curve (ViT-B-32 LR)

| Shots/class | BA |
|-------------|-----|
| 5 | ~0.28 |
| 10 | ~0.34 |
| 25 | 0.492 |
| 50 | **0.512** |

## Methods @ 50 shot (ViT-B-32)

| Method | BA |
|--------|-----|
| LR | **0.512** |
| prototype | 0.392 |
| k-NN | 0.384 |

## Re-run

```bash
python run_clip_sweep.py --models "ViT-B-32:openai" --prompts microscopy_short --templates multi3 --modes zeroshot
python run_clip_sweep.py --models "ViT-B-32:openai" --shots 5,10,25,50 --modes lr,knn,prototype --prompts simple --templates single
```
