# 实验记录索引

完整机器可读记录见 **`experiment_records.json`**；正式训练默认见 **`best_config.json`**。

---

## HP grid 在做什么？

?**??????**?????? 3 ????? **5-fold CV** ??????? 7 ??? ? 5 fold??

| ??? | ? |
|--------|-----|
| Backbone | DINOv2-S `vit_small_patch14_dinov2.lvd142m` |
| ?? | 518?518 |
| LoRA ? / dropout | 16 / 0.05 |
| LoRA ??? | qkv, proj, fc1, fc2 |
| batch | 4 |
| ?? | ?? PIL?flip / rotate / ColorJitter? |
| ??? | linear |
| seed | 42 |

| ???? | ?? |
|----------|------|
| **LoRA rank** | 4 / 8 / 16 |
| **epochs** | 20 / 25 / 30 |
| **cosine LR** | ? / ? |

**??**?`r8_e30_cosine` ? rank=8?**30 epochs**?**cosine LR ?**?BA=**0.668**  
???`grid_runs/grid_summary_hp.json`

---

## ??? sweep?epochs?

### HP grid?7 ??

| ?? | Epochs | BA |
|------|--------|-----|
| r8_e30_cosine | 30 | **0.668** |
| r8_e30 | 30 | 0.664 |
| r4_e25 | 25 | 0.656 |
| baseline_r8_e25 | 25 | 0.652 |
| r16_e25 | 25 | 0.648 |
| r8_e25_cosine | 25 | 0.640 |
| r8_e20 | 20 | 0.616 |

### Aug grid?5 ???? 25 ep / 518px?

| ?? | Epochs | BA |
|------|--------|-----|
| randaugment | 25 | 0.664 |
| mixup02 | 25 | 0.644 |
| mixup02_cutmix02 | 25 | 0.640 |
| cutmix02 | 25 | 0.624 |
| mixup02_randaug | 25 | 0.604 |

### Resolution sweep?4 ??? 25 ep?

| ?? | ??? | BA |
|------|--------|-----|
| res224 | 224 | 0.636 |
| res336 | 336 | 0.632 |
| res384 | 384 | 0.620 |
| res518 | 518 | **0.640** |

---

## 早期主线实验

| 实验 | Epochs | BA | JSON |
|------|--------|-----|------|
| LoRA 早期 | 5 | 0.352 | `lora_results.json` |
| DINOv2 LoRA | 25 | 0.636 | `lora_results_dino25.json` |
| 5-seed 重复 | 25 | 0.649±0.015 | `lora_repeat_runs/lora_repeats_summary.json` |
| reproduce | 25 | 0.660 | `lora_reproduce_seed42.json` |
| OOF baseline | 25 | 0.656 | `lora_oof_baseline.json` |
| LoRA+RAG | 25 | 0.672 (linear) | `lora_rag_results.json` |

---

## 后续实验默认配置

自 HP grid 完成后，`lora_common.py` / `run_lora_cv.py` / `run_lora_submit.py` 等**默认**与 `best_config.json` 一致：

- **30 epochs**，**cosine LR 开**，rank=8，518 输入，默认 PIL 增强（无 MixUp/CutMix/RandAug）

复现最佳 HP 配置：

```powershell
cd "d:\Big_School\semester2.2\ML(2)\week 15"
D:\Anaconda\envs\ml2_env\python.exe run_lora_cv.py --skip-baseline --hf-offline --out reproduce_best_hp.json
```

（无需再手动传 `--epochs 30 --cosine-lr`，已是默认值。）

---

*关联文件：`grid_runs/*.json`、`oof_output/`、`runs/`、`model_store/checkpoints/`*
