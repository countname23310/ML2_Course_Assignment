# 当前最佳模型完整配置说明

**方案名称**：DINOv2-S + PEFT LoRA + 线性分类头  
**主脚本**：`run_lora_cv.py`  
**依赖脚本**：`run_cv_baseline.py`（数据集、增强、`make_collate`）  
**环境**：`ml2_env`（见 `requirements.txt`）

---

## 1. 任务与数据

| 项 | 配置 |
|---|---|
| 任务 | 5 类细胞图像少样本分类（Class_0 ~ Class_4） |
| 训练集 | `week 15/data/`，250 张 PNG，每类 50 张 |
| ???? | 32?32 RGB?H&E ???? patch? |
| ???????? | 5-fold ???????`StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)` |
| ?? | Balanced Accuracy (BA)?Macro-F1 |
| ?? seed | 42 |

---

## 2. ?????Backbone?

| ? | ? |
|---|---|
| ?? ID | `vit_small_patch14_dinov2.lvd142m` |
| ?? | [timm](https://github.com/huggingface/pytorch-image-models) |
| ??? | DINOv2-S?LVD-142M ????????? |
| ???????? | 22,655,717 |
| ???? | 384 |
| ????? | **518?518?3**?timm ?? data config?? 224? |
| ??????? | `timm.create_model(..., pretrained=True, num_classes=0)` |
| ??????? | **?**??? `requires_grad=False`? |

**???**??? timm / Meta DINOv2 ??????????????????

---

## 3. LoRA ????PEFT?

| ? | ? |
|---|---|
| ? | HuggingFace [PEFT](https://github.com/huggingface/peft) |
| ?? | LoRA?Low-Rank Adaptation? |
| rank (r) | 8 |
| lora_alpha (?) | 16 |
| ???? | ?/r = 2.0 |
| lora_dropout | 0.05 |
| bias | none |
| ???? | `qkv`, `proj`, `fc1`, `fc2` |

### ??????ViT block ??

```
?? ? LayerNorm ? Self-Attention
                      qkv  : ?? Q/K/V
                      attn : ?????
                      proj : ????????output projection?
                   ? LayerNorm ? MLP
                      fc1  : MLP ??
                      fc2  : MLP ??
```

| ?? | ?? |
|---|---|
| qkv | ??????? |
| proj | ??????????? embedding ?? |
| fc1 / fc2 | MLP ????? |

**?????**?599,525?????? **2.65%**?

LoRA ??????????? \(W\)??

\[
y = Wx + \frac{\alpha}{r} \cdot BAx
\]

?? \(A \in \mathbb{R}^{r \times d_{in}}\)?\(B \in \mathbb{R}^{d_{out} \times r}\)?\(W\) ???

---

## 4. ???

| ? | ? |
|---|---|
| ?? | `nn.Linear(384, 5)` |
| ?? | backbone **????**??? L2 ???? |
| ???? | ? LoRA **?????**????? CrossEntropy ??? |
| ?? | `argmax(logits)` |

> **??**?`forward()` ?? raw ???`extract_features()` ? kNN ??????? L2 ??????? normalize ?? `forward()` ?? BA ?? ~0.56??????

---

## 5. ?????

| ? | ? |
|---|---|
| epochs | 25?? fold ????? |
| batch_size | 4?518?518 ?????16 ? OOM? |
| ??? | AdamW |
| lora_lr | 1e-4 |
| head_lr | 1e-3 |
| weight_decay | 0.01 |
| ???? | CrossEntropyLoss |
| checkpoint ?? | ? epoch ?**?????**?? BA??????? |
| num_workers | 0?DataLoader ???Windows ??? |
| device | CUDA????? |

---

## 6. ????????

### ?? / ?? transform

? timm ?????

```python
data_config = timm.data.resolve_model_data_config(model)
eval_transform = timm.data.create_transform(**data_config, is_training=False)
```

?? resize ? 518?518?ImageNet ?????????

### ?????PIL ??? tensor transform ???

??? `run_cv_baseline.py` ? `build_pil_augment()`?

| ?? | ?? |
|---|---|
| RandomHorizontalFlip | p=0.5 |
| RandomVerticalFlip | p=0.5 |
| RandomRotation | ?20? |
| ColorJitter | brightness=0.25, contrast=0.25, saturation=0.2, hue=0.03 |

---

## 7. ??????

```
250 ???
  ?? Fold 1: train 200 / val 50 ? ??? LoRA+? ? ? 25 ep ? ??
  ?? Fold 2: ...
  ...
  ?? Fold 5: ...
? ?? 5 ? BA ?? ? ???
```

- ??**?????** LoRA ??????????  
- ??????????????? checkpoint ?????  

---

## 8. ????

### ?? 5-fold CV????

```powershell
cd "d:\Big_School\semester2.2\ML(2)\week 15"
$env:PYTHONUNBUFFERED="1"
D:\Anaconda\envs\ml2_env\python.exe run_lora_cv.py `
  --skip-baseline `
  --classifier linear `
  --epochs 30 `
  --batch-size 4 `
  --seed 42 `
  --hf-offline `
  --out lora_reproduce_seed42.json
```

### ? seed ????

```powershell
D:\Anaconda\envs\ml2_env\python.exe run_lora_repeats.py `
  --seeds 42,43,44,45,46 `
  --epochs 30 `
  --batch-size 4 `
  --hf-offline
```

### 首次下载预训练权重（国内镜像）

```powershell
$env:HF_ENDPOINT="https://hf-mirror.com"
D:\Anaconda\envs\ml2_env\python.exe run_lora_cv.py --epochs 1 --batch-size 4
```

---

## 9. 完整 CLI 参数一览

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--data-root` | `week 15/data` | 训练数据目录 |
| `--model` | `vit_small_patch14_dinov2.lvd142m` | timm 模型名 |
| `--folds` | 5 | CV 折数 |
| `--seed` | 42 | 随机种子（划分 + numpy/torch） |
| `--batch-size` | 4 | 批大小 |
| `--rank` | 8 | LoRA rank |
| `--lora-alpha` | 16 | LoRA alpha |
| `--lora-dropout` | 0.05 | LoRA dropout |
| `--target-modules` | `qkv,proj,fc1,fc2` | LoRA 注入层 |
| `--epochs` | 25 | 每折训练轮数 |
| `--head-lr` | 1e-3 | 线性头学习率 |
| `--lora-lr` | 1e-4 | LoRA 学习率 |
| `--weight-decay` | 0.01 | AdamW 权重衰减 |
| `--classifier` | `linear` | `linear` / `knn` / `both` |
| `--k` | 5 | kNN 的 k（仅 knn/both） |
| `--skip-baseline` | false | 跳过冻结+LR baseline |
| `--hf-offline` | false | 离线读缓存权重 |
| `--out` | `lora_results.json` | 结果 JSON 路径 |

---

## 10. 实验结果摘要

| 运行 | 文件 | BA | Macro-F1 | 备注 |
|---|---|---|---|---|
| 首次完整 25 ep | `lora_results_dino25.json` | **0.636 ± 0.032** | 0.626 ± 0.037 | seed=42 |
| 5 seed 重复均值 | `lora_repeat_runs/lora_repeats_summary.json` | **0.649 ± 0.015** | — | seed 42–46 |
| 复现（seed=42） | `lora_reproduce_seed42.json` | **0.660 ± 0.025** | 0.656 ± 0.022 | 修复 bug 后 |
| kNN 对比（有 bug） | `lora_results_dino25_linear_vs_knn.json` | 0.560 | — | **勿引用**，forward 误用 normalize |

**推荐报告数值**：BA **0.649 ± 0.015**（5 次重复更稳健），或单次 **0.636 / 0.660** 并注明 GPU 随机波动。

---

## 11. 相关文件清单

```
week 15/
├── run_lora_cv.py              # 主训练脚本
├── run_lora_repeats.py         # 多 seed 重复
├── run_cv_baseline.py          # 数据/增强/baseline
├── requirements.txt            # Python 依赖
├── data/Class_0 … Class_4/     # 训练数据
├── lora_results_dino25.json    # 首次 0.636
├── lora_reproduce_seed42.json  # 复现 0.660
└── lora_repeat_runs/           # 5 seed 重复结果
    └── lora_repeats_summary.json
```

---

## 12. 提交阶段待办（尚未实现）

当前脚本仅做 **CV 评估**，未生成 `submission.csv`。提交需：

1. 在**全部 250 张**上训练最终 LoRA + 线性头（相同超参）  
2. 对测试集推理，输出 `filename,label` 格式 CSV  

可在 `run_lora_cv.py` 基础上新增 `train_full_and_predict.py`（待实现）。

---

*文档版本：2026-06-01 | 对应代码：`run_lora_cv.py`（normalize bug 已修复）*

---

## 13. HP grid ????????2026-06-03?

**HP grid** ?? backbone / 518 ?? / ?? PIL ????? **LoRA rank?4/8/16?**?**epochs?20/25/30?**?**cosine LR??/??**?  
???`r8_e30_cosine`?BA=**0.668** ? ?? `best_config.json`?

| ? | ????? |
|----|------------|
| epochs | **30** |
| cosine_lr | **?**?`--no-cosine-lr` ??? |
| rank | 8 |
| ?? | ? `best_config.json` |

???????`experiment_records.json` / `EXPERIMENT_RECORDS.md`  
Grid ???`grid_runs/grid_summary_hp.json`?`grid_summary_aug.json`

