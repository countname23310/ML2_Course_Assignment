# 细胞图像五分类实验报告（Week 15）

> 说明：工作区内未找到 `finalreport.docx`，本报告参考课程实验报告的常见写法（摘要—方法—实验—结果—讨论—结论），并结合 `WORK_SUMMARY.md` 与全部可复现结果撰写。  
> 环境：`D:\Anaconda\envs\ml2_env\python.exe`；数据：`week 15/data/`（250 张 PNG，5 类）；主指标：**Balanced Accuracy (BA)**。

---

## 摘要

本实验在极小样本（每类约 50 张）条件下，基于 **DINOv2-S + LoRA** 完成五类细胞图像分类。通过 **Linear 分支与 End2end 分支的概率融合**，在严格 5-fold 交叉验证下取得 **BA = 0.720**（`w=0.72`，三随机种子平均），为全文最可信主结果。  
在允许伪标签的 **200 dev / 50 frozen** 协议下，经真标签泄露修复与 v4 管线优化，transductive 评估最好约 **0.70**；强制 **dev200 全量训练** 后 teacher 提升至 **0.74**，student 最终仍为 **0.70**，未超过严格 CV 主结果。  
多模态（VL / caption）与更大骨干（DINOv2-Base）均未带来增益；文件名未打码的 VL 实验出现 ~1.0 的虚高，已排除。

---

## 1. 任务与数据

- **任务**：5 类细胞 PNG 图像分类。  
- **规模**：共 250 张，类别大致均衡。  
- **预处理**：DINOv2 默认 **518×518** 输入；LoRA 微调 backbone，线性头或 LN+Linear 头。  
- **评估指标**：Balanced Accuracy（各类召回率平均，缓解类不均衡）。

---

## 2. 方法概述

### 2.1 基线：DINOv2-S + LoRA

超参来自 HP grid（`best_config.json`，tag `r8_e30_cosine`）：

| 参数 | 值 |
|------|-----|
| Backbone | `vit_small_patch14_dinov2.lvd142m` |
| LoRA rank / alpha / dropout | 8 / 16 / 0.05 |
| target_modules | qkv, proj, fc1, fc2 |
| 训练 | 30 epoch，cosine LR，batch=4 |

### 2.2 双分支与融合（主结果来源）

1. **Linear 分支**：缓存 LoRA 特征，fold 内 sklearn LR，`predict_proba`。  
2. **End2end 分支**：PyTorch 头 `LN → Dropout → Linear`，输出 softmax。  
3. **融合**（三 seed 概率平均后）：

\[
\hat{p} = 0.72 \cdot p_{\text{linear}} + 0.28 \cdot p_{\text{end2end}}, \quad \hat{y} = \arg\max \hat{p}
\]

### 2.3 伪标签自训练（补充实验）

**协议**：200 张 dev（有真标签）+ 50 张 frozen（仅伪标签进训练，真标签仅用于最终 BA 评估）。

| 版本 | 要点 |
|------|------|
| v3 honest | `PathLabelDataset` 显式伪标签；blend LR 仅 dev support |
| v4 | dev200 LR support；3-seed student blend；soft KL + conf² 权重；teacher warm-start |
| v4 + **full dev200** | LoRA 在 **全部 dev200** 上训练，取消 inner val20 early-stop |

**约定**：伪标签本身不计为泄露；**frozen 真标签不得进入训练 loss**（曾用文件夹标签导致 0.92 虚高，已修复）。

---

## 3. 实验设计

### 3.1 协议 A：严格 5-fold CV（主结果）

- `StratifiedKFold(5, seed=42)`，每折 train 200 / val 50。  
- val 样本 **不参与** 该折训练；Linear 与 End2end 均为 fold-honest 缓存。  
- 报告 **5 折 BA 均值 ± 标准差**。

### 3.2 协议 B：200 / 50 dev–frozen（伪标签）

- `split_seed42.json`：dev 200，frozen 50。  
- 可选 inner split：dev180 训练 + dev20 early-stop（v4 默认）；或 **full dev200**（无 early-stop）。  
- frozen50 既作伪标签池又作评估集 → **transductive**，数值不可与 0.72 直接并列，仅作补充。

---

## 4. 结果

### 4.1 主结果（协议 A）

| 方法 | BA | 备注 |
|------|-----|------|
| **Linear + End2end blend (w=0.72)** | **0.720** | 3-seed prob_avg，主结果 |
| End2end 3-seed vote | 0.708 | |
| End2end 3-seed prob_avg | 0.704 | |
| Linear 3-seed prob_avg | 0.688 | |

各折 BA：`[0.76, 0.72, 0.72, 0.70, 0.70]`，std ≈ 0.020。  
结果文件：`runs/linear_end2end_blend_best.json`。

### 4.2 伪标签与自训练（协议 B，诚实实现）

| 实验 | dev 训练 | Teacher frozen BA | Best student BA | 说明 |
|------|----------|-----------------|-----------------|------|
| v3 honest | dev180+val20 | 0.62 | **0.68** | 修复真标签泄露后 |
| v4 | dev180+val20 | 0.66 | **0.70** @ round0 | soft pseudo + 3-seed |
| **v4 full dev200** | **dev200 全量** | **0.74** | **0.70** @ round2 | 本次新跑 |
| 泄露版 local/blend | — | — | ~~0.86–0.92~~ | **勿引用** |

**dev200 实验细节**（`runs/blend_self_train_dev200/`）：

| Round | n_train | n_pseudo | BA (blend) |
|-------|---------|----------|------------|
| 0 | 237 | 41 | 0.66 |
| 1 | 241 | 42 | 0.68 |
| 2 | 242 | 42 | **0.70** |

Teacher 在 frozen 上从 0.66（dev180）升至 **0.74**（dev200），说明全量 dev 训练显著强化 teacher；但 student 经伪标签迭代后在 round0 反而降至 0.66，最终 round2 才回到 0.70，**未优于 v4 dev180 的 round0**，也 **未超过 5-fold 0.72**。

### 4.3 消融与负结果

| 方向 | BA | 结论 |
|------|-----|------|
| DINOv2-Base Linear | 0.660 | 小样本下不如 Small |
| VL / caption（文件名打码） | ~0.56–0.63 | 远低于融合基线 |
| VL 未打码 | ~1.0 | 文件名泄漏，无效 |
| Mahalanobis 等融合 | <0.69 | 未超 Linear 单路 |

---

## 5. 讨论

### 5.1 为何 Round 0 不是 0.72？

0.72 是 **5-fold 平均 + 不同 val 划分 + 全折 200 训练 + 缓存 3-seed 融合**；frozen50 实验是 **单次 holdout + transductive 伪标签 + 重训 LoRA**，二者协议不同。即使 v4 在 round0 达到 0.70，也只表示在 **该 frozen50** 上的表现，不能替代主结果。

### 5.2 dev180 与 dev200

- **dev180**：dev200 中划出 10%（20 张）作 early-stop，LoRA loss 只用 180 张。  
- **dev200 全量**：200 张全部进 loss，固定 30 epoch，无 val 早停。  
- v4 已将 **blend LR support** 设为 dev200；再强制 LoRA dev200 主要提升 **teacher（0.66→0.74）**，student 受伪标签噪声与过拟合影响，最终仍约 0.70。

### 5.3 伪标签的价值

在诚实实现下，伪标签 **未稳定超越** 严格 CV 融合（0.72）。收益受限于：frozen 仅 50 张、teacher 在 frozen 上本身有限、伪标签 oracle 约 75–85%、多轮迭代易回退（round2 优于 round0 但不稳定）。

---

## 6. 结论

1. **报告主结果**：严格 5-fold CV，Linear + End2end 概率融合，**BA = 0.720**（`w=0.72`）。  
2. **伪标签补充**：transductive 协议下诚实管线最好 **≈0.70**（v4 dev180 round0 与 v4 dev200 round2）；teacher-only 在 dev200 上可达 **0.74**。  
3. **不推荐**：未打码 VL、文件夹真标签训练 frozen、将 0.92 与 0.72 并列。  
4. **后续若继续优化**：可尝试 round0 早停、5-fold OOF teacher、或最终提交用 0.72 融合模型 refit 全 250 张（`run_lora_submit.py`）。

---

## 7. 复现命令

```powershell
cd "week 15"

# 主结果（需已有 lora_rag_cache + end2end_probs）
D:\Anaconda\envs\ml2_env\python.exe run_remaining_angles.py  # 或对应 blend 脚本

# 伪标签 v4（dev180 + val20 early-stop）
D:\Anaconda\envs\ml2_env\python.exe run_blend_self_train.py `
  --conf-threshold 0.65 --rounds 2 --epochs 30 --input-size 518 --cosine-lr

# 伪标签 v4 + 强制 dev200
D:\Anaconda\envs\ml2_env\python.exe run_blend_self_train.py `
  --full-dev-train --conf-threshold 0.65 --rounds 2 --epochs 30 --input-size 518 --cosine-lr `
  --out-dir runs\blend_self_train_dev200
```

**关键脚本**：`run_blend_self_train.py` → `arm_b_dev_frozen_v4`；主融合结果见 `runs/linear_end2end_blend_best.json`。

---

*报告生成日期：2026-06-10*
