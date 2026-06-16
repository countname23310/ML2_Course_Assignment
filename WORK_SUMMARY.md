# Week 15 实验工作汇总

> 本文档整理 LoRA 细胞分类、融合管线、伪标签、骨干对比、VL 泄漏验证等全部工作。  
> **主结果（可写进报告）**：严格 5-fold CV，Linear + End2end 概率融合 **BA = 0.720**（`w=0.72`）。  
> 更新日期：2026-06-10

---

## 1. 任务与数据

| 项 | 说明 |
|----|------|
| 数据 | 250 张 PNG，5 类细胞图像 |
| 主指标 | Balanced Accuracy (BA) |
| 环境 | `D:\Anaconda\envs\ml2_env\python.exe` |
| 工作目录 | `week 15/` |

**文件名泄漏**：部分 VL prompt 若包含原始文件名（含类别信息），BA 可虚高至 ~1.0，**不可作为有效结果**。所有 honest VL 实验需 `mask_filename=True`。

---

## 2. 核心概念（写报告必区分）

### 2.1 OOS / OOF

| 术语 | 含义 |
|------|------|
| **OOS** (Out-of-sample) | 预测来自**从未在该图像（带标签）上训练**的模型 |
| **OOF** (Out-of-fold) | 5-fold CV 中，每张图只在其作为 **val 折** 时被预测一次 |

### 2.2 两种评估协议

| 协议 | 划分 | 是否用伪标签 | 能否与 0.72 直接比 |
|------|------|--------------|-------------------|
| **严格 5-fold CV** | 每折 train 200 / val 50，`cv_seed=42` | 否 | ✅ 主结果 |
| **200/50 dev–frozen** | dev 200 + frozen 50（`split_seed42.json`） | 可（frozen 作伪标签进 student） | ❌ transductive，数字偏高 |

### 2.3 Round 0/1/2（伪标签迭代）

- `--rounds 2` → 执行 round **0, 1, 2**（共 3 次 student 训练）
- **不是** epoch 数，**不是** fold 数
- **Teacher**：生成 frozen 伪标签的模型（只在 dev 上训练）
- **Student**：在 dev 真标签 + frozen 伪标签上重训的模型

### 2.4 LN（LayerNorm）

End2end 头结构：`LoRAClassifier` = **LN → Dropout → Linear**。  
Linear 0.688 分支在推理时用 **sklearn LR + 缓存特征**，不是 PyTorch LN head。

---

## 3. 最终 LoRA 配置

来源：`best_config.json`（HP grid 选中 `r8_e30_cosine`）

| 参数 | 值 |
|------|-----|
| Backbone | `vit_small_patch14_dinov2.lvd142m` (DINOv2-S) |
| 输入尺寸 | **518 px** |
| LoRA rank | 8，alpha=16，dropout=0.05 |
| target_modules | qkv, proj, fc1, fc2 |
| 训练 | 30 epoch，cosine LR，batch=4 |
| CV | 5-fold，`seed=42` |

---

## 4. 主结果 leaderboard（严格 5-fold，无泄漏）

| 方法 | BA | 说明 | 结果文件 |
|------|-----|------|----------|
| **Linear + End2end prob blend** | **0.720** | `w=0.72`；3-seed Linear prob_avg + 3-seed End2end prob_avg | `runs/linear_end2end_blend_best.json` |
| End2end 3-seed vote | 0.708 | LN head 多数票 | `runs/end2end_seed_fusion.json` |
| End2end 3-seed prob_avg | 0.704 | | 同上 |
| Linear 3-seed prob_avg | 0.688 | 缓存特征 + sklearn LR | `runs/lora_rag_cache_seed*/` |
| Linear+End2end blend (w=0.7) | 0.716 | 权重消融 | `runs/remaining_angles.json` |
| Caption B_concat_lr | 0.632 | VLM caption 特征拼接 LR | `runs/vlm_caption_pipeline.json` |
| VL masked @518 | 0.584 | Qwen2.5-VL，文件名打码 | `runs/vl_linear_hybrid.json` |
| local_text_llm | 0.588 | 纯文本 LLM，无图像 | `runs/controlled_ablation_cv.json` |
| DINOv2-**Base** Linear 3-seed | **0.660** | 更大骨干反而更差 | `runs/backbone_compare_summary.json` |

**0.72 融合公式**：

```
pred = argmax( w * p_linear + (1-w) * p_end2end )
w = 0.72
```

**各折 BA**（主结果）：`[0.76, 0.72, 0.72, 0.70, 0.70]`，std ≈ 0.020

---

## 5. 文件名泄漏实验（不可引用）

| 设置 | BA | 原因 |
|------|-----|------|
| ref_vlm_rag（未打码） | **1.000** | prompt 含文件名 |
| local_vl_aligned（未打码） | 0.996 | 同上 |
| vl_rag_image_ref（未打码） | 0.988 | 同上 |
| ref_vlm_rag **masked** | 0.284 | 打码后真实水平 |
| local_vl_aligned **masked** | 0.564 | 打码后 |

结论：**未打码 VL ~1.0 是泄漏，不是模型能力。**

---

## 6. 骨干替换实验

脚本：`run_backbone_compare.py`

| Backbone | 协议 | BA | vs DINOv2-S Linear |
|----------|------|-----|-------------------|
| DINOv2-S | 5-fold Linear 3-seed | 0.688 | baseline |
| DINOv2-Base | 5-fold Linear 3-seed | **0.660** | **−0.028** |
| Phikon-v2 | 权重已下载至 `model_store/huggingface/owkin--phikon-v2/` | 未完整 benchmark | — |

DINOv2-Base 曾 CUDA OOM，修复：`batch_size=2`。

**结论**：换更大 DINOv2-Base **未** 超过 Small；小样本 + LoRA 下 Base 未体现优势。

---

## 7. 伪标签实验

### 7.1 Local self-train（transductive，不可与 0.72 并列）

脚本：`run_local_self_train.py`  
协议：200 dev + frozen50 伪标签 + frozen50 评估  
Teacher：单头 end2end，conf=0.8

| Round | n_train | n_pseudo | frozen BA | 伪标签 oracle |
|-------|---------|----------|-----------|---------------|
| 0 | 180 | 26 | 0.66 | 73.1% |
| 1 | 206 | 36 | 0.72 | 86.1% |
| 2 | 216 | 36 | **0.86** | — |

结果文件：`runs/local_self_train/local_self_train_summary.json`

**注意**：frozen 进入训练集（transductive），**不能**与严格 5-fold 0.72 同等报告。

### 7.2 诚实伪标签 + 0.72 融合（Scheme A / B / C）

脚本：`run_pseudo_fusion_experiments.py`  
结果：`runs/pseudo_fusion_experiments.json`

#### Arm A — 严格 5-fold blend（复现主结果）

| 项 | 值 |
|----|-----|
| 泄漏 | **无** |
| BA | **0.720** |
| 伪标签 | 未使用 |

#### Arm C — OOF blend（250 张各预测一次）

| 项 | 值 |
|----|-----|
| 泄漏 | **无**（OOF 指标） |
| BA | **0.720** |
| 伪标签 | 未使用 |

#### Arm B v1 — dev-only blend teacher + frozen 伪标签

| 项 | 值 |
|----|-----|
| Teacher | **每轮重训** LoRA + LR + end2end blend |
| conf | 0.8 |
| Round 0→2 | n_pseudo: 27→6→6；frozen BA: 0.62→0.60→**0.70** |
| 最终 | **0.70** |

**v1 问题**：
1. 伪标签每轮**替换**而非累积（27→6）
2. 每轮重训 teacher，非固定 3-seed 0.72 teacher
3. Student 评估用 end2end only，非 blend

#### Arm B v2 — 改进版（固定 3-seed 0.72 teacher）

相对 v1 的改进：
1. **固定** 3-seed dev-only blend teacher（不在每轮重训）
2. 伪标签 **blend argmax** 作标签；**e2e max conf** 作阈值（3-seed mean e2e）
3. 伪标签 **累积**（union）
4. Student **warm-start** 跨 round
5. 评估用 **student blend**（与 0.72 公式一致）
6. Teacher 缓存：`runs/pseudo_fusion_b_v2/teacher_cache_v2.npz`（`--skip-teacher` 可跳过 Phase 1）

**B v2 运行结果**（conf=0.8, rounds=2）：

| 阶段 | frozen BA (blend) | 备注 |
|------|-----------------|------|
| Teacher-only（3-seed，无伪标签） | 0.62 | 200/50 上单次划分，非 5-fold 平均 |
| Round 0 (+13 pseudo, oracle 92.3%) | 0.64 | |
| Round 1 | **0.70** | 与 B v1 最佳持平 |
| Round 2（最终） | 0.64 | warm-start 方差，回退 |

**第一次 B v2（未修 conf）**：用 blend max prob 筛伪标签 → conf≥0.8 时 **n=0** → student 跌至 0.60。  
**修复后**：e2e 置信度筛伪标签 → 13 条，oracle 92.3%。

#### 伪标签 + 0.72 管线：是否退化？

| 对比对象 | 结论 |
|----------|------|
| vs **0.72 主结果** | **到不了 0.72**（协议不同 + teacher 在 frozen50 仅 ~0.62–0.70） |
| vs **teacher-only（同协议）** | **无稳定提升**；最好 0.70，最终轮可回退至 0.64 |
| vs **B v1 最终 0.70** | **持平**，未超越 |
| vs **local 0.86** | 远低于（伪标签少、teacher 不同、流程更保守） |

**一句话**：在「0.72 blend 当老师 + 200/50 伪标签」路径上，**伪标签没有带来稳定增益**；相对 0.72 诚实 CV 不能算增强版，只能标为 **transductive ablation**。

#### 未运行：Arm A_inner_masked

在 5-fold 内对 inner 80% 重训 LoRA 再伪标签 val 20%——计算量大，且用 full-fold cache 伪标签 train 会泄漏 in-sample 信号。

---

## 8. 0.72 管线结构（复现主结果）

```
对每个 fold (train 200 / val 50):
  对 seed ∈ {42, 43, 44}:
    训练 LoRA end2end → 缓存 Linear 特征 + end2end probs
  p_linear = mean_seed( LR.predict_proba(val) )
  p_e2e    = mean_seed( softmax(end2end(val)) )
  p_blend  = 0.72 * p_linear + 0.28 * p_e2e
  pred     = argmax(p_blend)
5-fold BA 平均 → 0.720
```

相关脚本/缓存：
- `lora_rag_cache.py` / `cache_end2end_probs.py` — fold-honest 特征与概率缓存
- `runs/lora_rag_cache_seed{42,43,44}/`
- `runs/end2end_probs_seed{42,43,44}/`

---

## 9. 关键脚本索引

| 脚本 | 用途 |
|------|------|
| `run_pseudo_fusion_experiments.py` | Scheme A/B/C 诚实伪标签 + 融合 |
| `run_local_self_train.py` | Local 伪标签（0.86 transductive） |
| `run_backbone_compare.py` | DINOv2-Base / Phikon 骨干对比 |
| `run_medical_lora_cv.py` | Phikon LoRA CV |
| `run_controlled_ablation_cv.py` | VL/文本/检索消融（含打码） |
| `run_rag_vl_cv.py` | RAG+VL pipeline |
| `refrence/self_train.py` | 参考伪标签（conf=0.9） |

**B v2 复现命令**：

```powershell
cd "week 15"
D:\Anaconda\envs\ml2_env\python.exe run_pseudo_fusion_experiments.py `
  --arms B_dev_frozen_v2 `
  --conf-threshold 0.8 --rounds 2 `
  --input-size 518 --epochs 30 --cosine-lr
```

Teacher 已缓存时：

```powershell
... --skip-teacher
```

---

## 10. 报告撰写建议

### 10.1 应作为主结果

- **BA = 0.720**，严格 5-fold CV，Linear+End2end blend，`w=0.72`，无伪标签，无泄漏

### 10.2 可作为消融 / 附录

| 内容 | 如何标注 |
|------|----------|
| End2end vote 0.708 | 同协议 ablation |
| DINOv2-Base 0.660 | 骨干对比，未超 Small |
| VL masked ~0.56–0.58 | 多模态尝试，远低于融合 |
| Local pseudo 0.86 | **transductive 200/50**，不可与 0.72 并列 |
| Scheme B frozen 0.64–0.70 | **transductive**，伪标签未稳定增益 |
| VL 未打码 ~1.0 | **泄漏 demo**，勿引用 |

### 10.3 禁止写法

- ❌ 「伪标签将 0.72 提升到 0.86」
- ❌ 「VL 达到 100% 准确率」
- ❌ 把 200/50 frozen BA 与 5-fold CV BA 混在一张表不加协议说明

---

## 11. 开放项 / 可选后续

1. Phikon-v2 完整 benchmark：`run_backbone_compare.py --backbone phikon_v2`
2. B v2 调参：`--conf-threshold 0.75` 增加伪标签；`--rounds 1` 停在 round1 的 0.70
3. 5-fold 内 honest pseudo（inner split 重训 LoRA）— 未做，成本高
4. 全量 250 refit + 测试集提交：`run_lora_submit.py`

---

## 12. 结果文件速查

| 文件 | 内容 |
|------|------|
| `runs/linear_end2end_blend_best.json` | 主结果 0.72 |
| `runs/pseudo_fusion_experiments.json` | A/C/B v1/B v2 伪标签融合 |
| `runs/local_self_train/local_self_train_summary.json` | Local 伪标签 0.86 |
| `runs/backbone_compare_summary.json` | DINOv2-Base 对比 |
| `runs/end2end_seed_fusion.json` | End2end 多种子融合 |
| `runs/remaining_angles.json` | blend 权重 sweep |
| `runs/controlled_ablation_cv.json` | VL 泄漏 + masked 消融 |
| `runs/vl_linear_hybrid.json` | 518px VL+Linear hybrid |
| `best_config.json` | 最终 LoRA 超参 |

---

## 13. 实验时间线摘要

1. HP grid → DINOv2-S LoRA 518px 基线 (~0.668 end2end)
2. Linear 缓存 + 3-seed 融合 → Linear 0.688
3. End2end LN head + 3-seed → 0.708 vote
4. Linear+End2end prob blend → **0.720**（主结果）
5. VL/RAG/ caption 多模态 → 打码后 ~0.56–0.63，低于融合
6. 发现文件名泄漏 → 打码验证，~1.0 作废
7. DINOv2-Base 替换 → 0.660，未超 Small
8. Local 伪标签 → transductive 0.86
9. Scheme A/B/C：诚实伪标签 + 0.72 teacher
10. B v2 改进固定 teacher + 累积伪标签 → **未稳定超过 B v1/0.72**
