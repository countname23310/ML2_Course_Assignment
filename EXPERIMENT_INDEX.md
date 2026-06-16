# Week 15 实验记录索引（写报告用）

**说明**：绝大多数 CV 实验**只保存 JSON 指标**，**不保存模型权重**（除非特别注明）。复现需用相同命令 + seed 重新训练。

---

## 1. 文档（报告主材料）

| 文件 | 内容 |
|------|------|
| `15.md` | 作业要求 |
| `REPORT.md` | 综合实验报告（方法、对比、OOF、TODO） |
| **`WORK_SUMMARY.md`** | **全文汇总：0.72 主结果、伪标签 A/B/C、骨干对比、VL 泄漏、报告规范** |
| `MODEL_CONFIG.md` | 最终 LoRA 方案完整配置与复现命令 |
| `EXPERIMENTS.md` | 三条 pipeline 注册表与 leaderboard |
| `experiment_log.md` | 早期 backbone 对比日志 |
| `clip_sweep_summary.md` | CLIP 64 组 sweep 摘要 |
| `PIPELINE3_PLAN.md` | RAG 方案设计 |
| `EXPERIMENT_RECORDS.md` | ???????? grid epochs/BA? |
| `experiment_records.json` | ???????? |
| `best_config.json` | HP grid ???????????? |
| `grid_runs/grid_summary_hp.json` | HP grid ?? |
| `grid_runs/grid_summary_aug.json` | Aug grid ?? |

---

## 2. 结果 JSON（按方案）

### Grid sweep?HP / Aug / Resolution?

| ?? | ?? BA | tag | epochs | ?? |
|------|---------|-----|--------|------|
| HP grid | **0.668** | r8_e30_cosine | 30 + cosine | `grid_runs/grid_summary_hp.json` |
| Aug grid | 0.664 | randaugment | 25 | `grid_runs/grid_summary_aug.json` |
| Resolution | 0.636 | res224 | 25 | `grid_runs/res*.json` |

?? `EXPERIMENT_RECORDS.md` / `experiment_records.json`?

### 最终方案：DINOv2-S + LoRA

| 文件 | BA (约) | 说明 |
|------|---------|------|
| `lora_results_dino25.json` | 0.636 | 首次 25 epoch 完整 CV |
| `lora_reproduce_seed42.json` | 0.660 | seed=42 复现 |
| `lora_oof_baseline.json` | 0.656 | OOF + 混淆矩阵（**Class_3/4 recall 低**） |
| `lora_repeat_runs/lora_repeats_summary.json` | **0.649±0.015** | 5 seed 重复（最稳健） |
| `lora_repeat_runs/lora_seed42_run1.json` … `seed46` | 0.624–0.668 | 各次明细 |
| `lora_results.json` | 0.352 | LoRA 5 epoch 快速测试（未收敛） |
| `lora_results_dino25_linear_vs_knn.json` | 0.560 linear | **含 normalize bug，勿引用** |
| `lora_rag_results.json` | — | LoRA + RAG 集成（跑完后填入） |

### Pipeline 1：timm 骨干

| 文件 | Best BA | 说明 |
|------|---------|------|
| `backbone_sweep_results.json` | 0.488 | 8 模型 feature+LR |
| `freeze_compare_results.json` | 0.524 | 冻结 vs 解冻 2 block |
| `medical_backbone_results.json` | — | Phikon 等 |
| `medical_backbone_phikonv2_results.json` | 0.516 | Phikon-v2 冻结+LR |

### Pipeline 1++：医学 / LoRA

| 文件 | BA | 说明 |
|------|-----|------|
| `medical_lora_phikonv2_results.json` | 0.576 | Phikon-v2 + LoRA |
| `medical_unfreeze_phikonv2.json` | 0.432 | 解冻过拟合 |
| `medical_unfreeze_phikon.json` | 0.356 | |
| `medical_unfreeze_phikonv2_1block.json` | — | 1 block 消融 |

### Pipeline 2：CLIP

| 文件 | Best BA | 说明 |
|------|---------|------|
| `clip_pipeline_results.json` | 0.508 | ViT-B-32 快速 run |
| `clip_sweep_results.json` | 0.512 | 64 组 full sweep |

### Pipeline 3：RAG（冻结 DINO 特征）

| 文件 | BA | 说明 |
|------|-----|------|
| `rag_pipeline_results.json` | 0.396 majority | **旧 RAG，非 LoRA 特征** |

---

## 3. 图表 / OOF

| 路径 | 说明 |
|------|------|
| `oof_output/oof_baseline.json` | 250 条 OOF 指标 + 混淆矩阵 |
| `oof_output/oof_confusion_baseline.png` | 混淆矩阵图 |
| `oof_output/oof_lora_rag*.json/png` | LoRA+RAG 跑完后生成 |

---

## 4. Model weights (pretrained + checkpoints)

### Pretrained (project local)

| Path | Notes |
|------|------|
| `model_store/timm/vit_small_patch14_dinov2.lvd142m/model.safetensors` | DINOv2-S (synced) |
| `model_store/huggingface/owkin--phikon-v2/` | Phikon-v2 after `sync_pretrained_models.py --all` |

Sync: `python sync_pretrained_models.py --all`

### Training checkpoints (default ON for LoRA scripts)

| Path | Script |
|------|--------|
| `model_store/checkpoints/lora_cv/fold{N}_seed{S}.pt` | `run_lora_cv.py` |
| `model_store/checkpoints/lora_rag_cv/` | `run_lora_rag_cv.py` |
| `model_store/checkpoints/submit/lora_full.pt` | `run_lora_submit.py` |

Older CV runs: JSON only, no `.pt`. See `model_store/README.md`.

---

## 5. 脚本 ↔ 实验 对照

| 脚本 | 产出 |
|------|------|
| `run_cv_baseline.py` | baseline feature/finetune |
| `run_backbone_sweep.py` | `backbone_sweep_results.json` |
| `run_freeze_compare.py` | `freeze_compare_results.json` |
| `run_lora_cv.py` | LoRA CV + `--save-oof` |
| `run_lora_repeats.py` | `lora_repeat_runs/` |
| `run_lora_submit.py` | `submission.csv` + checkpoint |
| `run_lora_rag_cv.py` | LoRA + RAG 集成 |
| `run_lora_grid.py` | `grid_runs/` |
| `run_medical_*.py` | 医学骨干 JSON |
| `run_clip_*.py` | CLIP JSON |
| `run_rag_cv.py` | 冻结 DINO RAG |

---

## 6. 报告推荐引用数字

| 用途 | 推荐来源 |
|------|----------|
| 主结果（稳健） | `lora_repeat_runs/lora_repeats_summary.json` → **0.649±0.015** |
| 单次最佳 | `lora_reproduce_seed42.json` → 0.660 |
| 误差分析 | `lora_oof_baseline.json` → 各类 recall |
| vs 解冻 | `freeze_compare_results.json` → 0.524 |
| vs CLIP | `clip_sweep_summary.md` → 0.512 |
| vs 旧 RAG | `rag_pipeline_results.json` → 0.396 |

---

*更新：加入 LoRA+RAG 实验索引；checkpoint 说明*
