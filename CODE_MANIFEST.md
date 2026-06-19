# 实验代码清单（GitHub 上传指南）

**仓库地址**：https://github.com/countname23310/ML2_Course_Assignment

本文档说明哪些代码需要上传、各脚本用途、以及依赖关系。

---

## 一、必须上传（核心复现链）

### 公共库

| 文件 | 作用 |
|------|------|
| `lora_common.py` | LoRA 构建、训练、特征提取、融合 |
| `cell_dataset.py` | PathLabelDataset、CellFewShotDataset、数据路径 |
| `model_store_utils.py` | timm/HF 权重缓存与离线加载 |
| `project_paths.py` | `vendor/` 与可选 `refrence/` 路径 |
| `vendor/data.py` | 数据列表、ImagePathDataset |
| `vendor/make_splits.py` | dev200 / frozen50 划分 |
| `fusion_utils.py` | 5-fold 评估与多种子/分支概率融合 |
| `stain_aug.py` | H&E 染色增强（可选） |
| `requirements.txt` | Python 依赖 |

### 主结果（BA=0.72）

| 脚本 | 用途 | 输出 |
|------|------|------|
| `run_cv_baseline.py` | 冻结/微调 baseline CV（**仅本地**，不上传 GitHub） |
| `run_lora_cv.py` | LoRA + Linear 5-fold CV | `lora_results*.json` |
| `run_lora_grid.py` | HP grid | `best_config.json` |
| `cache_end2end_probs.py` | 缓存 end2end 各折概率 | `runs/end2end_probs*/` |
| `lora_rag_cache.py` | 缓存 LoRA 特征（Linear 分支） | `runs/lora_rag_cache*/` |
| `run_end2end_seed_fusion.py` | End2end 多种子融合 | JSON |
| `run_linear_optimizations.py` | Linear 分支优化 | JSON |
| **`run_remaining_angles.py`** | **blend 权重搜索 → 0.72** | `runs/linear_end2end_blend_best.json` |
| **`run_submit_blend_csv.py`** | **全 250 训练 → 测试集 CSV** | `results/24124000.csv` |

### 伪标签管线

| 脚本 | 用途 |
|------|------|
| `unlabeled_pipeline.py` | 60k 伪标签 pipeline 核心（**仅本地**） |
| `run_unlabeled_pipeline.py` | 一键入口（**仅本地**） |
| `run_blend_self_train.py` | dev200/frozen50 自训练（v4/v5） |
| `run_pseudo_fusion_experiments.py` | A/B/C 诚实对比 arms |
| `run_local_self_train.py` | 本地 frozen50 伪标签 |
| `run_export_pseudo_labels.py` | 仅导出伪标签 |
| **`run_submit_pseudo_csv.py`** | **伪标签模型 → CSV** |

### 提交产物

| 路径 | 说明 |
|------|------|
| `results/24124000.csv` | 正式 blend 提交 |
| `results/24124000_pseudo.csv` | 伪标签提交（本地生成后上传） |
| `best_config.json` | 最优 LoRA 超参 |
| `runs/linear_end2end_blend_best.json` | 主结果 JSON（可选上传摘要；完整 runs/ 可不上传） |

---

## 二、建议上传（对比 / 消融实验）

### Baseline 与 sweep

| 脚本 | 路线 |
|------|------|
| `run_backbone_sweep.py` / `run_backbone_compare.py` | timm 骨干对比 |
| `run_freeze_compare.py` | 冻结 vs 解冻 |
| `run_clip_cv.py` / `run_clip_sweep.py` | CLIP zero-shot / feature LR |
| `run_lora_repeats.py` / `run_lora_resolution_sweep.py` | 重复实验 / 分辨率 |
| `run_medical_cv.py` / `run_medical_lora_cv.py` / `run_medical_unfreeze.py` | Phikon 医学模型 |
| `run_all_sweeps.py` / `run_priority_experiments.py` | 批量 sweep 入口 |

### RAG / VLM（探索性，非主结果）

| 脚本 | 说明 |
|------|------|
| `run_rag_cv.py` / `run_rag_k_sweep.py` / `run_rag_qwen7b.py` | 特征 RAG + LLM |
| `run_rag_vl_cv.py` / `run_vl_linear_hybrid.py` | Qwen2.5-VL |
| `run_vlm_caption_pipeline.py` | caption pipeline |
| `run_lora_rag_cv.py` / `run_lora_rag_llm.py` | LoRA 特征 + RAG |
| `download_qwen_vl.py` / `download_qwen7b.py` | 模型下载辅助 |

### Mahalanobis / 融合消融

| 脚本 | 说明 |
|------|------|
| `run_lora_mahalanobis_cv.py` | Mahalanobis CV |
| `run_strict_maha_cv.py` / `run_strict_maha_fusion.py` | 严格 Maha 融合 |
| `run_full_maha_cv.py` / `run_full_maha_fusion.py` | 完整 Maha |
| `run_strict_linear_rag_fusion.py` | Linear+RAG |

### 其他

| 脚本 | 说明 |
|------|------|
| `run_lora_full_train.py` / `run_lora_submit.py` | 全量训练 / 旧提交 |
| `run_self_train_pipeline.py` | reference 风格自训练 + Maha |
| `sync_pretrained_models.py` | 权重同步 |
| `lora_rag_analyze.py` / `pipeline_report.py` | 分析 / 汇总 |

---

## 三、不上传（已在 .gitignore）

| 路径 | 原因 |
|------|------|
| `server/` | 服务器专用 |
| `report/` | 报告生成与 docx |
| `refrence/` | 课程完整 reference；本仓库 `vendor/` 已含最小子集 |
| `runs/` | checkpoint、npz、日志（体积大，可重跑） |
| `model_store/` | 预训练权重 ~50GB |
| `data/unlabeled_cells/` | 61881 测试图 |

---

## 四、需要本地 `refrence/` 才能跑的脚本

以下脚本依赖课程 reference 中的 `transductive.py`、`train_lora.py`、`vlm_rag_*.py` 等（**未上传**）。Clone 后若需运行，请从课程材料复制 `refrence/` 到本地（已在 gitignore，不会进 GitHub）：

- `run_reference_pipeline.py`
- `run_reference_cv.py`
- `run_ref_cv_cache.py`
- `run_self_train_pipeline.py`
- `run_controlled_ablation_cv.py`
- `run_rag_vl_cv.py`

**主结果与正式提交不依赖 `refrence/`**，仅需 `vendor/`。

---

## 五、建议上传的文档 / 结果 JSON

| 文件 | 内容 |
|------|------|
| `15.md` | 作业要求 |
| `WORK_SUMMARY.md` | 全文实验汇总 |
| `MODEL_CONFIG.md` | 最终配置 |
| `EXPERIMENT_INDEX.md` | 实验索引 |
| `pipeline_comparison.json` | 各 pipeline BA 对比 |
| `runs/linear_end2end_blend_best.json` | 可复制到根目录或 `results/metrics/` |

可选：将关键 JSON 复制到 `results/metrics/` 便于报告引用（不必上传整个 `runs/`）。

---

## 六、推荐 GitHub 仓库最小集

若仓库体积要控制，至少包含：

1. 核心 `run_*.py`（6 个）+ `cell_dataset.py` + `fusion_utils.py` + `lora_common.py` + `model_store_utils.py`
2. `vendor/`、`project_paths.py`
3. `requirements.txt`、`README.md`、本文件、`15.md`、`WORK_SUMMARY.md`
4. `best_config.json`、`results/*.csv`
5. `data/Class_0` ~ `Class_4`（250 张，约数 MB）

测试集 `unlabeled_cells/` 与权重 `model_store/` 由评测方 / 本地提供。
