# GitHub 最小上传说明

仓库只保留 **主结果 BA=0.72** 与 **提交 CSV** 的最小复现链；探索脚本（CLIP/RAG/VLM/baseline 等）留在本地。

## 上传文件一览（约 18 个 .py）

| 类别 | 文件 |
|------|------|
| 数据与融合 | `cell_dataset.py`, `fusion_utils.py` |
| 训练公共 | `lora_common.py`, `model_store_utils.py`, `project_paths.py`, `stain_aug.py`, `vendor/` |
| 特征/概率缓存 | `cache_end2end_probs.py`, `lora_rag_cache.py` |
| 主结果复现 | `run_lora_grid.py` → `run_lora_cv.py` → 缓存 → `run_end2end_seed_fusion.py` → **`run_remaining_angles.py`** |
| 提交 | **`run_submit_blend_csv.py`**（监督 blend CSV） |
| 伪标签推理 | `run_submit_pseudo_csv.py`（读取已导出的 student 权重；训练管线在本地） |
| 配置与结果 | `best_config.json`, `results/*.csv`, `requirements.txt`, `README.md`, `CODE_MANIFEST.md` |

**不上传**：`run_cv_baseline.py`、`unlabeled_pipeline.py`、60+ 探索 `run_*.py`、`report/`、`runs/`、训练图片等。

## 复现主结果（简要）

```powershell
conda activate ml2_env
cd "week 15"

# 1. LoRA 超参（或直接使用仓库内 best_config.json）
python run_lora_grid.py

# 2. 缓存 Linear 特征 + End2end 概率（3 seed）
python lora_rag_cache.py --seeds 42,43,44 --epochs 30 --cosine-lr --input-size 518
python cache_end2end_probs.py --seeds 42,43,44

# 3. 分支融合 → BA=0.72
python run_end2end_seed_fusion.py --seeds 42,43,44
python run_remaining_angles.py

# 4. 全量训练 + 测试集 CSV
python run_submit_blend_csv.py --test-root data/unlabeled_cells/test_shuffled `
  --output results/24124000.csv --input-size 224
```

## 模块改名说明

原 `week15_data.py` 已重命名为 **`cell_dataset.py`**（数据集类与 `data/` 路径常量，无 `week15.py` 文件）。
