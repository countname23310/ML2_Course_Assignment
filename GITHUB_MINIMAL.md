# GitHub 最小上传说明

远程仓库看起来「没有本地那种分类文件夹」，原因如下：

1. **大目录被 `.gitignore` 排除**：`runs/`、`report/`、`grid_runs/`、`lora_repeat_runs/`、`model_store/`、`data/unlabeled_cells/` 等只在本地，从未 push。
2. **脚本平铺在仓库根目录**：历史上为快速实验，80+ 个 `run_*.py` 和 `*.json` 直接放在 `week 15/` 根下，没有 `pipelines/` 子包，所以 GitHub 首页像「一堆文件」。
3. **训练图占多数**：此前曾上传 250 张 `Class_X/*.png`，在网页上刷屏，更像数据 dump 而非代码结构。

## 最小上传集（当前策略）

| 类别 | 路径 |
|------|------|
| 公共模块 | `lora_common.py`, `week15_data.py`, `model_store_utils.py`, `project_paths.py`, `stain_aug.py`, `vendor/` |
| 主结果复现 | `run_cv_baseline.py`, `run_lora_cv.py`, `run_lora_grid.py`, `cache_end2end_probs.py`, `lora_rag_cache.py`, `run_end2end_seed_fusion.py`, `run_linear_optimizations.py`, `run_remaining_angles.py`, `run_submit_blend_csv.py` |
| 伪标签提交 | `unlabeled_pipeline.py`, `run_unlabeled_pipeline.py`, `run_submit_pseudo_csv.py` |
| 配置与结果 | `best_config.json`, `results/`（CSV + 关键 metrics JSON） |
| 文档 | `README.md`, `CODE_MANIFEST.md`, `15.md`, `data/README.md` |
| 依赖 | `requirements.txt` |

**不上传**：250 张训练 PNG、60+ 探索脚本、根目录实验 JSON、报告与 `runs/` 产物。

## 推送精简后的仓库

```powershell
cd "D:\Big_School\semester2.2\ML(2)\week 15"
git add .gitignore GITHUB_MINIMAL.md data/README.md README.md
git commit -m "Slim GitHub repo to minimal reproducible code"
git push origin main
```

若需从**历史**中删除大文件以缩小仓库体积，再执行：

```powershell
git filter-branch --force --index-filter "git rm -rf --cached --ignore-unmatch data/Class_0 data/Class_1 data/Class_2 data/Class_3 data/Class_4" HEAD
git push origin main --force
```
