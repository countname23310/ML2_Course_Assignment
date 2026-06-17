# ML-2 期末大作业：少样本细胞五分类

学号：**24124000** | 主指标：Balanced Accuracy / Macro-F1

**GitHub 仓库**：https://github.com/countname23310/ML2_Course_Assignment

## 快速开始

```powershell
conda activate ml2_env
cd "week 15"
pip install -r requirements.txt

# 数据：将课程 data/ 放到本目录（250 张 Class_0~4 + 可选 unlabeled_cells/test_shuffled）
# 预训练权重：首次运行会自动下载到 model_store/（已 gitignore，需本地缓存）

# 复现主结果融合（需先跑 lora cache + end2end cache，见 CODE_MANIFEST.md）
python run_remaining_angles.py

# 生成正式提交 CSV
python run_submit_blend_csv.py --test-root data/unlabeled_cells/test_shuffled `
  --output results/24124000.csv --input-size 224
```

## 目录结构

```
week 15/
├── results/              # 提交 CSV（上传 GitHub）
├── vendor/               # 最小数据/划分工具（替代 refrence/ 中的 data + make_splits）
├── lora_common.py        # LoRA 训练公共模块
├── run_*.py              # 各实验入口脚本
├── runs/                 # 实验产物（gitignore，本地重跑）
├── model_store/          # 预训练权重缓存（gitignore）
├── data/                 # 训练数据 Class_0~4（上传）；unlabeled_cells/（gitignore）
├── 15.md                 # 作业说明
├── CODE_MANIFEST.md      # 实验脚本清单与上传说明
└── WORK_SUMMARY.md       # 实验结果汇总
```

## 主结果

- **严格 5-fold CV**：Linear + End2end blend `w=0.72` → **BA = 0.720**
- **正式提交**：`results/24124000.csv`（监督 blend @224）
- **伪标签补充**：`results/24124000_pseudo.csv`（需本地生成）

## 不上传的内容（见 `.gitignore`）

| 目录 | 原因 |
|------|------|
| `server/` | 服务器部署脚本 |
| `report/` | 本地报告生成 |
| `refrence/` | 课程 reference 完整代码（本仓库用 `vendor/` 替代最小子集） |
| `runs/` |  checkpoint / 中间 npz（~GB 级） |
| `model_store/` | 预训练模型（~50GB） |
| `data/unlabeled_cells/` | 61881 张测试图（课程数据，不上传） |

## 依赖

见 `requirements.txt`：timm, peft, scikit-learn, transformers, open-clip-torch 等。

## 报告

实验报告草稿见 `WORK_SUMMARY.md`、`FINAL_REPORT.md`；Word 版在本地 `report/` 目录生成（不上传）。
