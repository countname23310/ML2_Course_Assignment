# 常用命令备忘（Week 15）

环境：`D:\Anaconda\envs\ml2_env\python.exe`  
工作目录：`week 15/`

---

## 1. 生成提交 CSV

### 正式提交（监督 blend，主方法）

```powershell
cd "D:\Big_School\semester2.2\ML(2)\week 15"

python -u run_submit_blend_csv.py `
  --test-root data/unlabeled_cells/test_shuffled `
  --output results/24124000.csv `
  --input-size 224 `
  --batch-size 4 `
  --epochs 30 `
  --cosine-lr `
  --work-dir runs/submit_224
```

- 方法：全 250 有标签 + Linear/End2end blend w=0.72，3 seed 平均  
- 断点续跑：同一命令再跑即可（已训 seed / 已存 predict chunk 会跳过）

### 伪标签管线提交（补充实验）

**cap=20（189 伪标签，round0 最佳）**

```powershell
python -u run_submit_pseudo_csv.py `
  --pipeline-dir runs/unlabeled_224 `
  --test-root data/unlabeled_cells/test_shuffled `
  --output results/24124000_pseudo.csv `
  --batch-size 4
```

**cap=50（492 伪标签，round1 最佳，frozen BA=0.72）**

```powershell
# 1) 训练（复用 teacher 预测时可只跑 filter_pseudo 之后）
python -u run_unlabeled_pipeline.py `
  --unlabeled-dir data/unlabeled_cells/test_shuffled `
  --out-dir runs/unlabeled_cap50 `
  --input-size 224 --rounds 1 --per-class-cap 50 `
  --conf-threshold 0.70 --epochs 30 --batch-size 4 --cosine-lr

# 2) 导出 CSV
python -u run_submit_pseudo_csv.py `
  --pipeline-dir runs/unlabeled_cap50 `
  --test-root data/unlabeled_cells/test_shuffled `
  --output results/24124000_pseudo_cap50.csv `
  --batch-size 4
```

**cap=100（982 伪标签，round0 最佳，frozen BA=0.72）**

```powershell
# 1) 训练
python -u run_unlabeled_pipeline.py `
  --unlabeled-dir data/unlabeled_cells/test_shuffled `
  --out-dir runs/unlabeled_cap100 `
  --input-size 224 --rounds 1 --per-class-cap 100 `
  --conf-threshold 0.70 --epochs 30 --batch-size 4 --cosine-lr

# 2) 导出 CSV
python -u run_submit_pseudo_csv.py `
  --pipeline-dir runs/unlabeled_cap100 `
  --test-root data/unlabeled_cells/test_shuffled `
  --output results/24124000_pseudo_cap100.csv `
  --batch-size 4
```

- 前提：`runs/.../model_export/` 里已有对应 round 的 `student_seed*_round*.pt`  
- 断点续跑：chunk 在 `runs/.../submit_pseudo/predict_chunks/`

### 518 分辨率版（更接近 CV 0.72 设置，更慢）

```powershell
python -u run_submit_blend_csv.py `
  --test-root data/unlabeled_cells/test_shuffled `
  --output results/24124000_518.csv `
  --input-size 518 `
  --work-dir runs/submit_518
```

---

## 2. 伪标签管线（训练 + 导出）

```powershell
cd "D:\Big_School\semester2.2\ML(2)\week 15"

python -u run_unlabeled_pipeline.py `
  --unlabeled-dir data/unlabeled_cells/test_shuffled `
  --out-dir runs/unlabeled_224 `
  --input-size 224 `
  --rounds 1 `
  --conf-threshold 0.70 `
  --margin-threshold 0.12 `
  --per-class-cap 20 `
  --max-pseudo-total 5000 `
  --predict-chunk-size 1000 `
  --epochs 30 `
  --batch-size 4 `
  --cosine-lr
```

中断后**原样再跑**即可从 `pipeline_state.json` 续跑。

---

## 3. 想「更多伪标签」时改哪些参数

默认 **不是** 置信度阈值卡到 189 张，而是 **每类 cap=20 × 两轮 ≈ 189**。要加数量请改：

```powershell
# 示例：放宽筛选 + 提高每类上限 + 多跑一轮 student
python -u run_unlabeled_pipeline.py `
  --unlabeled-dir data/unlabeled_cells/test_shuffled `
  --out-dir runs/unlabeled_more_pseudo `
  --conf-threshold 0.65 `
  --margin-threshold 0.10 `
  --per-class-cap 50 `
  --rounds 2 `
  --max-pseudo-total 5000 `
  ...
```

| 参数 | 调高/调低 | 对伪标签数量的影响 |
|------|-----------|-------------------|
| `--conf-threshold` | **降低**（如 0.65） | 更多样本通过 → **增多** |
| `--conf-threshold` | **提高**（如 0.85） | 更严 → **减少**（更干净） |
| `--per-class-cap` | **提高**（如 50） | 每轮每类多取 → **增多** |
| `--rounds` | **提高** | 多轮 student 再筛 → **可能增多** |
| `--margin-threshold` | **降低** | 边际要求松 → **增多** |
| `--max-pseudo-total` | 默认 5000 | 本次实验未触顶 |

---

## 4. Git 上传 GitHub

```powershell
cd "D:\Big_School\semester2.2\ML(2)\week 15"

git status
git add .
git commit -m "ML-2 final project: code, results, docs"
git remote add origin https://github.com/<user>/<repo>.git
git push -u origin main
```

不上传内容见 `.gitignore`（`server/`、`report/`、`refrence/`、`runs/`、`model_store/`、`data/unlabeled_cells/`）。

---

## 5. 主结果复现（CV 0.72）

```powershell
# 需先有 lora 特征 cache + end2end 概率 cache
python run_remaining_angles.py
# 结果：runs/linear_end2end_blend_best.json
```

---

*最后更新：2026-06-13*
