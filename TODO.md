# Week 15 TODO

## OOF 是什么？

**OOF = Out-of-Fold（折外预测）**

5-fold CV 里，每张图恰好有一次出现在验证集。OOF 就是把 5 次验证预测拼成 250 条——每张图对应一条「训练时没见过它」的预测。

| | 5-fold 平均 BA | OOF |
|---|---|---|
| 算什么 | 每折 50 张各算 BA，再平均 | 250 张合在一起算 BA / 混淆矩阵 |
| 额外产出 | 总体 BA | **逐类 recall、哪类易混** |

OOF **不是新模型**，只是用 CV 结果做更细分析；OOF BA 与折均 BA 在数学上应相同（同一批预测，只是汇总方式不同）。

---

## 高优先级（进行中 / 已完成）

- [x] 3-seed Linear 多数投票融合 → BA **0.676**
- [x] 3-seed **概率平均**融合 → BA **0.688**（优于投票）`runs/strict_linear_fusion_both.json`
- [x] Linear + RAG 权重扫描 → 最佳 w=0.9 BA **0.688**（与 prob_avg 相同，RAG 未额外增益）`runs/strict_linear_rag_fusion.json`
- [x] RandAugment strict 缓存 + 融合 → prob_avg 0.656（低于 0.688）
- [x] **HED + EMA + best-val(F1) 缓存 + 3-seed 融合** → vote **0.664**, prob_avg 0.648（低于 0.688）`runs/strict_linear_fusion_hed_ema.json`

---

## 中优先级（待做）

- [ ] 扩展 seed 45/46 缓存 + 5-seed 融合
- [ ] Phikon-v2 518px + HP best（需 `sync_pretrained_models.py --all`）
- [ ] DINOv2-Base + LoRA
- [ ] Focal Loss / 类别权重（HP best + RandAugment 上扫 `focal_gamma`）
- [ ] Linear + RAG + Maha 二层 stacking（OOF meta-learner，防 leakage）

---

## 低优先级 / 已证伪

- [x] Qwen / VL RAG — 不适合主分类器
- [x] Full-data Maha 0.832 — transductive，不能当 honest CV
- [x] TTA / weak class weights / MixUp — 低于 baseline
- [ ] 5-fold checkpoint 集成 → **测试集 submission**（`run_lora_submit.py`）
- [ ] Knowledge distillation（DINO ← CLIP/Phikon）
- [ ] `cudnn.deterministic` 完全可复现
- [ ] Final report docx

---

## 常用命令

```powershell
cd "d:\Big_School\semester2.2\ML(2)\week 15"
conda activate ml2_env

# RandAugment 特征缓存（~数小时 GPU）
python lora_rag_cache.py --seeds "42,43,44" --epochs 30 --cosine-lr --input-size 518 --randaugment --cache-tag randaug --hf-offline

# 融合实验（CPU，分钟级）
python run_strict_maha_fusion.py --seeds "42,43,44" --mode linear --fusion both --out runs/strict_linear_fusion_both.json
python run_strict_linear_rag_fusion.py --seeds "42,43,44" --concat --k 15

# RandAugment 缓存完成后
python run_strict_maha_fusion.py --seeds "42,43,44" --mode linear --fusion both --cache-tag randaug --out runs/strict_linear_fusion_randaug.json

# 测试集提交（需 --test-root）
python run_lora_submit.py --test-root PATH_TO_TEST --randaugment --hf-offline
```

---

## Notes

- 测试图不在本仓库；`--test-root` 指向课程 `final-project/test`。
- 当前 strict CV 最佳：**3-seed Linear 概率平均 0.688**（无 RandAugment，`runs/strict_linear_fusion_both.json`）
- RandAugment strict per-fold 融合仅 0.656；单 seed 端到端 RandAugment CV 0.684 与 strict 协议不可直接比
