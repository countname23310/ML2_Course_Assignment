# 提交结果（Submission）



| 文件 | 方法 | round0 BA | round1 BA | 说明 |

|------|------|-----------|-----------|------|

| **`24124000_pseudo_cap50.csv`** | `run_submit_pseudo_csv.py` | 0.68 | **0.72** | **★ 平台实际上传**（cap=50，492 伪标签，round1 @224） |

| `24124000.csv` | `run_submit_blend_csv.py` | — | — | 全监督 blend baseline（61k 仅推理，未上传） |

| `24124000_pseudo.csv` | `run_submit_pseudo_csv.py` | 0.68 | 0.66 | cap=20 消融 |

| `24124000_pseudo_cap100.csv` | `run_submit_pseudo_csv.py` | **0.72** | 0.68 | cap=100 消融 |



> **报告 CV 主结果 BA=0.72** 来自 strict 5-fold、无伪标签的 blend 验证；**frozen BA** 为 transductive 协议，不可与 0.72 直接比。  

> 伪标签 CSV 中，492 张来自 61k test pool 的样本**参与 student 训练**；对其余 test 图仅为 predict。



## 重新生成 cap50 提交



```powershell

cd "week 15"



python -u run_submit_pseudo_csv.py `

  --pipeline-dir runs/unlabeled_cap50 `

  --test-root data/unlabeled_cells/test_shuffled `

  --output results/24124000_pseudo_cap50.csv `

  --batch-size 4

```



上传 GitHub 时只跟踪 `results/*.csv`，根目录临时 CSV 已在 `.gitignore` 中忽略。

