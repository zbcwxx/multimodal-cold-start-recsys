# 多模态冷启动推荐系统（MovieLens-100K 复现）

一个带**预注册验收规则**的冷启动推荐实验仓库：把推荐评测拆成 `warm / user_cold / item_cold` 三种切分，用 5 个随机种子 + 95% 置信区间 + 配对 t 检验，按三条阈值（相对提升 >5%、绝对提升 >0.005、p<0.05）判定方法是否成立。

结论先写在这里：**只有 `item_cold` 场景通过验收**，`warm` 与 `user_cold` 未通过，Amazon Clothing 外部数据上完全无信号。详见 [`results/ACCEPTANCE_SUMMARY.md`](results/ACCEPTANCE_SUMMARY.md)。

> Overview: A small, reproducible cold-start recommendation benchmark on MovieLens-100K. Splits are `warm / user_cold / item_cold`; each model runs with 5 seeds and is judged by a pre-declared dual threshold (relative >5%, absolute >0.005, p<0.05). Only the `item_cold` split passes. Negative results are reported as-is.

---

## 1. 方法

- **数据**：MovieLens-100K（`u.data` / `u.item` / `u.user`，评分 ≥4 视为隐式正反馈），脚本自动下载。
- **切分**：
  - `warm`：全局按时间切，测试集取最近 20% 交互；
  - `user_cold`：测试集用户全部不在训练集；
  - `item_cold`：测试集物品全部不在训练集。
- **正负样本**：`mixed` 负采样（随机 + 热门采样混合）。
- **对比模型**：`popularity` / `mf` / `bpr` / `lightgcn` / `multimodal`（本文方法：ID 嵌入 + 文本特征 + 特征融合 + 门控）。
- **统计**：每模型 5 seeds（42–46），报告 mean ± CI95；与最强基线做配对 t 检验，同时输出 Shapiro-Wilk 正态性检验。
- **验收规则（事先声明，不改）**：NDCG@10 相对提升 >5% 且绝对提升 >0.005 且 p<0.05，三条全中才算通过。

## 2. 结果（MovieLens-100K，NDCG@10，mean ± CI95）

| 切分 | popularity | mf | bpr | lightgcn | **multimodal** |
|---|---:|---:|---:|---:|---:|
| warm | 0.1174 | 0.0310 | 0.0288 | 0.0213 | 0.0462 ± 0.0044 |
| user_cold | **0.4004** | 0.1086 | 0.1202 | 0.0503 | 0.1921 ± 0.0419 |
| item_cold | 0.0000 | 0.0014 | 0.0016 | 0.0027 | **0.0254 ± 0.0136** |

验收判定（vs 最强基线）：

| 切分 | 基线 NDCG@10 | 方法 NDCG@10 | 相对提升 | 绝对提升 | p 值 | 通过 |
|---|---:|---:|---:|---:|---:|---|
| item_cold | 0.00295 | 0.02535 | **+759%** | +0.0224 | 0.0329 | ✅ |
| user_cold | 0.40042 | 0.19208 | -52% | -0.2083 | 0.0006 | ❌ |
| warm | 0.11740 | 0.04615 | -61% | -0.0713 | <1e-5 | ❌ |

消融（`item_cold`，NDCG@10 逐步加特征）：`base` 0.0000 → `+gating` 0.0014 → `+mixed_neg` 0.0036 → `+SBERT 文本` **0.0254**。文本特征是唯一带来量级变化的因子；门控与混合负采样在小样本冷启动上贡献很小。`user_cold` 上则是 `+mixed_neg` 带来 +0.0495、`+SBERT` 再 +0.0607。

Synthetic 数据上的四模态消融（与真实数据结论独立，仅用于验证管线）：

| 配置 | Recall@10 | NDCG@10 |
|---|---:|---:|
| multimodal | 0.1076 ± 0.0167 | 0.0643 ± 0.0110 |
| text_only | 0.1040 ± 0.0006 | 0.0632 ± 0.0033 |
| image_only | 0.1020 ± 0.0094 | 0.0607 ± 0.0052 |
| id_only | 0.0944 ± 0.0010 | 0.0561 ± 0.0024 |

## 3. 诚实的边界

1. **MovieLens 没有图像**。真实数据上的 "multimodal" = 标题文本（TF-IDF 或 SBERT）+ 类型投影 + 用户属性，**图像模态未参与**。
2. **Amazon Clothing 5-core 外部验证失败**：开启文本 SBERT 后所有模型 NDCG@10 ≤ 0.0002，包括 `image_only`，未观察到可解释信号。`use_image_features` 当时为 `False`（图像特征 4096 维未接入）。该负结果保留在 `results` 与原始 artifacts 日志中，未做删改。
3. **popularity 在 `user_cold` 上仍然最强（0.4004）**，说明该切分下协同信号稀缺，个性化模型并未真正解决冷启动。
4. 训练预算受限（15 epochs、`max_train_steps=3200`、`embedding_dims=32`），模型规模 0.162M；结论只在这种预算下成立，不能外推到大模型或全量交互。

## 4. 复现

环境：Python ≥ 3.9，PyTorch ≥ 2.0。`sbert` 模式需要 `sentence-transformers` 并首次联网下载 `all-MiniLM-L6-v2`。

Windows + Anaconda 环境若报 `OMP: Error #15`（多份 OpenMP 运行时），先设 `set KMP_DUPLICATE_LIB_OK=TRUE`；这是环境冲突，不影响算法。

```bash
pip install -r requirements.txt

# 1) 合成数据快速自检（离线，几秒钟）
python train.py --epochs 8 --batch-size 256 --k 10 --mode multimodal
python infer.py --user-id 3 --topk 10

# 2) 合成数据四模态消融 + 出图
python run_experiments.py --epochs 5 --batch-size 256 --k 10

# 3) 真实数据基准（自动下载 MovieLens-100K，CPU 约 1 小时）
python -u run_real_benchmark.py --epochs 15 --seeds 42,43,44,45,46 \
  --splits warm,user_cold,item_cold \
  --models popularity,mf,bpr,lightgcn,multimodal \
  --embedding-dims 32 --text-feature-mode sbert \
  --max-train-samples 20000 --max-train-steps 3200 \
  --warm-split-mode global_time --warm-test-ratio 0.2 \
  --neg-sampling mixed --weight-decay 1e-5 --grad-clip 1.0 \
  --early-stop-patience 3 --early-stop-min-delta 1e-4 --early-stop-min-epochs 3 \
  --log-interval 50 --run-tag improved_sbert --out-dir artifacts/real_eval_improved_sbert
```

第 3 条命令的完整参数与产出结果一一对应 [`results/run_config.json`](results/run_config.json)；如果把 `--text-feature-mode` 换成 `tfidf` 则无需联网，但 `item_cold` 会退化到 0.0040（见 [`results/REAL_EVAL_4WAY_COMPARISON.md`](results/REAL_EVAL_4WAY_COMPARISON.md)）。

每次运行会写出：`raw_runs_real.csv`（逐次运行）、`summary_real.csv`（聚合 + CI95）、`significance_tests.csv`（配对检验）、`ACCEPTANCE_SUMMARY.md`（验收判定）、`REAL_EVAL_REPORT.md`（报告表格）、`run_config.json`（完整参数）。

## 5. 仓库结构

```text
.
├── data.py                  # 合成数据生成
├── dataset.py               # torch Dataset 封装
├── model.py                 # 多模态推荐模型（ID + 文本 + 融合 + 门控）
├── metrics.py               # Recall@K / NDCG@K
├── train.py                 # 单配置训练 + 评估 + 保存 artifacts
├── infer.py                 # 加载模型做 top-k 推荐
├── run_experiments.py       # 合成数据四模态消融 + 出图
├── run_real_benchmark.py    # MovieLens / Amazon 真实数据基准（含切分、基线、显著性检验）
├── run_submission.ps1       # 上面第 3 条命令的 PowerShell 封装
├── results/                 # 已跑通的结果表、图、验收报告（不含模型权重）
└── requirements.txt
```

`data/`（下载缓存与特征缓存）和 `artifacts/`（模型权重、逐次日志）不入库，按上面命令重新生成。

## 6. 数据来源

- MovieLens-100K：GroupLens Research，<https://files.grouplens.org/datasets/movielens/ml-100k.zip>（研究用途，见其 README）。
- Amazon Clothing 5-core：Stanford SNAP 产品图数据格式，脚本按 ASIN 下载。

## 7. 许可

代码 MIT。数据集遵循各自原始许可。
