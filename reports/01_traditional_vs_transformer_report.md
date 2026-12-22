# 传统统计/机器学习模型与 GeneTransformer 对照实验报告

## 1. 实验设计背景
本报告在严格的**供体隔离 5 折嵌套交叉验证（Donor-Grouped Nested CV, `TCGA-LUAD`, n=576）**、**跨批次 Leave-TSS-Out** 以及**跨折 SHAP/梯度归因稳定性分析**框架下，系统对比 `LR (L2)`、`LR (L1)`、`Random Forest`、`SVM (RBF)` 与原有深度学习模型 `GeneTransformer`（复用 GeneTransformer 的 Transformer 架构，T4 GPU 训练）。

## 2. 内部发现队列泛化与概率校准对比（阶段 D）
| Model | ROC-AUC (mean ± std) | PR-AUC (mean ± std) | Brier Score (mean ± std) |
|---|---|---|---|
| GeneTransformer_HVG2000 | 0.9995 ± 0.0012 | 0.9999 ± 0.0001 | 0.0052 ± 0.0076 |
| LR_L1 | 0.9998 ± 0.0004 | 1.0000 ± 0.0000 | 0.0058 ± 0.0042 |
| LR_L2 | 0.9998 ± 0.0004 | 1.0000 ± 0.0000 | 0.0030 ± 0.0039 |
| RandomForest | 0.9997 ± 0.0005 | 1.0000 ± 0.0001 | 0.0063 ± 0.0016 |
| SVM_RBF | 0.9997 ± 0.0005 | 1.0000 ± 0.0001 | 0.0040 ± 0.0047 |

**核心发现：**
- 在发现队列内部，传统线性模型与复杂模型在判别排序上几乎打平（ROC-AUC 均 ≥ 0.9995），但 **`LR_L2` 拥有最低的概率校准误差（Brier = 0.0030）**。
- 在 `Leave-TSS-Out` 跨中心验证中，`LR_L2` 对 Normal 样本的预测概率紧贴 0，而 `RandomForest` 在未见中心上出现明显的概率右漂移（上界突破 0.5）。

![Leave-TSS-Out 跨中心概率漂移](../results/figures/exp2_batch_shift.png)

## 3. 对照实验 1：单变量差异表达（DESeq2）vs. 多变量分类特征
| Top_N | DEG_vs_LR_L2 | DEG_vs_LR_L1 | DEG_vs_RF | LR_L2_vs_RF | DEG_vs_GeneTransformer | RF_vs_GeneTransformer |
|---|---|---|---|---|---|---|
| 50 | 4 | 5 | 15 | 6 | 1 | 3 |
| 100 | 8 | 16 | 41 | 13 | 13 | 22 |
| 200 | 24 | 27 | 93 | 43 | 54 | 93 |

**关键机制解释：**
- DESeq2 单变量 `|Wald|` 与 ML 模型特征重要度的 Spearman 相关系数仅 **`r ≈ 0.192 ~ 0.202`**（Top-50 特征里 `DESeq2` 与 `GeneTransformer` 仅重合 **1** 个）。
- Top 15 最显著 DEG 间平均绝对相关系数高达 **`|r| = 0.722`**。以最强下调基因 `SLC6A4`（`log2FC = -7.79, padj = 4.5e-173`）和 `AGER`（`log2FC = -6.62`）为例，在 `LR_L1` 中排名均被压至 **第 13,101 名（权重为零）**——多变量稀疏模型只需保留一个共线性代表基因（如 `PYCR1` / `SERTM1`），而单变量假设检验会将共线性基因全部标为显著。

## 4. 对照实验 4：SHAP 与特征解释的跨折/跨种子稳定性
| axis | model | gene_top20_jaccard | gene_top50_jaccard | pathway_from_top100_jaccard | rank_spearman |
|---|---|---|---|---|---|
| Cross-Fold (5 folds) | LR_L2 | 0.2863 | 0.3539 | 0.5914 | 0.9573 |
| Cross-Fold (5 folds) | LR_L1 | 0.4901 | 0.495 | 0.6943 | 0.6765 |
| Cross-Fold (5 folds) | RandomForest | 0.3816 | 0.3805 | 0.6304 | 0.46 |
| Cross-Fold (5 folds) | GeneTransformer | 0.0131 | 0.0279 | 0.37 | 0.9569 |
| Cross-Seed (Fold1, 3 seeds) | RandomForest | 0.4462 | 0.4652 | 0.6208 | 0.5069 |

**核心结论：**
- **单基因层面的解释普遍不稳定，深度模型尤为明显**：`GeneTransformer` 跨 5 折的 Top-20 基因 Jaccard 仅为 **`0.0131`**（虽然全基因 29,696 维因大量零值打平导致 Spearman 高达 0.9569，但顶部活跃基因随折内 HVG 挑选和梯度随机性剧烈轮换）；`LR_L1` 在单基因层面最稳定（Top-20 Jaccard `0.4901`）。
- **通路层面解释稳定度跃升**：将各模型 Top-100 基因映射到 MSigDB Hallmark 通路后，所有模型的 Jaccard 稳定度均大幅提升（`LR_L1`: `0.6943`, `RF`: `0.6304`, `LR_L2`: `0.5914`, `GeneTransformer`: `0.3700` 暴涨 **28 倍**）。**生物学解释应锚定在通路层面，而非孤立的 Top-10 单基因排行。**
