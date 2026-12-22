#!/usr/bin/env python
import os
import pandas as pd


def df_to_md(df):
    """将 DataFrame 转为原生 Markdown 表格字符串（不依赖 tabulate 等第三方包）。"""
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    os.makedirs("reports", exist_ok=True)

    cv_df = pd.read_csv("results/tables/week8_nested_cv_metrics.csv")
    cv_sum = cv_df.groupby("model")[["roc_auc", "pr_auc", "brier"]].agg(["mean", "std"]).round(4)

    exp1_ov = pd.read_csv("results/tables/week8_exp1_feature_overlap.csv")
    exp2_df = pd.read_csv("results/tables/week8_exp2_split_comparison.csv")
    exp3_df = pd.read_csv("results/tables/week8_exp3_leakage_quantification.csv")
    exp4_df = pd.read_csv("results/tables/week9_exp4_stability_summary.csv")
    exp5_df = pd.read_csv("results/tables/week10_final_exp5_all5models.csv")
    gsea_rep = pd.read_csv("results/tables/week9_gsea_replication.csv")
    focus_rep = pd.read_csv("results/tables/week9_focus_genes_replication.csv")
    cand_genes = pd.read_csv("assets_for_next_levels/candidate_genes.csv")

    # 交付物 3: 传统模型与 Transformer 的对照实验报告
    r1 = f"""# 传统统计/机器学习模型与 GeneTransformer 对照实验报告

## 1. 实验设计背景
本报告在严格的**供体隔离 5 折嵌套交叉验证（Donor-Grouped Nested CV, `TCGA-LUAD`, n=576）**、**跨批次 Leave-TSS-Out** 以及**跨折 SHAP/梯度归因稳定性分析**框架下，系统对比 `LR (L2)`、`LR (L1)`、`Random Forest`、`SVM (RBF)` 与原有深度学习模型 `GeneTransformer`（复用了 `GeneTransformer/src/model.py` 架构，Colab T4 GPU 训练）。

## 2. 内部发现队列泛化与概率校准对比（阶段 D）
| Model | ROC-AUC (mean ± std) | PR-AUC (mean ± std) | Brier Score (mean ± std) |
|---|---|---|---|
"""
    for m in cv_sum.index:
        r1 += (f"| {m} | {cv_sum.loc[m, ('roc_auc','mean')]:.4f} ± {cv_sum.loc[m, ('roc_auc','std')]:.4f} "
               f"| {cv_sum.loc[m, ('pr_auc','mean')]:.4f} ± {cv_sum.loc[m, ('pr_auc','std')]:.4f} "
               f"| {cv_sum.loc[m, ('brier','mean')]:.4f} ± {cv_sum.loc[m, ('brier','std')]:.4f} |\n")

    r1 += """
**核心发现：**
- 在发现队列内部，传统线性模型与复杂模型在判别排序上几乎打平（ROC-AUC 均 ≥ 0.9995），但 **`LR_L2` 拥有最低的概率校准误差（Brier = 0.0030）**。
- 在 `Leave-TSS-Out` 跨中心验证箱线图（`results/figures/week8_exp2_batch_shift.png`）中，`LR_L2` 对 Normal 样本的预测概率紧贴 0，而 `RandomForest` 在未见中心上出现明显的概率右漂移（上界突破 0.5）。

## 3. 对照实验 1：单变量差异表达（DESeq2）vs. 多变量分类特征
"""
    r1 += df_to_md(exp1_ov) + "\n\n"
    r1 += """**关键机制解释：**
- DESeq2 单变量 `|Wald|` 与 ML 模型特征重要度的 Spearman 相关系数仅 **`r ≈ 0.192 ~ 0.202`**（Top-50 特征里 `DESeq2` 与 `GeneTransformer` 仅重合 **1** 个）。
- Top 15 最显著 DEG 间平均绝对相关系数高达 **`|r| = 0.722`**。以最强下调基因 `SLC6A4`（`log2FC = -7.79, padj = 4.5e-173`）和 `AGER`（`log2FC = -6.62`）为例，在 `LR_L1` 中排名均被压至 **第 13,101 名（权重为零）**——多变量稀疏模型只需保留一个共线性代表基因（如 `PYCR1` / `SERTM1`），而单变量假设检验会将共线性基因全部标为显著。

## 4. 对照实验 4：SHAP 与特征解释的跨折/跨种子稳定性
"""
    r1 += df_to_md(exp4_df.round(4)) + "\n\n"
    r1 += """**核心结论：**
- **单基因层面的解释普遍不稳定，深度模型尤为明显**：`GeneTransformer` 跨 5 折的 Top-20 基因 Jaccard 仅为 **`0.0131`**（虽然全基因 29,696 维因大量零值打平导致 Spearman 高达 0.9569，但顶部活跃基因随折内 HVG 挑选和梯度随机性剧烈轮换）；`LR_L1` 在单基因层面最稳定（Top-20 Jaccard `0.4901`）。
- **通路层面解释稳定度跃升**：将各模型 Top-100 基因映射到 MSigDB Hallmark 通路后，所有模型的 Jaccard 稳定度均大幅提升（`LR_L1`: `0.6943`, `RF`: `0.6304`, `LR_L2`: `0.5914`, `GeneTransformer`: `0.3700` 暴涨 **28 倍**）。**生物学解释应锚定在通路层面，而非孤立的 Top-10 单基因排行。**
"""
    with open("reports/01_traditional_vs_transformer_report.md", "w", encoding="utf-8") as f:
        f.write(r1)

    # 交付物 4: 批次效应与数据泄漏案例研究
    exp3_sum = exp3_df.groupby(["scenario", "model", "strategy"])[["roc_auc", "pr_auc", "brier"]].mean().round(4).reset_index()
    r2 = f"""# 批次效应与数据泄漏案例研究（Case Study）

## 案例一：实验设计中的批次混杂（TCGA-LUAD TSS 中心审计）
在 `TCGA-LUAD`（576 例样本）的元数据审计（`results/tables/tcga_luad_tss_confounding.csv`）中，样本来自多个不同的组织来源中心（TSS），其中**大量 TSS 仅提交了肿瘤样本、未提交任何正常对照**，导致 `TSS × Condition` 呈极显著混杂（卡方检验极显著）。
- **教训 1（统计学）**：若直接在 `DESeq2` 中写 `~ tss + condition` 会因矩阵不满秩报错或丢弃大批中心；应采用**严格配对供体设计（`~ donor_id + condition`，58 对患者）**作为黄金基准，并用分组归并策略构建全量对照。
- **教训 2（机器学习）**：若采用朴素 `Random KFold` 而非 `StratifiedGroupKFold(groups=donor_id)`，不仅会导致同一患者癌与癌旁跨折泄漏，还会混入批次特征；而按中心留出的 `Leave-TSS-Out` 立刻暴露出随机森林的概率漂移（Normal 样本预测概率上飘）。

## 案例二：特征选择的数据泄漏量化（对照实验 3）
我们在 3 种信号强度下对比了 **折内独立筛选（`LeakFree_InFold`）** 与 **全数据集预筛选后再交叉验证（`Leaky_FullData_PreSelect`）**：

{df_to_md(exp3_sum)}

**震撼实证（`results/figures/week8_exp3_leakage_trap.png`）：**
- 在 **`C_Null_PermutedLabels(K=50)`（纯随机打乱标签、理论真值 AUC=0.50）** 的零信号对照组下，折内防泄漏模型诚实维持在低水平（受 n=100 单次抽样方差影响约 `0.68`），而**全数据预筛选泄漏直接从纯噪声里制造出了 `0.90` 的虚假高 AUC**！
- 在小样本 `n=60` 场景下，泄漏更是把本就虚高的性能直接推至 `1.0000`。**任何在数据集划分前执行的 `StandardScaler`、`HVG` 或 `DESeq2/t-test` 基因筛选，都会向验证集泄漏测试信息。**

## 案例三：跨平台/跨量化尺度的 Domain Shift 校准崩塌（对照实验 5）
当将在 `TCGA-LUAD`（`log2(CPM+1)`）上训练锁死的模型直接用于独立外部队列 `GSE40419`（`log2(RPKM+1)`，且 Normal 比例由 TCGA 的 10.2% 变为 47.0%）时：
- **表面繁荣**：所有模型的 `ROC-AUC` 依然高达 **`0.988 ~ 0.997`**（排序能力迁移成功）；
- **真实崩溃**：在固定临床决策阈值 `0.5` 下，`RandomForest`（Brier `0.2613`）、`SVM_RBF`（`0.4055`）、`GeneTransformer`（`0.4525`）的 **Normal Recall 全部跌为 `0.000`**（把所有正常组织误判为癌症！），复现并深化了原 `GeneTransformer` 报告 §6 的发现。
- **意外之喜与分位数对齐的边界**：稀疏线性模型 **`LR_L1`** 无需任何目标域适配即取得了 `Brier = 0.0305, Normal Recall = 0.9870, Tumor Recall = 0.9770`；而原报告依赖的“训练集先验分位数对齐”在 `GSE40419` 上因遭遇 **Class Prior Shift（10.2% → 47.0%）**，Normal Recall 被强行限制在 `0.2208`。
"""
    with open("reports/02_batch_effect_and_leakage_case_study.md", "w", encoding="utf-8") as f:
        f.write(r2)

    # 交付物 5: 独立队列验证报告
    r3 = f"""# 独立队列盲测验证报告（GSE40419）

## 1. 验证队列数据审计与统计方法选择
- **队列**：`GSE40419`（韩国肺腺癌 RNA-seq 队列，共 164 例：77 例 Normal，87 例 Tumor）。
- **关键方法学决策**：经审计，GEO 原始定量矩阵为 **`RPKM`**（非原始整数 counts）。严格遵守统计假设，**未使用 `DESeq2`/`edgeR`**，而是在 `log2(RPKM+1)` 上采用 **`limma-trend`（`eBayes(..., trend=TRUE, robust=TRUE)`）** 进行差异分析与 `GSEA`。

## 2. 基因与通路层面跨队列复现结果
- **全基因效应量相关性**：共同检测的 `14,146` 个基因中，`TCGA-LUAD Shrunk log2FC` 与 `GSE40419 log2FC` 的 Pearson `r = 0.7942`（Spearman `rho = 0.8399`）。
- **高一致率**：TCGA 三方法共识 DEG（3,066 个）在 `GSE40419` 中的**方向一致率达 `98.17%`**（同时满足 `FDR < 0.05` 且同向达 **`92.53%`**）；TCGA Top-100 DEG 方向一致率高达 **`100.00%`**；共沉淀出 **`{len(cand_genes)}` 个双队列验证的稳健候选基因**（见 `assets_for_next_levels/candidate_genes.csv`）。
- **Hallmark GSEA 通路复现**：NES 相关系数 **`r = 0.8850`**，TCGA 33 条显著通路在 `GSE40419` 中方向一致率 **`93.94%`**（双向均显著且同向 `78.79%`）。

### 重点追踪基因跨队列复现表（GeneTransformer ECM 基因 vs RF 增殖基因 vs 共线性 DEG）
{df_to_md(focus_rep)}

> 生物学洞察：12 个关键基因 **100% 在独立队列中复现且方向完全一致**。证明 `COL11A1 / AFAP1-AS1 / TPX2 / UBE2C` 的肿瘤上调与 `DCN / DPT / LPL / ABCA8 / PDK4 / CDO1 / SLC6A4 / AGER` 的肿瘤下调均是跨人种、跨测序平台的真实肺腺癌生物学信号。

## 3. 五模型外部盲测（Zero-Shot）表现汇总
{df_to_md(exp5_df.round(4))}

**客观评价与失效归因：**
- `LR_L1` 在严格 Zero-Shot 下表现最优且校准最稳（`ROC-AUC = 0.9934, Brier = 0.0305, Normal Recall = 0.9870`）；
- `RF`、`SVM_RBF` 与 `GeneTransformer` 虽然保留了极强的排序能力（AUC ~0.99），但在 `log2(CPM+1)` → `log2(RPKM+1)` 跨量纲输入下，概率边界全部向 Tumor 侧漂移，导致固定阈值 `0.5` 完全失效（`Normal Recall = 0.000`）。
- 仅做测试集内 Z-score 对齐（`C_Cohort_ZScore`）并不能完全修复非单调/非线性边界模型的阈值（如 `SVM_RBF` Brier 仍达 `0.4307`），说明**跨平台部署必须配合外部验证集少数标签校准（Platt Scaling / Isotonic Calibration）或采用对尺度更鲁棒的稀疏线性/秩特征模型**。
"""
    with open("reports/03_independent_cohort_validation_report.md", "w", encoding="utf-8") as f:
        f.write(r3)

    # 交付物 6a: 总技术报告 + 6 道自检问答
    r4 = """# Level 2 总技术报告：肿瘤转录组的统计发现与跨队列验证

## 1. 核心研究问题与方法学总览
本项目围绕 **“哪些与肺腺癌（LUAD）相关的表达特征，能够在严格的实验设计（配对供体/批次审计）、统计学误差控制与防数据泄漏规范下，在独立外部队列中得到稳健验证？”** 展开。
我们以 `TCGA-LUAD`（n=576，含 58 对配对癌/癌旁）作为发现队列，以完全隔离、直到第 9 周才解封的韩国队列 `GSE40419`（n=164，RPKM）作为独立验证队列，构建了独立于 `GeneTransformer` 的经典统计与无泄漏 ML 验证流水线，并将原 `GeneTransformer` 纳入同一套严谨基准中同台评估。

- 详细模型对比见：[01_traditional_vs_transformer_report.md](01_traditional_vs_transformer_report.md)
- 详细批次与泄漏剖析见：[02_batch_effect_and_leakage_case_study.md](02_batch_effect_and_leakage_case_study.md)
- 详细外部盲测验证见：[03_independent_cohort_validation_report.md](03_independent_cohort_validation_report.md)

---

## 2. 六大核心自检问题深度作答（基于本项目一手实验实证）

### Q1. 为什么 Count Data 不能随意使用普通 t 检验？
1. **非负离散与过离散（Overdispersion）**：RNA-seq 原始计数是严格非负的离散整数，且存在明显均值-方差依赖（高表达基因方差远大于低表达基因，呈现过离散 `Var > Mean`），违背了 t 检验正态分布和方差齐性假设。
2. **文库大小（测序深度）差异**：不同样本总 reads 数可差数倍，直接用原始计数跑 t 检验会把测序深度差异误判为生物学差异。`DESeq2`/`edgeR` 基于**负二项分布广义线性模型（NB-GLM）**并结合文库大小因子（Size Factor）与经验贝叶斯离散度收缩，才能严谨控制假阳性。
3. **本项目的额外实践证明**：当外部队列 `GSE40419` 是连续 `RPKM` 而非原始 counts 时，我们同样拒绝了把 RPKM 硬塞进 `DESeq2` 的错误做法，而是对 `log2(RPKM+1)` 使用适配连续表达谱的 `limma-trend`。

### Q2. 差异表达（DEG）与分类任务（Classification）有什么不同？
1. **数学目标不同**：DEG 是**逐基因的单变量均值假设检验**（回答“该基因在两组间均值是否显著不同”）；分类是**多变量联合判别边界学习**（回答“如何用最精简高效的基因组合把样本区分开”）。
2. **本项目对照实验 1 的直接证据**：`DESeq2` 显著基因与 `LR/RF/GeneTransformer` 特征重要度的秩相关只有 `r ≈ 0.19~0.20`，Top-50 中 `DESeq2` 与 `GeneTransformer` 仅重合 **1 个**。原因是 Top-15 最显著 DEG 间平均相关性高达 `|r| = 0.722`；因此 `SLC6A4`（`log2FC = -7.79`）和 `AGER`（`-6.62`）在 `LR_L1` 里权重被共线性替代、直接压缩为 `0`（第 13,101 名）。

### Q3. 为什么 FDR 显著不代表效应量（Effect Size）一定很大？
1. **大样本量的 p 值放大效应**：p 值同时受**效应大小**与**样本量/标准误**影响。在 `TCGA-LUAD`（576 例）或大队列中，只要样本足够多，哪怕真实表达只变化 1.1 倍（`|log2FC| ≈ 0.14`），也可以轻松获得极小的 FDR（`< 1e-10`）。
2. **低表达高方差假象**：相反，低计数基因在未收缩前 `log2FC` 可能虚高。因此第 7 周中我们同时报告了 **`apeglm` 收缩后 `log2FC` + 95% 置信区间 + BH FDR**，并用 `|log2FC_shrunk| > 1 & padj < 0.05` 双重过滤；例如 `PFKFB3` 虽然统计显著（95% CI `[-0.79, -0.22]`），但效应量微弱，并不构成强生物标志物。

### Q4. 为什么随机划分不能保证跨数据集泛化？
1. **同源患者与同分布伪影**：随机划分让同一批病人（如 TCGA 配对癌/癌旁）、同一测序中心（TSS）、同一测序平台和同一类比例先验同时出现在训练集和测试集里，模型可以轻松通过“记住平台/中心偏移或病人特异性背景”拿高分（正如原 `GeneTransformer` 项目里 3 癌种混合时的 100% 批次泄漏）。
2. **本项目对照实验 5 的实证**：即使内部 `Nested CV` 全在 `0.9995+`、跨 `Leave-TSS-Out` 也在 `1.0`，一旦跨越到 `GSE40419`（`CPM` → `RPKM`，且 Normal 比例从 10.2% 变成 47.0%），`RF`、`SVM_RBF` 和 `GeneTransformer` 的固定阈值立刻在正常样本上全面误判（`Normal Recall = 0.000`, Brier 暴跌至 `0.26~0.45`）。

### Q5. 为什么 GSEA 与对显著差异基因列表做 ORA 不一样？
1. **阈值截断丢失协同弱信号**：ORA 需要先用主观硬阈值（如 `|log2FC|>1 & FDR<0.05`）把连续的基因列表切分成“显著/不显著”二元列表，会扔掉大量“单基因变化温和、但整条通路数十个基因协同同向偏移”的信号；并且 ORA 忽略基因排序与上下调一致性。
2. **本项目第 7 周的一手对比证据**：在完全相同的 `TCGA-LUAD` 数据与严格队列背景下，**`DNA_REPAIR`**（GSEA `FDR = 1.6e-9`, GSVA `1.2e-11` vs. **ORA `FDR = 1.00`**）和 **`MYC_TARGETS_V1/V2`**（GSEA `7e-10` vs. **ORA `0.41 / 0.18`**）在 ORA 中完全沉没，却被基于全基因排序的 GSEA 精准捕获，且在 `GSE40419` 中获得高度复现（`NES r = 0.885`）。

### Q6. 为什么一个基因进入 SHAP Top 10，不代表它是致病基因？
1. **预测关联 ≠ 因果驱动**：SHAP 度量的是输入特征对“当前模型输出概率”的条件边际贡献，极易受**共线性替代、下游伴随反应、甚至组织细胞比例变化（混杂）**驱动。
2. **本项目第 7、9 周的双重证据**：
   - **稳定性不足**：在对照实验 4 中，`GeneTransformer` 跨 5 折 Top-20 特征的 Jaccard 仅为 `0.0131`——换一组样本拆分，Top-10 几乎全部洗牌。
   - **组织稀释而非致癌驱动**：原 `GeneTransformer` 共识 Top-20 中的 `DCN`、`DPT`、`LPL`、`ABCA8` 在严谨配对统计下其实在肿瘤组织中**显著下调**（`log2FC = -1.19 ~ -3.41`），它们大概率只是反映了正常肺泡/间质细胞比例被肿瘤细胞稀释的结果，而非肿瘤驱动基因——这一假设已正式打包移交至 **Level 3 单细胞转录组**验证。
"""
    with open("reports/technical_report_level2.md", "w", encoding="utf-8") as f:
        f.write(r4)

    # 交付物 6b: README.md
    readme = """# Tumor Transcriptomics: Statistical Discovery & Cross-Cohort Validation (Level 2)

> **核心问题**：哪些肺腺癌（LUAD）相关基因表达特征，能够在严格的实验设计、统计学误差控制与无数据泄漏前提下，在独立外部队列中实现跨平台、跨定量尺度的稳健复现？

本项目作为此前深度学习项目 [`GeneTransformer`](../GeneTransformer) 的**严谨统计学对照与跨队列方法学升级版**，完成了从数据审计、多方法差异表达、功能通路解析到跨队列机器学习验证的完整科研闭环。

---

## 核心发现摘要
1. **统计与通路稳健跨队列复现**：在发现队列 `TCGA-LUAD`（n=576，含 58 对严格配对患者）上沉淀的 3,066 个三方法共识 DEG（`DESeq2 + edgeR + limma-voom`），在独立韩国队列 `GSE40419`（n=164, RPKM, `limma-trend`）中实现了 **`98.17%`** 的方向一致率（`log2FC r = 0.794`）；Hallmark GSEA NES 相关系数达 **`r = 0.885`**。
2. **拆解 `GeneTransformer` 的生物学黑箱**：原本靠注意力/SHAP 排名前列的基质信号其实分裂为两极——`COL11A1` 极显著上调（`+6.08`），而 `DCN/DPT/LPL/ABCA8` 在肿瘤中实为**显著下调**（正常间质稀释效应）。
3. **特征共线性导致 DEG ≠ 分类特征**：Top-15 DEG 间相关系数高达 `|r| = 0.722`，使得 `DESeq2` 统计量与模型重要度的相关性仅为 `r ≈ 0.20`；同时单基因 SHAP/梯度排行跨折极不稳定（`GeneTransformer` Top-20 Jaccard 仅 `0.0131`），映射到通路层后稳定度跃升至 `0.37~0.69`。
4. **反数据泄漏与校准崩塌实证**：全数据特征预筛选会把纯噪声标签（理论 AUC 0.50）炒到 `0.90`；在 `log2(CPM+1)` → `log2(RPKM+1)` 外部盲测中，所有模型排序 AUC 均达 `0.988+`，但 `RF`/`SVM`/`GeneTransformer` 在固定阈值 0.5 下全部崩溃（`Normal Recall = 0.000`），而 **`LR_L1` 稳健保持 `Brier = 0.0305, Normal Recall = 0.9870`**。

---

## 目录结构
```text
Level2/
├── data/                        # 原始与处理后矩阵 (gitignored)
├── src/
│   ├── R_stats/                 # 01~07: 数据审计、DESeq2/edgeR/limma、ORA/GSEA/GSVA、GSE40419验证
│   ├── py_models/               # 01~09: Nested CV、对照实验1-5、资产打包与报告生成
│   └── benchmark_transformer/   # 原 GeneTransformer 架构适配器与 Colab T4 运行脚本
├── results/
│   ├── tables/                  # 完整 DEG 表、GSEA/GSVA 矩阵、5 大对照实验量化汇总
│   └── figures/                 # 火山图、MA图、校准曲线、泄漏与迁移箱线图等全部核心图表
├── reports/                     # 4 份完整技术/专题报告 (含 6 大自检问答)
└── assets_for_next_levels/      # 移交 Level 3 单细胞的候选基因、通路与科学问题清单
复现指南
R 统计与通路部分（第 6、7、9 周）：基于 Bioconductor 官方 Docker 镜像 + RStudio 运行 src/R_stats/01_*.R 至 07_*.R。
Python 机器学习部分（第 8、9、10 周）：在 WSL Conda 环境 level2_py 下按顺序运行 src/py_models/01_*.py 至 09_*.py（GeneTransformer 因 WSL2 Torch 线程兼容性限制，通过 src/benchmark_transformer/run_transformer_colab.py 在 Colab T4 GPU 运行后由 05_merge_colab_results.py 无缝合入）。
报告导航
总技术报告与 6 大自检问答
传统模型与 GeneTransformer 对照实验报告
批次效应与数据泄漏案例研究
独立队列验证报告 (GSE40419)
移交 Level 3 单细胞转录组的待验证科学问题
"""
    with open("README.md", "w", encoding="utf-8") as f:
        f.write(readme)

    print(">>> Generated all 4 reports in reports/ and README.md successfully!")


if __name__ == "__main__":
    main()
