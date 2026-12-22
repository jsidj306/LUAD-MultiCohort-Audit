# 批次效应与数据泄漏案例研究（Case Study）

## 案例一：实验设计中的批次混杂（TCGA-LUAD TSS 中心审计）
在 `TCGA-LUAD`（576 例样本）的元数据审计中，样本来自多个不同的组织来源中心（TSS），其中**大量 TSS 仅提交了肿瘤样本、未提交任何正常对照**，导致 `TSS × Condition` 呈极显著混杂（卡方检验极显著）。
- **教训 1（统计学）**：若直接在 `DESeq2` 中写 `~ tss + condition` 会因矩阵不满秩报错或丢弃大批中心；应采用**严格配对供体设计（`~ donor_id + condition`，58 对患者）**作为黄金基准，并用分组归并策略构建全量对照。
- **教训 2（机器学习）**：若采用朴素 `Random KFold` 而非 `StratifiedGroupKFold(groups=donor_id)`，不仅会导致同一患者癌与癌旁跨折泄漏，还会混入批次特征；而按中心留出的 `Leave-TSS-Out` 立刻暴露出随机森林的概率漂移（Normal 样本预测概率上飘）。

## 案例二：特征选择的数据泄漏量化（对照实验 3）
我们在 3 种信号强度下对比了 **折内独立筛选（`LeakFree_InFold`）** 与 **全数据集预筛选后再交叉验证（`Leaky_FullData_PreSelect`）**：

| scenario | model | strategy | roc_auc | pr_auc | brier |
|---|---|---|---|---|---|
| A_Full_Tumor_vs_Normal(K=20) | LR_L2 | LeakFree_InFold | 0.9979 | 0.9998 | 0.0096 |
| A_Full_Tumor_vs_Normal(K=20) | LR_L2 | Leaky_FullData_PreSelect | 0.9988 | 0.9999 | 0.009 |
| A_Full_Tumor_vs_Normal(K=20) | SVM_RBF | LeakFree_InFold | 0.9988 | 0.9999 | 0.0096 |
| A_Full_Tumor_vs_Normal(K=20) | SVM_RBF | Leaky_FullData_PreSelect | 0.9988 | 0.9999 | 0.0097 |
| B_SmallCohort_n60(K=30) | LR_L2 | LeakFree_InFold | 0.9875 | 0.9941 | 0.0192 |
| B_SmallCohort_n60(K=30) | LR_L2 | Leaky_FullData_PreSelect | 1.0 | 1.0 | 0.0026 |
| B_SmallCohort_n60(K=30) | SVM_RBF | LeakFree_InFold | 0.9938 | 0.9972 | 0.017 |
| B_SmallCohort_n60(K=30) | SVM_RBF | Leaky_FullData_PreSelect | 1.0 | 1.0 | 0.0041 |
| C_Null_PermutedLabels(K=50) | LR_L2 | LeakFree_InFold | 0.6844 | 0.725 | 0.2689 |
| C_Null_PermutedLabels(K=50) | LR_L2 | Leaky_FullData_PreSelect | 0.9007 | 0.8996 | 0.1506 |
| C_Null_PermutedLabels(K=50) | SVM_RBF | LeakFree_InFold | 0.6636 | 0.6667 | 0.2429 |
| C_Null_PermutedLabels(K=50) | SVM_RBF | Leaky_FullData_PreSelect | 0.9078 | 0.9179 | 0.1345 |

**震撼实证：**

![特征选择泄漏：纯噪声标签被炒到 AUC 0.90](../results/figures/exp3_leakage_trap.png)
- 在 **`C_Null_PermutedLabels(K=50)`（纯随机打乱标签、理论真值 AUC=0.50）** 的零信号对照组下，折内防泄漏模型诚实维持在低水平（受 n=100 单次抽样方差影响约 `0.68`），而**全数据预筛选泄漏直接从纯噪声里制造出了 `0.90` 的虚假高 AUC**！
- 在小样本 `n=60` 场景下，泄漏更是把本就虚高的性能直接推至 `1.0000`。**任何在数据集划分前执行的 `StandardScaler`、`HVG` 或 `DESeq2/t-test` 基因筛选，都会向验证集泄漏测试信息。**

## 案例三：跨平台/跨量化尺度的 Domain Shift 校准崩塌（对照实验 5）
当将在 `TCGA-LUAD`（`log2(CPM+1)`）上训练锁死的模型直接用于独立外部队列 `GSE40419`（`log2(RPKM+1)`，且 Normal 比例由 TCGA 的 10.2% 变为 47.0%）时：
- **表面繁荣**：所有模型的 `ROC-AUC` 依然高达 **`0.988 ~ 0.997`**（排序能力迁移成功）；
- **真实崩溃**：在固定临床决策阈值 `0.5` 下，`RandomForest`（Brier `0.2613`）、`SVM_RBF`（`0.4055`）、`GeneTransformer`（`0.4525`）的 **Normal Recall 全部跌为 `0.000`**（把所有正常组织误判为癌症！），复现并深化了原 `GeneTransformer` 报告 §6 的发现。
- **意外之喜与分位数对齐的边界**：稀疏线性模型 **`LR_L1`** 无需任何目标域适配即取得了 `Brier = 0.0305, Normal Recall = 0.9870, Tumor Recall = 0.9770`；而原报告依赖的“训练集先验分位数对齐”在 `GSE40419` 上因遭遇 **Class Prior Shift（10.2% → 47.0%）**，Normal Recall 被强行限制在 `0.2208`。

![跨平台 Domain Shift：固定阈值下的 Normal Recall 崩塌](../results/figures/exp5_external_score_shift.png)
