# LUAD Multi-Cohort Audit（肿瘤转录组统计发现与跨队列验证）

> **核心问题**：哪些肺腺癌（LUAD）相关基因表达特征，能够在严格的实验设计、统计学误差控制与
> 无数据泄漏前提下，在独立外部队列中实现跨平台、跨定量尺度的稳健复现？

本项目作为此前深度学习项目 [`GeneTransformer`](https://github.com/jsidj306/GeneTransformer)
的**严谨统计学对照与跨队列方法学升级版**，完成了从数据审计、多方法差异表达、功能通路解析到
跨队列机器学习验证的完整科研闭环。（英文版见 [README.md](README.md)。）

## 核心发现摘要

1. **统计与通路稳健跨队列复现**：在发现队列 `TCGA-LUAD`（n=576，含 58 对严格配对患者）上沉淀
   的 3,066 个三方法共识 DEG（`DESeq2 + edgeR + limma-voom`），在独立韩国队列 `GSE40419`
   （n=164, RPKM, `limma-trend`）中实现了 **98.17%** 的方向一致率（`log2FC r = 0.794`）；
   Hallmark GSEA NES 相关系数达 **r = 0.885**。
2. **拆解 `GeneTransformer` 的生物学黑箱**：原本靠注意力/SHAP 排名前列的基质信号分裂为两极——
   `COL11A1` 极显著上调（`+6.08`），而 `DCN/DPT/LPL/ABCA8` 在肿瘤中实为**显著下调**（正常间质
   稀释效应）。
3. **特征共线性导致 DEG ≠ 分类特征**：Top-15 DEG 间相关系数高达 `|r| = 0.722`，使得 `DESeq2`
   统计量与模型重要度的相关性仅为 `r ≈ 0.20`；单基因 SHAP/梯度排行跨折极不稳定
   （`GeneTransformer` Top-20 Jaccard 仅 `0.0131`），映射到通路层后稳定度跃升至 `0.37~0.69`。
4. **反数据泄漏与校准崩塌实证**：全数据特征预筛选会把纯噪声标签（理论 AUC 0.50）炒到 `0.90`；
   在 `log2(CPM+1)` → `log2(RPKM+1)` 外部盲测中，所有模型排序 AUC 均达 `0.988+`，但
   `RF`/`SVM`/`GeneTransformer` 在固定阈值 0.5 下全部崩溃（`Normal Recall = 0.000`），而
   **`LR_L1` 稳健保持 `Brier = 0.0305, Normal Recall = 0.9870`**。

## 目录结构

```text
├── data/                        # 原始与处理后矩阵 (gitignored)
├── src/
│   ├── R_stats/                 # 01~07: 数据审计、DESeq2/edgeR/limma、ORA/GSEA/GSVA、GSE40419验证
│   ├── py_models/               # 01~09: Nested CV、对照实验1-5、资产打包与报告生成
│   └── benchmark_transformer/   # 原 GeneTransformer 架构适配器与 Colab T4 运行脚本
├── results/
│   ├── tables/                  # 完整 DEG 表、GSEA/GSVA 矩阵、5 大对照实验量化汇总
│   └── figures/                 # 火山图、MA图、校准曲线、泄漏与迁移箱线图等核心图表
├── reports/                     # 4 份完整技术/专题报告 (含 6 大自检问答)
└── assets_for_next_levels/      # 移交单细胞转录组后续的候选基因、通路与科学问题清单
```

## 复现指南

- **R 统计与通路部分**：基于 Bioconductor 官方 Docker 镜像 + RStudio 运行
  `src/R_stats/01_*.R` 至 `07_*.R`。
- **Python 机器学习部分**：在 WSL Conda 环境 `level2_py` 下按顺序运行
  `src/py_models/01_*.py` 至 `09_*.py`（`GeneTransformer` 因 WSL2 Torch 线程兼容性限制，通过
  `src/benchmark_transformer/run_transformer_colab.py` 在 Colab T4 GPU 运行后由
  `05_merge_colab_results.py` 无缝合入）。

## 报告导航

- [总技术报告与 6 大自检问答](reports/technical_report_level2.md)
- [传统模型与 GeneTransformer 对照实验报告](reports/01_traditional_vs_transformer_report.md)
- [批次效应与数据泄漏案例研究](reports/02_batch_effect_and_leakage_case_study.md)
- [独立队列验证报告 (GSE40419)](reports/03_independent_cohort_validation_report.md)
- [移交单细胞转录组的待验证科学问题](assets_for_next_levels/open_biological_questions.md)

## 数据

`data/` 已 gitignore。`TCGA-LUAD` 与 `GSE40419` 均为公开数据，下载脚本见
`src/R_stats/01_download_audit_tcga.R` 与 `02_lock_validation_cohort.R`。

## License

MIT — 见 [LICENSE](LICENSE)。
