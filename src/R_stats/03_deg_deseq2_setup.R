#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  library(SummarizedExperiment)
  library(DESeq2)
  library(tidyverse)
})

dir.create("data/discovery_cohorts/models", recursive = TRUE, showWarnings = FALSE)
se <- readRDS("data/discovery_cohorts/tcga_luad_se_clean.rds")

counts_mat <- assay(se, "counts")
meta <- as.data.frame(colData(se))
row_info <- as.data.frame(rowData(se))

# ==============================================================================
# 1. 基因过滤：仅保留在至少 min_group 个样本中 count >= 10 的基因（无类别泄漏！）
#    注意：过滤阈值只看总表达量分布，不利用 Normal/Tumor 标签做预筛选
# ==============================================================================
min_group <- min(table(meta$condition))
keep_genes <- rowSums(counts_mat >= 10) >= min_group
message(sprintf(">>> Gene filtering (count >= 10 in >= %d samples): %d -> %d genes retained.",
                min_group, nrow(counts_mat), sum(keep_genes)))

counts_filt <- counts_mat[keep_genes, ]
row_filt <- row_info[keep_genes, ]

# ==============================================================================
# 2. 模型 A：严格配对供体设计 (~ donor_id + condition)
# ==============================================================================
paired_donors <- meta %>%
  group_by(donor_id) %>%
  summarise(n_cond = n_distinct(condition), .groups = "drop") %>%
  filter(n_cond == 2) %>%
  pull(donor_id)

meta_paired <- meta %>%
  filter(donor_id %in% paired_donors) %>%
  mutate(
    donor_id = factor(donor_id),
    condition = factor(condition, levels = c("Normal", "Tumor"))
  )

counts_paired <- counts_filt[, meta_paired$barcode]
stopifnot(identical(colnames(counts_paired), meta_paired$barcode))

message(sprintf("\n>>> [Model A: Paired Donor Design] Fitting DESeq2 on %d paired samples (%d donors)...",
                nrow(meta_paired), length(paired_donors)))
dds_paired <- DESeqDataSetFromMatrix(
  countData = counts_paired,
  colData = meta_paired,
  design = ~ donor_id + condition
)
dds_paired <- DESeq(dds_paired)
saveRDS(dds_paired, "data/discovery_cohorts/models/dds_tcga_luad_paired.rds")
message("    Saved Model A to data/discovery_cohorts/models/dds_tcga_luad_paired.rds")

# ==============================================================================
# 3. 模型 B：全队列批次控制设计 (~ tss_group + condition)
#    解决 TCGA 单一类别 TSS 导致的矩阵不满秩问题
# ==============================================================================
# 找出同时包含 >=3 Normal 和 >=3 Tumor 的主要 TSS
valid_tss <- meta %>%
  group_by(tss) %>%
  summarise(n_norm = sum(condition == "Normal"),
            n_tum = sum(condition == "Tumor"), .groups = "drop") %>%
  filter(n_norm >= 3 & n_tum >= 3) %>%
  pull(tss)

meta_full <- meta %>%
  mutate(
    tss_group = ifelse(tss %in% valid_tss, tss, "Other_TSS"),
    tss_group = factor(tss_group),
    condition = factor(condition, levels = c("Normal", "Tumor"))
  )

stopifnot(identical(colnames(counts_filt), meta_full$barcode))

message(sprintf("\n>>> [Model B: Full Cohort + TSS Design] Fitting DESeq2 on all %d samples (%d major TSS + Other)...",
                nrow(meta_full), length(valid_tss)))
dds_full <- DESeqDataSetFromMatrix(
  countData = counts_filt,
  colData = meta_full,
  design = ~ tss_group + condition
)
dds_full <- DESeq(dds_full)
saveRDS(dds_full, "data/discovery_cohorts/models/dds_tcga_luad_full.rds")
message("    Saved Model B to data/discovery_cohorts/models/dds_tcga_luad_full.rds")

# 快速打印默认 Wald 检验显著基因数预览（第 7 周再做 lfcShrink、CI 与完整对比）
res_p <- results(dds_paired, name = "condition_Tumor_vs_Normal", alpha = 0.05)
res_f <- results(dds_full, name = "condition_Tumor_vs_Normal", alpha = 0.05)

cat("\n================ 第 6 周 DESeq2 基线拟合完成预览 ================\n")
cat("Model A (严格配对) 显著 DEG (padj < 0.05, |log2FC| > 1):",
    sum(res_p$padj < 0.05 & abs(res_p$log2FoldChange) > 1, na.rm = TRUE), "\n")
cat("Model B (全量+TSS) 显著 DEG (padj < 0.05, |log2FC| > 1):",
    sum(res_f$padj < 0.05 & abs(res_f$log2FoldChange) > 1, na.rm = TRUE), "\n")