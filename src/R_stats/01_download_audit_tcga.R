#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  library(TCGAbiolinks)
  library(SummarizedExperiment)
  library(DESeq2)
  library(tidyverse)
  library(ggplot2)
})

dir.create("data/discovery_cohorts/GDCdata", recursive = TRUE, showWarnings = FALSE)
dir.create("results/tables", recursive = TRUE, showWarnings = FALSE)
dir.create("results/figures", recursive = TRUE, showWarnings = FALSE)

rds_path <- "data/discovery_cohorts/tcga_luad_se_clean.rds"

if (!file.exists(rds_path)) {
  message(">>> [1/4] Querying TCGA-LUAD STAR-Counts from GDC...")
  query <- GDCquery(
    project = "TCGA-LUAD",
    data.category = "Transcriptome Profiling",
    data.type = "Gene Expression Quantification",
    workflow.type = "STAR - Counts",
    sample.type = c("Primary Tumor", "Solid Tissue Normal")
  )
  
  message(">>> [2/4] Downloading GDC files (chunked for WSL stability)...")
  GDCdownload(
    query = query,
    directory = "data/discovery_cohorts/GDCdata",
    files.per.chunk = 20
  )
  
  message(">>> [3/4] Preparing SummarizedExperiment...")
  se_raw <- GDCprepare(query = query, directory = "data/discovery_cohorts/GDCdata")
  
  # 提取原始整数 counts (STAR unstranded)
  if ("unstranded" %in% assayNames(se_raw)) {
    counts_mat <- assay(se_raw, "unstranded")
  } else {
    counts_mat <- assay(se_raw, 1)
  }
  
  # 验证是否为非负整数
  stopifnot(all(counts_mat >= 0, na.rm = TRUE))
  stopifnot(all(counts_mat == floor(counts_mat), na.rm = TRUE))
  message("    Verified: Raw matrix contains non-negative integers.")
  
  # 解析 TCGA Barcode: TCGA-TSS-Participant-SampleVial-...
  meta <- as.data.frame(colData(se_raw))
  meta$barcode <- rownames(meta)
  meta <- meta %>%
    mutate(
      donor_id = substr(barcode, 1, 12),
      tss = substr(barcode, 6, 7),
      sample_code = substr(barcode, 14, 15),
      plate = substr(barcode, 22, 25),
      condition = case_when(
        sample_type == "Primary Tumor" ~ "Tumor",
        sample_type == "Solid Tissue Normal" ~ "Normal",
        TRUE ~ NA_character_
      )
    ) %>%
    filter(!is.na(condition))
  
  # 审计并去除同一患者同一种组织类型的技术重复/多管样本（防止伪重复）
  n_before <- nrow(meta)
  meta$donor_cond <- paste(meta$donor_id, meta$condition, sep = "_")
  meta <- meta %>%
    arrange(barcode) %>%
    filter(!duplicated(donor_cond))
  n_after <- nrow(meta)
  message(sprintf("    Removed %d duplicate donor-condition aliquots (%d -> %d samples).",
                  n_before - n_after, n_before, n_after))
  
  # 对齐矩阵与 metadata
  counts_mat <- counts_mat[, meta$barcode]
  meta$condition <- factor(meta$condition, levels = c("Normal", "Tumor"))
  
  # 构建干净的 SummarizedExperiment 保存
  se_clean <- SummarizedExperiment(
    assays = list(counts = counts_mat),
    rowData = rowData(se_raw),
    colData = DataFrame(meta)
  )
  saveRDS(se_clean, rds_path)
  message(">>> Saved clean Discovery SE object to: ", rds_path)
} else {
  message(">>> Loading cached clean SE object: ", rds_path)
  se_clean <- readRDS(rds_path)
}

# ==============================================================================
# [4/4] 实验设计与混杂因子深度审计 (Phase A Audit)
# ==============================================================================
meta <- as.data.frame(colData(se_clean))
counts_mat <- assay(se_clean, "counts")

cat("\n================ TCGA-LUAD 实验设计审计报告 ================\n")
cat("1. 样本总数与分组:\n")
print(table(meta$condition))

# 配对患者统计
paired_donors <- meta %>%
  group_by(donor_id) %>%
  summarise(n_cond = n_distinct(condition), .groups = "drop") %>%
  filter(n_cond == 2) %>%
  pull(donor_id)

cat(sprintf("\n2. 供体配对情况: 共 %d 位独立患者，其中 %d 位拥有配对的 Tumor + Normal 样本。\n",
            n_distinct(meta$donor_id), length(paired_donors)))

# 批次 (TSS) 与分组混杂度审计
tss_tab <- table(TSS = meta$tss, Condition = meta$condition)
tss_df <- as.data.frame.matrix(tss_tab) %>%
  rownames_to_column("TSS") %>%
  mutate(
    Total = Normal + Tumor,
    Has_Both = (Normal > 0 & Tumor > 0)
  ) %>%
  arrange(desc(Total))

write_csv(tss_df, "results/tables/tcga_luad_tss_confounding.csv")
cat(sprintf("\n3. 组织来源中心 (TSS) 审计: 共 %d 个 TSS，其中仅 %d 个 TSS 同时包含 Normal 和 Tumor。\n",
            nrow(tss_df), sum(tss_df$Has_Both)))
cat("   前 10 大 TSS 分布:\n")
print(head(tss_df, 10))

# 卡方检验检测 TSS 与 Condition 是否显著混杂
chisq_res <- suppressWarnings(chisq.test(tss_tab))
cat(sprintf("   TSS x Condition 独立性检验 p-value = %.3e (极显著混杂！建模必须处理)\n",
            chisq_res$p.value))

# 保存完整样本审计表
audit_out <- meta %>%
  select(barcode, donor_id, condition, tss, plate) %>%
  mutate(
    is_paired = donor_id %in% paired_donors,
    library_size = colSums(counts_mat)[barcode],
    detected_genes = colSums(counts_mat > 0)[barcode]
  )
write_csv(audit_out, "results/tables/tcga_luad_sample_audit.csv")

# 绘制探索性 QC PCA (VST 变换后，分别按 Condition 和 Top TSS 着色)
message(">>> Generating exploratory QC PCA plots...")
keep_genes <- rowSums(counts_mat >= 10) >= 20
dds_qc <- DESeqDataSetFromMatrix(
  countData = counts_mat[keep_genes, ],
  colData = meta,
  design = ~ 1
)
vsd <- vst(dds_qc, blind = TRUE)
pca_data <- plotPCA(vsd, intgroup = c("condition", "tss"), returnData = TRUE)
percentVar <- round(100 * attr(pca_data, "percentVar"))

# 仅高亮样本最多的前 6 个 TSS，其余归为 Other，方便观察批次
top_tss <- tss_df$TSS[1:6]
pca_data$tss_group <- ifelse(pca_data$tss %in% top_tss, pca_data$tss, "Other")

p1 <- ggplot(pca_data, aes(PC1, PC2, color = condition)) +
  geom_point(alpha = 0.75, size = 1.8) +
  scale_color_manual(values = c("Normal" = "#2b8cbe", "Tumor" = "#e34a33")) +
  labs(
    title = "TCGA-LUAD QC PCA (by Condition)",
    x = paste0("PC1: ", percentVar[1], "% variance"),
    y = paste0("PC2: ", percentVar[2], "% variance")
  ) +
  theme_bw(base_size = 11)

p2 <- ggplot(pca_data, aes(PC1, PC2, color = tss_group, shape = condition)) +
  geom_point(alpha = 0.75, size = 1.8) +
  labs(
    title = "TCGA-LUAD QC PCA (by Top TSS Batch)",
    x = paste0("PC1: ", percentVar[1], "% variance"),
    y = paste0("PC2: ", percentVar[2], "% variance")
  ) +
  theme_bw(base_size = 11)

pdf("results/figures/week6_tcga_qc_pca.pdf", width = 12, height = 5)
gridExtra::grid.arrange(p1, p2, ncol = 2)
dev.off()
message(">>> Done! PCA saved to results/figures/week6_tcga_qc_pca.pdf")