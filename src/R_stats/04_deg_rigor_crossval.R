#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  library(SummarizedExperiment)
  library(DESeq2)
  library(edgeR)
  library(limma)
  library(apeglm)
  library(tidyverse)
  library(ggrepel)
  library(gridExtra)
})

# 确保处于 Level2 根目录
stopifnot(dir.exists("data/discovery_cohorts"))
dir.create("results/tables", recursive = TRUE, showWarnings = FALSE)
dir.create("results/figures", recursive = TRUE, showWarnings = FALSE)

message(">>> [1/5] Loading DESeq2 models and gene annotations...")
se <- readRDS("data/discovery_cohorts/tcga_luad_se_clean.rds")
dds_paired <- readRDS("data/discovery_cohorts/models/dds_tcga_luad_paired.rds")
dds_full   <- readRDS("data/discovery_cohorts/models/dds_tcga_luad_full.rds")

# 提取基因注释 (Ensembl ID -> Gene Symbol / Gene Type)
row_df <- as.data.frame(rowData(se)) %>%
  rownames_to_column("ensembl_version") %>%
  transmute(
    ensembl_version = ensembl_version,
    ensembl_id = sub("\\..*", "", ensembl_version),
    gene_symbol = ifelse(is.na(gene_name) | gene_name == "", ensembl_id, gene_name),
    gene_type = as.character(gene_type)
  )

# ==============================================================================
# 2. DESeq2 未收缩 vs apeglm 收缩效应量 + 95% 置信区间 (以严格配对模型为主线)
# ==============================================================================
message(">>> [2/5] Computing unshrunk & apeglm-shrunk LFCs with 95% CIs (takes ~1-2 min)...")
coef_name <- "condition_Tumor_vs_Normal"

res_raw <- results(dds_paired, name = coef_name, pAdjustMethod = "BH")
res_shrunk <- lfcShrink(dds_paired, coef = coef_name, type = "apeglm")

# 同时提取全量+TSS模型的收缩结果作对照
res_full_shrunk <- lfcShrink(dds_full, coef = coef_name, type = "apeglm")

# 绘制 MA 图对比（展示为什么需要 LFC shrinkage：消除低表达高方差假象）
pdf("results/figures/week7_ma_plot_shrinkage.pdf", width = 11, height = 5)
par(mfrow = c(1, 2))
plotMA(res_raw, ylim = c(-8, 8), main = "Paired DESeq2: Unshrunk LFC (noisy low counts)")
plotMA(res_shrunk, ylim = c(-8, 8), main = "Paired DESeq2: apeglm Shrunk LFC")
dev.off()

# ==============================================================================
# 3. 多方法交叉验证：edgeR (QLF) & limma-voom (在完全相同的配对矩阵上运行)
# ==============================================================================
message(">>> [3/5] Running edgeR (QLF) & limma-voom on the exact same paired design...")
counts_paired <- counts(dds_paired)
meta_paired   <- as.data.frame(colData(dds_paired))
design_mat    <- model.matrix(~ donor_id + condition, data = meta_paired)
coef_idx      <- grep("conditionTumor", colnames(design_mat))
stopifnot(length(coef_idx) == 1)

# --- edgeR (TMM + Quasi-Likelihood F-test) ---
dge <- DGEList(counts = counts_paired)
dge <- calcNormFactors(dge, method = "TMM")
dge <- estimateDisp(dge, design_mat, robust = TRUE)
fit_edger <- glmQLFit(dge, design_mat, robust = TRUE)
qlf_res   <- glmQLFTest(fit_edger, coef = coef_idx)
tab_edger <- topTags(qlf_res, n = Inf, sort.by = "none")$table %>%
  rownames_to_column("ensembl_version") %>%
  transmute(
    ensembl_version,
    edger_logFC = logFC,
    edger_FDR   = FDR
  )

# --- limma-voom (精确权重 + Empirical Bayes) ---
v <- voom(dge, design_mat, plot = FALSE)
fit_limma <- lmFit(v, design_mat)
fit_limma <- eBayes(fit_limma)
tab_limma <- topTable(fit_limma, coef = coef_idx, number = Inf, sort.by = "none") %>%
  rownames_to_column("ensembl_version") %>%
  transmute(
    ensembl_version,
    limma_logFC = logFC,
    limma_FDR   = adj.P.Val
  )

# ==============================================================================
# 4. 整合完整 DEG 证据表 (含 95% 置信区间 & GeneTransformer 基因标记)
# ==============================================================================
message(">>> [4/5] Integrating complete DEG table...")
gt_ecm_genes <- c("ZNF521", "PFKFB3", "COL4A5", "LPL", "AFAP1-AS1", "CDO1",
                  "DPT", "LCN2", "COL11A1", "ABCA8", "ACADSB", "DCN", "FBLN2", "PDK4")
rf_prolif_genes <- c("TPX2", "ECT2", "UBE2C", "UBE2T", "PPAT", "BOP1")

deg_complete <- as.data.frame(res_shrunk) %>%
  rownames_to_column("ensembl_version") %>%
  transmute(
    ensembl_version,
    baseMean,
    log2FC_raw = res_raw[ensembl_version, "log2FoldChange"],
    wald_stat  = res_raw[ensembl_version, "stat"],
    log2FC_shrunk = log2FoldChange,
    lfcSE_shrunk  = lfcSE,
    ci95_low  = log2FC_shrunk - 1.96 * lfcSE_shrunk,
    ci95_high = log2FC_shrunk + 1.96 * lfcSE_shrunk,
    pvalue    = pvalue,
    padj_BH   = padj,
    full_cohort_log2FC_shrunk = res_full_shrunk[ensembl_version, "log2FoldChange"],
    full_cohort_padj = res_full_shrunk[ensembl_version, "padj"]
  ) %>%
  left_join(row_df, by = "ensembl_version") %>%
  left_join(tab_edger, by = "ensembl_version") %>%
  left_join(tab_limma, by = "ensembl_version") %>%
  mutate(
    sig_deseq2 = !is.na(padj_BH) & padj_BH < 0.05 & abs(log2FC_shrunk) > 1,
    sig_edger  = !is.na(edger_FDR) & edger_FDR < 0.05 & abs(edger_logFC) > 1,
    sig_limma  = !is.na(limma_FDR) & limma_FDR < 0.05 & abs(limma_logFC) > 1,
    consensus_3methods = sig_deseq2 & sig_edger & sig_limma,
    direction = case_when(
      sig_deseq2 & log2FC_shrunk > 1  ~ "Up_in_Tumor",
      sig_deseq2 & log2FC_shrunk < -1 ~ "Down_in_Tumor",
      TRUE ~ "Not_Sig"
    ),
    prior_tag = case_when(
      gene_symbol %in% gt_ecm_genes ~ "GeneTransformer_ECM_Metab",
      gene_symbol %in% rf_prolif_genes ~ "RF_Proliferation",
      TRUE ~ "Other"
    )
  ) %>%
  arrange(padj_BH, desc(abs(log2FC_shrunk)))

write_csv(deg_complete, "results/tables/tcga_luad_deg_complete.csv")
message("    Saved full DEG table to results/tables/tcga_luad_deg_complete.csv")

# 打印关键核查摘要
cat("\n================ 第 7 周 DEG 统计与交叉验证摘要 ================\n")
cat("1. DESeq2 (Paired) 显著 DEG (FDR<0.05, |log2FC_shrunk|>1):",
    sum(deg_complete$sig_deseq2), "\n")
cat("   其中 Tumor 上调:", sum(deg_complete$direction == "Up_in_Tumor"),
    "| Tumor 下调:", sum(deg_complete$direction == "Down_in_Tumor"), "\n")
cat("2. edgeR (Paired) 显著 DEG:", sum(deg_complete$sig_edger), "\n")
cat("3. limma-voom (Paired) 显著 DEG:", sum(deg_complete$sig_limma), "\n")
cat("4. 三方法高度一致的共识 DEG 数:", sum(deg_complete$consensus_3methods), "\n")
cat(sprintf("5. DESeq2 vs edgeR log2FC 相关系数 r = %.4f\n",
            cor(deg_complete$log2FC_shrunk, deg_complete$edger_logFC, use = "complete.obs")))
cat(sprintf("6. 配对模型 vs 全量模型 log2FC 相关系数 r = %.4f\n",
            cor(deg_complete$log2FC_shrunk, deg_complete$full_cohort_log2FC_shrunk, use = "complete.obs")))

cat("\n>>> 联动检视：GeneTransformer (ECM) 与 RF (增殖) 基因在 TCGA-LUAD RNA-seq 中的统计表现：\n")
prior_check <- deg_complete %>%
  filter(prior_tag != "Other") %>%
  select(gene_symbol, prior_tag, log2FC_shrunk, ci95_low, ci95_high, padj_BH, consensus_3methods)
print(as.data.frame(prior_check), row.names = FALSE)
write_csv(prior_check, "results/tables/week7_genetransformer_genes_in_rnaseq.csv")

# ==============================================================================
# 5. 核心可视化：火山图 + 三方法一致性散点图
# ==============================================================================
message(">>> [5/5] Plotting Volcano & Cross-method Consistency figures...")

vol_df <- deg_complete %>%
  filter(!is.na(padj_BH)) %>%
  mutate(neg_log10_fdr = -log10(pmax(padj_BH, 1e-300)))

# 挑选标注基因：Top 8 最显著 + 部分 GeneTransformer / RF 重点关注基因
top_hits <- vol_df %>% filter(sig_deseq2) %>% slice_head(n = 8) %>% pull(gene_symbol)
focus_hits <- c("COL11A1", "DCN", "DPT", "PFKFB3", "LPL", "TPX2", "UBE2C", "ECT2")
label_genes <- unique(c(top_hits, focus_hits))

p_vol <- ggplot(vol_df, aes(x = log2FC_shrunk, y = neg_log10_fdr)) +
  geom_point(aes(color = direction), alpha = 0.45, size = 1.2) +
  geom_point(
    data = filter(vol_df, prior_tag != "Other"),
    aes(fill = prior_tag), shape = 21, size = 2.8, color = "black", stroke = 0.6
  ) +
  geom_vline(xintercept = c(-1, 1), linetype = "dashed", color = "grey40") +
  geom_hline(yintercept = -log10(0.05), linetype = "dashed", color = "grey40") +
  geom_text_repel(
    data = filter(vol_df, gene_symbol %in% label_genes),
    aes(label = gene_symbol), size = 3.2, max.overlaps = 25, box.padding = 0.4
  ) +
  scale_color_manual(values = c("Down_in_Tumor" = "#2b8cbe",
                                "Not_Sig" = "grey75",
                                "Up_in_Tumor" = "#e34a33")) +
  scale_fill_manual(values = c("GeneTransformer_ECM_Metab" = "#feb24c",
                               "RF_Proliferation" = "#8856a7")) +
  labs(
    title = "TCGA-LUAD Paired Differential Expression (DESeq2 + apeglm)",
    subtitle = "Highlighted: GeneTransformer ECM/Metabolic vs RF Proliferation Signatures",
    x = "Shrunk log2 Fold Change (Tumor / Normal)",
    y = "-log10(BH Adjusted p-value)"
  ) +
  theme_bw(base_size = 11)

ggsave("results/figures/week7_volcano_paired_deseq2.pdf", p_vol, width = 9, height = 7)

p_corr <- ggplot(deg_complete, aes(x = log2FC_shrunk, y = edger_logFC)) +
  geom_point(alpha = 0.25, size = 1, color = "#3182bd") +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "red") +
  labs(
    title = "Cross-Method Effect Size Consistency",
    x = "DESeq2 Shrunk log2FC",
    y = "edgeR QLF log2FC"
  ) +
  theme_bw(base_size = 11)

ggsave("results/figures/week7_deseq2_vs_edger_corr.pdf", p_corr, width = 6, height = 5.5)
message(">>> Week 7 Phase B complete!")