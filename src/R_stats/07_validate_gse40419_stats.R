# 在 Docker RStudio 中新建并运行：src/R_stats/07_validate_gse40419_stats.R
suppressPackageStartupMessages({
  library(data.table)
  library(tidyverse)
  library(limma)
  library(clusterProfiler)
  library(msigdbr)
  library(ggplot2)
  library(gridExtra)
})

set.seed(42)
stopifnot(dir.exists("data/validation_cohorts/GSE40419"))
dir.create("results/tables", recursive = TRUE, showWarnings = FALSE)
dir.create("results/figures", recursive = TRUE, showWarnings = FALSE)

# ==============================================================================
# 0. 顺手导出 MSigDB Hallmark 基因集给第9周 Python 对照实验 4 使用
# ==============================================================================
hallmark_t2g <- if (packageVersion("msigdbr") >= "10.0.0") {
  msigdbr(species = "Homo sapiens", collection = "H")
} else {
  msigdbr(species = "Homo sapiens", category = "H")
}
hallmark_t2g <- hallmark_t2g %>% select(gs_name, gene_symbol) %>% distinct()
write_csv(hallmark_t2g, "data/discovery_cohorts/msigdb_hallmark_for_py.csv")

# ==============================================================================
# 1. 解封 GSE40419 并智能对齐样本与基因符号
# ==============================================================================
message(">>> [1/4] Unsealing GSE40419 independent validation cohort...")
meta <- read_csv("data/validation_cohorts/GSE40419/GSE40419_metadata_audit.csv", show_col_types = FALSE) %>%
  mutate(
    # 兜底修正：若之前 condition 标为 Check_Manually，按 title 前缀 (LC_N=Normal, LC_C=Tumor) 识别
    condition = case_when(
      condition %in% c("Normal", "Tumor") ~ condition,
      str_detect(title, "^LC_N|_N\\d+$") ~ "Normal",
      str_detect(title, "^LC_C|_C\\d+$") ~ "Tumor",
      TRUE ~ condition
    )
  ) %>%
  filter(condition %in% c("Normal", "Tumor"))

raw_df <- fread("data/validation_cohorts/GSE40419/GSE40419_LC-87_RPKM_expression.txt.gz", data.table = FALSE)

# 自动识别 Gene Symbol 列（包含 EGFR / GAPDH 的字符列）
char_cols <- names(raw_df)[sapply(raw_df, is.character)]
sym_col <- NULL
for (cc in char_cols) {
  if (all(c("EGFR", "GAPDH") %in% raw_df[[cc]])) {
    sym_col <- cc
    break
  }
}
if (is.null(sym_col)) sym_col <- char_cols[1]
message("    Detected gene symbol column: ", sym_col)

# 自动匹配样本列（兼容 title 或 gsm_id）
norm_str <- function(x) gsub("[^A-Za-z0-9]", "", tolower(x))
col_norm <- norm_str(colnames(raw_df))
title_norm <- norm_str(meta$title)
gsm_norm   <- norm_str(meta$gsm_id)

if (sum(title_norm %in% col_norm) >= 50) {
  match_idx <- match(title_norm, col_norm)
  meta$expr_col <- colnames(raw_df)[match_idx]
} else {
  match_idx <- match(gsm_norm, col_norm)
  meta$expr_col <- colnames(raw_df)[match_idx]
}
meta <- meta %>% filter(!is.na(expr_col))
message(sprintf("    Matched %d samples in GSE40419 (Normal=%d, Tumor=%d).",
                nrow(meta), sum(meta$condition == "Normal"), sum(meta$condition == "Tumor")))
stopifnot(nrow(meta) >= 50)

# 构建去重 Gene Symbol 矩阵
expr_mat <- as.matrix(raw_df[, meta$expr_col])
mode(expr_mat) <- "numeric"
syms <- trimws(as.character(raw_df[[sym_col]]))
valid_g <- !is.na(syms) & syms != "" & !duplicated(syms)
# 先按行均值降序排列再去重，保留高表达转录本
ord <- order(rowMeans(expr_mat, na.rm = TRUE), decreasing = TRUE)
expr_mat <- expr_mat[ord, ]
syms <- syms[ord]
keep_g <- !is.na(syms) & syms != "" & !duplicated(syms)
expr_mat <- expr_mat[keep_g, ]
rownames(expr_mat) <- syms[keep_g]
colnames(expr_mat) <- meta$gsm_id

# 检查是否已取过 log2（若最大值 > 50 说明是原始 RPKM，需做 log2(RPKM+1)）
if (max(expr_mat, na.rm = TRUE) > 50) {
  message("    Raw RPKM detected -> applying log2(RPKM + 1) transformation.")
  expr_log <- log2(expr_mat + 1)
} else {
  message("    Already log-transformed values detected.")
  expr_log <- expr_mat
}

# 导出给 Python 做外部盲测
expr_export <- as.data.frame(expr_log) %>% rownames_to_column("gene_symbol")
write_csv(expr_export, "data/validation_cohorts/GSE40419/gse40419_log2rpkm_for_ml.csv.gz")
write_csv(meta, "data/validation_cohorts/GSE40419/gse40419_metadata_for_ml.csv")

# ==============================================================================
# 2. 用 limma-trend 在 GSE40419 上运行严谨的差异表达 (绝对不用 DESeq2 跑 RPKM!)
# ==============================================================================
message(">>> [2/4] Running limma-trend on GSE40419 log2(RPKM+1)...")
meta$condition <- factor(meta$condition, levels = c("Normal", "Tumor"))
keep_expr <- rowMeans(expr_log > 0.5) >= 0.1
expr_filt <- expr_log[keep_expr, ]

design <- model.matrix(~ condition, data = meta)
fit <- lmFit(expr_filt, design)
fit <- eBayes(fit, trend = TRUE, robust = TRUE)
val_deg <- topTable(fit, coef = "conditionTumor", number = Inf, sort.by = "P") %>%
  rownames_to_column("gene_symbol") %>%
  transmute(
    gene_symbol,
    val_log2FC = logFC,
    val_t      = t,
    val_FDR    = adj.P.Val
  )
write_csv(val_deg, "results/tables/week9_gse40419_limma_deg.csv")

# ==============================================================================
# 3. 统计复现核查：TCGA-LUAD vs GSE40419 基因方向与效应量一致性
# ==============================================================================
message(">>> [3/4] Checking gene-level replication against TCGA-LUAD...")
tcga_deg <- read_csv("results/tables/tcga_luad_deg_complete.csv", show_col_types = FALSE) %>%
  filter(!is.na(gene_symbol), gene_symbol != "") %>%
  group_by(gene_symbol) %>%
  slice_min(order_by = padj_BH, n = 1, with_ties = FALSE) %>%
  ungroup()

comp_deg <- tcga_deg %>%
  inner_join(val_deg, by = "gene_symbol") %>%
  mutate(same_direction = sign(log2FC_shrunk) == sign(val_log2FC))

cons_genes <- comp_deg %>% filter(consensus_3methods)
top100_genes <- comp_deg %>% arrange(padj_BH) %>% slice_head(n = 100)

cat("\n================ 对照实验 5：GSE40419 统计与通路复现报告 ================\n")
cat(sprintf("1. 共同检测基因数: %d | 所有基因 log2FC Pearson r = %.4f (Spearman rho = %.4f)\n",
            nrow(comp_deg),
            cor(comp_deg$log2FC_shrunk, comp_deg$val_log2FC),
            cor(comp_deg$log2FC_shrunk, comp_deg$val_log2FC, method = "spearman")))
cat(sprintf("2. TCGA 三方法共识 DEG (%d 个) 在 GSE40419 中的方向一致率: %.2f%%\n",
            nrow(cons_genes), 100 * mean(cons_genes$same_direction)))
cat(sprintf("3. TCGA Top 100 DEG 在 GSE40419 中的方向一致率: %.2f%%\n",
            100 * mean(top100_genes$same_direction)))
cat(sprintf("4. TCGA 共识 DEG 在 GSE40419 中同样达到 FDR<0.05 且同向的比例: %.2f%%\n",
            100 * mean(cons_genes$same_direction & cons_genes$val_FDR < 0.05)))

# 检视之前重点追踪的 GeneTransformer / RF 基因在独立队列的表现
focus <- c("COL11A1", "AFAP1-AS1", "UBE2C", "TPX2", "LPL", "ABCA8", "CDO1", "PDK4", "DPT", "DCN", "SLC6A4", "AGER")
cat("\n>>> 关键候选基因在 TCGA vs GSE40419 中的跨队列对比:\n")
focus_tab <- comp_deg %>%
  filter(gene_symbol %in% focus) %>%
  select(gene_symbol, tcga_lfc = log2FC_shrunk, tcga_FDR = padj_BH, val_log2FC, val_FDR, same_direction)
print(as.data.frame(focus_tab), row.names = FALSE)
write_csv(focus_tab, "results/tables/week9_focus_genes_replication.csv")

# ==============================================================================
# 4. 通路复现核查：GSE40419 GSEA vs TCGA-LUAD GSEA
# ==============================================================================
message(">>> [4/4] Checking Hallmark GSEA replication in GSE40419...")
val_rank <- val_deg$val_t
names(val_rank) <- val_deg$gene_symbol
val_rank <- sort(val_rank, decreasing = TRUE)

gsea_val <- GSEA(
  geneList = val_rank, TERM2GENE = hallmark_t2g,
  pvalueCutoff = 1, pAdjustMethod = "BH", verbose = FALSE, seed = TRUE
)@result %>%
  transmute(Pathway = ID, val_NES = NES, val_FDR = p.adjust)

gsea_tcga <- read_csv("results/tables/week7_gsea_hallmark.csv", show_col_types = FALSE) %>%
  transmute(Pathway = ID, tcga_NES = NES, tcga_FDR = p.adjust)

comp_pw <- gsea_tcga %>%
  inner_join(gsea_val, by = "Pathway") %>%
  mutate(same_dir = sign(tcga_NES) == sign(val_NES))
write_csv(comp_pw, "results/tables/week9_gsea_replication.csv")

sig_tcga_pw <- comp_pw %>% filter(tcga_FDR < 0.05)
cat(sprintf("\n5. Hallmark 通路 NES 相关系数 r = %.4f\n", cor(comp_pw$tcga_NES, comp_pw$val_NES)))
cat(sprintf("6. TCGA 显著的 %d 条通路在 GSE40419 中的方向一致率: %.2f%% (均显著且同向比例: %.2f%%)\n",
            nrow(sig_tcga_pw),
            100 * mean(sig_tcga_pw$same_dir),
            100 * mean(sig_tcga_pw$same_dir & sig_tcga_pw$val_FDR < 0.05)))

# 绘制双图：基因 log2FC 复现散点图 + 通路 NES 复现散点图
p1 <- ggplot(comp_deg, aes(x = log2FC_shrunk, y = val_log2FC)) +
  geom_point(alpha = 0.18, size = 0.8, color = "#2b8cbe") +
  geom_hline(yintercept = 0, linetype = "dashed", color = "grey50") +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey50") +
  geom_abline(slope = 1, intercept = 0, linetype = "dotted", color = "red") +
  labs(
    title = sprintf("Gene Effect Size Replication (r = %.3f)", cor(comp_deg$log2FC_shrunk, comp_deg$val_log2FC)),
    x = "Discovery: TCGA-LUAD Shrunk log2FC",
    y = "Validation: GSE40419 log2FC (limma-trend)"
  ) +
  theme_bw(base_size = 11)

p2 <- ggplot(comp_pw, aes(x = tcga_NES, y = val_NES)) +
  geom_point(aes(color = tcga_FDR < 0.05 & val_FDR < 0.05), size = 2.5) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "grey50") +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey50") +
  scale_color_manual(values = c("FALSE" = "grey60", "TRUE" = "#e34a33"), name = "Both FDR<0.05") +
  labs(
    title = sprintf("Hallmark GSEA NES Replication (r = %.3f)", cor(comp_pw$tcga_NES, comp_pw$val_NES)),
    x = "Discovery: TCGA-LUAD NES",
    y = "Validation: GSE40419 NES"
  ) +
  theme_bw(base_size = 11)

pdf("results/figures/week9_exp5_deg_pathway_replication.pdf", width = 12, height = 5.2)
gridExtra::grid.arrange(p1, p2, ncol = 2)
dev.off()
message(">>> Done! Saved results/figures/week9_exp5_deg_pathway_replication.pdf")