#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  library(SummarizedExperiment)
  library(DESeq2)
  library(clusterProfiler)
  library(org.Hs.eg.db)
  library(enrichplot)
  library(msigdbr)
  library(GSVA)
  library(limma)
  library(pheatmap)
  library(tidyverse)
})

set.seed(42)
dir.create("results/tables", recursive = TRUE, showWarnings = FALSE)
dir.create("results/figures", recursive = TRUE, showWarnings = FALSE)

message(">>> [1/5] Preparing deduplicated gene symbols & MSigDB gene sets...")
deg <- read_csv("results/tables/tcga_luad_deg_complete.csv", show_col_types = FALSE)
dds_paired <- readRDS("data/discovery_cohorts/models/dds_tcga_luad_paired.rds")

# 清理并按 gene_symbol 去重（若同一 symbol 对应多个 Ensembl，保留统计量绝对值最大者）
deg_sym <- deg %>%
  filter(!is.na(gene_symbol), gene_symbol != "", !is.na(wald_stat)) %>%
  group_by(gene_symbol) %>%
  slice_max(order_by = abs(wald_stat), n = 1, with_ties = FALSE) %>%
  ungroup()

universe_genes <- deg_sym$gene_symbol
sig_up   <- deg_sym %>% filter(direction == "Up_in_Tumor") %>% pull(gene_symbol)
sig_down <- deg_sym %>% filter(direction == "Down_in_Tumor") %>% pull(gene_symbol)

# 兼容不同版本 msigdbr 获取 Hallmark (H) 与 GO:CC (C5:CC)
get_msigdb_t2g <- function(cat_code, subcat_code = NULL) {
  df <- if (packageVersion("msigdbr") >= "10.0.0") {
    msigdbr(species = "Homo sapiens", collection = cat_code, subcollection = subcat_code)
  } else {
    msigdbr(species = "Homo sapiens", category = cat_code, subcategory = subcat_code)
  }
  df %>% select(gs_name, gene_symbol) %>% distinct()
}

hallmark_t2g <- get_msigdb_t2g("H")
gocc_t2g     <- get_msigdb_t2g("C5", "GO:CC")
reactome_t2g <- get_msigdb_t2g("C2", "CP:REACTOME")

# ==============================================================================
# 2. ORA：严格以队列检出基因为背景 (universe)，并区分 Up / Down 方向
# ==============================================================================
message(">>> [2/5] Running ORA with cohort-specific universe background...")

ora_h_up <- enricher(
  gene = sig_up, universe = universe_genes, TERM2GENE = hallmark_t2g,
  pAdjustMethod = "BH", pvalueCutoff = 1, qvalueCutoff = 1
)@result %>% mutate(Direction = "Up_in_Tumor")

ora_h_down <- enricher(
  gene = sig_down, universe = universe_genes, TERM2GENE = hallmark_t2g,
  pAdjustMethod = "BH", pvalueCutoff = 1, qvalueCutoff = 1
)@result %>% mutate(Direction = "Down_in_Tumor")

ora_hallmark_all <- bind_rows(ora_h_up, ora_h_down) %>% arrange(p.adjust)
write_csv(ora_hallmark_all, "results/tables/week7_ora_hallmark_directional.csv")

# 顺带跑一次 GO:CC ORA，直接对比 GeneTransformer 中的 "Collagen-Containing ECM"
ora_gocc_up   <- enricher(sig_up, universe = universe_genes, TERM2GENE = gocc_t2g)@result %>% mutate(Direction = "Up")
ora_gocc_down <- enricher(sig_down, universe = universe_genes, TERM2GENE = gocc_t2g)@result %>% mutate(Direction = "Down")
write_csv(bind_rows(ora_gocc_up, ora_gocc_down), "results/tables/week7_ora_gocc.csv")

# ==============================================================================
# 3. GSEA：全基因排序（无阈值截断），提取 NES 与 Leading-Edge 核心基因
# ==============================================================================
message(">>> [3/5] Running GSEA (Hallmark + GO:CC + Reactome) on full ranked list...")
gene_rank <- deg_sym$wald_stat
names(gene_rank) <- deg_sym$gene_symbol
gene_rank <- sort(gene_rank, decreasing = TRUE)

gsea_hallmark <- GSEA(
  geneList = gene_rank, TERM2GENE = hallmark_t2g,
  pvalueCutoff = 1, pAdjustMethod = "BH", verbose = FALSE, seed = TRUE
)
gsea_hallmark_df <- gsea_hallmark@result %>% arrange(p.adjust, desc(abs(NES)))
write_csv(gsea_hallmark_df, "results/tables/week7_gsea_hallmark.csv")

gsea_gocc <- GSEA(
  geneList = gene_rank, TERM2GENE = gocc_t2g,
  pvalueCutoff = 0.05, pAdjustMethod = "BH", verbose = FALSE, seed = TRUE
)
write_csv(gsea_gocc@result, "results/tables/week7_gsea_gocc_sig.csv")

gsea_reactome <- GSEA(
  geneList = gene_rank, TERM2GENE = reactome_t2g,
  pvalueCutoff = 0.05, pAdjustMethod = "BH", verbose = FALSE, seed = TRUE
)
write_csv(gsea_reactome@result, "results/tables/week7_gsea_reactome_sig.csv")

# 绘制 GSEA 经典图：Top 3 激活通路 & Top 3 抑制通路 + Ridgeplot
top_pos <- gsea_hallmark_df %>% filter(NES > 0) %>% slice_head(n = 3) %>% pull(ID)
top_neg <- gsea_hallmark_df %>% filter(NES < 0) %>% slice_head(n = 3) %>% pull(ID)

pdf("results/figures/week7_gsea_hallmark_plots.pdf", width = 10, height = 7)
if (length(top_pos) > 0) {
  print(gseaplot2(gsea_hallmark, geneSetID = top_pos, title = "Top Activated Hallmarks in Tumor"))
}
if (length(top_neg) > 0) {
  print(gseaplot2(gsea_hallmark, geneSetID = top_neg, title = "Top Suppressed Hallmarks in Tumor"))
}
print(dotplot(gsea_hallmark, showCategory = 15, split = ".sign") + facet_grid(. ~ .sign) +
        ggtitle("GSEA Hallmark Enrichment (Activated vs Suppressed)"))
dev.off()

# ==============================================================================
# 4. GSVA & ssGSEA：单样本通路活性评分 (基于配对队列 VST 矩阵)
# ==============================================================================
message(">>> [4/5] Computing sample-level GSVA & ssGSEA scores (Hallmark)...")
vsd_paired <- vst(dds_paired, blind = FALSE)
vst_mat <- assay(vsd_paired)

# 把 VST 行名转成去重的 Gene Symbol（保留平均表达量最高的探针/转录本）
sym_map <- deg %>%
  filter(!is.na(gene_symbol), gene_symbol != "") %>%
  select(ensembl_version, gene_symbol) %>%
  distinct()

valid_rows <- intersect(rownames(vst_mat), sym_map$ensembl_version)
vst_sub <- vst_mat[valid_rows, ]
row_syms <- sym_map$gene_symbol[match(valid_rows, sym_map$ensembl_version)]

# 按平均表达量去重
row_means <- rowMeans(vst_sub)
ord <- order(row_means, decreasing = TRUE)
vst_sub <- vst_sub[ord, ]
row_syms <- row_syms[ord]
keep_uniq <- !duplicated(row_syms)
vst_sym_mat <- vst_sub[keep_uniq, ]
rownames(vst_sym_mat) <- row_syms[keep_uniq]

# 构建 Hallmark gene list
hallmark_list <- split(hallmark_t2g$gene_symbol, hallmark_t2g$gs_name)

# 版本兼容调用 GSVA / ssGSEA (兼容 Bioconductor >=3.18 新 API 与旧 API)
if (packageVersion("GSVA") >= "1.50.0") {
  gsva_par   <- gsvaParam(vst_sym_mat, hallmark_list, kcdf = "Gaussian")
  gsva_mat   <- gsva(gsva_par, verbose = FALSE)
  ssgsea_par <- ssgseaParam(vst_sym_mat, hallmark_list)
  ssgsea_mat <- gsva(ssgsea_par, verbose = FALSE)
} else {
  gsva_mat   <- gsva(vst_sym_mat, hallmark_list, method = "gsva", kcdf = "Gaussian", verbose = FALSE)
  ssgsea_mat <- gsva(vst_sym_mat, hallmark_list, method = "ssgsea", verbose = FALSE)
}

write.csv(gsva_mat, "results/tables/tcga_luad_paired_hallmark_gsva.csv")
write.csv(ssgsea_mat, "results/tables/tcga_luad_paired_hallmark_ssgsea.csv")

# 对 GSVA 通路活性分数做配对 limma 检验 (Tumor vs Normal)
meta_p <- as.data.frame(colData(dds_paired))
design_gsva <- model.matrix(~ donor_id + condition, data = meta_p)
fit_gsva <- eBayes(lmFit(gsva_mat, design_gsva))
gsva_diff <- topTable(fit_gsva, coef = grep("conditionTumor", colnames(design_gsva)),
                      number = Inf, sort.by = "P") %>%
  rownames_to_column("Pathway")
write_csv(gsva_diff, "results/tables/week7_gsva_pathway_limma.csv")

# 绘制 Top 25 差异 Hallmark 通路活性热图
top25_pw <- head(gsva_diff$Pathway, 25)
anno_col <- data.frame(Condition = meta_p$condition, row.names = rownames(meta_p))
# 按 Normal 在左, Tumor 在右排序更直观
col_order <- order(meta_p$condition)

pdf("results/figures/week7_gsva_hallmark_heatmap.pdf", width = 10, height = 8)
pheatmap(
  gsva_mat[top25_pw, col_order],
  annotation_col = anno_col[col_order, , drop = FALSE],
  annotation_colors = list(Condition = c(Normal = "#2b8cbe", Tumor = "#e34a33")),
  cluster_cols = FALSE,
  show_colnames = FALSE,
  scale = "row",
  main = "Top 25 Differential Hallmark Pathway Activities (GSVA, Paired LUAD)"
)
dev.off()

# ==============================================================================
# 5. 三种通路方法深度对比表：ORA vs GSEA vs GSVA
# ==============================================================================
message(">>> [5/5] Summarizing ORA vs GSEA vs GSVA comparison...")
ora_best <- ora_hallmark_all %>%
  group_by(ID) %>%
  slice_min(order_by = p.adjust, n = 1, with_ties = FALSE) %>%
  ungroup() %>%
  transmute(Pathway = ID, ORA_Best_Dir = Direction, ORA_FDR = p.adjust)

gsea_sum <- gsea_hallmark_df %>%
  transmute(
    Pathway = ID,
    GSEA_NES = NES,
    GSEA_FDR = p.adjust,
    Leading_Edge_Top5 = sapply(strsplit(core_enrichment, "/"), function(x) paste(head(x, 5), collapse = ","))
  )

gsva_sum <- gsva_diff %>%
  transmute(Pathway, GSVA_logFC = logFC, GSVA_FDR = adj.P.Val)

pathway_compare <- gsea_sum %>%
  left_join(ora_best, by = "Pathway") %>%
  left_join(gsva_sum, by = "Pathway") %>%
  arrange(GSEA_FDR)

write_csv(pathway_compare, "results/tables/week7_ora_gsea_gsva_comparison.csv")

cat("\n================ 第 7 周通路分析完成摘要 ================\n")
cat("ORA 显著 Hallmark 通路 (FDR < 0.05):", sum(ora_hallmark_all$p.adjust < 0.05), "\n")
cat("GSEA 显著 Hallmark 通路 (FDR < 0.05):", sum(gsea_hallmark_df$p.adjust < 0.05), "\n")
cat("GSVA 显著差异 Hallmark 通路 (FDR < 0.05):", sum(gsva_diff$adj.P.Val < 0.05), "\n")
cat("\n前 10 条显著通路三方法对比预览:\n")
print(as.data.frame(head(pathway_compare %>% select(-Leading_Edge_Top5), 10)), row.names = FALSE)