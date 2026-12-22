suppressPackageStartupMessages({
  library(SummarizedExperiment)
  library(tidyverse)
})

se <- readRDS("data/discovery_cohorts/tcga_luad_se_clean.rds")
counts_mat <- assay(se, "counts")
meta <- as.data.frame(colData(se))
row_df <- as.data.frame(rowData(se))

keep <- rowSums(counts_mat >= 10) >= 20
counts_sub <- counts_mat[keep, ]
syms <- as.character(row_df$gene_name[keep])

valid <- !is.na(syms) & syms != ""
counts_sub <- counts_sub[valid, ]
syms <- syms[valid]

ord <- order(rowSums(counts_sub), decreasing = TRUE)
counts_sub <- counts_sub[ord, ]
syms <- syms[ord]
uniq_idx <- !duplicated(syms)

counts_export <- as.data.frame(counts_sub[uniq_idx, ])
counts_export <- tibble::rownames_to_column(counts_export, "gene_symbol")
counts_export$gene_symbol <- syms[uniq_idx]

meta_export <- meta %>%
  select(any_of(c("barcode", "donor_id", "condition", "tss", "plate", "ajcc_pathologic_stage")))

write_csv(counts_export, "data/discovery_cohorts/tcga_luad_counts_ml.csv.gz")
write_csv(meta_export, "data/discovery_cohorts/tcga_luad_metadata_ml.csv")

cat(sprintf(">>> Exported %d unique genes x %d samples for Python ML!\n",
            nrow(counts_export), ncol(counts_export) - 1))
