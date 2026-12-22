#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  library(GEOquery)
  library(tidyverse)
})

dir.create("data/validation_cohorts/GSE40419", recursive = TRUE, showWarnings = FALSE)
options(timeout = 600)

message(">>> [1/3] Fetching GSE40419 metadata via GEOquery...")
gse <- getGEO("GSE40419", GSEMatrix = TRUE, getGPL = FALSE)
pheno <- pData(gse[[1]])

# 解析临床表型（判断 Tumor vs Normal 与配对情况）
pheno_clean <- pheno %>%
  rownames_to_column("gsm_id") %>%
  select(gsm_id, title, source_name_ch1, starts_with("characteristics_ch1")) %>%
  mutate(
    condition = case_when(
      str_detect(tolower(paste(title, source_name_ch1)), "normal|non-tumor|adjacent") ~ "Normal",
      str_detect(tolower(paste(title, source_name_ch1)), "tumor|cancer|adenocarcinoma|luad") ~ "Tumor",
      TRUE ~ "Check_Manually"
    )
  )

cat("\n================ 独立验证队列 GSE40419 审计 ================\n")
cat("样本总数:", nrow(pheno_clean), "\n")
print(table(pheno_clean$condition))
cat("\n前 5 行样本标题预览 (确认标签解析准确):\n")
print(head(pheno_clean[, c("gsm_id", "title", "source_name_ch1", "condition")], 5))

write_csv(pheno_clean, "data/validation_cohorts/GSE40419/GSE40419_metadata_audit.csv")

# 下载 NCBI 官方生成的 RNA-seq 整数 raw counts（若存在）
message("\n>>> [2/3] Checking NCBI generated raw counts for GSE40419...")
ncbi_url <- "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE40nnn/GSE40419/suppl/GSE40419_raw_counts_GRCh38.p13_NCBI.tsv.gz"
dest_file <- "data/validation_cohorts/GSE40419/GSE40419_raw_counts_GRCh38.p13_NCBI.tsv.gz"

dl_status <- tryCatch({
  download.file(ncbi_url, destfile = dest_file, mode = "wb", quiet = FALSE)
  TRUE
}, error = function(e) {
  message("    NCBI auto-counts not found at standard URL. Fetching supplementary file list instead...")
  FALSE
})

if (!dl_status || !file.exists(dest_file)) {
  supp_info <- getGEOSuppFiles("GSE40419", makeDirectory = FALSE,
                               baseDir = "data/validation_cohorts/GSE40419",
                               fetch_files = TRUE)
  message("    Downloaded original GEO supplementary files to data/validation_cohorts/GSE40419/")
} else {
  # 仅读取前 5 行前 5 列核查是否是整数 counts，绝不偷看分布或做统计！
  peek <- read.delim(gzfile(dest_file), nrows = 5)[, 1:5]
  cat("\n>>> [3/3] 仅抽查前 5x5 核对数据类型（确认是整数 counts）:\n")
  print(peek)
}

cat("\n>>> [LOCKED] GSE40419 已审计完毕并封存，第 9 周之前请勿对其做任何统计或过滤！\n")