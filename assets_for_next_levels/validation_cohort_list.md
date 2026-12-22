# Audited Cohorts for Cross-Level Reuse (Level 3, 5, 6, 7)

## 1. Discovery Cohort: TCGA-LUAD
- **Data Type:** Bulk RNA-seq (`STAR - Counts`, raw integer counts)
- **Sample Size:** 576 deduplicated samples (59 Normal, 517 Primary Tumor); includes **58 paired Tumor-Normal donors**.
- **Confounding Audit:** Across multiple Tissue Source Sites (TSS), only 6 centers submitted >=3 Normal & >=3 Tumor samples; majority of TSS only submitted Tumors (`Chi-square p < 1e-10`). Paired donor design (`~ donor_id + condition`) is strongly recommended for statistical discovery.
- **Class Prior:** 10.2% Normal / 89.8% Tumor.

## 2. Independent External Cohort: GSE40419 (Korean LUAD, Seo et al.)
- **Data Type:** Bulk RNA-seq (`RPKM`, continuous length-normalized expression — **do NOT feed to DESeq2/edgeR**; use `limma-trend` on `log2(RPKM+1)`).
- **Sample Size:** 164 samples (77 Normal, 87 Tumor).
- **Gene Overlap with TCGA:** 14,146 / 15,913 matched genes depending on filtering.
- **Class Prior Shift Warning:** 47.0% Normal vs. TCGA's 10.2% Normal (breaks prevalence-based quantile alignment thresholds!).
