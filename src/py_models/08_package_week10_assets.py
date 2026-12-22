#!/usr/bin/env python
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def main():
    os.makedirs("assets_for_next_levels", exist_ok=True)
    os.makedirs("results/tables", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)

    print(">>> [1/3] Integrating all 5 models (incl. Colab GeneTransformer) for Exp 5 summary...")
    df_ext = pd.read_csv("results/tables/week9_exp5_external_ml_metrics.csv")

    # 纳入你在 Colab 上刚跑出的 GeneTransformer 外部盲测结果
    gt_ext_rows = [
        {"roc_auc": 0.9890, "pr_auc": 0.9924, "brier": 0.4525, "normal_recall": 0.0000,
         "tumor_recall": 1.0000, "model": "GeneTransformer_HVG2000",
         "setting": "A_Strict_ZeroShot_Fixed0.5", "threshold": 0.5},
        {"roc_auc": 0.9890, "pr_auc": 0.9924, "brier": 0.4525, "normal_recall": 0.2208,
         "tumor_recall": 1.0000, "model": "GeneTransformer_HVG2000",
         "setting": "B_Quantile_Aligned", "threshold": np.nan},
        {"roc_auc": 0.9601, "pr_auc": 0.9456, "brier": 0.4007, "normal_recall": 0.1039,
         "tumor_recall": 1.0000, "model": "GeneTransformer_HVG2000",
         "setting": "C_Cohort_ZScore_Aligned", "threshold": 0.5},
    ]
    df_ext = df_ext[~df_ext["model"].str.startswith("GeneTransformer")]
    df_ext_all = pd.concat([df_ext, pd.DataFrame(gt_ext_rows)], ignore_index=True)
    df_ext_all.to_csv("results/tables/week10_final_exp5_all5models.csv", index=False)

    # 绘制全项目核心对比总图：内部 Nested CV vs 外部独立队列 (ROC-AUC vs Brier Score)
    df_int = pd.read_csv("results/tables/week8_nested_cv_metrics.csv")
    int_mean = df_int.groupby("model")[["roc_auc", "brier"]].mean()
    ext_a = df_ext_all[df_ext_all["setting"] == "A_Strict_ZeroShot_Fixed0.5"].set_index("model")

    order = ["LR_L2", "LR_L1", "RandomForest", "SVM_RBF", "GeneTransformer_HVG2000"]
    labels = ["LR (L2)", "LR (L1)", "Random Forest", "SVM (RBF)", "GeneTransformer"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(order))
    w = 0.35

    axes[0].bar(x - w/2, [int_mean.loc[m, "roc_auc"] for m in order], w, label="Discovery (TCGA Nested CV)", color="#2b8cbe", edgecolor="black")
    axes[0].bar(x + w/2, [ext_a.loc[m, "roc_auc"] for m in order], w, label="External (GSE40419 Zero-Shot)", color="#feb24c", edgecolor="black")
    axes[0].set_ylim(0.90, 1.01)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=15, ha="right")
    axes[0].set_ylabel("ROC-AUC"); axes[0].set_title("Discrimination Transfers Across Cohorts")
    axes[0].legend()

    axes[1].bar(x - w/2, [int_mean.loc[m, "brier"] for m in order], w, label="Discovery (TCGA Nested CV)", color="#2b8cbe", edgecolor="black")
    axes[1].bar(x + w/2, [ext_a.loc[m, "brier"] for m in order], w, label="External (GSE40419 Zero-Shot)", color="#e34a33", edgecolor="black")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, rotation=15, ha="right")
    axes[1].set_ylabel("Brier Score (Lower = Better Calibrated)")
    axes[1].set_title("Calibration Breakdown Under CPM -> RPKM Shift")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("results/figures/week10_summary_dashboard.png", dpi=200)
    plt.close()

    print(">>> [2/3] Packaging candidate_genes.csv & candidate_pathways.csv for Level 3+...")
    tcga_deg = pd.read_csv("results/tables/tcga_luad_deg_complete.csv")
    val_deg  = pd.read_csv("results/tables/week9_gse40419_limma_deg.csv")
    ml_imp   = pd.read_csv("results/tables/week8_ml_feature_importance.csv")

    tcga_clean = (tcga_deg[tcga_deg["consensus_3methods"] == True]
                  .dropna(subset=["gene_symbol"])
                  .sort_values("padj_BH")
                  .drop_duplicates("gene_symbol"))

    cand_genes = (tcga_clean.merge(val_deg, on="gene_symbol", how="inner")
                            .merge(ml_imp, on="gene_symbol", how="left"))
    cand_genes = cand_genes[
        (cand_genes["val_FDR"] < 0.05) &
        (np.sign(cand_genes["log2FC_shrunk"]) == np.sign(cand_genes["val_log2FC"]))
    ].copy()
    cand_genes["abs_mean_lfc"] = (cand_genes["log2FC_shrunk"].abs() + cand_genes["val_log2FC"].abs()) / 2.0
    cand_genes = cand_genes.sort_values("padj_BH")

    keep_cols = [
        "gene_symbol", "ensembl_id", "gene_type", "direction",
        "log2FC_shrunk", "ci95_low", "ci95_high", "padj_BH",
        "val_log2FC", "val_FDR", "prior_tag",
        "imp_LR_L1", "imp_LR_L2", "imp_RandomForest", "imp_GeneTransformer"
    ]
    cand_genes[[c for c in keep_cols if c in cand_genes.columns]].to_csv(
        "assets_for_next_levels/candidate_genes.csv", index=False
    )
    print(f"    Saved {len(cand_genes)} cross-cohort validated consensus genes -> assets_for_next_levels/candidate_genes.csv")

    # 打包候选通路与 leading-edge genes
    gsea_tcga = pd.read_csv("results/tables/week7_gsea_hallmark.csv")
    gsea_rep  = pd.read_csv("results/tables/week9_gsea_replication.csv")
    cand_pw = gsea_rep.merge(gsea_tcga[["ID", "setSize", "leading_edge", "core_enrichment"]],
                             left_on="Pathway", right_on="ID", how="left").drop(columns=["ID"])
    cand_pw = cand_pw[(cand_pw["tcga_FDR"] < 0.05) & (cand_pw["val_FDR"] < 0.05) & (cand_pw["same_dir"])]
    cand_pw = cand_pw.sort_values("tcga_FDR")
    cand_pw.to_csv("assets_for_next_levels/candidate_pathways.csv", index=False)
    print(f"    Saved {len(cand_pw)} replicated Hallmark pathways -> assets_for_next_levels/candidate_pathways.csv")

    print(">>> [3/3] Writing validation_cohort_list.md & open_biological_questions.md...")
    with open("assets_for_next_levels/validation_cohort_list.md", "w", encoding="utf-8") as f:
        f.write("""# Audited Cohorts for Cross-Level Reuse (Level 3, 5, 6, 7)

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
""")

    with open("assets_for_next_levels/open_biological_questions.md", "w", encoding="utf-8") as f:
        f.write("""# Open Biological Questions Handed Off to Level 3 (scRNA-seq)

1. **Stromal Dilution vs. Active Tumor-ECM Remodeling (`COL11A1` vs `DCN`/`DPT`)**
   - *Observation in Level 2:* In paired TCGA-LUAD and GSE40419, `COL11A1` is massively upregulated (`log2FC = +6.08` TCGA / `+1.83` GSE40419), whereas canonical stromal/ECM genes prioritized by `GeneTransformer` (`DCN`, `DPT`, `LPL`, `ABCA8`, `PDK4`) are strongly downregulated (`log2FC = -1.19` to `-3.41`).
   - *Hypothesis for Level 3 scRNA-seq:* Bulk RNA-seq mixes cellular proportions with per-cell expression. `COL11A1` likely marks an expanding tumor-specific myofibroblast/myCAF population, whereas `DCN`/`DPT` drop due to relative dilution of normal resident alveolar fibroblasts and adipocytes.

2. **Collinearity Driven by Cell-Type Composition (`SLC6A4`, `AGER`, `RTKN2`)**
   - *Observation in Level 2:* Top bulk DEGs show `|r| = 0.722` pairwise correlation (`SLC6A4` `-7.79`, `AGER` `-6.62`). L1 Logistic Regression eliminates `SLC6A4` and `AGER` (rank 13,101) while retaining single proxies.
   - *Hypothesis for Level 3 scRNA-seq:* Are these strong negative bulk markers co-expressed primarily in normal alveolar type I (AT1, `AGER`) and pulmonary capillary endothelial cells (`SLC6A4`, `RTKN2`), meaning bulk classifiers are partly detecting loss of normal alveolar architecture?

3. **Intra-Tumoral Heterogeneity of Proliferation & DNA Repair (`E2F_TARGETS`, `MYC_TARGETS`, `DNA_REPAIR`)**
   - *Observation in Level 2:* `MYC_TARGETS_V1/V2` and `DNA_REPAIR` fail ORA (`FDR = 0.41 / 1.00`) yet are highly significant in GSEA/GSVA (`FDR ~ 1e-10`) and replicate across cohorts (`r = 0.885`).
   - *Hypothesis for Level 3 scRNA-seq:* Do malignant epithelial subpopulations split into distinct cycling (`E2F/G2M`-high) vs. quiescent/invasive (`EMT/ECM`-high) states that bulk averaging obscures?
""")

if __name__ == "__main__":
    main()
