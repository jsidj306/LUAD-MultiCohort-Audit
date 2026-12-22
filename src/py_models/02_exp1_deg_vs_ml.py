#!/usr/bin/env python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from utils_data import load_discovery_data

def main():
    print(">>> [Exp 1] Comparing Week 7 DESeq2 DEGs vs Week 8 ML & GeneTransformer Features...")
    deg = pd.read_csv("results/tables/tcga_luad_deg_complete.csv")
    imp = pd.read_csv("results/tables/week8_ml_feature_importance.csv")
    X, _, _ = load_discovery_data()

    deg_clean = (deg.dropna(subset=["gene_symbol", "wald_stat"])
                    .sort_values("padj_BH")
                    .drop_duplicates("gene_symbol"))
    merged = pd.merge(imp, deg_clean, on="gene_symbol", how="inner")
    merged["abs_wald"] = merged["wald_stat"].abs()

    has_gt = "imp_GeneTransformer" in merged.columns

    # 1. Top-N 重合率 (N = 50, 100, 200)
    top_deg = merged.sort_values("padj_BH")["gene_symbol"].tolist()
    top_l1  = merged.sort_values("imp_LR_L1", ascending=False)["gene_symbol"].tolist()
    top_l2  = merged.sort_values("imp_LR_L2", ascending=False)["gene_symbol"].tolist()
    top_rf  = merged.sort_values("imp_RandomForest", ascending=False)["gene_symbol"].tolist()
    top_gt  = merged.sort_values("imp_GeneTransformer", ascending=False)["gene_symbol"].tolist() if has_gt else []

    overlap_rows = []
    for n in [50, 100, 200]:
        row = {
            "Top_N": n,
            "DEG_vs_LR_L2": len(set(top_deg[:n]) & set(top_l2[:n])),
            "DEG_vs_LR_L1": len(set(top_deg[:n]) & set(top_l1[:n])),
            "DEG_vs_RF": len(set(top_deg[:n]) & set(top_rf[:n])),
            "LR_L2_vs_RF": len(set(top_l2[:n]) & set(top_rf[:n])),
        }
        if has_gt:
            row["DEG_vs_GeneTransformer"] = len(set(top_deg[:n]) & set(top_gt[:n]))
            row["RF_vs_GeneTransformer"] = len(set(top_rf[:n]) & set(top_gt[:n]))
        overlap_rows.append(row)

    df_ov = pd.DataFrame(overlap_rows)
    df_ov.to_csv("results/tables/week8_exp1_feature_overlap.csv", index=False)
    print("\n--- Top-N 特征重合数统计 ---")
    print(df_ov.to_string(index=False))

    # 2. 共线性诊断：DESeq2 最显著前 15 个 DEG 在各模型中的排名
    top15 = merged.sort_values("padj_BH").head(15).copy()
    imp_cols = ["imp_LR_L1", "imp_LR_L2", "imp_RandomForest"] + (["imp_GeneTransformer"] if has_gt else [])
    for col in imp_cols:
        ranks = merged[col].rank(ascending=False)
        top15[f"rank_{col.replace('imp_','')}"] = ranks.loc[top15.index].astype(int)

    corr_mat = X[top15["gene_symbol"].tolist()].corr().values
    mean_corr = (np.abs(corr_mat).sum() - len(corr_mat)) / (len(corr_mat)**2 - len(corr_mat))
    print(f"\n--- Top 15 最显著 DEG 的平均基因间绝对相关系数 |r| = {mean_corr:.3f} (高度共线性！) ---")
    show_cols = ["gene_symbol", "log2FC_shrunk", "padj_BH", "rank_LR_L1", "rank_LR_L2", "rank_RandomForest"]
    if has_gt:
        show_cols.append("rank_GeneTransformer")
    print(top15[show_cols].to_string(index=False))
    top15.to_csv("results/tables/week8_exp1_top15_deg_ml_ranks.csv", index=False)

    # 3. 绘图对比
    n_plots = 3 if has_gt else 2
    fig, axes = plt.subplots(1, n_plots, figsize=(5.5 * n_plots, 4.8))
    pairs = [("imp_LR_L2", "LR(L2) |coef|", "#2b8cbe"),
             ("imp_RandomForest", "RandomForest Gini", "#e34a33")]
    if has_gt:
        pairs.append(("imp_GeneTransformer", "GeneTransformer Grad*Input", "#8856a7"))

    for i, (col, ylabel, color) in enumerate(pairs):
        r, _ = spearmanr(merged["abs_wald"], merged[col])
        axes[i].scatter(merged["abs_wald"], merged[col], alpha=0.25, s=10, color=color)
        axes[i].set_title(f"DESeq2 |Wald| vs {ylabel}\n(Spearman r = {r:.3f})")
        axes[i].set_xlabel("DESeq2 |Wald Statistic| (Univariate)")
        axes[i].set_ylabel(ylabel)

    plt.tight_layout()
    plt.savefig("results/figures/week8_exp1_deg_vs_ml.png", dpi=200)
    plt.close()
    print(">>> Exp 1 saved to results/figures/week8_exp1_deg_vs_ml.png")

if __name__ == "__main__":
    main()
