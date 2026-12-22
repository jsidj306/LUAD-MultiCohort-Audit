#!/usr/bin/env python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
from sklearn.calibration import calibration_curve
from utils_data import compute_binary_metrics

# 1. 合并 Nested CV 指标
m_base = pd.read_csv("results/tables/week8_nested_cv_metrics.csv")
m_gt   = pd.read_csv("results/tables/week8_gt_nested_cv_metrics.csv")
m_base = m_base[~m_base["model"].str.startswith("GeneTransformer")]
m_all  = pd.concat([m_base, m_gt], ignore_index=True)
m_all.to_csv("results/tables/week8_nested_cv_metrics.csv", index=False)
print("=== 四模型 + GeneTransformer Nested CV 汇总 ===")
print(m_all.groupby("model")[["roc_auc", "pr_auc", "brier"]].agg(["mean", "std"]).round(4))

# 2. 合并特征重要度（供 02_exp1_deg_vs_ml.py 自动纳入 GeneTransformer）
imp_base = pd.read_csv("results/tables/week8_ml_feature_importance.csv")
imp_gt   = pd.read_csv("results/tables/week8_gt_importance.csv")
for col in ["imp_GeneTransformer", "imp_GeneTransformer_attn"]:
    if col in imp_base.columns:
        imp_base = imp_base.drop(columns=[col])
imp_merged = imp_base.merge(
    imp_gt[["gene_symbol", "imp_GeneTransformer", "imp_GeneTransformer_attn"]],
    on="gene_symbol", how="left"
)
imp_merged.to_csv("results/tables/week8_ml_feature_importance.csv", index=False)

# 3. 合并 OOF 预测并更新全模型 ROC / PR / 校准曲线图
oof_base = pd.read_csv("results/tables/week8_nested_cv_oof_preds.csv")
oof_gt   = pd.read_csv("results/tables/week8_gt_oof_preds.csv")
oof_base["GeneTransformer"] = oof_gt["GeneTransformer"].values
oof_base.to_csv("results/tables/week8_nested_cv_oof_preds.csv", index=False)

y = oof_base["y_true"].values
model_cols = ["LR_L2", "LR_L1", "RandomForest", "SVM_RBF", "GeneTransformer"]
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for name in model_cols:
    probs = oof_base[name].values
    fpr, tpr, _ = roc_curve(y, probs)
    prec, rec, _ = precision_recall_curve(y, probs)
    pt, pp = calibration_curve(y, probs, n_bins=8, strategy="quantile")
    met = compute_binary_metrics(y, probs)
    axes[0].plot(fpr, tpr, label=f"{name} ({met['roc_auc']:.4f})")
    axes[1].plot(rec, prec, label=f"{name} ({met['pr_auc']:.4f})")
    axes[2].plot(pp, pt, marker="o", label=f"{name} (Brier={met['brier']:.4f})")

axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4); axes[0].set_title("OOF ROC Curve"); axes[0].legend(fontsize=8)
axes[1].set_title("OOF PR Curve"); axes[1].legend(fontsize=8)
axes[2].plot([0, 1], [0, 1], "k--"); axes[2].set_title("Calibration Curve"); axes[2].legend(fontsize=8)
plt.tight_layout()
plt.savefig("results/figures/week8_nested_cv_roc_pr_calibration.png", dpi=200)
plt.close()

# 4. 合并对照实验 2 (Leave-TSS-Out)
exp2_base = pd.read_csv("results/tables/week8_exp2_split_comparison.csv")
exp2_gt   = pd.read_csv("results/tables/week8_gt_exp2_tss.csv")
exp2_base = exp2_base[~exp2_base["model"].str.startswith("GeneTransformer")]
exp2_all  = pd.concat([exp2_base, exp2_gt], ignore_index=True)
exp2_all.to_csv("results/tables/week8_exp2_split_comparison.csv", index=False)
print("\n=== 对照实验 2 (Leave-TSS-Out 纳入 GeneTransformer) ===")
print(exp2_all[exp2_all["scheme"] == "3_Leave_TSS_Out"].groupby("model")[["roc_auc", "pr_auc", "brier"]].mean().round(4))
