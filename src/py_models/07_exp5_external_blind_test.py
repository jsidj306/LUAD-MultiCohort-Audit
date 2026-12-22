#!/usr/bin/env python
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import recall_score, roc_auc_score, average_precision_score, brier_score_loss

from utils_data import compute_binary_metrics


def align_matrix_to_discovery(val_df, discovery_genes):
    """将外部队列基因对齐到 TCGA-LUAD 训练时的特征顺序（缺失基因补0）。"""
    val_t = val_df.set_index("gene_symbol").T  # samples x genes
    common = set(val_t.columns) & set(discovery_genes)
    aligned = val_t.reindex(columns=discovery_genes, fill_value=0.0)
    return aligned, len(common)


def eval_with_threshold(y_true, y_prob, thresh):
    y_pred = (y_prob >= thresh).astype(int)
    return {
        "normal_recall": float(recall_score(y_true, y_pred, pos_label=0)),
        "tumor_recall": float(recall_score(y_true, y_pred, pos_label=1)),
    }


def main():
    print(">>> [Exp 5] Zero-Shot External Validation on GSE40419 (log2 RPKM)...")
    bundle = joblib.load("data/discovery_cohorts/models/week8_locked_discovery_models.joblib")
    models = bundle["models"]
    disc_genes = bundle["gene_names"]

    val_raw = pd.read_csv("data/validation_cohorts/GSE40419/gse40419_log2rpkm_for_ml.csv.gz")
    val_meta = pd.read_csv("data/validation_cohorts/GSE40419/gse40419_metadata_for_ml.csv")

    X_val_df, n_common = align_matrix_to_discovery(val_raw, disc_genes)
    X_val_df = X_val_df.loc[val_meta["gsm_id"]]
    y_val = (val_meta["condition"] == "Tumor").astype(int).values
    X_val = X_val_df.values.astype(np.float32)

    print(f"    Discovery genes: {len(disc_genes)} | Overlap with GSE40419: {n_common} ({100*n_common/len(disc_genes):.1f}%)")
    print(f"    GSE40419 Samples: {len(y_val)} (Normal={(y_val==0).sum()}, Tumor={(y_val==1).sum()})")

    # 获取 TCGA 发现集的 Normal 比例（约 59/576 ≈ 0.102），用于 §5 分位数对齐阈值
    disc_meta = pd.read_csv("data/discovery_cohorts/tcga_luad_metadata_ml.csv")
    train_normal_prev = float((disc_meta["condition"] == "Normal").mean())

    records = []
    prob_store = {}

    for name, pipe in models.items():
        # --- A. 严格 Zero-Shot (固定阈值 0.5) ---
        probs_raw = pipe.predict_proba(X_val)[:, 1]
        prob_store[name] = probs_raw
        m_a = compute_binary_metrics(y_val, probs_raw)
        m_a.update(eval_with_threshold(y_val, probs_raw, 0.5))
        m_a.update({"model": name, "setting": "A_Strict_ZeroShot_Fixed0.5", "threshold": 0.5})
        records.append(m_a)

        # --- B. 分位数对齐阈值 (无标签测试集分位数对齐) ---
        q_thresh = float(np.quantile(probs_raw, train_normal_prev))
        m_b = compute_binary_metrics(y_val, probs_raw)
        m_b.update(eval_with_threshold(y_val, probs_raw, q_thresh))
        m_b.update({"model": name, "setting": "B_Quantile_Aligned", "threshold": q_thresh})
        records.append(m_b)

        # --- C. 队列内 Z-score 尺度重校准（消除 CPM vs RPKM 量纲偏移）---
        if "scaler" in pipe.named_steps:
            X_val_hvg = pipe.named_steps["hvg"].transform(X_val)
            mu_v = X_val_hvg.mean(axis=0, keepdims=True)
            sd_v = np.maximum(X_val_hvg.std(axis=0, keepdims=True), 1e-6)
            X_val_z = (X_val_hvg - mu_v) / sd_v
            probs_z = pipe.named_steps["clf"].predict_proba(X_val_z)[:, 1]
            m_c = compute_binary_metrics(y_val, probs_z)
            m_c.update(eval_with_threshold(y_val, probs_z, 0.5))
            m_c.update({"model": name, "setting": "C_Cohort_ZScore_Aligned", "threshold": 0.5})
            records.append(m_c)

    df_ext = pd.DataFrame(records)
    df_ext.to_csv("results/tables/week9_exp5_external_ml_metrics.csv", index=False)

    print("\n================ 对照实验 5：GSE40419 独立盲测结果 ================")
    cols_show = ["setting", "model", "roc_auc", "pr_auc", "brier", "normal_recall", "tumor_recall"]
    print(df_ext[cols_show].round(4).to_string(index=False))

    # 保存盲测概率供分析
    pd.DataFrame({**prob_store, "y_true": y_val, "gsm_id": val_meta["gsm_id"].values}).to_csv(
        "results/tables/week9_exp5_external_probs.csv", index=False
    )

    # 绘图：可视化外部队列中 Normal vs Tumor 预测概率的 Domain Shift 偏移
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4.5), sharey=True)
    for i, name in enumerate(models):
        p = prob_store[name]
        axes[i].boxplot([p[y_val == 0], p[y_val == 1]], labels=["Normal", "Tumor"], showfliers=False)
        axes[i].axhline(0.5, color="red", linestyle="--", alpha=0.6, label="Fixed 0.5")
        axes[i].set_title(f"{name}\nAUC={roc_auc_score(y_val, p):.3f}")
        if i == 0:
            axes[i].set_ylabel("Predicted P(Tumor) on GSE40419 (Zero-Shot)")
    plt.tight_layout()
    plt.savefig("results/figures/week9_exp5_external_score_shift.png", dpi=200)
    plt.close()
    print(">>> Exp 5 figure saved to results/figures/week9_exp5_external_score_shift.png")


if __name__ == "__main__":
    main()
