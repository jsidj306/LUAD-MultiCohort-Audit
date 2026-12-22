#!/usr/bin/env python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from utils_data import load_discovery_data, compute_binary_metrics

def run_leakage_pair(X, y, groups, k_feat, scenario_name):
    cv = StratifiedGroupKFold(n_splits=5)
    records = []

    models = {
        "LR_L2": LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=42),
        "SVM_RBF": SVC(kernel="rbf", C=1.0, probability=True, class_weight="balanced", random_state=42),
    }

    # --- 1. 正确做法：每一折训练集内部独立标准化 + SelectKBest(f_classif) ---
    for fold, (tr, te) in enumerate(cv.split(X, y, groups), 1):
        for m_name, clf in models.items():
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("sel", SelectKBest(f_classif, k=k_feat)),
                ("clf", clf)
            ])
            pipe.fit(X[tr], y[tr])
            probs = pipe.predict_proba(X[te])[:, 1]
            m = compute_binary_metrics(y[te], probs)
            m.update({"scenario": scenario_name, "strategy": "LeakFree_InFold", "model": m_name, "fold": fold})
            records.append(m)

    # --- 2. 错误做法（泄漏）：在划分前用全量数据做 SelectKBest(f_classif) + 标准化 ---
    X_scaled_all = StandardScaler().fit_transform(X)
    selector_all = SelectKBest(f_classif, k=k_feat).fit(X_scaled_all, y)
    X_leaked = selector_all.transform(X_scaled_all)

    for fold, (tr, te) in enumerate(cv.split(X_leaked, y, groups), 1):
        for m_name, clf in models.items():
            clf.fit(X_leaked[tr], y[tr])
            probs = clf.predict_proba(X_leaked[te])[:, 1]
            m = compute_binary_metrics(y[te], probs)
            m.update({"scenario": scenario_name, "strategy": "Leaky_FullData_PreSelect", "model": m_name, "fold": fold})
            records.append(m)

    return records

def main():
    print(">>> [Exp 3] Quantifying Data Leakage (In-Fold vs Full-Data Feature Selection)...")
    X_df, y, meta = load_discovery_data()
    X = X_df.values
    groups = meta["donor_id"].values
    rng = np.random.RandomState(42)

    all_recs = []

    # 场景 A: 全量 TCGA-LUAD Tumor vs Normal (Top-20 特征)
    all_recs.extend(run_leakage_pair(X, y, groups, k_feat=20, scenario_name="A_Full_Tumor_vs_Normal(K=20)"))

    # 场景 B: 模拟小样本队列 (20 Normal + 40 Tumor, Top-30 特征)
    norm_idx = np.where(y == 0)[0]
    tum_idx  = np.where(y == 1)[0]
    sub_idx = np.concatenate([
        rng.choice(norm_idx, size=20, replace=False),
        rng.choice(tum_idx, size=40, replace=False)
    ])
    all_recs.extend(run_leakage_pair(X[sub_idx], y[sub_idx], groups[sub_idx],
                                     k_feat=30, scenario_name="B_SmallCohort_n60(K=30)"))

    # 场景 C: 零信号置换控制（对小样本或全量随机打乱标签，真实应为 AUC=0.50）
    # 取 100 个均衡样本并完全随机置换标签，展示纯噪声如何被预筛选炒出假高分
    bal_idx = np.concatenate([
        rng.choice(norm_idx, size=50, replace=False),
        rng.choice(tum_idx, size=50, replace=False)
    ])
    y_perm = rng.permutation(y[bal_idx])
    all_recs.extend(run_leakage_pair(X[bal_idx], y_perm, groups[bal_idx],
                                     k_feat=50, scenario_name="C_Null_PermutedLabels(K=50)"))

    df = pd.DataFrame(all_recs)
    df.to_csv("results/tables/week8_exp3_leakage_quantification.csv", index=False)

    summary = df.groupby(["scenario", "model", "strategy"])[["roc_auc", "pr_auc", "brier"]].mean().round(4)
    print("\n================ 对照实验 3：特征选择数据泄漏量化表 ================")
    print(summary)

    # 绘制直观对比柱状图
    piv = df.groupby(["scenario", "strategy"])["roc_auc"].mean().unstack()
    ax = piv[["LeakFree_InFold", "Leaky_FullData_PreSelect"]].plot(
        kind="bar", figsize=(10, 5), color=["#2b8cbe", "#e34a33"], edgecolor="black"
    )
    ax.axhline(0.5, color="grey", linestyle="--", label="Random Chance (0.5)")
    ax.set_title("Data Leakage Illusion: In-Fold vs Full-Data Feature Pre-Selection")
    ax.set_ylabel("Mean 5-Fold ROC-AUC")
    ax.set_ylim(0.3, 1.05)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig("results/figures/week8_exp3_leakage_trap.png", dpi=200)
    plt.close()
    print(">>> Exp 3 figure saved to results/figures/week8_exp3_leakage_trap.png")

if __name__ == "__main__":
    main()
