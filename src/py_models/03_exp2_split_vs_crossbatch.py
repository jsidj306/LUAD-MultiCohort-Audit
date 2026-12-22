#!/usr/bin/env python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from utils_data import load_discovery_data, HVGSelector, compute_binary_metrics

def eval_scheme(name, splitter, X, y, groups, models):
    records = []
    normal_probs_all = {m: [] for m in models}
    for fold, (tr, te) in enumerate(splitter.split(X, y, groups), 1):
        if len(np.unique(y[te])) < 2:
            continue
        for m_name, pipe in models.items():
            pipe.fit(X[tr], y[tr])
            probs = pipe.predict_proba(X[te])[:, 1]
            metrics = compute_binary_metrics(y[te], probs)
            metrics.update({"scheme": name, "model": m_name, "fold": fold})
            records.append(metrics)
            normal_probs_all[m_name].extend(probs[y[te] == 0])
    return records, normal_probs_all

def main():
    print(">>> [Exp 2] Random Split vs Donor-Grouped vs Leave-TSS-Out (Cross-Batch)...")
    X_df, y, meta = load_discovery_data()
    X = X_df.values
    donors = meta["donor_id"].values
    tss = meta["tss"].values

    # 为保证 Leave-TSS-Out 每个测试折都有足够 Normal 与 Tumor 计算 AUC，
    # 找出同时含 >=3 Normal 和 >=3 Tumor 的主要 TSS，把这些独立 TSS 划进测试折，
    # 而把"只有Tumor的TSS"全放在训练集，保证任何测试中心都绝对没在训练时出现过！
    tss_counts = meta.groupby("tss")["condition"].value_counts().unstack(fill_value=0)
    valid_tss = tss_counts[(tss_counts.get("Normal", 0) >= 3) & (tss_counts.get("Tumor", 0) >= 3)].index.tolist()
    print(f"    Found {len(valid_tss)} TSS centers with >=3 Normal & >=3 Tumor for strict Cross-TSS testing.")

    models = {
        "LR_L2": Pipeline([("hvg", HVGSelector(2000)), ("scaler", StandardScaler()),
                           ("clf", LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced", random_state=42))]),
        "RandomForest": Pipeline([("hvg", HVGSelector(2000)),
                                  ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42))]),
        "SVM_RBF": Pipeline([("hvg", HVGSelector(2000)), ("scaler", StandardScaler()),
                             ("clf", SVC(kernel="rbf", C=1.0, probability=True, class_weight="balanced", random_state=42))]),
    }

    all_recs = []
    normal_shift = {}

    # 1. Naive Random KFold (有配对患者泄漏 & 批次混合)
    r1, np1 = eval_scheme("1_Random_KFold", StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                          X, y, None, models)
    all_recs.extend(r1)
    normal_shift["1_Random_KFold"] = np1

    # 2. Donor-Grouped KFold (消除患者泄漏，批次仍混合)
    r2, np2 = eval_scheme("2_Donor_Grouped", StratifiedGroupKFold(n_splits=5),
                          X, y, donors, models)
    all_recs.extend(r2)
    normal_shift["2_Donor_Grouped"] = np2

    # 3. Strict Leave-TSS-Out (测试折为完全未见过的新TSS中心，且强制隔离同donor)
    # 若某位病人只在某TSS采样，TSS本身自然隔离donor；逐一留出每个 valid_tss 作为测试集
    r3 = []
    np3 = {m: [] for m in models}
    for test_center in valid_tss:
        te_mask = (tss == test_center)
        # 保险起见，训练集中也剔除测试中心出现过的 donor（虽然TCGA一病人通常只在一个TSS）
        test_donors = set(donors[te_mask])
        tr_mask = (~te_mask) & (~np.isin(donors, list(test_donors)))
        for m_name, pipe in models.items():
            pipe.fit(X[tr_mask], y[tr_mask])
            probs = pipe.predict_proba(X[te_mask])[:, 1]
            metrics = compute_binary_metrics(y[te_mask], probs)
            metrics.update({"scheme": "3_Leave_TSS_Out", "model": m_name, "fold": test_center})
            r3.append(metrics)
            np3[m_name].extend(probs[y[te_mask] == 0])
    all_recs.extend(r3)
    normal_shift["3_Leave_TSS_Out"] = np3

    df_res = pd.DataFrame(all_recs)
    df_res.to_csv("results/tables/week8_exp2_split_comparison.csv", index=False)

    print("\n================ 对照实验 2：划分方式 vs 跨批次泛化 ================")
    print(df_res.groupby(["scheme", "model"])[["roc_auc", "pr_auc", "brier"]].mean().round(4))

    # 绘图：对比不同划分策略下 Normal 样本预测概率分布的漂移（检验校准崩溃）
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for idx, m_name in enumerate(models):
        data_box = [normal_shift[s][m_name] for s in ["1_Random_KFold", "2_Donor_Grouped", "3_Leave_TSS_Out"]]
        axes[idx].boxplot(data_box, labels=["Random", "DonorGrp", "LeaveTSS"], showfliers=False)
        axes[idx].set_title(f"{m_name}: Predicted P(Tumor) on Normal Samples")
        axes[idx].set_ylabel("Predicted Prob(Tumor) [Ideal -> 0]")
        axes[idx].axhline(0.5, color="red", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("results/figures/week8_exp2_batch_shift.png", dpi=200)
    plt.close()
    print(">>> Exp 2 figure saved to results/figures/week8_exp2_batch_shift.png")

if __name__ == "__main__":
    main()
