#!/usr/bin/env python
import itertools
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from utils_data import load_discovery_data, HVGSelector


def get_top_k_set(scores, gene_names, k):
    idx = np.argsort(scores)[::-1][:k]
    return set(gene_names[idx])


def pairwise_jaccard(sets_list):
    vals = []
    for a, b in itertools.combinations(sets_list, 2):
        vals.append(len(a & b) / max(len(a | b), 1))
    return float(np.mean(vals)), float(np.std(vals))


def pairwise_spearman(vecs_list):
    vals = []
    for a, b in itertools.combinations(vecs_list, 2):
        r, _ = spearmanr(a, b)
        vals.append(r)
    return float(np.mean(vals)), float(np.std(vals))


def map_genes_to_hallmark(gene_set, hallmark_df):
    """统计 Top 基因集中命中的 Hallmark 通路（至少命中 >= 2 个基因），返回激活通路集合。"""
    sub = hallmark_df[hallmark_df["gene_symbol"].isin(gene_set)]
    counts = sub["gs_name"].value_counts()
    return set(counts[counts >= 2].index)


def extract_tree_shap(clf, X_eval):
    """兼容 shap >=0.45 (3D array) 与旧版 (list) 的 TreeExplainer 正类 SHAP 提取。"""
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X_eval)
    if isinstance(sv, list):
        sv_pos = sv[1]
    elif sv.ndim == 3:
        sv_pos = sv[:, :, 1]
    else:
        sv_pos = sv
    return np.mean(np.abs(sv_pos), axis=0)


def main():
    print(">>> [Exp 4] Evaluating SHAP & Explanation Stability (Cross-Fold & Cross-Seed)...")
    X_df, y, meta = load_discovery_data()
    X = X_df.values
    gene_names = X_df.columns.to_numpy()
    donors = meta["donor_id"].values
    hallmark_df = pd.read_csv("data/discovery_cohorts/msigdb_hallmark_for_py.csv")

    cv = StratifiedGroupKFold(n_splits=5)
    n_hvg = 2000

    fold_shap = {"LR_L2": [], "LR_L1": [], "RandomForest": []}
    rng = np.random.RandomState(42)

    for fold, (tr, te) in enumerate(cv.split(X, y, donors), 1):
        hvg = HVGSelector(n_hvg).fit(X[tr])
        sel_idx = hvg.selected_idx_
        X_tr_h = hvg.transform(X[tr])
        X_te_h = hvg.transform(X[te])

        scaler = StandardScaler().fit(X_tr_h)
        X_tr_s = scaler.transform(X_tr_h)
        X_te_s = scaler.transform(X_te_h)

        eval_idx = np.arange(len(X_te_s))
        if len(eval_idx) > 60:
            eval_idx = rng.choice(eval_idx, size=60, replace=False)

        # 1. LR_L2 Linear SHAP
        lr2 = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced", random_state=42).fit(X_tr_s, y[tr])
        sv_lr2 = shap.LinearExplainer(lr2, X_tr_s).shap_values(X_te_s[eval_idx])
        v2 = np.zeros(X.shape[1])
        v2[sel_idx] = np.mean(np.abs(sv_lr2), axis=0)
        fold_shap["LR_L2"].append(v2)

        # 2. LR_L1 Linear SHAP
        lr1 = LogisticRegression(
            penalty="l1", solver="liblinear", C=0.2, max_iter=2000,
            class_weight="balanced", random_state=42
        ).fit(X_tr_s, y[tr])
        sv_lr1 = shap.LinearExplainer(lr1, X_tr_s).shap_values(X_te_s[eval_idx])
        v1 = np.zeros(X.shape[1])
        v1[sel_idx] = np.mean(np.abs(sv_lr1), axis=0)
        fold_shap["LR_L1"].append(v1)

        # 3. RandomForest TreeSHAP
        rf = RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=42
        ).fit(X_tr_h, y[tr])
        sv_rf = extract_tree_shap(rf, X_te_h[eval_idx])
        vrf = np.zeros(X.shape[1])
        vrf[sel_idx] = sv_rf
        fold_shap["RandomForest"].append(vrf)
        print(f"    Computed Fold {fold}/5 SHAP for LR_L2, LR_L1, RandomForest.")

    # 4. 纳入 Colab 导回的 GeneTransformer 5 折 Grad*Input 重要度
    gt_df = pd.read_csv("results/tables/week8_gt_importance.csv").set_index("gene_symbol").loc[gene_names]
    gt_cols = [f"fold{i}_grad_imp" for i in range(1, 6)]
    if all(c in gt_df.columns for c in gt_cols):
        fold_shap["GeneTransformer"] = [gt_df[c].values for c in gt_cols]

    # 5. 计算跨折稳定性指标（基因层 Top-20 / Top-50 Jaccard + Spearman + 通路层 Jaccard）
    summary_rows = []
    for m_name, vecs in fold_shap.items():
        top20_sets = [get_top_k_set(v, gene_names, 20) for v in vecs]
        top50_sets = [get_top_k_set(v, gene_names, 50) for v in vecs]
        top100_sets = [get_top_k_set(v, gene_names, 100) for v in vecs]
        pw_sets = [map_genes_to_hallmark(s, hallmark_df) for s in top100_sets]

        j20_m, _ = pairwise_jaccard(top20_sets)
        j50_m, _ = pairwise_jaccard(top50_sets)
        jpw_m, _ = pairwise_jaccard(pw_sets)
        rho_m, _ = pairwise_spearman(vecs)

        summary_rows.append({
            "axis": "Cross-Fold (5 folds)",
            "model": m_name,
            "gene_top20_jaccard": j20_m,
            "gene_top50_jaccard": j50_m,
            "pathway_from_top100_jaccard": jpw_m,
            "rank_spearman": rho_m,
        })

    # 6. 跨随机种子稳定性 (固定 Fold 1，测试 Seeds 42, 123, 2024 对 RF 的随机波动)
    tr0, te0 = next(cv.split(X, y, donors))
    hvg0 = HVGSelector(n_hvg).fit(X[tr0])
    X_tr0, X_te0 = hvg0.transform(X[tr0]), hvg0.transform(X[te0])
    rf_seed_vecs = []
    for sd in [42, 123, 2024]:
        rf_s = RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=sd
        ).fit(X_tr0, y[tr0])
        v = np.zeros(X.shape[1])
        v[hvg0.selected_idx_] = extract_tree_shap(rf_s, X_te0[:60])
        rf_seed_vecs.append(v)

    j20_sd, _ = pairwise_jaccard([get_top_k_set(v, gene_names, 20) for v in rf_seed_vecs])
    j50_sd, _ = pairwise_jaccard([get_top_k_set(v, gene_names, 50) for v in rf_seed_vecs])
    jpw_sd, _ = pairwise_jaccard(
        [map_genes_to_hallmark(get_top_k_set(v, gene_names, 100), hallmark_df) for v in rf_seed_vecs]
    )
    rho_sd, _ = pairwise_spearman(rf_seed_vecs)
    summary_rows.append({
        "axis": "Cross-Seed (Fold1, 3 seeds)",
        "model": "RandomForest",
        "gene_top20_jaccard": j20_sd,
        "gene_top50_jaccard": j50_sd,
        "pathway_from_top100_jaccard": jpw_sd,
        "rank_spearman": rho_sd,
    })

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv("results/tables/week9_exp4_stability_summary.csv", index=False)
    print("\n================ 对照实验 4：SHAP/特征解释稳定性汇总 ================")
    print(df_sum.round(4).to_string(index=False))

    # 7. 导出各模型 5 折稳定重合的核心共识 Top-15 基因（已将 top50_sets 提到循环外）
    consensus_rows = []
    for m_name, vecs in fold_shap.items():
        mean_v = np.mean(vecs, axis=0)
        top50_sets = [get_top_k_set(v, gene_names, 50) for v in vecs]
        top_idx = np.argsort(mean_v)[::-1][:15]
        for rk, idx in enumerate(top_idx, 1):
            g_sym = gene_names[idx]
            freq = sum(1 for s in top50_sets if g_sym in s)
            consensus_rows.append({
                "model": m_name,
                "rank": rk,
                "gene_symbol": g_sym,
                "top50_fold_freq": int(freq),
                "mean_importance": float(mean_v[idx]),
            })
    pd.DataFrame(consensus_rows).to_csv("results/tables/week9_exp4_top15_consensus_genes.csv", index=False)

    # 8. 绘图：单基因 Jaccard vs 通路 Jaccard
    df_cf = df_sum[df_sum["axis"] == "Cross-Fold (5 folds)"].set_index("model")
    ax = df_cf[["gene_top20_jaccard", "gene_top50_jaccard", "pathway_from_top100_jaccard"]].plot(
        kind="bar", figsize=(9.5, 5), color=["#9ecae1", "#3182bd", "#e6550d"], edgecolor="black"
    )
    ax.set_title("Control Exp 4: Gene-Level vs Pathway-Level Explanation Stability (5-Fold)")
    ax.set_ylabel("Mean Pairwise Jaccard Similarity")
    ax.set_ylim(0, 1.05)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig("results/figures/week9_exp4_shap_stability.png", dpi=200)
    plt.close()
    print(">>> Exp 4 figure saved to results/figures/week9_exp4_shap_stability.png")


if __name__ == "__main__":
    main()
