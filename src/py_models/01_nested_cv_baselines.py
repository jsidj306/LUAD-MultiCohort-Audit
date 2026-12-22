#!/usr/bin/env python
import argparse
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_curve, precision_recall_curve
from sklearn.calibration import calibration_curve

from utils_data import load_discovery_data, HVGSelector, compute_binary_metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-transformer", action="store_true",
                        help="同时评估 GeneTransformer (CPU下默认HVG=1000)")
    parser.add_argument("--n-hvg", type=int, default=2000)
    args = parser.parse_args()

    os.makedirs("results/tables", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)
    os.makedirs("data/discovery_cohorts/models", exist_ok=True)

    print(">>> [1/4] Loading TCGA-LUAD log2(CPM+1) matrix (leak-free)...")
    X, y, meta = load_discovery_data()
    groups = meta["donor_id"].values
    gene_names = X.columns.to_numpy()

    outer_cv = StratifiedGroupKFold(n_splits=5)
    inner_cv = StratifiedGroupKFold(n_splits=3)

    # 定义基线模型与内层超参网格
    model_specs = {
        "LR_L2": (
            Pipeline([("hvg", HVGSelector(args.n_hvg)),
                      ("scaler", StandardScaler()),
                      ("clf", LogisticRegression(penalty="l2", max_iter=2000, class_weight="balanced", random_state=42))]),
            {"clf__C": [0.01, 0.1, 1.0, 10.0]}
        ),
        "LR_L1": (
            Pipeline([("hvg", HVGSelector(args.n_hvg)),
                      ("scaler", StandardScaler()),
                      ("clf", LogisticRegression(penalty="l1", solver="liblinear", max_iter=2000, class_weight="balanced", random_state=42))]),
            {"clf__C": [0.05, 0.2, 1.0, 5.0]}
        ),
        "RandomForest": (
            Pipeline([("hvg", HVGSelector(args.n_hvg)),
                      ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=2, random_state=42))]),
            {"clf__max_depth": [6, 12, None]}
        ),
        "SVM_RBF": (
            Pipeline([("hvg", HVGSelector(args.n_hvg)),
                      ("scaler", StandardScaler()),
                      ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42))]),
            {"clf__C": [0.5, 1.0, 5.0]}
        ),
    }

    if args.with_transformer:
        import sys
        sys.path.append("src/benchmark_transformer")
        from gene_transformer import GeneTransformerClassifier
        gt_hvg = min(1000, args.n_hvg)  # CPU 友好规模；若有 GPU 可设更大
        model_specs["GeneTransformer"] = (
            Pipeline([("hvg", HVGSelector(gt_hvg)),
                      ("scaler", StandardScaler()),
                      ("clf", GeneTransformerClassifier(epochs=10, batch_size=16, random_state=42))]),
            None  # Transformer 固定结构超参，不跑内层网格避免耗时过长
        )

    print(">>> [2/4] Running 5-fold Donor-Grouped Nested CV...")
    fold_records = []
    oof_preds = {name: np.zeros(len(y)) for name in model_specs}
    # 记录各模型特征重要度（映射到全基因维度，方便对照实验 1）
    feat_imp_sum = {name: np.zeros(X.shape[1]) for name in ["LR_L2", "LR_L1", "RandomForest"]}
    if args.with_transformer:
        feat_imp_sum["GeneTransformer"] = np.zeros(X.shape[1])

    X_arr = X.values
    for fold_idx, (tr_idx, te_idx) in enumerate(outer_cv.split(X_arr, y, groups), start=1):
        X_tr, y_tr, g_tr = X_arr[tr_idx], y[tr_idx], groups[tr_idx]
        X_te, y_te = X_arr[te_idx], y[te_idx]
        # 严格检查供体无交叉
        assert len(set(g_tr) & set(groups[te_idx])) == 0, "Donor leakage detected!"

        for name, (pipe, param_grid) in model_specs.items():
            if param_grid is not None:
                gs = GridSearchCV(pipe, param_grid, cv=inner_cv, scoring="average_precision", n_jobs=2)
                gs.fit(X_tr, y_tr, groups=g_tr)
                best_est = gs.best_estimator_
            else:
                best_est = pipe.fit(X_tr, y_tr)

            probs = best_est.predict_proba(X_te)[:, 1]
            oof_preds[name][te_idx] = probs
            m = compute_binary_metrics(y_te, probs)
            m.update({"model": name, "fold": fold_idx, "n_test": len(y_te), "n_normal_test": int((y_te == 0).sum())})
            fold_records.append(m)

            # 提取该折在原始全基因坐标下的重要度
            sel_idx = best_est.named_steps["hvg"].selected_idx_
            clf = best_est.named_steps["clf"]
            if name in ["LR_L2", "LR_L1"]:
                feat_imp_sum[name][sel_idx] += np.abs(clf.coef_[0]) / 5.0
            elif name == "RandomForest":
                feat_imp_sum[name][sel_idx] += clf.feature_importances_ / 5.0
            elif name == "GeneTransformer":
                X_te_hvg = best_est.named_steps["scaler"].transform(best_est.named_steps["hvg"].transform(X_te))
                feat_imp_sum[name][sel_idx] += clf.get_input_gradient_importance(X_te_hvg) / 5.0

        print(f"    Fold {fold_idx}/5 finished.")

    df_metrics = pd.DataFrame(fold_records)
    df_metrics.to_csv("results/tables/week8_nested_cv_metrics.csv", index=False)

    summary = df_metrics.groupby("model")[["roc_auc", "pr_auc", "brier"]].agg(["mean", "std"])
    print("\n================ 第 8 周 Nested CV 性能与校准汇总 ================")
    print(summary.round(4))

    # 保存汇总特征重要度
    df_imp = pd.DataFrame({"gene_symbol": gene_names})
    for k, v in feat_imp_sum.items():
        df_imp[f"imp_{k}"] = v
    df_imp.to_csv("results/tables/week8_ml_feature_importance.csv", index=False)

    # 保存 OOF 预测结果
    df_oof = pd.DataFrame(oof_preds, index=X.index)
    df_oof["y_true"] = y
    df_oof["donor_id"] = groups
    df_oof["tss"] = meta["tss"].values
    df_oof.to_csv("results/tables/week8_nested_cv_oof_preds.csv")

    print(">>> [3/4] Plotting ROC, PR & Calibration curves...")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for name in model_specs:
        probs = oof_preds[name]
        fpr, tpr, _ = roc_curve(y, probs)
        prec, rec, _ = precision_recall_curve(y, probs)
        prob_true, prob_pred = calibration_curve(y, probs, n_bins=8, strategy="quantile")
        m_all = compute_binary_metrics(y, probs)

        axes[0].plot(fpr, tpr, label=f"{name} (AUC={m_all['roc_auc']:.4f})")
        axes[1].plot(rec, prec, label=f"{name} (PR={m_all['pr_auc']:.4f})")
        axes[2].plot(prob_pred, prob_true, marker="o", label=f"{name} (Brier={m_all['brier']:.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("OOF ROC Curve (Donor-Grouped Nested CV)")
    axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8)

    axes[1].set_title("OOF Precision-Recall Curve")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)

    axes[2].plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    axes[2].set_title("Probability Calibration Curve")
    axes[2].set_xlabel("Mean Predicted Probability"); axes[2].set_ylabel("Fraction of Positives")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("results/figures/week8_nested_cv_roc_pr_calibration.png", dpi=200)
    plt.close()

    print(">>> [4/4] Fitting locked discovery models on full TCGA-LUAD for Week 9 validation...")
    locked_models = {}
    for name, (pipe, param_grid) in model_specs.items():
        if param_grid is not None:
            gs = GridSearchCV(pipe, param_grid, cv=inner_cv, scoring="average_precision", n_jobs=2)
            gs.fit(X_arr, y, groups=groups)
            locked_models[name] = gs.best_estimator_
        else:
            locked_models[name] = pipe.fit(X_arr, y)
    joblib.dump({"models": locked_models, "gene_names": gene_names},
                "data/discovery_cohorts/models/week8_locked_discovery_models.joblib")
    print(">>> Done! Saved locked models and figures.")

if __name__ == "__main__":
    main()
