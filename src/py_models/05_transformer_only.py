#!/usr/bin/env python
import numpy as np
import pandas as pd
import torch
import sys

torch.set_num_threads(1)

sys.path.append("src/py_models")
sys.path.append("src/benchmark_transformer")

from utils_data import load_discovery_data, HVGSelector, compute_binary_metrics
from gene_transformer import GeneTransformerClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

print(">>> [Transformer only] Loading data...")
X, y, meta = load_discovery_data()
groups = meta["donor_id"].values
X_arr = X.values
gene_names = X.columns.to_numpy()
gt_hvg = 256

outer = StratifiedGroupKFold(n_splits=5)
oof = np.zeros(len(y))
imp_sum = np.zeros(X.shape[1])
records = []

for fold, (tr, te) in enumerate(outer.split(X_arr, y, groups), 1):
    pipe = Pipeline([
        ("hvg", HVGSelector(gt_hvg)),
        ("scaler", StandardScaler()),
        ("clf", GeneTransformerClassifier(epochs=5, batch_size=16, random_state=42)),
    ])
    pipe.fit(X_arr[tr], y[tr])
    probs = pipe.predict_proba(X_arr[te])[:, 1]
    oof[te] = probs
    m = compute_binary_metrics(y[te], probs)
    m.update({"model": "GeneTransformer", "fold": fold})
    records.append(m)

    sel = pipe.named_steps["hvg"].selected_idx_
    Xte = pipe.named_steps["scaler"].transform(pipe.named_steps["hvg"].transform(X_arr[te]))
    imp_sum[sel] += pipe.named_steps["clf"].get_input_gradient_importance(Xte) / 5.0
    print(f"    Fold {fold}/5 done: roc_auc={m['roc_auc']:.4f} pr_auc={m['pr_auc']:.4f} brier={m['brier']:.4f}")

df = pd.DataFrame(records)
print("\n================ GeneTransformer (Donor-Grouped 5-fold) ================")
print(df[["roc_auc", "pr_auc", "brier"]].mean().round(4))
df.to_csv("results/tables/week8_transformer_metrics.csv", index=False)

# 保存 GeneTransformer 特征重要度，供 02 合并对比
df_imp = pd.DataFrame({"gene_symbol": gene_names, "imp_GeneTransformer": imp_sum})
df_imp.to_csv("results/tables/week8_transformer_importance.csv", index=False)

# 合并进主重要度表
main = pd.read_csv("results/tables/week8_ml_feature_importance.csv")
merged = main.merge(df_imp, on="gene_symbol", how="left")
merged.to_csv("results/tables/week8_ml_feature_importance.csv", index=False)
print(">>> Saved transformer metrics + merged importance.")
