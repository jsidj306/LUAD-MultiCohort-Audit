#!/usr/bin/env python
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

# 兼容相对导入
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, "../.."))
sys.path.insert(0, THIS_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "src/py_models"))

from model import GeneTransformer
from utils_data import load_discovery_data, HVGSelector, compute_binary_metrics


def train_and_eval_gt(X_tr, y_tr, X_te, n_hvg=2000, epochs=15, batch_size=16, lr=3e-4, seed=42):
    """在单折上严格无泄漏训练 GeneTransformer，并提取概率 + Grad*Input + CLS Attention。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 折内 HVG 筛选 + 折内标准化
    hvg = HVGSelector(n_top=n_hvg).fit(X_tr)
    X_tr_hvg = hvg.transform(X_tr)
    X_te_hvg = hvg.transform(X_te)

    scaler = StandardScaler().fit(X_tr_hvg)
    X_tr_s = scaler.transform(X_tr_hvg).astype(np.float32)
    X_te_s = scaler.transform(X_te_hvg).astype(np.float32)

    # 2. 训练模型
    n_neg = max((y_tr == 0).sum(), 1)
    n_pos = max((y_tr == 1).sum(), 1)
    weights = torch.tensor([1.0 / n_neg, 1.0 / n_pos], dtype=torch.float32, device=device)
    weights = weights / weights.sum() * 2.0

    net = GeneTransformer(
        n_genes=X_tr_s.shape[1], d_model=128, n_layers=2, n_heads=4,
        dim_feedforward=256, n_classes=2, dropout=0.1
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    tr_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr_s), torch.tensor(y_tr, dtype=torch.long)),
        batch_size=batch_size, shuffle=True
    )
    net.train()
    for _ in range(epochs):
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(net(bx), by)
            loss.backward()
            optimizer.step()
        scheduler.step()

    # 3. 推理测试集概率
    net.eval()
    te_loader = DataLoader(TensorDataset(torch.tensor(X_te_s)), batch_size=batch_size, shuffle=False)
    probs = []
    with torch.no_grad():
        for (bx,) in te_loader:
            probs.append(torch.softmax(net(bx.to(device)), dim=-1).cpu().numpy())
    probs = np.vstack(probs)[:, 1]

    # 4. 提取解释性重要度：Grad*Input (DeepSHAP近似) + [CLS] Attention
    #    为省显存，均用小 batch 在测试样本上计算（最多取前 60 个分层样本加速）
    rng = np.random.RandomState(seed)
    idx_eval = np.arange(len(X_te_s))
    if len(idx_eval) > 60:
        idx_eval = rng.choice(idx_eval, size=60, replace=False)

    bg_mean = X_tr_s.mean(axis=0)
    grad_imp = np.zeros(X_te_s.shape[1], dtype=np.float64)
    attn_imp = np.zeros(X_te_s.shape[1], dtype=np.float64)

    for i in idx_eval:
        xi = torch.tensor(X_te_s[i:i+1], device=device, requires_grad=True)
        logits = net(xi)
        (logits[0, 1] - logits[0, 0]).backward()
        grad_imp += np.abs((X_te_s[i] - bg_mean) * xi.grad.detach().cpu().numpy()[0])

        with torch.no_grad():
            att_w = net.get_attention_weights(xi.detach()).cpu().numpy()[0]
            attn_imp += att_w

    grad_imp /= len(idx_eval)
    attn_imp /= len(idx_eval)

    # 清理显存
    state_cpu = {k: v.cpu() for k, v in net.state_dict().items()}
    del net
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    artifacts = {
        "state_dict": state_cpu,
        "selected_idx": hvg.selected_idx_,
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "n_genes": X_tr_s.shape[1],
    }
    return probs, grad_imp, attn_imp, hvg.selected_idx_, artifacts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-hvg", type=int, default=2000,
                        help="与基线对齐用 2000；若想还原原报告可用 5000")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    os.makedirs("results/tables", exist_ok=True)
    os.makedirs("data/discovery_cohorts/models", exist_ok=True)

    device_str = "CUDA GPU" if torch.cuda.is_available() else "CPU"
    print(f">>> Running GeneTransformer on {device_str} | n_hvg={args.n_hvg}, epochs={args.epochs}")

    X_df, y, meta = load_discovery_data(
        os.path.join(ROOT_DIR, "data/discovery_cohorts/tcga_luad_counts_ml.csv.gz"),
        os.path.join(ROOT_DIR, "data/discovery_cohorts/tcga_luad_metadata_ml.csv")
    )
    X = X_df.values
    gene_names = X_df.columns.to_numpy()
    donors = meta["donor_id"].values
    tss = meta["tss"].values

    # ==========================================================================
    # Part 1: 严格 5 折 Donor-Grouped Nested CV (与 week8 经典基线完全相同的划分)
    # ==========================================================================
    t0 = time.time()
    cv = StratifiedGroupKFold(n_splits=5)
    oof_probs = np.zeros(len(y))
    metrics_rows = []
    grad_imp_sum = np.zeros(X.shape[1])
    attn_imp_sum = np.zeros(X.shape[1])
    fold_imp_records = {}  # 为第 9 周对照实验 4（解释稳定性）提前留存每一折的排行

    for fold, (tr, te) in enumerate(cv.split(X, y, donors), 1):
        probs, g_imp, a_imp, sel_idx, _ = train_and_eval_gt(
            X[tr], y[tr], X[te], n_hvg=args.n_hvg, epochs=args.epochs,
            batch_size=args.batch_size, seed=42
        )
        oof_probs[te] = probs
        m = compute_binary_metrics(y[te], probs)
        m.update({"model": f"GeneTransformer_HVG{args.n_hvg}", "fold": fold,
                  "n_test": len(te), "n_normal_test": int((y[te] == 0).sum())})
        metrics_rows.append(m)

        grad_imp_sum[sel_idx] += g_imp / 5.0
        attn_imp_sum[sel_idx] += a_imp / 5.0

        fold_vec = np.zeros(X.shape[1])
        fold_vec[sel_idx] = g_imp
        fold_imp_records[f"fold{fold}_grad_imp"] = fold_vec

        print(f"    [CV Fold {fold}/5] ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | Brier={m['brier']:.4f}")

    df_cv = pd.DataFrame(metrics_rows)
    df_cv.to_csv("results/tables/week8_gt_nested_cv_metrics.csv", index=False)
    print("\n>>> 5-Fold Mean:", df_cv[["roc_auc", "pr_auc", "brier"]].mean().round(4).to_dict())

    pd.DataFrame({"barcode": X_df.index, "GeneTransformer": oof_probs, "y_true": y}).to_csv(
        "results/tables/week8_gt_oof_preds.csv", index=False
    )

    df_imp = pd.DataFrame({
        "gene_symbol": gene_names,
        "imp_GeneTransformer": grad_imp_sum,
        "imp_GeneTransformer_attn": attn_imp_sum,
        **fold_imp_records
    })
    df_imp.to_csv("results/tables/week8_gt_importance.csv", index=False)

    # ==========================================================================
    # Part 2: 对照实验 2 — Leave-TSS-Out 跨批次验证 (与脚本 03 完全相同的 6 个中心)
    # ==========================================================================
    tss_counts = meta.groupby("tss")["condition"].value_counts().unstack(fill_value=0)
    valid_tss = tss_counts[(tss_counts.get("Normal", 0) >= 3) & (tss_counts.get("Tumor", 0) >= 3)].index.tolist()
    print(f"\n>>> Running Exp 2 Leave-TSS-Out across {len(valid_tss)} centers...")

    tss_rows = []
    normal_probs_tss = []
    for tc in valid_tss:
        te_mask = (tss == tc)
        test_donors = set(donors[te_mask])
        tr_mask = (~te_mask) & (~np.isin(donors, list(test_donors)))
        probs, _, _, _, _ = train_and_eval_gt(
            X[tr_mask], y[tr_mask], X[te_mask], n_hvg=args.n_hvg, epochs=args.epochs,
            batch_size=args.batch_size, seed=42
        )
        m = compute_binary_metrics(y[te_mask], probs)
        m.update({"scheme": "3_Leave_TSS_Out", "model": f"GeneTransformer_HVG{args.n_hvg}", "fold": tc})
        tss_rows.append(m)
        normal_probs_tss.extend(probs[y[te_mask] == 0])

    df_tss = pd.DataFrame(tss_rows)
    df_tss.to_csv("results/tables/week8_gt_exp2_tss.csv", index=False)
    np.save("results/tables/week8_gt_exp2_normal_probs.npy", np.array(normal_probs_tss))
    print(">>> Leave-TSS-Out Mean:", df_tss[["roc_auc", "pr_auc", "brier"]].mean().round(4).to_dict())

    # ==========================================================================
    # Part 3: 在全量发现集上训练并保存锁定模型 (.pt) 供第 9 周外部盲测
    # ==========================================================================
    print("\n>>> Fitting final locked GeneTransformer on full TCGA-LUAD discovery set...")
    _, _, _, _, locked_art = train_and_eval_gt(
        X, y, X[:10], n_hvg=args.n_hvg, epochs=args.epochs, batch_size=args.batch_size, seed=42
    )
    locked_art["gene_names"] = gene_names
    torch.save(locked_art, "data/discovery_cohorts/models/week8_gt_locked_model.pt")
    print(f">>> All done in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
