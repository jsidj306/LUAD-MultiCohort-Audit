import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss, roc_curve, precision_recall_curve
)
from sklearn.calibration import calibration_curve
from sklearn.base import BaseEstimator, TransformerMixin

def load_discovery_data(
    counts_path="data/discovery_cohorts/tcga_luad_counts_ml.csv.gz",
    meta_path="data/discovery_cohorts/tcga_luad_metadata_ml.csv"
):
    """读取原始计数矩阵与元数据，返回样本×基因的 log2(CPM+1) 矩阵（零跨样本泄漏）。"""
    df_counts = pd.read_csv(counts_path, index_col="gene_symbol")
    meta = pd.read_csv(meta_path)
    meta = meta.set_index("barcode").loc[df_counts.columns]

    # 转置为 Samples x Genes
    counts_sg = df_counts.T.astype(np.float32)

    # 严格的样本内 CPM 归一化：每行独立除以该样本总 counts * 1e6
    lib_size = counts_sg.sum(axis=1).values[:, None]
    cpm = (counts_sg.values / np.maximum(lib_size, 1.0)) * 1e6
    X_logcpm = pd.DataFrame(
        np.log2(cpm + 1.0),
        index=counts_sg.index,
        columns=counts_sg.columns
    )
    y = (meta["condition"] == "Tumor").astype(int).values
    return X_logcpm, y, meta


class HVGSelector(BaseEstimator, TransformerMixin):
    """严格仅在训练折内计算方差并挑选 Top-K HVG（防止特征选择泄漏）。"""
    def __init__(self, n_top=2000):
        self.n_top = n_top
        self.selected_idx_ = None

    def fit(self, X, y=None):
        X_arr = np.asarray(X)
        variances = np.var(X_arr, axis=0)
        k = min(self.n_top, X_arr.shape[1])
        self.selected_idx_ = np.argsort(variances)[::-1][:k]
        return self

    def transform(self, X):
        X_arr = np.asarray(X)
        return X_arr[:, self.selected_idx_]


def compute_binary_metrics(y_true, y_prob):
    """计算第 8 周核心指标：ROC-AUC, PR-AUC, Brier Score (校准误差)."""
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }
