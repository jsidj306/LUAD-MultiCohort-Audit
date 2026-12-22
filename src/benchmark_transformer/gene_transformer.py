import os
import importlib.util
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.base import BaseEstimator, ClassifierMixin

# 直接动态加载你原有的 GeneTransformer/src/model.py，保证架构 100% 一致
ORIG_MODEL_PATH = "/mnt/d/QLDownload/Cursor/项目2/scratch/GeneTransformer/src/model.py"
if not os.path.exists(ORIG_MODEL_PATH):
    raise FileNotFoundError(f"未找到原模型文件: {ORIG_MODEL_PATH}")

spec = importlib.util.spec_from_file_location("orig_gt_model", ORIG_MODEL_PATH)
orig_gt_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig_gt_mod)
OrigGeneTransformer = orig_gt_mod.GeneTransformer


class GeneTransformerClassifier(BaseEstimator, ClassifierMixin):
    """将原有的 GeneTransformer 封装为兼容 sklearn Nested CV 的二分类器 (Normal=0, Tumor=1)."""

    def __init__(self, d_model=128, n_layers=2, n_heads=4, dim_feedforward=256,
                 dropout=0.1, epochs=12, batch_size=16, lr=3e-4, random_state=42):
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.random_state = random_state
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)
        self.train_mean_ = X_arr.mean(axis=0, keepdims=True)  # 作为 SHAP/Grad*Input 基线背景

        X_t = torch.tensor(X_arr, dtype=torch.float32)
        y_t = torch.tensor(y_arr, dtype=torch.long)
        n_genes = X_t.shape[1]

        # 类别不平衡加权
        n_neg = max((y_t == 0).sum().item(), 1)
        n_pos = max((y_t == 1).sum().item(), 1)
        weights = torch.tensor([1.0 / n_neg, 1.0 / n_pos], dtype=torch.float32, device=self.device_)
        weights = weights / weights.sum() * 2.0

        # 实例化你原有的 GeneTransformer (把 n_classes 改为 2)
        self.net_ = OrigGeneTransformer(
            n_genes=n_genes,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            dim_feedforward=self.dim_feedforward,
            n_classes=2,
            dropout=self.dropout
        ).to(self.device_)

        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        loader = DataLoader(TensorDataset(X_t, y_t), batch_size=self.batch_size, shuffle=True)
        self.net_.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                bx, by = bx.to(self.device_), by.to(self.device_)
                optimizer.zero_grad()
                logits = self.net_(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()
            scheduler.step()
        return self

    def predict_proba(self, X):
        self.net_.eval()
        X_t = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32)
        loader = DataLoader(TensorDataset(X_t), batch_size=self.batch_size, shuffle=False)
        probs = []
        with torch.no_grad():
            for (bx,) in loader:
                bx = bx.to(self.device_)
                logits = self.net_(bx)
                probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.vstack(probs)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def get_input_gradient_importance(self, X):
        """按你报告 §7 的公式计算 Deep SHAP 近似: |(x - mean_bg) * d(logit1 - logit0)/dx|"""
        self.net_.eval()
        X_arr = np.asarray(X, dtype=np.float32)
        bg = self.train_mean_
        grads_all = []
        # 逐样本计算（batch=1 防 OOM，与你报告一致）
        for i in range(X_arr.shape[0]):
            xi = torch.tensor(X_arr[i:i+1], dtype=torch.float32, device=self.device_, requires_grad=True)
            logits = self.net_(xi)
            diff = logits[0, 1] - logits[0, 0]
            diff.backward()
            delta = X_arr[i] - bg[0]
            shap_approx = np.abs(delta * xi.grad.detach().cpu().numpy()[0])
            grads_all.append(shap_approx)
        return np.mean(grads_all, axis=0)

    def get_cls_attention_importance(self, X):
        """直接调用你 model.py 原生的 O(L) get_attention_weights() 接口"""
        self.net_.eval()
        X_t = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32)
        loader = DataLoader(TensorDataset(X_t), batch_size=4, shuffle=False)
        attns = []
        for (bx,) in loader:
            bx = bx.to(self.device_)
            attns.append(self.net_.get_attention_weights(bx).cpu().numpy())
        return np.mean(np.vstack(attns), axis=0)
