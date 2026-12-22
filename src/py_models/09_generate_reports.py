#!/usr/bin/env python
"""09_generate_reports.py

从 results/tables/*.csv 读取已产出的实验结果，汇总为一张轻量级指标表，
写入 results/tables/summary_metrics.md。

设计原则：README.md 与 reports/*.md 已手工精修，本脚本只做「数值汇总」，不生成任何
正文/模板，也绝不覆盖 README.md 或 reports/ 下的文件。
"""
import os

import pandas as pd


def _load_optional(path):
    """读取单个 CSV；不存在则返回 None（fresh clone 时 results/tables 可能为空）。"""
    return pd.read_csv(path) if os.path.exists(path) else None


def df_to_md(df):
    """DataFrame -> Markdown 表格（兼容空表）。"""
    if df is None or len(df) == 0:
        return "*(无数据)*"
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def _summarize_cv(cv):
    if cv is None or "model" not in cv.columns:
        return None
    metric_cols = [c for c in ("roc_auc", "pr_auc", "brier") if c in cv.columns]
    if not metric_cols:
        return None
    s = cv.groupby("model")[metric_cols].agg(["mean", "std"]).round(4)
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    return s.reset_index()


def _summarize_leakage(leak):
    if leak is None or not {"scenario", "model", "strategy"} <= set(leak.columns):
        return None
    metric_cols = [c for c in ("roc_auc", "pr_auc", "brier") if c in leak.columns]
    if not metric_cols:
        return None
    return leak.groupby(["scenario", "model", "strategy"])[metric_cols].mean().round(4).reset_index()


def main():
    os.makedirs("results/tables", exist_ok=True)

    cv = _load_optional("results/tables/nested_cv_metrics.csv")
    ext = _load_optional("results/tables/final_exp5_all5models.csv")
    leak = _load_optional("results/tables/exp3_leakage_quantification.csv")
    stab = _load_optional("results/tables/exp4_stability_summary.csv")

    cv_summary = _summarize_cv(cv)
    leak_summary = _summarize_leakage(leak)

    lines = [
        "# 实验结果指标汇总（自动生成）",
        "",
        "> 本文件由 `09_generate_reports.py` 从 `results/tables/*.csv` 汇总生成，仅作数值速览；",
        "> 正式报告见 `reports/*.md`。",
        "",
        "## 1. 内部 Nested CV（按模型，mean / std）",
        "",
        df_to_md(cv_summary),
        "",
        "## 2. 外部盲测 Zero-Shot（五模型）",
        "",
        df_to_md(ext),
        "",
        "## 3. 数据泄漏量化",
        "",
        df_to_md(leak_summary),
        "",
        "## 4. 解释稳定性（SHAP / 梯度跨折）",
        "",
        df_to_md(stab),
        "",
    ]

    out = "results/tables/summary_metrics.md"
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    n_loaded = sum(1 for x in (cv, ext, leak, stab) if x is not None)
    print(f">>> 已汇总 {n_loaded}/4 类结果，写入 {out}")


if __name__ == "__main__":
    main()
