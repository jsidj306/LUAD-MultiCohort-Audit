# LUAD Multi-Cohort Audit

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![R](https://img.shields.io/badge/R-4.x-blue.svg)](https://www.r-project.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A rigorous statistical audit and cross-cohort validation of lung adenocarcinoma (LUAD)
expression features. The central question: **which LUAD-associated expression features
replicate across platforms and quantification scales, under proper experimental design,
multiple-testing control, and no data leakage?**

This is the statistics-first companion to the deep-learning project
[`GeneTransformer`](https://github.com/jsidj306/GeneTransformer): it rebuilds the same
biological question with classical methods, then re-benchmarks the Transformer inside the same
leakage-free harness. Chinese version: [README_zh.md](README_zh.md).

## Key findings

1. **Robust cross-cohort replication.** 3,066 consensus DEGs (DESeq2 + edgeR + limma-voom)
   from `TCGA-LUAD` (n = 576, 58 matched pairs) replicate in the held-out Korean cohort
   `GSE40419` (n = 164, RPKM, limma-trend) with **98.17%** direction consistency
   (`log2FC r = 0.794`); Hallmark GSEA NES correlation reaches **r = 0.885**.
2. **The Transformer's black box decomposes.** The stroma signal its attention/SHAP surfaced
   splits in two: `COL11A1` is strongly up-regulated (`+6.08`), while `DCN/DPT/LPL/ABCA8` are
   in fact significantly down-regulated in tumour — a normal-stroma dilution effect.
3. **Feature collinearity means DEG ≠ classification feature.** The top-15 DEGs correlate at
   `|r| = 0.722`, so DESeq2 statistics and model importance only agree at `r ≈ 0.20`; single-gene
   SHAP/gradient ranks are unstable across folds (GeneTransformer top-20 Jaccard = 0.0131), while
   pathway-level stability rises to 0.37–0.69.
4. **Leakage inflates, calibration collapses.** Pre-split feature selection inflates pure-noise
   labels to AUC 0.90. In the `log2(CPM+1)` → `log2(RPKM+1)` external blind test every model
   ranks at AUC 0.988+, yet RF / SVM / GeneTransformer all collapse at a fixed 0.5 threshold
   (`Normal Recall = 0.000`), while `LR_L1` stays robust (`Brier = 0.0305`, `Normal Recall =
   0.9870`).

## Repository layout

```text
├── data/                        # raw + processed matrices (gitignored)
├── src/
│   ├── R_stats/                 # 01–07: cohort audit, DESeq2/edgeR/limma, ORA/GSEA/GSVA, GSE40419
│   ├── py_models/               # 01–09: nested CV, experiments 1–5, asset packaging, report gen
│   └── benchmark_transformer/   # GeneTransformer adapter + Colab T4 runner
├── results/
│   ├── tables/                  # full DEG table, GSEA/GSVA matrices, experiment summaries
│   └── figures/                 # volcano/MA/calibration plots, leakage & transfer boxplots
├── reports/                     # 4 technical reports (incl. 6 self-check Q&A)
└── assets_for_next_levels/      # candidate genes/pathways handed to single-cell follow-up
```

## Reproduction

- **R / statistics & pathway** (weeks 6, 7, 9): run `src/R_stats/01_*.R` … `07_*.R` in the
  Bioconductor Docker image + RStudio.
- **Python / ML** (weeks 8, 9, 10): run `src/py_models/01_*.py` … `09_*.py` in the WSL conda env
  `level2_py`. GeneTransformer is run on a Colab T4 GPU via
  `src/benchmark_transformer/run_transformer_colab.py` (WSL2 Torch thread-compat limitation) and
  merged back by `05_merge_colab_results.py`.

## Reports

- [Total technical report & 6 self-check Q&A](reports/technical_report_level2.md)
- [Traditional models vs GeneTransformer](reports/01_traditional_vs_transformer_report.md)
- [Batch effect & leakage case study](reports/02_batch_effect_and_leakage_case_study.md)
- [Independent-cohort validation (GSE40419)](reports/03_independent_cohort_validation_report.md)
- [Open questions handed to single-cell follow-up](assets_for_next_levels/open_biological_questions.md)

## Data

`data/` is gitignored. `TCGA-LUAD` and `GSE40419` are public; download scripts live in
`src/R_stats/01_download_audit_tcga.R` and `02_lock_validation_cohort.R`.

## License

MIT — see [LICENSE](LICENSE).
