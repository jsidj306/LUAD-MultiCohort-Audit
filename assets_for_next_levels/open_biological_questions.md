# Open Biological Questions Handed Off to Single-Cell Follow-up (scRNA-seq)

1. **Stromal Dilution vs. Active Tumor-ECM Remodeling (`COL11A1` vs `DCN`/`DPT`)**
   - *Observation in bulk RNA-seq:* In paired TCGA-LUAD and GSE40419, `COL11A1` is massively upregulated (`log2FC = +6.08` TCGA / `+1.83` GSE40419), whereas canonical stromal/ECM genes prioritized by `GeneTransformer` (`DCN`, `DPT`, `LPL`, `ABCA8`, `PDK4`) are strongly downregulated (`log2FC = -1.19` to `-3.41`).
   - *Hypothesis for single-cell follow-up:* Bulk RNA-seq mixes cellular proportions with per-cell expression. `COL11A1` likely marks an expanding tumor-specific myofibroblast/myCAF population, whereas `DCN`/`DPT` drop due to relative dilution of normal resident alveolar fibroblasts and adipocytes.

2. **Collinearity Driven by Cell-Type Composition (`SLC6A4`, `AGER`, `RTKN2`)**
   - *Observation in bulk RNA-seq:* Top bulk DEGs show `|r| = 0.722` pairwise correlation (`SLC6A4` `-7.79`, `AGER` `-6.62`). L1 Logistic Regression eliminates `SLC6A4` and `AGER` (rank 13,101) while retaining single proxies.
   - *Hypothesis for single-cell follow-up:* Are these strong negative bulk markers co-expressed primarily in normal alveolar type I (AT1, `AGER`) and pulmonary capillary endothelial cells (`SLC6A4`, `RTKN2`), meaning bulk classifiers are partly detecting loss of normal alveolar architecture?

3. **Intra-Tumoral Heterogeneity of Proliferation & DNA Repair (`E2F_TARGETS`, `MYC_TARGETS`, `DNA_REPAIR`)**
   - *Observation in bulk RNA-seq:* `MYC_TARGETS_V1/V2` and `DNA_REPAIR` fail ORA (`FDR = 0.41 / 1.00`) yet are highly significant in GSEA/GSVA (`FDR ~ 1e-10`) and replicate across cohorts (`r = 0.885`).
   - *Hypothesis for single-cell follow-up:* Do malignant epithelial subpopulations split into distinct cycling (`E2F/G2M`-high) vs. quiescent/invasive (`EMT/ECM`-high) states that bulk averaging obscures?
