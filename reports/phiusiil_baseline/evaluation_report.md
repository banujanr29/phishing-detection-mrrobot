# PhiUSIIL External Baseline (FE v2)

**Date (UTC):** 2026-07-21T19:07:46.674239+00:00  
**Model:** XGBoost (`C:\Users\banuj\Downloads\phishing-detection\models\tuned\XGBoost\model_bundle.joblib`)  
**FE contract:** `fe_v2_canonical` / matrix `v2`  
**Dataset:** PhiUSIIL (`URL`→`url`; Catalog FE only; no vendor features)  
**Label polarity:** UCI remapped via `y_project = 1 - label_uci` (project: 1=phishing)  
**Samples:** 235,795

## Metrics

| Metric | PhiUSIIL (FE v2, corrected polarity) | Notebook 08 test (FE v2) |
|--------|-------------------------------------:|-------------------------:|
| Accuracy | 0.811166 | 0.991162 |
| Precision | 0.991652 | 0.977067 |
| Recall | 0.563653 | 0.876285 |
| F1 | 0.718763 | 0.923936 |
| ROC-AUC | 0.819887 | 0.991162 |
| PR-AUC | 0.852109 | 0.961400 |
| FP | 479 | 134 |
| FN | 44,047 | 806 |

## Confidence

- Mean confidence (all): 0.977925
- Mean confidence (correct): 0.983010
- Mean confidence (incorrect): 0.956082

## Research answers

1. **Generalization to PhiUSIIL (FE v2 + polarity remap):** F1 = 0.7188 vs Notebook 08 test F1 = 0.9239.

2. **Absolute F1 drop vs NB08:** 0.20517288471159778 ; accuracy drop = 0.179996.

3. **Measurable external gap?** Yes — residual shift remains after canonicalization.

4. **Adaptive suitability?** Suitable as a polarity-correct external/OOD stream for NB09, without silent train contamination.

## Artefacts

- `baseline_metrics.json`
- `classification_report.csv`
- `confusion_matrix.csv`
- `prediction_results.csv`
- `figures/`
