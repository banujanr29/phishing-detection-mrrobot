# PhiUSIIL Pre-Adaptive Baseline Evaluation

**Date (UTC):** 2026-07-21T16:17:41.064971+00:00  
**Model:** LightGBM (`C:\Users\banuj\Downloads\phishing-detection\models\tuned\LightGBM\model_bundle.joblib`)  
**Dataset:** PhiUSIIL (`URL`→`url`, `label` only; Catalog v2 FE; no vendor features)  
**Samples:** 235,795

## Metrics

| Metric | PhiUSIIL baseline | Notebook 08 test |
|--------|------------------:|-----------------:|
| Accuracy | 0.571950 | 1.000000 |
| Precision | 0.571927 | 1.000000 |
| Recall | 1.000000 | 1.000000 |
| F1 | 0.727676 | 1.000000 |
| ROC-AUC | 0.477117 | 1.000000 |
| PR-AUC | 0.522870 | 1.000000 |
| FP | 100,932 | 0 |
| FN | 0 | 0 |

## Confidence

- Mean confidence (all): 0.999990
- Mean confidence (correct): 0.999989
- Mean confidence (incorrect): 0.999991

## Research answers

1. **Generalization to PhiUSIIL:** F1 = 0.7277 on an external dataset vs perfect in-domain test performance indicates partial transfer under Catalog v2 features alone.

2. **Comparison with Notebook 08:** Absolute F1 drop = 0.272324; accuracy drop = 0.428050.

3. **Measurable degradation?** Yes — external performance is materially below the frozen in-domain ceiling.

4. **Domain-shift evidence?** Yes — error counts and metric gaps relative to the coupled Tranco/PhishTank test set support distribution shift.

5. **Suitability as adaptive production stream?** Suitable as a controlled external/OOD stream for demonstrating adaptive learning, provided protocol treats PhiUSIIL as evaluation/stream data (not silent train contamination) and documents label semantics.

## Artefacts

- `baseline_metrics.json`
- `classification_report.csv`
- `confusion_matrix.csv`
- `prediction_results.csv`
- `figures/`
