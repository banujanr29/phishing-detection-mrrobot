# Notebook 08 Evaluation Report

## Final test results (XGBoost champion, FE v2)

| Metric | Value |
|--------|------:|
| Accuracy | 0.991162 |
| Precision | 0.977067 |
| Recall | 0.876285 |
| F1 | 0.923936 |
| ROC-AUC | 0.991162 |
| PR-AUC | 0.961400 |
| FP | 134 |
| FN | 806 |

## Explainability

Top SHAP features: url_length, domain_length, alpha_ratio, num_dots, digit_ratio

## Error analysis

False positives: 134  
False negatives: 806

## Limitations

Near-ceiling lexical performance; source–label coupling; static learning cannot track campaign drift.

## Transition

Static baseline is frozen for Notebook 09 adaptive learning comparisons.
