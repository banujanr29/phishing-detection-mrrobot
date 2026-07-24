# Notebook 09 Experiment Summary

Generated (UTC): 2026-07-22T10:47:10.165733+00:00

## Protocol freeze

- FE contract: `fe_v2_canonical` / `v2`
- Model family: `XGBoost`
- Drift: PSI ∧ KS ∧ Performance
- Promotion: candidate F1 > current F1
- Stream order: Easy → Medium → Hard (no shuffle)
- Eval cadence: every 500 verified samples once window full

## Within-tier Adaptive − Static

```
  tier  phishing_prevalence  static_f1  adaptive_f1  static_accuracy  adaptive_accuracy  static_precision  adaptive_precision  static_recall  adaptive_recall  static_pr_auc  adaptive_pr_auc  static_roc_auc  adaptive_roc_auc  n_cycles  n_retrains  n_promotions  n_rejections  delta_accuracy  delta_precision  delta_recall  delta_f1  delta_pr_auc  delta_roc_auc
  easy             0.197585   0.019512     0.019512         0.804361           0.804361          1.000000            1.000000       0.009852         0.009852       0.197631         0.197631        0.476263          0.476263       157         157             0           157             0.0              0.0           0.0       0.0           0.0            0.0
medium             0.234752   0.244016     0.244016         0.797870           0.797870          1.000000            1.000000       0.138963         0.138963       0.465129         0.465129        0.650822          0.650822       157         157             0           157             0.0              0.0           0.0       0.0           0.0            0.0
  hard             0.851981   0.890959     0.890959         0.831268           0.831268          0.991237            0.991237       0.809106         0.809106       0.985570         0.985570        0.914576          0.914576       157          22             0            22             0.0              0.0           0.0       0.0           0.0            0.0
```

## Validation

```json
{
  "adaptive_protocol_unchanged": true,
  "fe_v2_used": true,
  "feature_matrix_version": "v2",
  "serving_model_family": "XGBoost",
  "authoritative_artefact": "current_model.joblib",
  "stream_order": [
    "easy",
    "medium",
    "hard"
  ],
  "shuffle": false,
  "eval_cadence": 500,
  "window_size": 500,
  "initial_model_version": "v1.0",
  "final_model_version": "v1.0",
  "max_samples_per_tier": null,
  "resume_from_tier": "hard",
  "prior_tiers_warm_started": [
    "easy",
    "medium"
  ],
  "tiers_executed": [
    "hard"
  ]
}
```
