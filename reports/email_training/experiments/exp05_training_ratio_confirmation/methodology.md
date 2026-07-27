# EXP05 — Training-Ratio Confirmation Methodology

**Experiment ID:** `EXP_EMAIL_05`  
**Version:** `exp05_training_ratio_confirmation_v1`

## Research question

What TRAIN negative-to-positive ratio provides the best defensible trade-off between phishing
detection, false-positive burden, negative-data diversity, computational cost, and future
adaptive-learning practicality?

## Prior evidence

- EXP04 broad sweep: candidate region 1:5–1:10 (`TRAINING_RATIO_INCONCLUSIVE`)
- Notebook 05 EDA: source-shortcut risk, URL/HTML diagnostics, composition stability

## Pre-registered selection policy

```json
{
  "policy_version": "exp05_ratio_selection_v1",
  "primary_requirements": {
    "min_mean_phishing_recall": 0.9,
    "max_mean_fp_per_1000_legitimate": 1.0,
    "min_mean_phishing_precision": 0.95,
    "max_phishing_recall_std": 0.03,
    "max_phishing_f1_std": 0.03,
    "require_all_negative_sources_present": true,
    "require_ham_and_spam_present": true,
    "require_whole_leakage_groups": true
  },
  "diversity_requirements": {
    "max_source_proportion_deviation_pp": 3.0,
    "max_subtype_proportion_deviation_pp": 3.0
  },
  "secondary_objectives_order": [
    "higher_phishing_f1_mean",
    "higher_pr_auc_mean",
    "lower_false_positives_mean",
    "lower_false_negatives_mean",
    "lower_source_deviation",
    "lower_computational_cost"
  ],
  "parsimony_rule": {
    "practically_equivalent_f1_abs_diff": 0.005,
    "practically_equivalent_pr_auc_abs_diff": 0.003,
    "prefer_smaller_training_set_when_equivalent": true
  },
  "analysis_thresholds": {
    "primary_fixed_threshold": 0.5,
    "sensitivity_threshold_grid": [
      0.3,
      0.35,
      0.4,
      0.45,
      0.5,
      0.55,
      0.6,
      0.65,
      0.7
    ],
    "sensitivity_is_diagnostic_only": true
  },
  "outcome_labels": {
    "single_ratio_selected": "TRAINING_RATIO_SELECTED",
    "region_retained": "TRAINING_RATIO_REGION_RETAINED",
    "inconclusive": "TRAINING_RATIO_INCONCLUSIVE"
  },
  "note": "Policy registered before EXP05 metric inspection. NATURAL is reference-only and must not win automatically on PR-AUC alone."
}
```

## Experimental design

- Finer ratios: 1:4 through 1:12 plus NATURAL reference control
- TRAIN-only nested leakage-group sampling (source × subtype stratification)
- Seeds: 42–46
- Fixed TF-IDF + Logistic Regression probe (same as EXP04)
- PRIMARY analysis: threshold 0.5
- SENSITIVITY analysis: predefined validation threshold grid (diagnostic only)

## Boundaries

EXP05 produces **TRAINING_RATIO_POLICY_EVIDENCE** only.

It does **not** freeze a production training subset, train a production model, or evaluate TEST.
