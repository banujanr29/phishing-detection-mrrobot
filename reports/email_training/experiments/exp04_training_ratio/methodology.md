# EXP04 — Training Class-Ratio / Negative-Sampling Methodology

**Experiment ID:** `EXP_EMAIL_04`  
**Version:** `exp04_training_ratio_v1`

## Research question

How does the amount of non-phishing training data affect phishing-detection performance when
the phishing training population is held constant and evaluation uses the unchanged natural
validation partition?

## Scope

- **TRAIN-only** negative subsampling from the frozen TRAIN population
- **VALIDATION-only** evaluation (natural distribution, no rebalancing)
- **TEST not loaded** for modelling, selection, or diagnostics

## Sampling design

1. Atomic unit: `leakage_group_id` (negative groups never split)
2. All 1,045 TRAIN phishing records included in every configuration
3. Nested negative subsets across ratios where feasible
4. Deterministic stratified group ordering by source × subtype with seeds 42–46
5. Exact negative counts approximate targets because groups are atomic

## Model control

- Text: `subject_original + "\n" + body_original`
- Features: fixed TF-IDF configuration (fit on sampled TRAIN only)
- Classifier: fixed Logistic Regression without `class_weight='balanced'`
- Threshold: fixed 0.5 (no per-ratio threshold tuning)

## TF-IDF configuration

```json
{
  "lowercase": true,
  "ngram_range": [
    1,
    2
  ],
  "min_df": 2,
  "max_features": 50000,
  "strip_accents": "unicode",
  "sublinear_tf": true,
  "dtype": "<class 'numpy.float32'>"
}
```

## Logistic Regression configuration

```json
{
  "solver": "liblinear",
  "penalty": "l2",
  "C": 1.0,
  "class_weight": null,
  "max_iter": 2000,
  "random_state": 42
}
```

## Decision policy

This experiment compares **training-data configurations**, not tuned decision rules.
Threshold optimisation is deferred to a later experiment after a training subset is selected.
