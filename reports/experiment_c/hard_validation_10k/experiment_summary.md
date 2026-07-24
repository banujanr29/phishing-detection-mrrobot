# Experiment C — Hard 10k PPAW Validation

**Created (UTC):** 2026-07-22T13:53:32.596028+00:00  
**Official Experiment C:** `False`  
**Scope:** Hard stream only, first 10,000 samples  
**Output:** `reports/experiment_c/hard_validation_10k`  

> This is a **validation** run only. It does **not** overwrite Experiment A, Experiment B, or the future full Experiment C directory.

## Protocol

- FE v2 / XGBoost / champion hyperparameters / drift / promotion / window / cadence unchanged
- Corpus membership unchanged (`original ∪ all adaptive`)
- Adaptive strategy: **PPAW-Exact only** (MAGG off)

## Activity

| Metric | Exp A Hard 10k | PPAW Hard val 10k | Δ |
|--------|---------------:|------------------:|--:|
| Adaptive cycles | 20 | 20 | 0 |
| Drift-positive | 18 | 18 | 0 |
| Retrains | 18 | 18 | 0 |
| Promotions | 0 | 0 | 0 |
| Rejections | 18 | 18 | 0 |

## Online prediction metrics (first 10k Hard URLs)

| Metric | Exp A | PPAW val | Δ (val − A) |
|--------|------:|---------:|------------:|
| accuracy | 0.7846 | 0.7846 | 0 |
| precision | 0.988333 | 0.988333 | 0 |
| recall | 0.745508 | 0.745508 | 0 |
| f1 | 0.849916 | 0.849916 | 0 |
| roc_auc | 0.875868 | 0.875868 | 0 |
| pr_auc | 0.973505 | 0.973505 | 0 |

## Candidate quality

| Metric | Exp A | PPAW val |
|--------|------:|---------:|
| Mean candidate F1 | 0.91733 | 0.903854 |
| Mean ΔF1 vs deployed | -0.00660632 | -0.0200814 |
| Median ΔF1 vs deployed | -0.00659058 | -0.0200583 |

### Paired by Hard `row_in_tier` (PPAW − Exp A candidate F1)

- Paired retrains: **18**
- Mean ΔF1: **-0.0134751**
- Median ΔF1: **-0.0133249**
- Best improvement: **-0.0114825**
- Worst degradation: **-0.0153208**

## PPAW diagnostics

- Retrains with PPAW log: **18**
- Branch counts: `{'ppaw_exact': 18}`
- Fallback usage: `{'ppaw_exact': 18, 'ppaw_class_only': 0, 'uniform': 0}`
- λ* mean/median/min/max: 125.674 / 92.596 / 52.1046 / 376.564
- μ* mean/median/min/max: 0.135923 / 0.130066 / 0.127158 / 0.173619
- Weighted prior mean: 0.0612548 (target 0.0612548)
- Adaptive share mean: 0.15 (target 0.15)
- Weight dynamism mean/max: 883.123 / 2168.91

## Runtime

- Total elapsed: **2e+02 s**
- Mean retrain cycle: **11 s**
- Mean non-retrain cycle: **1.5 s**

## Conclusion

1. Does PPAW improve candidate quality on Hard? **False**
2. Are rejection margins smaller than Experiment A? **False**
3. Are there any promotions? **False**
4. Evidence PPAW is helping before full Exp C? **False**

- Mean paired ΔF1 (PPAW − Exp A) at matched Hard row_in_tier: -0.013475102868400412
- Mean candidate F1 PPAW=0.9038544932690655 vs Exp A=0.917329596137466
- Mean ΔF1 vs deployed: PPAW=-0.02008141869079842 vs Exp A=-0.006606315822398006
- Promotions: 0
- Experiment A Hard first 10k occurred after Easy+Medium accumulation (adaptive_n ≈ 157k+). This validation is Hard-isolated (adaptive starts empty).
