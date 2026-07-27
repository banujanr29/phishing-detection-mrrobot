# Post-Experiment Mixed-Distribution Model Evaluation — Pre-Registration

Generated (UTC): 2026-07-25T13:57:32.849687+00:00

## Purpose

Evaluate endpoint models (v1.0, F v1.59, recovered G counterfactual) on:
- Historical_Final (`datasets/ml/test.csv`)
- Recent_Final (DeepURLBench January 2023, untouched by F/G)
- Mixed_Final (50:50 stratified historical + chronological recent)

## Test datasets

| Component | Source | Notes |
|-----------|--------|-------|
| Historical | `test.csv` | Prior NB08 use for v1.0 disclosed |
| Recent | DeepURLBench 2023-01 | Remote parquet extraction |
| Mixed | 50:50, seed=42 | Balanced distribution stress test |

## Overlap policy

Remove raw or normalized URL overlap vs train/val/test and frozen F/G stream.
PhiUSIIL: flag only, do not remove.

## Models

- v1.0: `models/archive/model_v1.0.joblib`
- F v1.59: `reports/experiment_f/adaptive_models/deployed/current_model.joblib`
- G: recovered final counterfactual at eval `ca68de99-3bbd-4b3a-9db7-a212d1aa7dbd`

## Threshold

0.5 (frozen)

## Primary endpoint

ΔF1_Mixed(F v1.59 − v1.0) via combined confusion matrix (not averaged F1).

If G verified: also ΔF1_Mixed(G − v1.0) and ΔF1_Mixed(G − F).

## Bootstrap

B=2000, seed=42, paired indices.

## Interpretation

Pre-defined cases A–E from `docs/Final_Mixed_Distribution_Evaluation_Design.md`.
