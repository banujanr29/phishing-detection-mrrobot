# Experiment B Dev Validation Summary

Generated (UTC): 2026-07-22T11:25:56.384250+00:00

## Setup
- MAGG: enabled (G=2000)
- Subset: first 10,000 samples per tier (Easy/Medium/Hard)
- Output: 
eports/experiment_b/dev/ (Experiment A untouched)

## Runtime
- Cycles: 60
- Total cycle processing time: 232.6s
- Mean retrain cycle: 11.28s
- Mean non-retrain cycle: 1.41s
- Retrain cycle time share: 72.7%

## Gate statistics
- Drift-positive cycles: 58
- Retrains allowed/triggered: 15
- Retrains suppressed by MAGG: 43
- Suppression rate among drift: 74.1%

## Retraining statistics
- Promotions: 0
- Rejections: 15
- Final model version: v1.0
- Final adaptive dataset size: 30000

## By tier
`
{
  "easy": {
    "n_cycles": 20,
    "n_drift": 20,
    "n_retrain": 5,
    "n_suppressed": 15
  },
  "hard": {
    "n_cycles": 20,
    "n_drift": 18,
    "n_retrain": 5,
    "n_suppressed": 13
  },
  "medium": {
    "n_cycles": 20,
    "n_drift": 20,
    "n_retrain": 5,
    "n_suppressed": 15
  }
}
`

## Correctness checks
- Drift continued every cadence cycle (see cycle logs).
- MAGG suppressions logged with 
etrain_suppressed_by_growth_gate=True.
- Experiment A artefacts under 
eports/nb09/ were not overwritten.
