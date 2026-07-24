# NB09 Candidate Rejection Analysis

Generated (UTC): 2026-07-22T10:55:43.159635+00:00

## Scope

- Adaptive protocol **unchanged**.
- Promotion rule **unchanged**: `candidate_f1 > current_f1`.
- Drift detection **unchanged**.
- This document explains observed rejections; it does not propose rule changes.

## Assumptions / limitations

- Comparison source: `reports/nb09/cycles/cycles_{tier}.csv`
- PR-AUC in comparison payload: `False`
- Frozen RetrainingEngine / ModelComparator payloads do not persist PR-AUC for candidates; PR-AUC deltas are therefore unavailable without re-training (which this analysis deliberately does not do).

## Aggregate summary

- Retraining events analysed: **336**
- Promotions: **0**
- Rejections: **336**
- Average ΔF1: **-0.006909**
- Average ΔPrecision: **-0.007671**
- Average ΔRecall: **-0.006247**
- Average ΔROC-AUC: **-0.009362**
- Average ΔPR-AUC: **unavailable** (not persisted)
- Exact F1 ties: **False**
- Near-ties (|ΔF1| ≤ 0.0001): **False**
- Candidates consistently underperformed on F1: **True**

### Interpretation

Every candidate was rejected because validation F1 was strictly below the deployed F1; there were no F1 ties and no near-ties (eps=0.0001).

Candidates typically underperformed on precision, recall, and ROC-AUC together; a minority improved recall but still lost F1 because precision fell.

### Rejection margin distribution (ΔF1)

```json
{
  "deficit_0.005_to_0.007": 229,
  "deficit_0.007_to_0.010": 104,
  "deficit_gt_0.010": 3,
  "deficit_eps_to_0.005": 0,
  "near_tie_non_positive": 0,
  "would_promote_positive": 0
}
```

### Dominant failure modes

```json
{
  "f1_lost_both_sides_recall_larger_deficit": 218,
  "f1_lost_both_sides_precision_larger_deficit": 110,
  "f1_lost_despite_recall_gain_precision_drop_dominates": 6,
  "f1_lost_precision_only": 2
}
```

### By stream tier

```json
{
  "easy": {
    "n_rejections": 157,
    "average_delta_f1": -0.006866927618250093,
    "average_delta_recall": -0.006501410268317577,
    "average_delta_precision": -0.007272181479721309,
    "mean_retraining_duration_seconds": 12.11684102866233
  },
  "medium": {
    "n_rejections": 157,
    "average_delta_f1": -0.006897069940661629,
    "average_delta_recall": -0.006743868876820243,
    "average_delta_precision": -0.007038282046344508,
    "mean_retraining_duration_seconds": 13.75793476178338
  },
  "hard": {
    "n_rejections": 22,
    "average_delta_f1": -0.00729754224114186,
    "average_delta_recall": -0.0008790902114002423,
    "average_delta_precision": -0.015034780851529927,
    "mean_retraining_duration_seconds": 15.5020108045457
  }
}
```

## Formal rejection reason (every event)

Promotion requires **strict** improvement: `candidate_f1 > current_f1`.
Every rejected candidate failed this gate (`candidate_is_better = false`,
comparator reason: `Current model retained`).

## Per-event table

See `rejection_events.csv` for the full event-level extract
(metrics, deltas, adaptive size, class mix, drift stats, duration,
dominant failure mode).
