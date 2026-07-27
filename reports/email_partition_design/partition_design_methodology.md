# Email Corpus v1 — Partition Design Methodology

**Design version:** `email_partition_design_v1`  
**Status:** PARTITION_DESIGN_COMPLETE_FREEZE_PENDING

## Objective

Design a leakage-safe, reproducible train/validation/test partition strategy for frozen Email Corpus v1.
This stage does **not** freeze final split CSVs or perform class balancing.

## Atomic unit

`leakage_group_id` — all members of a group must remain in the same partition.

## Candidate strategies evaluated

[
  "70_15_15",
  "75_12.5_12.5",
  "80_10_10"
]

## Seeds evaluated

[42, 43, 44, 45, 46]

## Recommendation

| Field | Value |
|-------|-------|
| Strategy | `70_15_15` |
| Seed | 42 |
| Status | `PARTITION_DESIGN_COMPLETE_FREEZE_PENDING` |

Strategy 70_15_15 selected because it balances target-size deviation (total deviation=0.0000), evaluation-positive counts (validation=224, test=224), and seed stability (mean phishing count std=0.8684) relative to alternatives. Larger validation/test fractions improve positive evaluation reliability at the cost of fewer training positives.

## Test-set governance (future freeze)

- **TEST:** untouched final evaluation; no tuning or model selection
- **VALIDATION:** hyperparameters, thresholds, model selection
- **TRAIN:** fitting; future class-ratio and positive-sufficiency experiments operate here only

## Corpus integrity

Input SHA-256: `6568ce10c53f65b1a41fb654828ba212ef2d2a6596e6da06beb46a7bdae5e614`  
Post-analysis SHA-256: `6568ce10c53f65b1a41fb654828ba212ef2d2a6596e6da06beb46a7bdae5e614`
