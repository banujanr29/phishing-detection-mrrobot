# Experiment F Pre-Registration — External DDAP Validation

## Status

Experiment F is an **external validation** of the already-frozen DDAP policy
developed in Experiment E (PhiUSIIL stream). **No parameter may be tuned**
using Experiment F outcomes.

## Research question

Can frozen DDAP transfer to an independent chronological DeepURLBench stream
while preserving historical model performance?

## Frozen stream

- Path: `data/external/deepurlbench/deepurlbench_external_frozen.parquet`
- SHA-256: `496adde22e57a4f7e5f0e90d5f534f2de4d47b6b701775b5fd6b80fe257e8640`
- Rows: 50241

## Frozen DDAP parameters

- RWR W = 10000
- Holdout H = 500
- δ = 0.004945
- Threshold = 0.5
- PPAW = OFF

## δ rationale

δ=0.004945 established during Experiment E DDAP development; carried forward unchanged so DeepURLBench remains external validation, not a tuning dataset.

## Starting model

- `v1.0` original supervised champion
- NOT Experiment E final v1.9

## Promotion rule

overlap_count==0 AND candidate_recent_F1 > deployed_recent_F1 AND candidate_historical_F1 >= deployed_historical_F1 - delta

## Retraining corpus

original_train ∪ latest W=10000 eligible external adaptive rows

- PhiUSIIL history excluded: True
