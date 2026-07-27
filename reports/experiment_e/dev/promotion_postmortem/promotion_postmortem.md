# Experiment E-dev — Promotion Post-Mortem

## Executive summary

- **Promotions:** 9 (1 Medium, 8 Hard, 0 Easy)
- **Mean promoted ΔRecent F1:** 0.004112 (median 0.003012)
- **Promoted ΔRecent F1 range:** [0.001156, 0.018477]
- **Microscopic promotions (ΔRecent F1 < 0.001):** 0
- **Sequential δ accumulation vs v1.0:** False
- **Evidence classification:** WEAK POSITIVE EVIDENCE
- **Full Experiment E recommendation:** DO NOT RUN FULL EXPERIMENT E
- **Bootstrap CIs excluding zero (lower bound > 0):** 0/9

## SAFE TO CLAIM

- DDAP executed 57/57 leakage-free dual-distribution evaluations with zero overlap.
- The pre-registered promotion rule produced selective promotions (9) vs rejections (48).
- Promotions clustered under distribution shift (Hard tier) consistent with adaptive intent.
- Historical non-inferiority held stepwise; no single promotion violated the δ gate.

## NOT SAFE TO CLAIM

- That promoted models are *significantly* more accurate in a inferential sense without wider holdouts.
- That mean ΔRecent F1 (+0.000565 over all evals) implies large operational gain.
- That 500-sample holdouts eliminate promotion noise — several gains are 1–3 sample flips.
- That persistence on unseen blocks always exceeds the promotion block (mixed subsequent performance).
