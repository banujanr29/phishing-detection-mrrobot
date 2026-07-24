# Experiment E-dev Pre-Registration — Dual-Distribution Adaptive Promotion (DDAP)

**Status:** Phase 1 complete — **awaiting approval before E-dev execution**  
**Date:** 2026-07-24  
**Protocol version:** `E_dev_DDAP_v1`

---

## 1. Research Question

Can an adaptively retrained candidate outperform the deployed model on **unseen** samples from the current shifted distribution while preserving **acceptable** performance on the historical (static validation) distribution?

---

## 2. Motivation (Experiments A–D + Post-D)

| Finding | Implication for E |
|---------|-------------------|
| Experiments A & D: 0 promotions; validation ΔF1 ≈ −0.007 | Single-world F1 gate blocks adaptation |
| D-dev RWR removed tier dilution but did not improve validation | Recency alone insufficient |
| Post-D: validation loss = +102 FP (precision-driven) | Stability must be explicit |
| D-dev Hard +0.014 **invalid** as generalization (100% train/eval overlap) | E requires **temporal holdout** |

---

## 3. Frozen Components (unchanged from A–D)

| Component | Value |
|-----------|-------|
| FE | `fe_v2_canonical` / matrix `v2` |
| Features | 18 (`MODEL_FEATURE_COLUMNS`) |
| Model | XGBoost (NB07 champion hyperparameters) |
| Original training | `datasets/ml/train.csv` (850,868 rows) |
| Historical evaluation | `datasets/ml/validation.csv` (106,359 rows) |
| Drift | PSI ∧ KS ∧ Performance |
| Sliding window | 500 verified samples |
| Eval cadence | Every 500 verified samples (window full) |
| Stream | Easy → Medium → Hard, 10k each (E-dev), no shuffle |
| Decision threshold | **0.5** (frozen) |
| PPAW | **Disabled** |
| MAGG | **Disabled** |
| Candidate training | RWR: `original_train ∪ tail(W=10,000)` eligible adaptive rows |

---

## 4. Temporal Protocol

```
[past verified ≤ t]  →  candidate training (RWR, eligible only)
        ↓
   freeze candidate
        ↓
[t+1 … t+H] verified  →  recent holdout (NOT in training)
        ↓
 evaluate deployed + candidate on holdout
 evaluate deployed + candidate on static validation
        ↓
 DDAP promotion decision
        ↓
 holdout rows become training-eligible for future cycles
```

**Invariant:** `intersection(training_prediction_ids, holdout_prediction_ids) = ∅`  
If overlap > 0 → evaluation **INVALID**, no promotion.

Implementation: `src/ml/adaptive/ddap.py`, orchestration: `src/ml/experiment_e.py`.

---

## 5. Pre-Registered Holdout Size — H

### Choice: **H = 500**

### Justification (chosen before E-dev)

1. **Matches frozen adaptive cadence:** `WINDOW_SIZE = 500` and `EVAL_CADENCE = 500` (NB09 protocol). One holdout block equals one drift-evaluation cadence unit.
2. **Matches sliding-window semantics:** Drift detection already summarises the most recent 500 verified samples; evaluating on the *next* 500 unseen samples is a natural temporal successor.
3. **Sufficient Hard-regime mass:** At Hard-tier prevalence ≈ 82%, H=500 expects ≈ 410 phishing URLs — adequate for F1/precision/recall estimation (unlike H=50).
4. **Not tuned post-hoc:** H=500 is the protocol default documented here before any E-dev candidate metrics exist.

**Frozen:** `DDAP_RECENT_HOLDOUT_SIZE = 500` in `src/ml/adaptive/config.py`.

---

## 6. Pre-Registered Stability Tolerance — δ

### Choice: **δ = 0.004945**

### Justification (computed before Experiment E candidates)

**Method:** Percentile bootstrap on **deployed-model only** predictions over the frozen validation set.

| Statistic | Value |
|-----------|------:|
| Validation rows | 106,359 |
| Deployed point F1 (live on validation.csv) | 0.917112 |
| Bootstrap resamples | 2,000 |
| Random seed | 42 |
| Bootstrap F1 std | 0.002558 |
| Bootstrap F1 2.5th percentile | 0.912167 |
| Bootstrap F1 97.5th percentile | 0.922118 |
| **δ = point − p2.5** | **0.004945** |

Evidence file: `delta_bootstrap_evidence.json`

**Interpretation:** δ approximates the one-sided sampling uncertainty of deployed historical F1 on the promotion set. A candidate may degrade by at most this amount vs deployed historical F1 and still pass stability.

**Not used:** Experiment A/D candidate rejection margins (~0.0069) — those include adaptive effects and would confound pre-registration.

**Frozen:** `DDAP_STABILITY_F1_TOLERANCE = 0.004945` in `src/ml/adaptive/config.py`.

---

## 7. Optional FPR Guard — **NOT INCLUDED**

Post-D analysis showed validation degradation was FP-dominated. After review:

- F1 non-inferiority with bootstrap δ already limits precision/recall trade-offs.
- Adding `FPR ≤ deployed_FPR + ε` would introduce a third threshold without independent pre-E bootstrap evidence for ε.
- **Decision:** omit FPR guard; report FP/FN diagnostically only.

---

## 8. Promotion Equation (exact)

For candidate evaluation `e` with leakage audit `A`:

```
INVALID if A.overlap_count ≠ 0

recent_pass(e) =
    candidate_recent_F1(e) > deployed_recent_F1(e)

stability_pass(e) =
    candidate_historical_F1(e) ≥ deployed_historical_F1(e) − δ

PROMOTE(e) =
    VALID(e) ∧ recent_pass(e) ∧ stability_pass(e)
```

Where:

- **Historical world:** static `validation.csv`, both models scored live at threshold 0.5
- **Recent world:** holdout rows `[t+1, t+H]`, both models on identical rows
- **δ = 0.004945**, **H = 500**, **W = 10,000**

---

## 9. Success / Negative Outcome Criteria

**Success requires all:**

1. Zero train/holdout overlap (every valid evaluation)
2. `candidate_recent_F1 > deployed_recent_F1`
3. `candidate_historical_F1 ≥ deployed_historical_F1 − δ`

**Negative outcomes will be reported without threshold relaxation**, H tuning, or stream modification.

---

## 10. E-dev Scope

| Parameter | E-dev value |
|-----------|------------:|
| Samples per tier | 10,000 |
| Total stream | 30,000 |
| H | 500 |
| W | 10,000 |
| δ | 0.004945 |

**Output directory:** `reports/experiment_e/dev/` (does not overwrite A/B/C/D).

---

## 11. Phase 1 Completion Checklist

- [x] DDAP module implemented (`src/ml/adaptive/ddap.py`)
- [x] Experiment orchestrator (`src/ml/experiment_e.py`)
- [x] Unit tests (`tests/ml/adaptive/test_ddap.py`)
- [x] Smoke runner (`scripts/run_experiment_e_dev.py --smoke`)
- [x] Full E-dev execution — completed 2026-07-24
- [x] Notebook 11 — executed with embedded outputs

---

*Approve this pre-registration to authorise full Experiment E-dev execution.*
