# Notebook 09 Evaluation Plan

**Project:** Adaptive Phishing Detection Framework  
**Purpose:** Experimental evaluation methodology for progressive Easy → Medium → Hard streaming under the frozen adaptive protocol  
**Status:** Methodology only — Notebook 09 not implemented  
**Date (UTC):** 2026-07-22  
**Stream artefacts:** `reports/stream_difficulty/{easy,medium,hard}_stream.csv` (frozen; do not repartition)

---

## 0. Scope and non-goals

This plan defines **what to measure and how to interpret** adaptive learning on the constructed streams.

**Must not change:** FE v2, XGBoost champion recipe, adaptive drift rule (PSI ∧ KS ∧ Performance), F1 promotion, window size (500), retrain corpus (original ∪ all adaptive), stream tier construction.

**Adaptive protocol remains scientifically unchanged.** Evaluation reporting is layered *around* the protocol so class-mix and difficulty confounds do not masquerade as adaptation effects.

---

## 1. Stream characteristics review (confound analysis)

| Property | Easy | Medium | Hard | Confound risk |
|----------|-----:|-------:|-----:|---------------|
| n | 78,599 | 78,598 | 78,598 | Low (balanced length) |
| Mean difficulty | 0.133 | 0.326 | 0.502 | Intended treatment |
| Phishing prevalence | **19.8%** | **23.5%** | **85.2%** | **High** — metrics sensitive to base rate |
| Pre-adaptation error rate | 0.196 | 0.202 | **0.169** | **High** — Hard is not “worst accuracy” |
| Pred. phishing rate | 0.002 | 0.033 | 0.695 | High — prediction policy vs prevalence |
| Avg confidence | 0.999 | 0.992 | 0.943 | Medium — Hard more uncertain |
| Avg novelty (IF) | 0.335 | 0.388 | 0.590 | Intended (OOD intensity) |
| Novelty pct vs train | 0.265 | 0.644 | 0.947 | Intended |

### Critical interpretation warnings

1. **Hard ≠ highest error.** Hard has the *lowest* static error (0.169) but extreme phishing prevalence (85%). Comparing raw Accuracy across tiers without prevalence context is **invalid**.
2. **Difficulty ≠ label noise.** Tiers were built from novelty + uncertainty, not from errors. Adaptation may improve recall/F1 while Accuracy moves non-monotonically.
3. **Class prior shift across tiers** will change Precision/Recall trade-offs even if the decision surface is fixed. Any “improvement” claim must be **within-tier** (before vs after adaptation on the same tier) and/or use **prevalence-aware** metrics.
4. **Easy/Medium under-predict phishing** (pred rates 0.2% / 3.3% vs true ~20–23%) → high FN risk; Hard over-represents phishing → FP/FN structure differs.
5. **Drift/retrain frequency** may correlate with novelty and prevalence, not only with “true concept drift.” Report cycle counts per tier alongside metrics.

---

## 2. Evaluation design principles

1. **Within-tier causal contrast (primary):** For each tier, compare **static champion (no adaptive updates)** vs **adaptive protocol** on the *same* ordered stream.
2. **Never rank tiers by Accuracy alone.** Rank/report F1, PR-AUC, and FN/FP with prevalence.
3. **Log stream context every time a metric is reported:** phishing prevalence, n, difficulty mean, novelty mean, uncertainty mean.
4. **Separate adaptation activity from predictive quality:** retrain/promotion counts are process metrics, not substitutes for F1.
5. **Hold validation promotion rule fixed:** candidate validation F1 > current F1 (already frozen); still *report* validation F1 of candidates for auditability.
6. **One frozen cadence for NB09:** e.g. call `evaluate_adaptive_cycle` only when the sliding window is full, after each verified batch of size *k* (choose *k* once and document). Do not tune cadence to maximise promotions.

### Recommended experimental arms (minimum)

| Arm | Description |
|-----|-------------|
| A0 Static | Deployed XGBoost; log predictions; **no** verify→adapt cycles (or verify for metrics only without `evaluate_adaptive_cycle`) |
| A1 Adaptive | Full frozen protocol: verify → window → conjunctive drift → retrain → F1 promote |

Optional later (not required for first NB09): A0 vs A1 on concatenated Easy→Medium→Hard continuous stream vs per-tier resets.

---

## 3. Metrics collected **before adaptation** (per stream tier)

Record at stream start, using the **current deployed model** (bootstrap v1.0 or last promoted), **before** any adaptive update on that tier.

### 3.1 Stream context (mandatory covariates)

| Metric | Rationale |
|--------|-----------|
| n_samples | Stage size |
| class_distribution / phishing_prevalence | Base-rate confound control |
| difficulty_score {min, max, mean, median} | Confirm tier identity |
| mean novelty / novelty percentile | OOD intensity |
| mean uncertainty / mean confidence | Model-centric difficulty |
| predicted_phishing_rate (static) | Policy vs prevalence gap |

### 3.2 Static predictive quality (primary + supporting)

| Metric | Role | Rationale |
|--------|------|-----------|
| **F1** | **Primary** | Aligns with NB07/promotion; balances P/R under shifting priors |
| **PR-AUC** | **Primary** (when scores available) | Prevalence-robust ranking quality for phishing |
| **Recall** | **Primary** (phishing) | Security-relevant; Easy/Medium likely FN-heavy |
| Precision | Supporting | Interprets FP cost; unstable under prior shift |
| Accuracy | Supporting only | Misleading across 20% vs 85% phishing tiers |
| ROC-AUC | Supporting | Useful but less informative under extreme imbalance than PR-AUC |
| Confusion matrix, FP, FN | Supporting / diagnostic | Explains P/R moves |
| Mean confidence on correct vs incorrect | Supporting | Calibration / failure mode |

**Definition:** Compute on the full tier in original order with a single frozen model state (pre-adaptation snapshot for that tier).

---

## 4. Metrics collected **after each adaptive cycle**

A “cycle” = one invocation of `evaluate_adaptive_cycle` that reaches drift evaluation (window full). Persist via existing `reports/adaptive/` artefacts plus a NB09 cycle table.

### 4.1 Process / protocol metrics (mandatory)

| Metric | Rationale |
|--------|-----------|
| cycle_index, stream_tier, timestamp | Traceability |
| window_count, window_full | Cadence compliance |
| PSI summary (avg/max, drifted feature count/names) | Distribution evidence |
| KS summary (avg/max KS, significant feature count) | Statistical evidence |
| performance_summary (window Acc/P/R/F1) | Serving-window quality |
| psi_trigger, ks_trigger, performance_trigger | Which conjuncts fired |
| drift_detected | Gate outcome |
| retraining_triggered | Adaptation attempt |
| candidate_created / rejected / promoted | Promotion funnel |
| current_model_version | Version lineage |
| adaptive_dataset_size | Growing train mass |
| candidate validation metrics (Acc/P/R/F1/ROC-AUC) | Why promote/reject |
| comparison ΔF1 (candidate − current) | Promotion margin |

### 4.2 Optional snapshot after promotion only

| Metric | Rationale |
|--------|-----------|
| Post-promotion quick-check F1 on **held buffer** or next *m* stream samples | Early signal; not a substitute for end-of-stream eval |

Do **not** retune thresholds using these snapshots.

---

## 5. Metrics collected **after each stream** (end of Easy / Medium / Hard)

### 5.1 End-of-stream predictive quality (same metric set as §3.2)

Compute on **all labels in the tier** under the **final model state** after finishing that tier’s adaptive run (Arm A1), and identically under Arm A0 for contrast.

| Contrast | Meaning |
|----------|---------|
| A1 − A0 ΔF1, ΔRecall, ΔPR-AUC | Adaptive benefit **within tier** |
| A1 − A0 ΔAccuracy | Report but do not primary-rank |
| A1 − A0 ΔFP, ΔFN | Error-type shift |

### 5.2 End-of-stream adaptation activity

| Metric | Rationale |
|--------|-----------|
| n_cycles_evaluated | Exposure to drift checks |
| n_retraining_events | How often AND-gate opened |
| n_promotions / n_rejections | Selection pressure |
| final_model_version | Outcome |
| final_adaptive_dataset_size | Data absorbed |
| mean window F1 over cycles | Serving stability |

### 5.3 Prevalence-conditioned reporting (required narrative table)

For each tier × arm, always print:

`phishing_prevalence | F1 | Precision | Recall | PR-AUC | FN | FP | n_promotions`

This is the **dissertation-facing** summary that prevents Accuracy-only misreadings.

---

## 6. Recommended plots and visualisations

| Plot | Purpose |
|------|---------|
| 1. Prevalence bar chart (Easy/Med/Hard) | Make the main confound visible |
| 2. Static vs Adaptive F1 (grouped bars per tier) | Primary result |
| 3. Static vs Adaptive Recall & Precision (faceted) | Security vs alert burden |
| 4. PR curves per tier (A0 vs A1) | Ranking quality under imbalance |
| 5. Confusion matrices 2×3 (tier × arm) | FP/FN structure |
| 6. Cumulative promotions / retrains vs sample index | Adaptation activity timeline |
| 7. Window F1 / PSI max / KS max over cycles | Drift evidence over time |
| 8. Difficulty / novelty / uncertainty distributions by tier | Confirm stream construction |
| 9. ΔF1 (A1−A0) vs phishing prevalence (scatter of 3 tiers) | Discuss prior–benefit interaction |
| 10. Version timeline (v1.0 → v1.k) annotated by tier | Provenance |

Avoid plots that only show Accuracy across tiers without prevalence annotation.

---

## 7. Primary vs supporting metrics

### Primary research metrics (answer the research question)

1. **Within-tier ΔF1 (Adaptive − Static)**  
2. **Within-tier ΔRecall (phishing)**  
3. **Within-tier ΔPR-AUC** (if probabilities logged throughout)  
4. **Promotion / retrain counts per tier** (process outcome of the frozen AND-gate)  
5. **Drift trigger composition** (how often PSI/KS/Perf fire jointly vs partially)

### Supporting metrics (interpretation / dissertation honesty)

- Accuracy, Precision, ROC-AUC  
- Confusion matrix, FP, FN  
- Class distribution / phishing prevalence (covariates)  
- Confidence / uncertainty / novelty means  
- Window statistics, adaptive dataset size  
- Candidate validation metrics and ΔF1 margins  
- Model version lineage  

### Explicitly secondary / caution metrics

- **Cross-tier Accuracy ranking** — not a success criterion  
- **Cross-tier raw F1 ranking without prevalence** — interpret with care  

---

## 8. Confounding variables to discuss in the dissertation

1. **Phishing prevalence shift** (20% → 23% → 85%) across difficulty tiers.  
2. **Difficulty definition** (novelty + uncertainty) ≠ error rate; Hard is OOD/phishing-heavy, not necessarily “hardest to classify.”  
3. **Prediction base-rate mismatch** on Easy/Medium (model predicts almost all legitimate).  
4. **Conjunctive drift gate** may fire more on Hard due to novelty/performance window effects correlated with prior.  
5. **Growing adaptive dataset** carries Easy/Medium samples into Hard retrains (ordered progressive design) — cumulative contamination vs benefit.  
6. **Validation-based promotion** uses the static ML validation split, not stream labels — scientifically intentional but distinct from stream F1.  
7. **Window size 500** vs tier length ~78k — many cycles possible; cadence choice affects event counts.  
8. **Label verification assumption** — NB09 supplies ground truth; real deployment would not.

---

## 9. Suggested NB09 reporting skeleton (artefacts)

```
reports/adaptive_nb09/
  protocol_freeze.json          # cadence, arms, seeds, versions
  per_tier/
    easy/{static_metrics,adaptive_metrics,cycles.csv,end_summary.json}
    medium/...
    hard/...
  contrasts/
    adaptive_minus_static.csv   # Δ metrics per tier
  figures/
    ...
```

Cycle rows should join to existing `reports/adaptive/{cycles,drift,promotions}/` when persistence is enabled.

---

## 10. Risks to experimental validity

| Risk | Mitigation in this plan |
|------|-------------------------|
| Declaring Hard “better” because Accuracy is higher | Primary = within-tier ΔF1/Recall/PR-AUC + prevalence tables |
| Tuning cadence until promotions look good | Freeze cadence before runs |
| Comparing tiers as if i.i.d. same prior | Never; always condition on prevalence |
| Using only window F1 as success | Window F1 is a drift *input*; end-of-stream metrics are outcomes |
| Silent FE/model changes mid-NB09 | Protocol freeze document; FE v2 contract asserts already in pipeline |
| Interpreting more promotions as better adaptation | Report as process metric; judge by predictive Δ |

---

## 11. Confirmation

- Stream CSVs are **not** modified or repartitioned by this plan.  
- Adaptive algorithm, drift rule, promotion rule, FE v2, and XGBoost are **unchanged**.  
- This document only specifies **evaluation methodology** for Notebook 09.

---

## 12. Metric rationale (concise)

| Metric | Why collect |
|--------|-------------|
| F1 | Matches promotion/selection protocol; balances errors |
| Recall | Phishing miss cost; Easy/Medium under-prediction |
| Precision | Alert burden; shifts with prevalence |
| PR-AUC | Ranking under imbalance (esp. Hard) |
| ROC-AUC | Threshold-free supplement |
| Accuracy | Familiar but confound-prone — supporting only |
| CM / FP / FN | Mechanistic explanation of P/R |
| Prevalence / class dist. | Essential covariates |
| Novelty / uncertainty / confidence | Link streams to difficulty construction |
| PSI/KS/Perf triggers | Audit frozen AND-gate |
| Retrain / promote counts | Adaptation intensity |
| Adaptive dataset size / window stats | Protocol state transparency |
