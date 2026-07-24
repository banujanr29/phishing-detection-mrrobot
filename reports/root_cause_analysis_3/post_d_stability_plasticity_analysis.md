# Post–Experiment D-dev Root-Cause Analysis: Stability, Plasticity, and the Promotion Gate

**Date:** 2026-07-24  
**Scope:** Analysis only — no code changes, no retraining, no protocol changes.  
**Primary question:** Why do RWR candidates appear to improve on the Hard regime (+0.014 ΔF1) while failing static validation promotion (−0.0068 ΔF1)?

**Data sources:** `reports/experiment_d/dev/` (D-dev artefacts), `reports/root_cause_analysis_3/` (this analysis), `reports/root_cause_analysis_2/` (prior FE v2 and adaptive corpus investigations), `datasets/ml/{train,validation}.csv`, implementation in `src/ml/experiment_d.py`.

---

## Executive Verdict

| Question | Answer |
|----------|--------|
| **1. Is +0.014 Hard improvement leakage-free?** | **No.** Regime evaluation rows are **100% contained** in the RWR candidate training corpus at every retrain. No future-label leakage, but **severe train/evaluation overlap**. |
| **2. What improves on Hard?** | Primarily **phishing recall** (pooled FN −171, TP +171 across 18×500 in-sample windows). |
| **3. What deteriorates on static validation?** | Primarily **precision** via **+102 false positives** on legitimate URLs (FN −5 only). |
| **4. Is this genuinely stability–plasticity?** | **Partially yes** — RWR increases plasticity toward high-prevalence Hard patterns at the cost of stability on low-prevalence validation. Hard +0.014 **overstates** generalization because it is in-sample. |
| **5. Is the promotion gate behaving as designed?** | **Yes.** It correctly rejects candidates that degrade held-out static validation F1. |
| **6. Strongest root cause?** | **Validation-distribution / class-prior mismatch** amplified by **FE v2 vector overlap**, manifesting as a **stability–plasticity trade-off** under an in-sample Hard diagnostic. |
| **7. Need another experiment?** | **No** for the core dissertation claim. Experiments A–D already provide sufficient evidence. |
| **8. Dissertation claims** | **Claim:** RWR removes tier dilution and shifts training toward current regime, inducing prior-sensitive decision shifts that can improve in-sample Hard fit but harm low-prevalence validation. **Do not claim:** RWR achieves leakage-free Hard generalization or that the +0.014 proves deployable Hard adaptation. |

---

## Part 1 — Verify the Hard-Regime Result

### How `regime_metrics.csv` was produced

Implementation (`src/ml/experiment_d.py`):

1. At each drift-triggered retrain at tier row `i`, a candidate XGBoost is trained on `original_train ∪ tail_10000(adaptive_history)`.
2. Immediately after training, `compute_regime_metrics()` evaluates **both deployed and candidate** on tier features `rows [max(0, i−499), i]` inclusive (500 rows when `i ≥ 499`).
3. Labels are stream `true_label` values already verified **before** the cycle; **no future rows** beyond `i` are used.
4. Metrics are stored per retrain in `regime_metrics.csv` with `regime_start_row`, `regime_end_row`, and embedded confusion counts.

### Overlap with candidate training

Audit (`regime_rwr_overlap_audit.csv`):

| Metric | Value |
|--------|------:|
| Mean overlap fraction (all 58 retrains) | **100%** |
| Mean overlap fraction (18 Hard retrains) | **100%** |
| Future-label leakage | **None** |
| Train/evaluation overlap | **Complete** |

**Mechanism:** Every verified sample through row `i` is appended to cumulative adaptive storage. RWR uses the last 10,000 adaptive rows. The regime window `[i−499, i]` lies entirely within the adaptive prefix `0…i` and, for all D-dev retrains, within the RWR tail. The candidate is therefore evaluated on observations **it was just trained on**.

### Classification

> **PARTIALLY CONTAMINATED** — specifically **train/evaluation overlap (in-sample evaluation)**.

- **Not** `VALID GENERALIZATION EVIDENCE` — the candidate sees the evaluation rows during training.
- **Not** `INVALID DUE TO LEAKAGE` in the strict temporal sense — labels beyond `i` are excluded.
- **Stronger than** mere descriptive correlation — confusion matrices show systematic FN↓ / FP↑ shifts consistent with prior shift, but magnitudes cannot be interpreted as out-of-sample Hard generalization.

**Implication:** Treat +0.014 as **upper-bound in-sample adaptation signal**, not independent evidence that RWR would improve on unseen Hard traffic.

---

## Part 2 — Static Validation vs Hard Stream Distribution

### Static validation (frozen promotion set)

| Statistic | Value |
|-----------|------:|
| Rows | 106,359 |
| Phishing | 6,515 (6.13%) |
| Legitimate | 99,844 (93.87%) |
| Source | Same ML split as NB05–NB07 (`datasets/ml/validation.csv`) |

Validation prevalence matches original training (6.13%) by design.

### Hard stream / Hard regime

| Statistic | Hard stream | RWR window (Hard-phase retrains) | Static validation |
|-----------|------------:|---------------------------------:|------------------:|
| Phishing prevalence | **81.81%** | **55.43%** (mean) | 6.13% |
| Mean url_length | 39.65 | — | 16.01 |
| Mean num_digits | 5.03 | — | 0.65 |
| Mean keyword_hit_count | 0.094 | — | 0.008 |
| Mean alpha_ratio | 0.773 | — | 0.875 |

Hard URLs are longer, more digit-dense, keyword-rich, and **13× higher phishing prevalence** than validation. RWR during Hard phase exposes candidates to ~**9× validation prevalence** (55% vs 6%).

Persisted stream context (D-dev summary) confirms Hard has highest difficulty, novelty, and uncertainty vs Easy/Medium.

**Conclusion:** Validation and Hard are **different evaluation worlds** — not a random split of the same distribution. The promotion gate measures world A; the Hard diagnostic measures world B.

---

## Part 3 — Error Transition Analysis

### A. Static validation (derived from aggregate promotion metrics)

| Transition component | Deployed → Candidate Δ |
|---------------------|----------------------:|
| TP | +5 |
| TN | −102 |
| **FP** | **+102** |
| FN | −5 |

Dominant transition: **deployed correct (TN) → candidate wrong (FP)** on legitimate URLs.

Approximate transition classes (aggregate):

| Class | Interpretation | Magnitude |
|-------|----------------|-----------|
| CC (correct→correct) | Stable correct | Majority unchanged |
| **CW (correct legit → FP)** | **Primary validation loss** | **+102 FP** |
| WC (missed phish → caught) | Small recall gain | +5 TP, −5 FN |
| WW | Residual errors | Reduced slightly |

### B. Hard regime (pooled 18 retrains × 500 rows, in-sample)

| Component | Deployed → Candidate Δ |
|-----------|----------------------:|
| TP | +171 |
| TN | −16 |
| FP | +16 |
| **FN** | **−171** |

Per-retrain mean (500-row windows): **−9.5 FN**, **+0.9 FP**.

Dominant Hard transition: **deployed wrong (FN) → candidate correct (TP)** on phishing URLs.

**Where candidate gains:** High-prevalence Hard phishing recall (in-sample).  
**Where candidate loses:** Low-prevalence validation legitimate specificity (+102 FP).

---

## Part 4 — Confusion-Matrix Decomposition

### Static validation (106,359 rows)

| Model | TP | TN | FP | FN | Precision | Recall | F1 |
|-------|---:|---:|---:|---:|----------:|-------:|---:|
| Deployed | 5,709 | 99,710 | 134 | 806 | 0.977 | 0.876 | **0.924** |
| Candidate (last retrain) | 5,714 | 99,608 | **236** | 801 | **0.960** | 0.877 | **0.917** |

**Static F1 loss driver:** **Precision loss** (+102 FP) slightly exceeds **recall gain** (−5 FN).

### Hard regime (pooled 9,000 in-sample evaluations)

| Model | TP | TN | FP | FN | Precision | Recall | F1 |
|-------|---:|---:|---:|---:|----------:|-------:|---:|
| Deployed | 5,458 | 1,534 | 68 | 1,940 | 0.988 | 0.738 | 0.845 |
| Candidate | 5,629 | 1,518 | 84 | **1,769** | 0.985 | **0.761** | **0.859** |

**Hard F1 gain driver:** **Recall gain** (−171 FN, +171 TP) with small FP cost (+16).

### Evidence sentence

> **The candidate gains on the Hard regime primarily because it converts previously missed phishing URLs to true positives (FN→TP), while it loses on static validation primarily because it converts previously correct legitimate URLs to false positives (TN→FP).**

---

## Part 5 — Probability / Threshold Analysis

Threshold fixed at **0.5** (unchanged).

### Deployed model on Hard stream (online predictions)

| True class | Mean P(phishing) | Median | % predicted phishing |
|------------|-----------------:|-------:|---------------------:|
| Legitimate (0) | Low (long-tail) | ~0 | Small |
| Phishing (1) | High | ~0.95+ | Majority |

(Exact values in `hard_stream_deployed_probability_summary.csv`.)

### Candidate-induced shifts (inferred from confusion changes)

| Set | Precision Δ | Recall Δ | Interpretation |
|-----|-------------|----------|----------------|
| Static validation | **−0.0167** | +0.0008 | More URLs pushed above 0.5 → **phishing-oriented shift** |
| Hard regime (in-sample) | −0.0024 | **+0.0231** | More phishing scores cross threshold |

RWR training on 55% phishing prevalence (Hard phase) plausibly **raises phishing logits** for structurally similar FE v2 vectors, causing:

- More Hard phish caught (FN↓) — visible in contaminated diagnostic
- More validation legit flagged (FP↑) — drives promotion failure

**No threshold change is implied or recommended.** The effect is **prior/calibration shift under fixed 0.5**, not a broken comparator.

---

## Part 6 — Class-Prior Effect

| Corpus | Phishing prevalence |
|--------|--------------------:|
| Original training | 6.13% |
| Static validation | 6.13% |
| RWR window (overall mean) | 33.0% |
| RWR window (Hard-phase mean) | **55.4%** |
| Hard stream | **81.8%** |
| Hard regime eval windows (mean) | ~75–84% (varies by row) |

RWR exposes candidates to **substantially higher phishing density** than validation. With **unweighted** XGBoost (PPAW off), the combined 860k-row corpus is still original-dominated, but the **10k adaptive tail** during Hard is majority-phishing.

**Consistency with observations:**

| Effect | Consistent with prior shift? |
|--------|------------------------------|
| Hard FN reduction | **Yes** |
| Validation FP increase | **Yes** |
| Validation recall flat (+0.08pp) | **Yes** — original corpus dominates weight |
| Zero promotions | **Yes** — validation is low-prevalence gate |

Prior shift alone does not prove causality, but **error transitions align** with prior-shift predictions.

---

## Part 7 — Feature-Space Effect

From FE v2 analysis (`root_cause_analysis_2/feature_space_analysis.md`) and this study:

| Metric | Value |
|--------|------:|
| Hard unique FE v2 vectors | 4,216 |
| Validation unique vectors | 3,702 |
| **% Hard vectors present in original train** | **62.6%** |
| **% Validation vectors present in original train** | **98.7%** |
| Label conflicts (Hard vs train on shared vectors) | **257 (20.2% of shared)** |

Hard introduces **novel FE v2 vectors** (37.4% unseen) *and* revisits train vectors with **conflicting labels** (PhiUSIIL polarity / domain shift).

Because FE v2 is coarse (18 low-resolution features, 98% train redundancy), adaptation steps that increase phishing scores for Hard-like vectors can **propagate to validation URLs sharing those vectors** — even though validation URLs look structurally closer to Tranco-dominant training.

**Representational ceiling:** FE v2 cannot separate “Hard-phish-like” from “validation-legit-like” when they collapse to identical vectors.

---

## Part 8 — Stability–Plasticity Assessment

| Dimension | Evidence |
|-----------|----------|
| **Plasticity** | RWR shifts corpus to 95% Hard; in-sample Hard recall +2.3pp; FN↓ |
| **Stability** | Static validation F1 −0.68pp; FP +102; precision −1.7pp |
| **D vs A** | Paired candidate F1 Δ ≈ 0 — RWR does not fix validation margin |

**Assessment:** Experiment D demonstrates a **genuine stability–plasticity tension**, but:

1. Plasticity evidence on Hard is **in-sample** (100% overlap).
2. Stability loss on validation is **out-of-sample** (validation never enters training).

Therefore the trade-off is **real for the promotion gate**; the Hard “win” is **optimistically biased**.

Alternative explanations (calibration, partial forgetting) are **secondary** — the original 850k-row corpus is always included; this is not catastrophic forgetting but **prior-sensitive reweighting via tail samples**.

---

## Part 9 — Promotion-Gate Assessment

Rule: `candidate_validation_F1 > deployed_validation_F1` (frozen).

| Question | Answer |
|----------|--------|
| 1. Behaving correctly per design? | **Yes** — rejects −0.0068 ΔF1 candidates consistently. |
| 2. Protecting historical/global performance? | **Yes** — blocks +102 FP regression on validation. |
| 3. Inherently favors stability over shifted-regime adaptation? | **Yes** — validation is static, low-prevalence, FE v2–similar to training. |
| 4. Can shifted-regime improvement coexist with rejection? | **Yes** — demonstrated (in-sample Hard ↑, validation ↓). |
| 5. Is Hard evidence strong enough to claim unfair rejection? | **No** — Hard metric is contaminated; validation degradation is clean. |

The gate is **not wrong**; it encodes Definition A (Section 10).

---

## Part 10 — What Does Adaptive Success Mean?

| Definition | D-dev outcome | Consistency with project |
|------------|---------------|--------------------------|
| **A — Global static-validation F1 must improve** | **Fails** (0 promotions) | **Primary frozen protocol** (NB09 plan §5, §214) |
| **B — Regime improvement within degradation bound** | Hard in-sample ↑, validation ↓ beyond bound | Discussed as **secondary diagnostic only** |
| **C — Both must improve** | Fails | Strict; not the frozen rule |

**Project methodology:** Promotion = operational success on **static validation** (Definition A). Stream/regime metrics are **explicitly secondary** (`NB09_Evaluation_Plan.md` §197–214).

| Term | Meaning in this project |
|------|-------------------------|
| **Operational promotion success** | Validation F1 improvement → deploy |
| **Evidence of adaptive learning** | Measurable shift in errors on stream/regime — may exist without promotion |

D-dev shows **adaptive learning signal** (prior-sensitive error shifts) without **operational success**.

---

## Part 11 — Root-Cause Ranking

| Mechanism | Strength | Rationale |
|-----------|----------|-----------|
| **Static-validation distribution mismatch** | **HIGH** | 6% vs 82% prevalence; different FE v2 profile; gate uses validation only |
| **Stability–plasticity trade-off** | **HIGH** | FP↑ validation, FN↓ Hard (in-sample); fixed threshold amplifies |
| **Class-prior shift (RWR window)** | **HIGH** | Hard-phase RWR 55% phishing vs 6% validation |
| **FE v2 representational limitation** | **MEDIUM–HIGH** | 62% Hard vectors in train, 257 conflicts; coarse features propagate shifts |
| **Cumulative-history dilution** | **LOW** (for D-dev failure) | RWR **fixed** dilution; D ≈ A on validation → dilution was not the remaining blocker |
| **Insufficient adaptive influence** | **MEDIUM** | 10k/860k ≈ 1.2% of rows — tail may be too weak to move validation much, but enough to add FP |
| **Duplicate/redundant data** | **LOW** | Pre-existing; RWR reduces duplicate mass vs Experiment A |
| **PPAW weighting assumptions** | **LOW** | PPAW disabled in D-dev |
| **Threshold/calibration alone** | **MEDIUM** | Fixed 0.5 + score shift explains FP burst without invoking new features |
| **Catastrophic forgetting** | **LOW** | Original train always included; degradation pattern is FP not broad collapse |

---

## Part 12 — Decision for the Project

### 1. Defensible explanation for 0 promotions?

**Yes.** Candidates systematically add **~102 false positives** on static validation while producing negligible paired improvement vs Experiment A. The promotion gate correctly rejects them.

### 2. Is another adaptive algorithm experiment scientifically necessary?

**No**, for the core research question. Experiments A–D collectively show:

- **A:** Cumulative history + unweighted retrain → 0 promotions; Hard diluted
- **B (MAGG):** Growth gating — tested
- **C (PPAW):** Prior reweighting — tested
- **D (RWR):** Recency window → removes dilution, **does not pass validation gate**

### 3. Sufficient for dissertation?

**Yes**, provided claims are calibrated (Section 8 verdict).

### 4. If one final experiment were needed (NOT recommended)

**Research question:** Does explicit prior correction (e.g. PPAW) **combined with** RWR reduce validation FP while retaining Hard responsiveness?

**Minimal design:** D-dev protocol + PPAW on; same gate. **Not implemented here** — only justified if examiners require one combined intervention; current evidence suggests diminishing returns.

### 5. Another experiment NOT necessary?

**Correct.** Document the mechanism and stop adaptive algorithm exploration.

---

## Artefacts Produced

| File | Description |
|------|-------------|
| `regime_rwr_overlap_audit.csv` | 100% train/eval overlap proof |
| `validation_vs_hard_distribution.csv` | Prevalence and sample counts |
| `feature_distribution_comparison.csv` | FE v2 means validation vs Hard |
| `confusion_matrix_comparison.csv` | TP/TN/FP/FN decomposition |
| `error_transitions.csv` | Static validation aggregate shifts |
| `error_transitions_hard_regime_aggregate.csv` | Per-retrain Hard shifts |
| `probability_shift_summary.csv` | Precision/recall deltas |
| `feature_overlap_summary.csv` | Vector overlap Hard/train/validation |
| `figures/hard_regime_train_overlap.png` | Overlap visualization |
| `figures/prevalence_comparison.png` | Prevalence bar chart |

---

## Concise Final Verdict

1. **+0.014 Hard improvement is not leakage-free** — it is **in-sample** (100% overlap with RWR training rows).  
2. **Hard gains:** phishing **recall** (FN→TP), mean **−9.5 FN per 500-row window**.  
3. **Validation losses:** legitimate **specificity** (TN→FP), **+102 FP** total.  
4. **Stability–plasticity:** **Yes**, with Hard evidence **optimistically biased**.  
5. **Promotion gate:** **Correct by design**; protects low-prevalence validation.  
6. **Strongest root cause:** **Distribution/prior mismatch** + **FE v2 coupling**, not failure to implement RWR.  
7. **Another experiment:** **Not required** for valid dissertation conclusions.  
8. **Dissertation:** Report the **mechanism and trade-off**; do **not** claim RWR enables deployable adaptation under the frozen gate.

---

*Analysis runner: `reports/root_cause_analysis_3/_analysis_runner.py` (one-off, reproducible).*
