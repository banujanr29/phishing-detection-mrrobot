# Pre-Retraining Gate Recommendation (Experiment A Follow-up)

**Project:** Adaptive Phishing Detection Framework  
**Status:** Analysis only — **no protocol implementation**  
**Date (UTC):** 2026-07-22  
**Evidence base:** Notebook 09 Experiment A (`reports/nb09/`), rejection analysis (`reports/nb09/rejection_analysis/`)

---

## 0. Non-negotiable constraints

This recommendation **must not** alter:

| Frozen component | Status |
|------------------|--------|
| FE v2 (`fe_v2_canonical` / matrix `v2`) | Unchanged |
| XGBoost champion recipe | Unchanged |
| Promotion rule (`candidate_f1 > current_f1`) | Unchanged |
| Drift detection (PSI ∧ KS ∧ Performance) | Unchanged |

Any new control must sit **after** drift is declared and **before** `RetrainingEngine.train_candidate_model`, as an optional **pre-retraining gate**. Drift cycles, artefacts, and serving behaviour remain intact when the gate suppresses a retrain.

---

## 1. Experiment A facts that motivate a gate

| Quantity | Value |
|----------|------:|
| Adaptive cycles evaluated | 471 |
| Drift-positive cycles | 336 |
| Retraining events | 336 |
| Promotions | 0 |
| Rejections | 336 |
| Mean ΔF1 (candidate − deployed) | ≈ **−0.00691** |
| Max candidate F1 observed | 0.9179 |
| Deployed F1 (gate target) | 0.9239 |
| Mean retrain cycle wall time | ≈ **13.1 s** |
| Mean non-retrain cycle wall time | ≈ **1.8 s** |
| Share of cycle time spent in retrain cycles | ≈ **94.7%** (4403 s / 4651 s) |

### Workflow bottleneck (current)

```
verify sample → (cadence) evaluate_adaptive_cycle
    → window full?
        → detect_drift (PSI ∧ KS ∧ Perf)     [cheap relative to train]
        → if drift: train XGBoost on original ∪ all adaptive   [DOMINANT COST]
        → compare F1 → promote or reject
```

In Experiment A, **every drift-positive cycle immediately retrained**. Because evaluation cadence = `WINDOW_SIZE` = 500, and Easy/Medium almost always triggered conjunctive drift, the system effectively **refit XGBoost every 500 newly verified URLs**.

### Evidence of redundant refits

Between consecutive retrains:

- Adaptive dataset growth is **500 samples in 329 / 335** intervals (median growth = one window).
- Absolute change in **candidate validation F1** has median ≈ **0.00019**; **87%** of consecutive pairs differ by &lt; 0.0005; **99%** by &lt; 0.001.

Interpretation: successive candidates are nearly identical on the promotion metric, yet each costs a full XGBoost fit on ~1.0M–1.2M rows. The promotion rule never fired; the compute purchased almost no decision diversity.

---

## 2. Where a gate may legally sit

```
drift_detected == True
        │
        ▼
┌───────────────────────────┐
│  PRE-RETRAINING GATE      │  ← new experimental factor (optional)
│  (analysis recommendation)│
└───────────────────────────┘
        │ pass
        ▼
train_candidate_model → ModelComparator → promote/reject
```

**Preserved:**

- Drift statistics and drift artefacts every cadence cycle  
- Sliding window semantics  
- Promotion rule and comparator  
- FE v2 feature contract and XGBoost hyperparameters  

**Changed only if later implemented:** whether a drift-positive cycle is allowed to invoke retraining.

This is scientifically a **cost-control / sample-accumulation** factor, not a change to drift physics or promotion ethics.

---

## 3. Candidate gate designs (literature-aligned)

| ID | Gate idea | Literature affinity | Fits frozen stack? | Measurable from NB09 artefacts? |
|----|-----------|---------------------|--------------------|----------------------------------|
| G1 | **Minimum adaptive dataset growth since last retrain attempt** | Deferred / batched updates; sample-complexity waiting before refit | Yes | Yes (exact counterfactuals) |
| G2 | Minimum newly verified samples since last retrain | Same as G1 if “new” ≡ adaptive append count | Yes | Yes (equivalent to G1 here) |
| G3 | Adaptive-dataset novelty threshold (e.g. IF / PSI vs last retrain corpus) | Novelty-triggered adaptation; OOD batching | Yes in principle | Partial (need novelty vs *last retrain*, not only stream scores) |
| G4 | Adaptive information gain / label entropy change | Active learning / info-theoretic update triggers | Yes in principle | Weak without redefining IG on URL tabular features |
| G5 | Candidate-stability proxy (skip if last ΔF1 margin large & growth small) | Early-exit / redundant-training avoidance | Yes | Yes, but uses outcome of prior retrain (path-dependent) |
| G6 | Raise eval cadence only | Operational scheduling | Changes experiment design more than a gate | Yes, but blurs drift monitoring frequency |

### Brief critique

**G3 (novelty).** Attractive given Hard-tier novelty design, but novelty is already entangled with stream construction. A second novelty threshold risks **double-counting** the same signal that built Easy/Medium/Hard and is harder to justify as independent of the frozen difficulty methodology.

**G4 (information gain).** Poorly identified for this feature space without a new estimator; high researcher degrees of freedom; weak reproducibility for a dissertation “single knob.”

**G5 (stability proxy).** Empirically motivated (tiny consecutive F1 moves), but couples the gate to previous candidate metrics and can behave oddly after a rare near-promotion. More complex to defend than a pure sample-count rule.

**G6 (cadence only).** Reducing how often `evaluate_adaptive_cycle` runs also reduces **drift observability**. The preferred design keeps drift monitoring dense and only sparsifies **retraining**.

**G1/G2 (minimum growth).** Simplest causal story: *do not spend a full supervised refit until the adaptive corpus has materially changed.* Aligns with practice in streaming ML where updates are deferred until a batch of new labelled points accumulates (batch incremental learning; periodic retraining schedules in industrial drift systems).

---

## 4. Counterfactual estimates from Experiment A

Assumption for simulation: keep chronological retrain opportunities; allow a retrain only when

\[
\Delta n_{\text{adaptive}} \ge G
\]

since the **last allowed retrain attempt** (reject or promote). Drift-positive cycles with insufficient growth become **drift-only** (≈ 1.8 s).

| Growth gate \(G\) | Retrains kept | Retrain reduction | Est. cycle runtime* | Runtime reduction | Best ΔF1 among kept | Best ΔF1 overall |
|------------------:|-------------:|------------------:|--------------------:|------------------:|--------------------:|-----------------:|
| 500 (status quo) | 336 | 0% | ≈ 4651 s | 0% | −0.00602 | −0.00602 |
| 1000 (2× window) | 170 | **49%** | ≈ 2781 s | **≈ 40%** | −0.00602 | −0.00602 |
| 1500 (3×) | 115 | **66%** | — | — | −0.00602 | −0.00602 |
| **2000 (4×)** | **88** | **≈ 74%** | **≈ 1857 s** | **≈ 60%** | −0.00611 | −0.00602 |
| 2500 (5×) | 71 | ≈ 79% | ≈ 1665 s | ≈ 64% | −0.00611 | −0.00602 |
| 5000 (10×) | 38 | ≈ 89% | ≈ 1293 s | ≈ 72% | −0.00611 | −0.00602 |

\*Runtime model: \(K \cdot 13.1 + (336-K)\cdot 1.8 + 135\cdot 1.8\) seconds for adaptive **cycle** wall time only (excludes FE cache / streaming predict overhead outside cycles).

### Adaptive performance effect (Experiment A)

- **No missed promotions** under any \(G\) tested: every candidate failed the frozen F1 rule by ≥ ≈ 0.006.
- Skipping intermediate refits therefore **cannot have changed deployed model trajectory** in Experiment A (deployed version remained `v1.0` throughout).
- Expected effect on *reported* within-tier Adaptive−Static deltas in Experiment A: **none**, because promotion never occurred.
- Expected effect in a *future* regime where a candidate *would* promote: adaptation is **delayed by at most \(G\) verified samples** after drift persists — a latency cost, not a rule change.

### Quality risk summary

| Risk | Severity under Experiment A evidence | Mitigation |
|------|--------------------------------------|------------|
| Delayed promotion when a rare strong candidate appears | Not observed (no near-misses; max ΔF1 still ≪ 0) | Start with \(G=2000\); log gated-skip events for audit |
| Under-reaction to sudden concept change | Drift still monitored every cadence; only train is deferred | Optional safety valve later (not recommended now): force retrain if performance drop exceeds a *separate* research factor |
| Gate hides failed science | Low if skips are logged with drift summaries | Mandatory `retrain_suppressed_by_gate` in cycle status |

---

## 5. Single best strategy

### Recommendation: **Minimum Adaptive Growth Gate (MAGG)**

**Definition.** After each retrain attempt (promote **or** reject), suppress further retraining until at least

\[
G^\star = 2000 \quad (4 \times \texttt{WINDOW\_SIZE})
\]

new samples have been appended to the adaptive dataset.  
While suppressed, continue:

1. Streaming prediction / verification  
2. Cadence-driven `evaluate_adaptive_cycle`  
3. Full PSI ∧ KS ∧ Performance drift evaluation and artefact logging  
4. Status flag: `retraining_triggered=False`, `retrain_suppressed_by_growth_gate=True`

**Do not change:** FE v2, XGBoost, promotion rule, drift thresholds, window size, or retrain corpus definition (original ∪ entire adaptive dataset) when a retrain *is* allowed.

### Why this is the single best choice

1. **Causal clarity.** Retrain cost is justified only when the adaptive corpus changed enough to plausibly move validation metrics. Experiment A shows 500-sample increments move candidate F1 by ~10⁻⁴ on average — far below the ~7×10⁻³ F1 deficit to deployment.
2. **Separates monitoring from actuation.** Drift detection stays high-frequency; expensive actuation becomes low-frequency. This is the correct split when XGBoost full refits dominate runtime.
3. **Estimates are strong and artefact-backed.** Unlike novelty/IG gates, MAGG admits exact counterfactuals on NB09 logs.
4. **Preserves research integrity.** Promotion remains a pure F1 test; the gate only asks “is it worth paying for another candidate yet?”
5. **Balanced operating point.** \(G=2000\) targets ~**74% fewer retrains** and ~**60% cycle-time reduction** without approaching the more aggressive \(G=5000\) latency regime.

### Explicitly not recommended as the primary strategy

- Novelty-only or IG-only gates (harder to identify, weaker counterfactuals, overlap with stream design).  
- Changing cadence instead of gating retrain (reduces drift observability).  
- Weakening the F1 promotion rule or relaxing conjunctive drift (forbidden and scientifically separate).

---

## 6. Expected impact (planning numbers)

| Metric | Status quo (Exp. A) | With MAGG \(G=2000\) (counterfactual) |
|--------|---------------------|----------------------------------------|
| Retraining events | 336 | ≈ **88** (−74%) |
| Adaptive cycle wall time | ≈ 1.29 h | ≈ **0.52 h** (−60%) |
| Promotions (Exp. A) | 0 | **0** (unchanged) |
| Deployed model path (Exp. A) | always `v1.0` | always `v1.0` |
| Within-tier Adaptive−Static deltas (Exp. A) | all ≈ 0 | all ≈ 0 |
| Future adaptation latency | update on every drift+cadence | up to **2000** verified samples after a retrain before the next attempt |

---

## 7. Implementation sketch (for a later milestone — not now)

When approved as Experiment B:

1. Add config `MIN_ADAPTIVE_GROWTH_FOR_RETRAIN = 2000` (new experimental factor; document as such).  
2. In `evaluate_adaptive_cycle`, after `drift_detected` and **before** `train_candidate_model`, check growth since `last_retrain_attempt_adaptive_size`.  
3. Record gate decisions in cycle JSON (for dissertation audit).  
4. Re-run NB09 protocol with MAGG as the **only** changed factor; compare retrain counts, wall time, promotions, and within-tier deltas to Experiment A.

**Out of scope until then:** no code changes to the adaptive package.

---

## 8. Conclusion

Experiment A shows that conjunctive drift correctly (and frequently) fires, but **immediate XGBoost retraining after every drift window is economically unjustified**: candidates are near-duplicates on F1 and uniformly fail the frozen promotion rule by a stable margin.

The single best next strategy is a **Minimum Adaptive Growth Gate at \(G=2000\)** — a pre-retraining control that preserves FE v2, XGBoost, drift detection, and F1 promotion while cutting approximately **three-quarters of retrains** and about **60% of adaptive cycle runtime**, with **no change** to Experiment A’s adaptive outcomes under counterfactual replay.

---

## Appendix A — Evidence paths

- `reports/nb09/cycles/cycles_{easy,medium,hard}.csv`  
- `reports/nb09/rejection_analysis/rejection_events.csv`  
- `reports/nb09/rejection_analysis/rejection_summary.json`  
- `src/ml/adaptive/adaptive_pipeline.py` (`evaluate_adaptive_cycle`)  
- `src/ml/adaptive/config.py` (frozen protocol comments)

## Appendix B — Related literature motifs (for dissertation framing)

Cite as *motifs*, not as identical algorithms:

- Periodic / batched retraining under drift monitoring (industrial streaming systems).  
- Separation of **change detection** from **model replacement** decisions.  
- Sample-accumulation before expensive supervised updates (batch incremental learning).  

Avoid claiming MAGG is ADWIN/Page–Hinkley; those alter detection itself, which remains frozen here.
