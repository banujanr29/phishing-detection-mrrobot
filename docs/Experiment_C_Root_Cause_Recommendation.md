# Experiment C — Root Cause Analysis & Research Recommendation

**Project:** Adaptive Phishing Detection Framework  
**Status:** Research recommendation only — **no implementation**  
**Date (UTC):** 2026-07-22  
**Evidence base:** Experiment A (`reports/nb09/`), rejection analysis, deployed metadata, train/validation priors, stream difficulty artefacts

---

## 0. Constraints for any future Experiment C design

Must remain unchanged:

| Component | Frozen value |
|-----------|----------------|
| Feature engineering | FE v2 (`fe_v2_canonical` / matrix `v2`) |
| Model family / recipe | XGBoost (NB07 champion hyperparameters) |
| Promotion rule | `candidate_f1 > current_f1` |
| Drift detection | PSI ∧ KS ∧ Performance (not the subject of C) |

Experiment C may change **only** how the retraining corpus is *constructed or weighted* before the same XGBoost trainer fits a candidate.

---

## 1. Experiment A facts (what must be explained)

| Fact | Value |
|------|------:|
| Retrains / rejections / promotions | 336 / 336 / 0 |
| Mean ΔF1 (candidate − deployed) | **−0.00691** |
| ΔF1 range | −0.0113 → −0.0060 (no ties, no near-ties) |
| Mean ΔPrecision | −0.00767 (all negative) |
| Mean ΔRecall | −0.00625 (328↓ / 6↑ / 2 flat) |
| Mean ΔROC-AUC | −0.00936 (all negative) |
| Consecutive candidate F1 change (median) | ≈ **0.00019** |
| Original train size / phishing rate | 850,868 / **≈ 6.13%** |
| Validation size / phishing rate | 106,359 / **≈ 6.13%** |
| Deployed comparison F1 (metadata) | **0.9239** (sourced from **test** eval) |
| Champion selection F1 (`best_cv_f1`) | **0.9231** (validation-oriented search) |
| Typical candidate validation F1 | ≈ **0.917** |
| Adaptive bag phishing rate (Easy→Hard cumulative) | ≈ **42.8%** |
| Stream phishing rates | Easy ≈ 19.8%, Medium ≈ 23.5%, Hard ≈ 85.2% |
| Adaptive / (train+adaptive) row share at end | ≈ **22%** |
| Corr(ΔF1, adaptive phishing prevalence) | **−0.65** |
| Hard-tier mean ΔPrecision | **−0.015** (worst) |

Promotion always fails the frozen F1 gate because candidates are **strictly worse** on the comparison metric—not because they tie.

---

## 2. Causal analysis (six investigations)

### Cause 1 — Adaptive dataset composition is harmful

**Claim.** The adaptive bag is not an “error-correcting” sample of the validation world; it is a **difficulty-ordered stream** with a **much higher phishing prior** than train/validation.

**Evidence.**

- Streams were built from novelty + uncertainty tiers, not from residual errors of the deployed model (NB09 evaluation plan).
- Easy/Medium static prediction phishing rates were ~0.2% / ~3.3% vs true ~20–23% → adaptive labels add many phishing URLs the model under-called, but also add a **prior shift**.
- Cumulative adaptive phishing rate ≈ 42.8% vs validation ≈ 6.1%.
- ΔF1 worsens as adaptive prevalence rises (corr −0.65); Hard retrains show the largest precision collapse.

**How to verify.**

- Compare feature/label histograms: original train vs adaptive Easy vs adaptive Hard vs validation.
- Ablation: retrain at fixed adaptive size using (a) Easy-only, (b) Hard-only, (c) mixed bag; measure validation F1.

**Likelihood:** **High (≈ 0.8).** Composition is not neutral noise; it is a strong prior + OOD mixture relative to the promotion split.

---

### Cause 2 — Full original ∪ adaptive dilutes adaptive knowledge

**Claim.** With ~851k original rows, adaptive rows never dominate the empirical risk; early retrains give adaptive weight ≪ 1%; even at stream end adaptive is only ~22% of rows. XGBoost therefore mostly re-learns the original regime, while still being perturbed by the adaptive minority.

**Evidence.**

- Logs: `original=850868 | adaptive∈[500 … ~2.2e5]`.
- Candidate F1 barely moves between consecutive retrains (median |Δ| ≈ 2×10⁻⁴) despite +500 adaptive rows—consistent with a saturated, original-dominated fit.
- Adding more adaptive data never closes the ~0.007 F1 gap to the deployed baseline.

**How to verify.**

- Fit candidates with adaptive upweighted (or original subsampled) at the same adaptive snapshots; if validation F1 rises toward/above 0.923, dilution is causal.
- Learning curves of validation F1 vs adaptive weight share.

**Likelihood:** **High (≈ 0.75)** as a *co-factor* with prior shift. Dilution alone does not explain the **direction** of the deficit (precision/recall both fall); it explains **why adaptation is weak and sticky**.

---

### Cause 3 — Adaptive samples contain conflicting distributions

**Claim.** Progressive accumulation mixes incompatible regimes (low-novelty / ~20% phish Easy with high-novelty / ~85% phish Hard) into one training bag.

**Evidence.**

- Explicit progressive design: Hard retrains include all Easy+Medium verified rows (evaluation plan: “cumulative contamination vs benefit”).
- Hard-tier rejection profile differs: mean ΔPrecision ≈ −0.015 vs ≈ −0.007 on Easy/Medium; worst ΔF1 (−0.011) occurs at largest adaptive size / highest cumulative prevalence.
- Drift fires often on Easy/Medium (157 retrains each) vs Hard (22)—the bag is dominated by early-tier mass before Hard arrives.

**How to verify.**

- Retrain using only the last \(W\) adaptive samples (or tier-homogeneous bags) vs full history; compare validation F1 and confusion patterns.
- Cluster adaptive features by tier; measure between-tier PSI/KS (already large in cycle drift summaries).

**Likelihood:** **High (≈ 0.7)** that conflict amplifies prior shift and prevents a single XGBoost surface from improving validation F1.

---

### Cause 4 — Adaptive samples are too similar to existing training data

**Claim.** Adaptive rows add little new information (near-duplicates of train), so refits cannot beat the champion.

**Evidence for.**

- Easy tier has lowest novelty; many Easy cycles still retrain and still lose ~0.007 F1—suggests Easy adds limited useful diversity *or* harmful prior mass.

**Evidence against.**

- Hard was constructed for high Isolation-Forest novelty and high uncertainty; Hard is **not** “too similar.”
- Drift detectors fire on PSI/KS against the deployed baseline—distributional difference is detected by design.

**How to verify.**

- Nearest-neighbour / PSI of adaptive rows vs original train, stratified by tier.
- Retrain with Easy-only vs Hard-only adaptive additions.

**Likelihood:** **Low–moderate (≈ 0.35) as the primary global cause.** Plausible for Easy; poor as the explanation for the whole experiment (Hard contradicts it). Treat as a secondary Easy-tier effect.

---

### Cause 5 — Retraining corpus construction prevents effective adaptation

**Claim.** The frozen construction rule—**unweighted** `original_train ∪ entire_adaptive_dataset`—is the structural mechanism linking causes 1–3: it forces every candidate to optimise an empirical risk whose **class prior and mixture of regimes** differ from the validation world that gates promotion.

**Evidence.**

- Corpus rule is explicit in `RetrainingEngine` and Experiment A logs.
- Unweighted concat ⇒ training phishing rate is a size-weighted blend of 6% (original) and 20–85% (adaptive streams), while promotion F1 is computed on validation at **6%**.
- Outcome signature matches prior mismatch: precision almost always down; recall usually down; ROC-AUC always down; F1 stuck ~0.007 below baseline.
- Note: deployed metadata F1 is from **test**, candidates from **validation**; champion `best_cv_f1` ≈ 0.9231 ≈ test 0.9239, so the ~0.007 gap is **not** explained away by split mismatch alone (mismatch ≈ 0.0008). Still, promotion compares candidate **validation** F1 to a **test** number—worth cleaning later, but not the main 0.007 deficit.

**How to verify.**

- Hold model/FE/promotion fixed; change only corpus construction/weighting; re-score the same adaptive snapshots.
- Report train effective prior, validation F1, and ΔF1 vs Experiment A.

**Likelihood:** **Very high (≈ 0.85)** that corpus construction is the **root engineering cause** of systematic non-promotion.

---

### Cause 6 — Alternative retraining strategies (keeping FE / XGBoost / promotion)

Strategies that remain compatible with the freeze:

| Strategy | Addresses | Risk |
|----------|-----------|------|
| A. Upsample / upweight adaptive rows only | Dilution (2) | Raises phishing prior further → may worsen validation F1 |
| B. Recent-window adaptive only ∪ original | Conflict (3), some dilution | Discards early adaptive mass; may lose Easy error signal |
| C. Error-only adaptive (FN/FP) ∪ original | Composition (1) | Needs reliable error definition; smaller N |
| D. **Prior-preserving weighted union (all adaptive kept)** | 1, 2, 3, 5 | Requires careful weight design; still same features/model |
| E. Subsample original to match adaptive size | Dilution (2) | Throws away original coverage; high variance |

**Which has the highest probability of a promotable candidate?**  
**D**, not A: Experiment A shows the failure mode is **validation F1 under a 6% prior**, while unweighted union **inflates phishing mass**. Pure adaptive upweighting (A) fights dilution but aggravates the prior mismatch that correlates with ΔF1 (−0.65). Prior-preserving weighting keeps adaptive *feature patterns* while restoring an effective prior aligned with the promotion split, and can still assign non-trivial total mass to adaptive rows (anti-dilution).

---

## 3. Synthesis — why every candidate underperformed

Experiment A did not fail because drift was “wrong” or because XGBoost could not fit. It failed because **each candidate was trained on an unweighted mixture whose label prior and tier mixture disagree with the validation distribution used (effectively) for promotion**, while the **adaptive minority was too weak to redefine the decision surface** and too **phishing-heavy to be a harmless fine-tune**. The result is a stable ~0.007 validation F1 deficit (precision and recall both typically down), never crossing `candidate_f1 > current_f1`.

```
Stream adaptive bag (phish 20–85%, mixed tiers)
        │
        ▼
Unweighted ∪ with original (phish ~6%, n≈851k)
        │
        ▼
XGBoost champion recipe (unchanged)
        │
        ▼
Validation F1 @ phish ~6%  →  always ~0.917 < 0.924
        │
        ▼
Promotion rejected (336/336)
```

---

## 4. Single recommended enhancement for Experiment C

### Recommendation: **Prior-Preserving Adaptive Weighting (PPAW)**

**Definition (design only).**  
Keep the same membership rule in spirit—**use original training rows and all verified adaptive rows**—but when calling the XGBoost trainer, supply **`sample_weight`** (or an equivalent stratified resampling that realises the same effective weights) such that:

1. **Prior preservation:** the *weighted* phishing rate of the training corpus equals the **validation phishing rate** (≈ 6.13%), matching the split that determines promotion F1.  
2. **Anti-dilution:** the *total* adaptive weight mass is bounded below (e.g. adaptive weight share ≥ a chosen floor such as 10–25% of total weight), so adaptive patterns are not swamped by 851k original rows.  
3. **Unchanged:** FE v2 features, XGBoost family and champion hyperparameters, conjunctive drift, and `candidate_f1 > current_f1`.

**Concrete weight sketch (for later implementation, not now).**

Let \(n_0^+, n_0^-\) be original phishing/legitimate counts and \(n_a^+, n_a^-\) adaptive counts. Choose class weights (and optionally an adaptive-group multiplier) so that:

\[
\frac{\sum w_i \mathbf{1}[y_i=1]}{\sum w_i} = \pi_{\mathrm{val}} \approx 0.0613
\]

while \(\sum_{i \in \mathrm{adaptive}} w_i / \sum_i w_i \ge \rho\) for a pre-registered \(\rho\) (e.g. 0.15).

**Why this is the single best bet given Experiment A evidence.**

1. Directly targets the measured failure signature (validation F1↓ with precision↓, correlated with adaptive prevalence).  
2. Fixes dilution without discarding adaptive samples (unlike recent-window-only or error-only as the *primary* lever).  
3. Avoids the trap of “just upweight adaptive,” which would likely **increase** phishing prior further.  
4. Keeps the frozen promotion ethics: a candidate must still beat deployed F1 on the same comparator; we only stop training a systematically mis-prioritized mixture.  
5. Technically native to XGBoost (`sample_weight` in `fit`)—no new model family.

**What Experiment C should measure (when implemented later).**

- Same Easy→Medium→Hard protocol as A (or MAGG-enabled B as compute control).  
- Primary: number of promotions; distribution of ΔF1; mean candidate validation F1.  
- Diagnostics: effective training prior vs validation prior; adaptive weight share; per-tier rejection margins.  
- Success criterion (pre-register): at least one promotion **or** mean ΔF1 statistically > Experiment A’s −0.00691 with the same promotion rule.

**Explicitly not recommended as the sole Experiment C change.**

- Changing the promotion rule or drift rule.  
- Switching away from XGBoost / FE v2.  
- Adaptive-only upweighting without prior preservation.  
- Claiming Hard “similarity to train” as the main cause.

---

## 5. Conclusion

Every Experiment A candidate underperformed because **unweighted original ∪ adaptive training optimises the wrong empirical prior/mixture for a validation-gated F1 promotion test**, while adaptive mass remains diluted. The single highest-probability enhancement for Experiment C is **Prior-Preserving Adaptive Weighting (PPAW)**—same data membership and same XGBoost/FE/promotion stack, but weights that restore a validation-aligned prior and guarantee adaptive samples meaningful influence.

---

## Appendix — Key artefact paths

- `reports/nb09/rejection_analysis/rejection_events.csv`  
- `reports/nb09/rejection_analysis/rejection_summary.json`  
- `models/deployed/metadata.json`  
- `models/tuned/XGBoost/model_bundle.json` (`best_cv_f1`)  
- `reports/evaluation/evaluation_metrics.json` (test F1 used in deploy metadata)  
- `docs/NB09_Evaluation_Plan.md` (prevalence confound / cumulative adaptive design)  
- `src/ml/adaptive/retraining_engine.py` (unweighted `concat` corpus rule)
