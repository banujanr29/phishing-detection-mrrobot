# Research Completion Strategy

**Date:** 2026-07-24  
**Status:** Decision-oriented audit only — no code changes, no experiments executed as part of this document.  
**Objective:** Identify the shortest scientifically defensible path to complete the final-year adaptive phishing detection research.

---

## 1. Current Evidence (Established)

### 1.1 Supervised baseline (frozen)

| Item | Value | Source |
|------|-------|--------|
| FE contract | `fe_v2_canonical`, 18 Catalog features | `src/feature_engineering/constants.py` |
| Champion | XGBoost (NB07 hyperparameters) | `models/tuned/XGBoost/` |
| Train / validation size | 850,868 / 106,359 | `datasets/ml/train.csv` |
| Validation phishing rate | ≈ 6.13% | `docs/Experiment_C_Root_Cause_Recommendation.md` |
| In-domain test F1 | **0.924** | `reports/evaluation/`, deployed metadata |
| PhiUSIIL external F1 (FE v2, URL-only) | **0.719** | `reports/phiusiil_baseline/evaluation_report.md` |
| Deployed comparison F1 | **0.924** (test metrics in metadata) | `models/deployed/metadata.json` |

### 1.2 Adaptive experiments completed

| Experiment | Outcome | Artefacts |
|------------|---------|-----------|
| **A — Progressive Easy→Medium→Hard, unweighted** | 336 retrains, **0 promotions**, mean ΔF1 ≈ **−0.0069** | `reports/nb09/` |
| **Rejection analysis** | All 336 candidates strictly below deployed F1; no near-ties | `reports/nb09/rejection_analysis/` |
| **B — MAGG (dev 10k/tier)** | Runtime gate validated; 0 promotions on subset | `reports/experiment_b/dev/` |
| **C — PPAW sanity (Easy, 1 retrain)** | Identities hold; implementation correct | `reports/experiment_c/ppaw_sanity/` |
| **C — Hard 10k PPAW (non-official)** | 18/18 retrains `ppaw_exact`; **worse** mean candidate F1 (−0.020 vs −0.007 Exp A); 0 promotions | `reports/experiment_c/hard_validation_10k/` |
| **Official progressive Experiment C** | **Not run** | — |

### 1.3 Root-cause investigations (recent)

| Finding | Evidence |
|---------|----------|
| **Tier accumulation** | During Hard retrains, Hard-origin rows are **0.63%–29.9%** of adaptive bag (mean **7%**); Easy+Medium ≈ **93%** | `reports/root_cause_analysis_2/adaptive_dataset_investigation.md` |
| **Corpus dilution** | Hard rows are **0.10%–6.23%** of combined retrain corpus (851k original + adaptive) | Same |
| **Prior mismatch** | Adaptive cumulative phishing ≈ 42.8%; streams 20%–85%; validation 6.1%; corr(ΔF1, adaptive prevalence) ≈ **−0.65** | `docs/Experiment_C_Root_Cause_Recommendation.md` |
| **FE v2 redundancy** | Train: 850,868 rows → **15,685** unique vectors (**98.16%** redundant); Tranco alone → **1,850** vectors | `reports/root_cause_analysis_2/feature_space_analysis.md` |
| **PPAW Hard mechanism** | Prior preservation forces **μ ≈ 0.13–0.17**, suppressing adaptive phishing relative to adaptive legitimate on Hard-majority bags | `reports/experiment_c/hard_validation_10k/postmortem_analysis.md` |
| **No extractor bug** | Redundancy is design + dataset structure, not implementation error | Feature-space investigation |

### 1.4 Stream and evaluation design (frozen context)

- Streams built from PhiUSIIL difficulty tiers; **prevalence confound** documented (Easy 19.8%, Hard 85.2% phishing).  
- NB09 evaluation plan defines **within-tier ΔF1 (Adaptive − Static)** as primary research metric; promotion count is process outcome, not sole success criterion.  
- Experiment A produced **zero within-tier adaptive benefit** because **no model was ever promoted** (deployed v1.0 throughout).

---

## 2. Remaining Research Problem

**Primary question (unchanged):** Under a frozen drift-gated adaptive protocol, can verified streaming data produce candidate models that **pass the promotion gate** and improve **deployment-relevant** phishing detection?

**What is now known:**

1. The adaptive **machinery works** (drift fires, candidates train, comparator runs).  
2. The **promotion gate never opens** under Experiment A or Hard 10k PPAW.  
3. Multiple **independent causes** are documented: cumulative tier composition, original-corpus dilution, validation–stream distribution mismatch, FE v2 representation collapse.  
4. **Global validation F1** may be the wrong sole success criterion for an OOD progressive stream — but weakening the gate post hoc would invalidate the experiment.

**What remains scientifically open:**

- Does **changing only the retraining corpus construction** (without FE/model/promotion changes) allow a promotable candidate?  
- If not, is there **regime-specific improvement** (Hard stream / shifted prior) that is masked by the static validation gate?  
- Can the dissertation close with a **causal negative result** plus one minimal confirmatory experiment?

---

## 3. Direction A — Fix Adaptive Corpus Composition (FE v2 frozen)

### 3.1 Hypothesis

The strongest remaining **structural** bottleneck is `original_train ∪ entire_cumulative_adaptive_history`, which (a) dilutes adaptive rows against 851k originals and (b) forces Hard-phase retrains to mostly re-learn Easy/Medium mass.

### 3.2 Conceptual options (not implemented)

| Intervention | Addresses | Risk |
|--------------|-----------|------|
| Recent-window adaptive only | Tier accumulation, dilution | Discards early adaptive signal |
| Tier-balanced sampling | Easy/Medium dominance | Extra hyperparameters; may not fix prior mismatch |
| Tier-aware / recency weighting | Composition + emphasis | Overlaps PPAW; Hard 10k PPAW failed |
| PPAW progressive (official Exp C) | Prior + dilution | Hard-only stress test was **pessimistic but worse**; μ-suppression on Hard |

### 3.3 Cleanest single minimal causal experiment

**Recommendation: Recent-Window Retraining (RWR)**

- **Change:** Retrain on `original_train ∪ last_W verified adaptive samples` (insertion order), not entire adaptive history.  
- **Freeze:** FE v2, XGBoost, drift (PSI∧KS∧Performance), promotion (`candidate validation F1 > deployed F1`), streams, cadence, window size.  
- **Single knob:** `W` (pre-register e.g. **10,000** — matches validated dev subset scale; equals ~128 Hard retrains worth at cadence 500).  
- **Why this over PPAW as next test:** Directly targets **strongest measured evidence** (tier accumulation + dilution) with one interpretable parameter and no dual-moment weight pathology documented on Hard bags.  
- **Why this over tier-balanced sampling:** One rule, no stratification logic; causal story is “does forgetting early tiers restore Hard influence?”

### 3.4 Inference

RWR is the **cleanest Direction A test**. Progressive PPAW remains a **secondary** hypothesis (already implemented) but is **lower priority** after Hard 10k underperformance.

---

## 4. Direction B — Promotion Evaluation Alignment

### 4.1 Implementation facts

- Candidates scored on **validation split** (6.13% phishing, in-domain).  
- Deployed `current_f1` = **test F1 0.924** from metadata (`models/deployed/metadata.json`); champion CV F1 ≈ 0.9231 — split mismatch explains ≈ **0.0008**, not the ≈ **0.007** candidate deficit.  
- Adaptive training mixture: cumulative stream with **20%–85%** tier phishing vs validation **6%**.  
- Rejection events: `current_f1` fixed at 0.924 for all 336 events; `candidate_f1` ≈ 0.917 (`rejection_events.csv`).

### 4.2 Evidence on misalignment

| Observation | Implication |
|-------------|-------------|
| Candidates lose on **precision and recall together** (328/336 recall↓) | Not a single-metric trade-off hidden in F1 |
| Hard tier: mean ΔPrecision **−0.015** vs **−0.007** Easy/Medium | Hard-adaptation attempts hurt precision on validation most |
| NB09 plan already requires **within-tier stream metrics** | Regime evaluation is **pre-planned**, not ad hoc |
| No saved candidate model artefacts | Cannot retroactively score candidates on Hard stream without retraining |

### 4.3 Regime-aware evaluation — justified or goalpost-moving?

| Approach | Verdict |
|----------|---------|
| **Add pre-registered secondary metrics** (Hard-stream holdout F1, recall, PR-AUC on tier slices; report alongside validation F1) | **Scientifically justified** — measures what adaptation targets; does not change promotion |
| **Change promotion gate to Hard-stream F1** post hoc | **Goalpost-moving** unless frozen before the next experiment |
| **Dual-gate promotion** (validation AND stream) | Requires new protocol version; not minimal |

### 4.4 Inference

Direction B does **not** replace Direction A. It defines **how to interpret** the next experiment:

- **Primary gate (frozen):** validation F1 promotion.  
- **Secondary outcomes (register now):** Hard-tier streaming F1 / recall for **counterfactual candidates** (same retrains, new corpus rule).

**Realistic success mode B:** Candidates may improve **Hard-regime metrics** while failing global validation F1 — that is a **meaningful adaptive-learning finding**, not a failure, if pre-registered and honestly reported.

---

## 5. Direction C — Richer FE v3

### 5.1 Expected benefit

Deferred Catalog features (entropy, path/query length, subdomain count, TLD) would **increase feature-space uniqueness** (theoretically) and distinguish URLs that FE v2 collapses (57k+ URLs sharing one vector on Tranco-like patterns).

### 5.2 Cost

| Cost item | Severity |
|-----------|----------|
| Regenerate NB04 feature matrix | HIGH |
| Retrain NB05–NB08 baselines + champion | HIGH |
| Re-bootstrap deployed model + adaptive v1.0 | HIGH |
| Re-score stream difficulty / rebuild tiers? | MEDIUM–HIGH (methodology coupling) |
| Rerun Experiment A + investigations | HIGH |
| Lose direct comparability with all FE v2 artefacts | HIGH |

### 5.3 Research value for **adaptive learning** specifically

**Inference:** FE v3 might improve **static** ceiling and representation of Hard URLs, but it **does not directly test** the documented adaptive failure modes (cumulative corpus, prior mismatch, promotion misalignment). It restarts the supervised pipeline to fix a **representation limit** that is already **characterised and explained**.

### 5.4 Conclusion

**Not worth doing at this stage** for completing the adaptive-learning research efficiently. Reserve for **future work** section. FE v2 remains the frozen experimental contract.

---

## 6. Direction D — PhiUSIIL Rich Feature Set

### 6.1 Facts

- PhiUSIIL evaluation in this project uses **FE v2 URL features only** (`reports/phiusiil_baseline/` — “no vendor features”).  
- PhiUSIIL native dataset contains **many non-URL features** (richer representation).  
- Streams and difficulty tiers were derived from **FE v2 + deployed XGBoost** on PhiUSIIL URLs (`scripts/score_stream_difficulty.py`).

### 6.2 Deployment feasibility

**Inference:** PhiUSIIL vendor features are **not generally extractable** from URL-only deployment without proprietary/HTML/WHOIS pipelines — conflicts with offline URL modality scope.

### 6.3 Research-question impact

| Concern | Assessment |
|---------|------------|
| Shifts focus to static classification benchmark | **HIGH risk** |
| Breaks comparability with NB04–NB09 FE v2 stack | **HIGH** |
| Adaptive story becomes “fine-tune on richer static features” | Changes contribution framing |
| External validity argument | Could support **auxiliary** “representation limit” discussion only |

### 6.4 Conclusion

**Avoid for main pipeline.** Cite PhiUSIIL richness only as **motivation** for why URL-only FE v2 + external shift (F1 0.72) justify adaptation research. Optional **one-page auxiliary comparison** is not worth implementation cost now.

---

## 7. Can the Static Champion Be Beaten on Validation F1?

### 7.1 Established reasons it is difficult

| Factor | Evidence |
|--------|----------|
| Large, strong baseline | 850k rows; test F1 0.924 near champion CV F1 |
| Adaptive data volume | Even full stream adds ≤22% rows vs original |
| FE v2 collision | 83.9% adaptive rows share (feature, label) with train; new Hard signal is low-dimensional |
| Prior shift | Training mixture ≠ validation 6% phishing |
| Consistent deficit | ΔF1 ≈ −0.007 across all tiers; not noise |

### 7.2 Methodologically defensible success definitions

| Definition | Defensible? | Notes |
|------------|-------------|-------|
| **A. Higher global validation F1 + promotion** | Yes, but **low probability** given A + Hard PPAW | Would be strongest positive result |
| **B. Improved Hard-regime / stream metrics with frozen validation gate** | **Yes** — aligns with NB09 plan and OOD motivation | Must be pre-registered; promotion may still fail |
| **C. Causal negative: corpus fix does not help** | **Yes** — valid FYP contribution | Closes adaptive mechanism question |

**Inference:** Expect **B or C**, not A, unless RWR (or similar) produces a promotion. Do **not** redefine success to force A.

---

## 8. Decision Matrix

Scores: **LOW / MEDIUM / HIGH**.

| Criterion | A: Corpus fix (RWR) | B: Regime eval (reporting) | C: FE v3 | D: PhiUSIIL features |
|-----------|---------------------|----------------------------|----------|---------------------|
| Expected research value | **HIGH** | **HIGH** (interpretation) | MEDIUM | LOW |
| Probability of useful evidence | **MEDIUM** | **HIGH** (even if promotion fails) | LOW–MEDIUM | LOW |
| Implementation effort | **LOW–MEDIUM** | **LOW** (metrics/logging only) | **HIGH** | **HIGH** |
| Compute / runtime | **MEDIUM** (10k dev → full if promising) | **LOW** | **HIGH** | **HIGH** |
| Risk of invalidating prior work | **LOW** | **LOW** | **HIGH** | **HIGH** |
| Dissertation clarity | **HIGH** | **HIGH** | MEDIUM | LOW |
| Time to completion | **MEDIUM** | **LOW** | **HIGH** | **HIGH** |

### Final ranking (best → worst for completing research now)

1. **Direction A — Recent-Window Retraining (RWR)**  
2. **Direction B — Pre-registered regime-aware evaluation (secondary metrics)**  
3. **Direction C — FE v3**  
4. **Direction D — PhiUSIIL rich features**

**Note:** Official **progressive PPAW** ranks between A and C — implementation exists, but Hard 10k evidence **lowers expected success**; treat as **optional** if RWR fails, not the primary path.

---

## 9. Final Recommendation — ONE Path

### **Adopt: Experiment D — Recent-Window Retraining (RWR) + frozen promotion + pre-registered regime metrics**

Single coherent path: fix the **strongest documented structural cause** (cumulative corpus) with **one parameter**, keep all frozen protocol elements, and **evaluate honestly** on both validation (gate) and Hard stream (regime).

---

### 9.1 What to investigate next?

1. Read-only confirmation of RWR feasibility in `RetrainingEngine` / `AdaptiveDatasetManager` (slice last `W` by insertion order — no new data).  
2. Pre-register `W = 10_000` and secondary metrics (Hard-stream candidate F1, recall, PR-AUC on rows seen **after** each retrain window).  
3. Document that progressive PPAW is **deferred** unless RWR shows partial improvement.

### 9.2 What to implement next (minimal)?

1. **RWR flag** in retraining path: `adaptive_corpus = adaptive.tail(W)` before concat (default `W=None` → Experiment A behaviour for reproducibility).  
2. **Regime metric logging** at each retrain: score candidate + deployed on **current-tier trailing holdout** (e.g. next 500 Hard labels not in training window).  
3. No changes to FE, XGBoost hyperparameters, drift, promotion comparator, streams.

### 9.3 Smallest experiment required

**Experiment D-dev:** Progressive Easy→Medium→Hard on **first 10,000 samples per tier** (same scale as Experiment B dev), RWR `W=10_000`, unweighted, MAGG optional (off for causal clarity).

- **Runtime expectation:** Similar order to Experiment B dev (~minutes–tens of minutes, not full 336-retrain marathon).  
- **Output directory:** `reports/experiment_d/rwr_dev_10k/` (do not overwrite `reports/nb09/`).

If D-dev shows **any promotion** OR **Hard-regime candidate ΔF1 > Experiment A paired retrains**, run **Experiment D-full** on frozen full streams (~one Experiment A-scale run).

### 9.4 Result that supports the hypothesis

**Corpus-composition hypothesis supported if any of:**

- ≥ **1 promotion** (`candidate validation F1 > 0.924`), **or**  
- Mean **Hard-tier candidate F1** (or recall) on pre-registered holdout **> Experiment A** at matched `row_in_tier`, **or**  
- Mean validation **ΔF1 > −0.0069** (Experiment A mean) with same promotion rule.

### 9.5 Result that rejects the hypothesis

**Rejected if:**

- **0 promotions** and Hard-regime / validation candidate metrics **≤ Experiment A** (same paired windows),  
- RWR-full (if run) reproduces Experiment A-style stable **−0.007** validation deficit.

### 9.6 After either outcome

| Outcome | Next step |
|---------|-----------|
| **Supported (promotion or regime gain)** | Run D-full; write results chapter; optional MAGG + RWR combined run for runtime story; **do not** reopen FE v3 |
| **Rejected** | Close adaptive intervention chapter as **negative causal result**; document investigations (corpus, FE space, PPAW stress); dissertation thesis: *“Frozen protocol + FE v2: drift-gated retraining insufficient to beat strong static baseline under validation-gated promotion”*; **do not** rerun NB04–08 or Experiment A |

**Do not** chain into FE v3 or PhiUSIIL main pipeline after rejection — write future work instead.

### 9.7 Experiments that remain dissertation-valid (keep as-is)

- Notebooks 01–08 / FE v2 supervised pipeline  
- PhiUSIIL external baseline (FE v2, URL-only)  
- Domain-shift validation / canonicalization study  
- **Experiment A** (primary adaptive negative result)  
- Rejection analysis (336 events)  
- Root-cause investigations (adaptive corpus, feature space)  
- Experiment B MAGG dev validation  
- PPAW sanity + Hard 10k PPAW stress test (implementation correctness + pessimistic bound)  
- Stream difficulty methodology  

### 9.8 Experiments that should NOT be rerun

- **Experiment A** (complete; baseline for comparison)  
- Full supervised retraining (NB07/08)  
- Stream tier construction (`reports/stream_difficulty/`)  
- FE v2 extraction on master dataset  
- Hard-only PPAW 10k (already done)  
- Easy PPAW sanity check  

### 9.9 Should FE v2 remain frozen?

**Yes.** All adaptive evidence is tied to FE v2; investigations explain redundancy without requiring v3 to complete the adaptive story.

### 9.10 Should PhiUSIIL rich features be avoided for the main pipeline?

**Yes.** Use PhiUSIIL as **stream source and external benchmark only** (FE v2 URL path). Rich features are out of scope for deployment-aligned adaptive learning.

---

## 10. Step-by-Step Completion Plan

| Step | Action | Type |
|------|--------|------|
| 1 | Approve this strategy; pre-register D-dev protocol (`W`, metrics, gates) | Decision |
| 2 | Implement RWR + regime metric logging (minimal diff) | Implementation |
| 3 | Run **Experiment D-dev** (10k/tier, RWR) | One experiment |
| 4 | Paired comparison vs Experiment A / B dev retrains | Analysis |
| 5a | If supported → **Experiment D-full** | One experiment |
| 5b | If rejected → skip full rerun; write negative conclusion | Analysis |
| 6 | Dissertation write-up: Methods (frozen protocol) → A (negative) → investigations → D (intervention) → discussion | Writing |
| 7 | Optional: one-page “why not FE v3 / PhiUSIIL features now” in future work | Writing |

**Estimated critical path:** Steps 2–4 only before dissertation results chapter can be finalised.

---

## 11. Dissertation Story (Both Outcomes)

### Positive outcome (D supports corpus hypothesis)

> A strong static FE v2 XGBoost baseline (F1 0.92 in-domain) could not be improved by unweighted cumulative retraining on OOD streams (Experiment A: 0/336 promotions). Root-cause analysis traced failure to cumulative tier composition and validation–stream prior mismatch. Recent-window retraining — keeping only the last 10k verified samples — restored sufficient Hard-regime influence to [promote / improve Hard F1], demonstrating that **adaptation can work when the retraining corpus matches the deployment shift**, even under a frozen F1 gate.

### Negative outcome (D rejects corpus hypothesis)

> Under a rigorous frozen protocol, conjunctive drift gating reliably triggered retraining but **never** produced a validation-superior candidate (336/336 rejections). Systematic investigation identified corpus composition, FE v2 representation collapse, and prior mismatch as mechanistic explanations; PPAW stress tests showed prior repair alone worsens Hard cold-start candidates. Recent-window retraining did not overcome the ≈0.007 F1 deficit. The contribution is a **documented negative result** with causal diagnostics — adaptive learning as implemented is **insufficient** to beat a strong static model on FE v2 without broader representation or protocol changes (future work).

Both stories are **scientifically valid** for a final-year project.

---

## 12. Label Key

| Label | Used for |
|-------|----------|
| **Evidence** | Measured in artefacts or code |
| **Inference** | Logical conclusion from evidence |
| **Hypothesis** | Testable claim not yet fully decided |
| **Recommendation** | Proposed action for project completion |

---

*End of strategy document. No implementation was performed. Official progressive Experiment C (PPAW) was not executed. Experiment D (RWR) is proposed as the single next intervention.*
