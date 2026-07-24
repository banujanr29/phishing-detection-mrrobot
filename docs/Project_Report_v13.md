# Project Report v13

**Project:** Adaptive Phishing Detection Framework  
**Milestone:** Notebook 09 Experiment A, Rejection Analysis, MAGG (Experiment B), and Experiment C PPAW Mathematical Design  
**Date:** 2026-07-22 (UTC)  
**Branch:** `feature/url-adaptive-learning-pipeline-v2`  
**Author:** Banujan Ravishankar  
**Master dataset SHA-256:** `8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e`

---

## 1. Executive Summary

This report documents **all research and engineering completed after Project Report v12**. The adaptive URL pipeline moved from a bootstrapped deployment into measured streaming experiments. The scientific arc of this milestone is:

1. **Measure** the frozen adaptive protocol under difficulty-ordered traffic (**Experiment A**).
2. **Explain** why candidates never promoted (**rejection analysis**).
3. **Control cost** without changing drift physics or promotion ethics (**MAGG / Experiment B**).
4. **Specify** the next adaptation-quality intervention as mathematics (**PPAW / Experiment C design**).

### Headline empirical result (Experiment A)

On full Easy → Medium → Hard streams (~78.6k URLs per tier), the frozen protocol produced:

| Quantity | Value |
|----------|------:|
| Adaptive cycles evaluated | 471 |
| Drift-positive cycles that retrained | 336 |
| Promotions | **0** |
| Rejections | **336** |
| Mean ΔF1 (candidate − deployed) | ≈ **−0.00691** |
| Final deployed version | still **v1.0** |

This negative result is scientifically valuable. It shows that the current unweighted retrain corpus rule cannot clear the frozen promotion gate under the intended stream difficulty model. Follow-on work therefore did **not** relax FE v2, XGBoost hyperparameters, conjunctive drift, or the strict F1 promotion inequality. Instead it (a) reduced redundant compute with MAGG and (b) designed Prior-Preserving Adaptive Weighting (PPAW) to repair the training objective while keeping membership, features, labels, model family, and promotion rule unchanged.

### What remained frozen

- Feature Engineering contract: `fe_v2_canonical` / matrix `v2`
- Champion learner: XGBoost with Notebook 07 hyperparameters
- Drift: PSI **∧** KS **∧** Performance
- Promotion: `candidate_f1 > current_f1` (strict)
- Master identity and Catalog v2 (18 Approved features)
- For Experiments A/B: unweighted corpus membership `original ∪ all adaptive`

### Phase status

Adaptive streaming evaluation (NB09 Experiment A) is closed. Rejection science is closed. MAGG is implemented and validated on a development subset (Experiment B). Experiment C is **design-complete** (PPAW equations frozen in `docs/Experiment_C_PPAW_Mathematical_Design.md`) but **not yet coded**.

---

## 2. Objectives Completed

1. Construct and freeze Easy / Medium / Hard stream tiers from novelty + uncertainty difficulty scores, without shuffling within tiers.
2. Publish Notebook 09 evaluation methodology: primary contrasts are **within-tier Adaptive − Static**; Easy-vs-Hard Accuracy rankings are disallowed because of prevalence confounding.
3. Implement the NB09 experiment runner (`src/ml/nb09_experiment.py`) with progressive Easy→Medium→Hard state, protocol freeze JSON, caching, resume, and artefact isolation.
4. Execute **Experiment A** on full streams under MAGG disabled (Experiment A–identical adaptive behaviour).
5. Analyse **all 336 rejections** with per-event deltas, failure modes, tier breakdowns, and correlation of ΔF1 with adaptive phishing prevalence.
6. Design the **Minimum Adaptive Growth Gate (MAGG)** from Experiment A cost evidence; choose **G = 2000** as the Experiment B factor.
7. Implement MAGG as an **optional** pre-retrain gate (default **off**), with audit fields attached only when enabled.
8. Validate Experiment B on a **10,000-sample-per-tier** development subset under `reports/experiment_b/dev/` without overwriting Experiment A.
9. Perform Experiment C root-cause analysis and write the full **PPAW mathematical specification** (design only — no PPAW code in this milestone).

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `notebooks/urls/09_adaptive_streaming_evaluation.ipynb` | Notebook 09 experiment notebook |
| `src/ml/nb09_experiment.py` | Experiment A/B orchestration and streaming loop |
| `src/ml/nb09_rejection_analysis.py` | Rejection diagnostics from comparison artefacts |
| `scripts/run_nb09_experiment.py` | CLI (`--enable-magg`, growth, caps, resume, report-dir) |
| `scripts/run_nb09_rejection_analysis.py` | Rejection analysis CLI |
| `docs/NB09_Evaluation_Plan.md` | Evaluation methodology authority |
| `docs/Pre_Retraining_Gate_Recommendation.md` | MAGG design authority |
| `docs/Experiment_C_Root_Cause_Recommendation.md` | Why candidates failed |
| `docs/Experiment_C_PPAW_Mathematical_Design.md` | PPAW equations and implementation spec |
| `reports/stream_difficulty/*` | Difficulty scores + Easy/Medium/Hard stream CSVs |
| `reports/nb09/*` | Experiment A artefacts (cycles, predictions, summaries) |
| `reports/nb09/rejection_analysis/*` | Rejection tables, JSON, figures |
| `reports/experiment_b/dev/*` | Experiment B development run |
| `docs/report-figures/v13/*` | This milestone’s PNG figures |
| `docs/Project_Report_v13.md` / `.pdf` | This report |
| `scripts/generate_project_report_v13.py` | PDF/MD report generator |
| `scripts/generate_project_report_v13_figures.py` | Figure generator |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `src/ml/adaptive/config.py` | `ENABLE_MAGG=False`, `MIN_ADAPTIVE_GROWTH_FOR_RETRAIN=2000` |
| `src/ml/adaptive/adaptive_pipeline.py` | MAGG gate after drift / before train; audit logging |
| `src/ml/adaptive/__init__.py` | Export MAGG config symbols |
| `tests/ml/adaptive/test_adaptive_pipeline.py` | MAGG on/off, suppress, and growth tests |
| Supporting pre-NB09 adaptive fixes on the same branch | XGBoost retrain alignment, FE contract helpers, deploy authority, experiment recorder |

**Explicitly not modified by MAGG or by the PPAW design:** FE package logic, `drift_detector` thresholds, `model_comparator` promotion inequality, champion hyperparameters.

---

## 5. Technical Implementation

### 5.1 Difficulty streams (precondition for NB09)

**Why difficulty tiers exist.** Adaptive learning must be evaluated under controlled difficulty escalation, not under an i.i.d. reshuffle that destroys stream semantics. Each eligible URL received a difficulty score combining:

- Isolation-Forest **novelty** relative to the FE v2 training feature distribution, and
- Deployed-model **uncertainty** (prediction confidence / entropy proxy).

Tertile partitions produced Easy / Medium / Hard CSVs. **Within each tier, rows keep ascending `sample_index` order (no shuffle).** Progressive experiment order is Easy → Medium → Hard so the adaptive dataset and sliding window accumulate across tiers.

**Prevalence consequence (intentional confound).** Approximate phishing rates:

| Corpus / stream | Phishing prevalence |
|-----------------|--------------------:|
| Original train / validation | ≈ **6.13%** |
| Easy stream | ≈ **19.8%** |
| Medium stream | ≈ **23.5%** |
| Hard stream | ≈ **85.2%** |
| Adaptive cumulative (end of Exp A) | ≈ **42.8%** |

Therefore dissertation reporting uses **within-tier Adaptive − Static** deltas. Ranking Easy vs Hard by Accuracy would confound difficulty with base rate.

---

### 5.2 Experiment A protocol (MAGG disabled)

**Caller-driven cadence.** For each verified sample the runner:

1. Predict with deployed XGBoost.
2. Record probability / confidence / label.
3. Append to the adaptive dataset and to the sliding window of size `WINDOW_SIZE = 500`.
4. Every 500 verified samples (window full), call `evaluate_adaptive_cycle`.

**Cycle physics (frozen).**

1. **Drift** is conjunctive:

\[
\mathrm{drift} \;=\; \mathrm{PSI}\;\land\;\mathrm{KS}\;\land\;\mathrm{Performance}
\]

2. **If drift:** train a candidate on the unweighted corpus

\[
\mathcal{D} \;=\; \mathcal{O}_{\mathrm{train}} \;\cup\; \mathcal{A}_{\mathrm{all}},
\qquad
w_i \;=\; 1 \;\forall i
\]

using champion XGBoost hyperparameters (~850,868 original rows at ≈6.13% phishing, plus all verified adaptive rows).

3. **Promote** iff the frozen strict inequality holds:

\[
\mathrm{Promote}
\;\Leftrightarrow\;
\mathrm{F1}_c \;>\; \mathrm{F1}_d
\]

where \(\mathrm{F1}_c\) is candidate validation F1 and \(\mathrm{F1}_d\) is the deployed comparison baseline F1. Define

\[
\Delta\mathrm{F1} \;:=\; \mathrm{F1}_c - \mathrm{F1}_d.
\]

**Why this protocol was run first.** Project Report v12 audited the adaptive stack but did not measure it under streaming traffic. Experiment A is the mandatory empirical baseline: without it, any gate or weighting change would be unanchored.

**Experiment A results (full streams).**

| Quantity | Value |
|----------|------:|
| Cycles evaluated | 471 |
| Drift + retrain events | 336 |
| Promotions | 0 |
| Mean ΔF1 | ≈ −0.00691 |
| ΔF1 range | ≈ −0.0113 … −0.0060 |
| Mean ΔPrecision / ΔRecall / ΔROC-AUC | ≈ −0.00767 / −0.00625 / −0.00936 |
| Typical candidate validation F1 | ≈ 0.917 |
| Deployed comparison F1 | 0.9239 |
| Final model version | v1.0 |

**Interpretation.** Drift fires often (as expected under Easy→Hard escalation). Retraining fires every time drift fires (MAGG off). The promotion gate never opens. Candidates are systematically slightly worse than the deployed model on validation F1, not randomly noisy around the threshold.

---

### 5.3 Rejection analysis — equations and findings

All 336 retrain events left comparison artefacts. Formal reason was always:

> Current model retained because `candidate_f1 ≤ current_f1`.

**Findings that matter for research decisions.**

1. **No ties / near-ties.** Across all 336 events, \(\Delta\mathrm{F1} < 0\) with no \(|\Delta\mathrm{F1}| \le 10^{-4}\) near-ties. The gate is not “almost firing.”
2. **Secondary metrics move with F1.** Precision almost always down; recall usually down (both-down mode in 328/336 on the recall direction); ROC-AUC always down. Six cases of recall gain were insufficient to offset precision loss.
3. **Hard tier is worst on precision.** Mean ΔPrecision ≈ −0.015 on Hard, coinciding with phishing-heavy adaptive accumulation.
4. **Prior-shift signal.**

\[
\mathrm{corr}\!\left(\Delta\mathrm{F1},\; \widehat{\pi}_{\mathcal{A}}\right)
\;\approx\;
-0.65
\]

where \(\widehat{\pi}_{\mathcal{A}}\) is adaptive-bag phishing prevalence at the retrain. Higher adaptive phishing rate associates with **worse** candidate ΔF1.

**Why rejection analysis was required before changing the protocol.** Without it, a natural but incorrect response would be “retrain more often” or “upweight adaptive phishing.” The correlation evidence shows that amplifying adaptive prevalence would likely **worsen** the promotion deficit.

Artefacts: `reports/nb09/rejection_analysis/`.

---

### 5.4 MAGG — Minimum Adaptive Growth Gate (Experiment B factor)

#### 5.4.1 Why a pre-retrain gate was needed

Experiment A spent ≈ **94.7%** of adaptive cycle wall time in retrain cycles (~13.1 s mean) versus ~1.8 s for drift-only cycles. Between consecutive retrains:

- Adaptive growth was **500 samples in 329/335** intervals (median = one window).
- Absolute change in candidate validation F1 had median ≈ **0.00019**; 87% of consecutive pairs differed by &lt; 0.0005; 99% by &lt; 0.001.

Successive candidates were nearly identical on the promotion metric, yet each cost a full XGBoost fit on ~1.0M–1.2M rows. The compute purchased almost **no decision diversity**.

#### 5.4.2 Legal insertion point

MAGG sits **after** `drift_detected == True` and **before** `train_candidate_model`. Drift statistics and artefacts remain; only actuation (retrain) may be suppressed.

#### 5.4.3 Gate equation

Let \(n_t = |\mathcal{A}|\) at cycle \(t\), and let \(n_{\mathrm{last}}\) be the adaptive size at the previous retrain **attempt** (reject or promote). With threshold \(G = 2000\):

\[
\mathrm{allow\_retrain}
\;=\;
\begin{cases}
\mathrm{True} & \text{if } \neg \mathrm{ENABLE\_MAGG}\\
\mathrm{True} & \text{if } n_{\mathrm{last}} \text{ is undefined (first attempt)}\\
\mathrm{True} & \text{if } n_t - n_{\mathrm{last}} \ge G\\
\mathrm{False} & \text{otherwise (suppress)}
\end{cases}
\]

**Chosen constants.**

| Constant | Value | Why |
|----------|------:|-----|
| `ENABLE_MAGG` default | `False` | Preserve Experiment A reproducibility and log schema |
| \(G\) | 2000 | ≈ 4× `WINDOW_SIZE`; Exp A counterfactual ≈74% fewer retrains and ≈60% cycle-time cut; no missed promotions in A (there were none to miss) |

**Why G = 2000 rather than other candidates.** Alternatives (novelty thresholds, information-gain triggers, stability proxies) either need new sensors, are path-dependent on prior candidate outcomes, or cannot be counterfactually audited from existing NB09 artefacts. Growth-since-last-retrain is measurable, auditable, and does not alter drift physics.

#### 5.4.4 Implementation details

- Config: `src/ml/adaptive/config.py`
- Gate + audit: `src/ml/adaptive/adaptive_pipeline.py`
- When MAGG is **off**, no MAGG fields are written (Experiment A schema unchanged).
- When MAGG is **on**, cycles record: `gate_checked`, `adaptive_dataset_size`, `last_retrain_adaptive_size`, `growth_since_last_retrain`, `gate_threshold`, `retrain_allowed`, `retrain_suppressed_by_growth_gate`, `suppression_reason`; on retrain also `retraining_duration`, `candidate_training_size`, `candidate_validation_metrics`.
- Checkpoint field `last_retrain_attempt_adaptive_size` updates only when MAGG is enabled.
- CLI: `--enable-magg`, `--min-adaptive-growth`.

---

### 5.5 Experiment B development validation

**Intent.** Validate gate correctness and runtime behaviour on a **development subset** (first 10,000 samples per tier), with outputs isolated under `reports/experiment_b/dev/`, without overwriting Experiment A.

| Metric | Value |
|--------|------:|
| Cycles | 60 |
| Drift detected | 58 |
| Retrains | 15 |
| MAGG suppressions | 43 (~74% of drift-positive cycles) |
| Promotions | 0 |
| Mean retrain cycle time | ≈ 11.3 s |
| Mean non-retrain cycle time | ≈ 1.4 s |
| Final adaptive dataset size | 30,000 |
| Final model version | v1.0 |

**Gate behaviour check.** Suppression reasons were exclusively

\[
\mathrm{growth\_since\_last\_retrain} \in \{500, 1000, 1500\}
\;<\;
G = 2000
\]

exactly the intended intermediate cadences between allowed retrains.

**What Experiment B does *not* claim.** The 10k/tier run is a **correctness and cost** validation, not the final dissertation effect-size estimate for MAGG on full streams. Full-stream Experiment B remains optional future work if production-scale timing is needed.

---

### 5.6 Experiment C — root cause and PPAW mathematics (design only)

#### 5.6.1 Root cause (why candidates fail)

MAGG reduces unnecessary compute but does not create promotions. Experiment C therefore asks **why** candidates underperform.

The root engineering cause is the **unweighted corpus construction** used at every retrain:

\[
\mathcal{D} = \mathcal{O} \cup \mathcal{A},\qquad w_i = 1.
\]

Three interacting mechanisms:

1. **Class-prior mismatch.** Validation phishing rate \(\pi_{\mathrm{val}} \approx 0.061\), while adaptive cumulative phishing reaches ≈0.43 (Hard alone ≈0.85). Unweighted ERM trains under a shifted prior while promotion evaluates F1 on a rare-phishing validation split.
2. **Dilution.** Even at full stream end, adaptive rows remain a minority of \(\mathcal{D}\) (≤≈22% of rows against ~851k originals), so adaptive patterns contribute little to the empirical risk.
3. **Conflicting regimes.** Progressive Easy→Hard accumulation mixes dissimilar regimes into one bag without regime-aware weighting.

**Why not “just upweight adaptive”?** Because \(\mathrm{corr}(\Delta\mathrm{F1},\widehat{\pi}_{\mathcal{A}})\approx -0.65\), adaptive-only upweighting would amplify the dominant failure mode (prior shift) while only partially addressing dilution.

#### 5.6.2 PPAW decision — Prior-Preserving Adaptive Weighting

**Membership unchanged.** Every original training row and every verified adaptive row is retained. PPAW changes **only** the per-row `sample_weight` vector passed into XGBoost `fit`.

**Factored weights.**

\[
\boxed{w_i \;=\; \lambda_{g_i}\,\mu_{y_i}}
\]

with group \(g_i \in \{\mathcal{O},\mathcal{A}\}\) and class \(y_i \in \{0,1\}\).

**Why both factors are required.**

| Scheme | Hits \(\pi^\star\)? | Hits \(\rho^\star\)? | Verdict |
|--------|:------------------:|:--------------------:|---------|
| Class weights only | Yes | No | Fails anti-dilution early |
| Group weights only | No | Yes | Fails prior preservation (Exp A mode) |
| **Group × class** | **Yes** | **Yes** | **Required** |

#### 5.6.3 Pre-registered targets

\[
\pi^\star \;=\; \widehat{\pi}_{\mathrm{val}} \;\approx\; 0.0612548
\qquad\text{(exact validation empirical rate; not a rounded 6.13%)}
\]

\[
\rho^\star \;=\; 0.15
\]

**Why \(\pi^\star\) from validation, not test.** Promotion is decided on validation F1. Aligning the training prior to the promotion distribution avoids leakage and matches the decision metric’s world.

**Why \(\rho^\star = 0.15\).** In Experiment A, adaptive row share never exceeded ≈0.22 even at full stream end, and early retrains had share ≪ 0.01. Setting \(\rho^\star=0.15\) forces meaningful adaptive mass (anti-dilution) without letting the adaptive bag dominate the objective.

#### 5.6.4 Exact constraints

Gauge fixing (scale invariance of XGBoost weights up to a constant):

\[
\lambda_{\mathcal{O}} = 1,\qquad \mu_{-} = 1.
\]

Unknowns: \(\lambda_{\mathcal{A}} = \lambda > 0\) and \(\mu_{+} = \mu > 0\).

Define cell masses \(W_{g,y} = \lambda_g \mu_y n_g^{y}\), \(W_{+} = \sum_g W_{g,+}\), \(W_{-} = \sum_g W_{g,-}\), \(W = W_{+}+W_{-}\), \(W_{\mathcal{A}} = \sum_y W_{\mathcal{A},y}\), and odds \(r^\star = \pi^\star/(1-\pi^\star)\).

**Constraint C1 — prior preservation**

\[
\frac{W_{+}}{W} = \pi^\star
\quad\Leftrightarrow\quad
\frac{W_{+}}{W_{-}} = r^\star.
\]

**Constraint C2 — anti-dilution**

\[
\frac{W_{\mathcal{A}}}{W} = \rho^\star.
\]

#### 5.6.5 Closed-form / numeric solve

From C1 + gauge:

\[
\boxed{
\mu(\lambda)
=
r^\star\cdot
\frac{n_{\mathcal{O}}^{-} + \lambda\,n_{\mathcal{A}}^{-}}{n_{\mathcal{O}}^{+} + \lambda\,n_{\mathcal{A}}^{+}}
}
\tag{E1}
\]

With \(\mu=\mu(\lambda)\):

\[
W_{\mathcal{A}}(\lambda)=\lambda\bigl(\mu(\lambda)\,n_{\mathcal{A}}^{+} + n_{\mathcal{A}}^{-}\bigr),
\quad
W_{\mathcal{O}}(\lambda)=\mu(\lambda)\,n_{\mathcal{O}}^{+} + n_{\mathcal{O}}^{-}.
\]

C2 becomes the scalar equation

\[
W_{\mathcal{A}}(\lambda)\,(1-\rho^\star)
=
\rho^\star\,W_{\mathcal{O}}(\lambda).
\tag{E2}
\]

Solve for unique \(\lambda^\star > 0\) (safeguarded Brent search when coded), then \(\mu^\star = \mu(\lambda^\star)\).

**Per-row assignment (E3)**

\[
w_i =
\begin{cases}
\mu^\star & i\in\mathcal{O},\; y_i=1\\
1 & i\in\mathcal{O},\; y_i=0\\
\lambda^\star\mu^\star & i\in\mathcal{A},\; y_i=1\\
\lambda^\star & i\in\mathcal{A},\; y_i=0
\end{cases}
\]

**Normalization (E4)** — preserves \(\pi^\star\) and \(\rho^\star\):

\[
\tilde{w}_i
=
\frac{w_i}{\frac{1}{n}\sum_{j\in\mathcal{D}} w_j}
\qquad\text{so}\quad
\mathrm{mean}(\tilde{w})=1.
\]

Fit:

\[
\text{XGBoost}(\ldots,\; \texttt{sample\_weight}=\tilde{w})
\]

with champion hyperparameters unchanged. Promotion still uses \(\mathrm{F1}_c > \mathrm{F1}_d\).

#### 5.6.6 Intuition

- \(\lambda\) says: “pay more attention to adaptive **rows**” (anti-dilution).
- \(\mu\) says: “do not let the phishing-heavy adaptive bag pull the training prior away from validation” (prior preservation).

Because weights factor, adaptive phishing and adaptive legitimate are both boosted by \(\lambda\), then phishing in **both** groups is adjusted by \(\mu\). Adaptive **feature patterns** matter more; the **label prior** stays validation-aligned.

#### 5.6.7 Rejected alternatives (and why)

| Alternative | Why inferior for Experiment C |
|-------------|-------------------------------|
| Adaptive-only upweighting | Increases effective phishing prior; Exp A shows ΔF1 worsens as adaptive prevalence rises |
| Original downsampling | Discards coverage; changes effective membership; high variance |
| sklearn-style `class_weight` only | Usually targets \(\pi\approx 0.5\) or inverse-frequency — **not** \(\pi^\star\approx 0.061\); ignores dilution |
| Random oversampling | Multiplicity artefacts; weaker exact prior control |
| SMOTE | Synthesizes features → **violates FE v2** real-URL semantics |

#### 5.6.8 Status in this milestone

PPAW is **specified**, not implemented. Implementation is the first Next Step (Section 10).

---

## 6. Research Decisions

| Decision | Choice | Why |
|----------|--------|-----|
| Primary eval contrast | Within-tier Adaptive − Static | Hard ≈85% phishing invalidates Easy-vs-Hard Accuracy ranking |
| Stream order | Easy → Medium → Hard, no within-tier shuffle | Controlled escalation + temporal/stream semantics |
| Cadence | 500 = `WINDOW_SIZE` | Align evaluation with drift window; one frozen schedule |
| Promotion | Strict F1 &gt; | Frozen research ethics; diagnose failures instead of relaxing the gate |
| Retrain corpus (A/B) | Full original ∪ all adaptive, unweighted | Frozen baseline; later shown to be the adaptation bottleneck |
| Exp B cost control | MAGG with \(G=2000\), opt-in | Counterfactual: ~74% fewer retrains, ~60% cycle-time cut; no missed promotions in A |
| Default MAGG | Off | Preserve Experiment A reproducibility and schema |
| Exp B first run | 10k/tier under `reports/experiment_b/dev/` | Gate correctness without destroying Exp A artefacts or claiming full-stream effect sizes |
| Exp C direction | PPAW, not adaptive-only upweight | ΔF1 correlates negatively with adaptive prevalence |
| \(\pi^\star\) source | Validation empirical rate | Promotion-aligned prior; avoid test leakage |
| \(\rho^\star\) | 0.15 | Meaningful adaptive mass without adaptive dominance |
| PPAW membership | Keep all rows | Minimal intervention; preserves original support of the champion |

---

## 7. Challenges Encountered

1. **Windows file lock on Hard `online_predictions.csv`** mid Experiment A (`PermissionError`) interrupted the longest tier write.
2. **Zero promotions despite frequent drift** — the system was “working” (detecting change and retraining) but never improving the promotion metric.
3. **Runtime dominated by redundant XGBoost full refits** (~13 s) vs drift-only cycles (~2 s), with consecutive candidates nearly identical.
4. **Prior mismatch** between adaptive streams and validation made naive “train harder on adaptive phishing” scientifically unsafe.
5. **Configurability gap** initially (MAGG only in config constants) — Experiment B needed CLI/NB09 wiring before a safe isolated run.
6. **Temptation to change frozen components** (promotion threshold, drift conjunction, FE) after zero promotions — resisted to keep causal attribution clean.

---

## 8. Solutions Implemented

1. **Atomic CSV writes**, partial flush, and `online_predictions_full.csv` fallback for large prediction artefacts.
2. **Hard-tier resume** via `--resume-from-tier hard` with warm-start of adaptive dataset/window from Easy+Medium online predictions (no re-cycling of completed tiers).
3. **Rejection analysis module** producing per-event CSV + aggregate JSON/MD/figures under `reports/nb09/rejection_analysis/`.
4. **MAGG** with Experiment A–identical default; rich audit fields only when enabled; unit tests for on/off/suppress/growth.
5. **Experiment B isolation** under `reports/experiment_b/dev/` with runtime/gate/retrain summaries.
6. **Written authorities:** `Pre_Retraining_Gate_Recommendation.md`, `Experiment_C_Root_Cause_Recommendation.md`, `Experiment_C_PPAW_Mathematical_Design.md` (PPAW code deferred).
7. **Feature caches + incremental prediction flush** in the NB09 runner to keep full-stream runs tractable.

---

## 9. Screenshots / Diagrams

All figures are stored as separate PNGs under `docs/report-figures/v13/` with large fonts and spacing for dissertation readability:

| File | Content |
|------|---------|
| `v13_milestone_timeline.png` | Chronology since Project Report v12 |
| `v13_experiment_a_protocol.png` | Experiment A adaptive cycle |
| `v13_rejection_analysis.png` | Rejection margins and per-tier deltas |
| `v13_prior_mismatch.png` | Phishing prevalence across corpora |
| `v13_magg_gate.png` | MAGG placement after drift / before train |
| `v13_experiment_b_dev_stats.png` | Experiment B development outcomes |
| `v13_root_cause_chain.png` | Corpus construction → rejection causal chain |
| `v13_ppaw_design.png` | PPAW dual constraints and factored weights |

---

## 10. Next Development Tasks

1. **Implement PPAW-Exact** in `RetrainingEngine` behind an Experiment C flag (default **off**); unit-test the \(\pi^\star\) and \(\rho^\star\) identities after weighting.
2. **Run Experiment C** on the same 10k/tier development subset first, then full streams if promising — FE/XGB/drift/promotion remain frozen.
3. **Compare** promotions, ΔF1 distributions, \(\lambda^\star/\mu^\star\) trajectories, and weight diagnostics against Experiments A and B.
4. Optionally **align deployed comparison F1 to validation** (metadata currently carries test F1; gap ≈ 0.0008, minor vs the −0.007 mean deficit).
5. Optionally run **full-stream Experiment B** if the dissertation needs production-scale MAGG timing.
6. **Defer FastAPI / frontend** until adaptive experiments show at least one scientifically explained promotion path.

---

## 11. Version History

| Version | Milestone |
|---------|-----------|
| v02–v08 | Dataset → FE → baselines → tuning |
| v09 | Notebook 08 test evaluation + SHAP |
| v10 | Adaptive backend foundation |
| v11 | PhiUSIIL RCA + FE v2 decision |
| v12 | FE v2 implementation, NB04–08, deploy bootstrap, pre-NB09 audit |
| **v13** | **NB09 Experiment A, rejection analysis, MAGG Experiment B (dev), Experiment C PPAW design** |

Previous reports are preserved (not overwritten): `docs/Project_Report_v12.md` / `.pdf`, and earlier versions.

---

## 12. Images

PNG assets for this report live in `docs/report-figures/v13/` and are intentionally separate from the PDF so they can be inserted into the dissertation independently.

---

*End of Project Report v13.*
