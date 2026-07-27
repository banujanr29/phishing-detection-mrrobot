# Project Report v14

**Project:** Adaptive Phishing Detection Framework  
**Milestone:** PPAW Implementation (Experiment C validation), Root-Cause Investigations, Recent-Window Retraining (Experiment D), and Dual-Distribution Adaptive Promotion (Experiment E)  
**Date:** 2026-07-24 (UTC)  
**Branch:** `feature/url-adaptive-learning-pipeline-v2`  
**Author:** Banujan Ravishankar  
**Master dataset SHA-256:** `8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e`

---

## 1. Executive Summary

This report documents **all research and engineering completed after Project Report v13**. Project Report v13 closed with Experiment A measured, rejection science complete, MAGG validated, and **PPAW specified but not coded**. This milestone implements that specification, empirically stress-tests it, investigates deeper structural causes of adaptation failure, and introduces two successor protocols that finally produce **promotions under a pre-registered dual-world gate**.

### Scientific arc since v13

1. **Implement** PPAW-Exact (`src/ml/adaptive/ppaw.py`) and verify dual-moment identities with unit tests and a single-retrain sanity check.
2. **Stress-test** PPAW on Hard-only 10k (`reports/experiment_c/hard_validation_10k/`) — identities hold, but candidate quality **worsens** vs Experiment A (paired mean ΔF1 ≈ **−0.0135**).
3. **Investigate** why unweighted adaptation fails structurally (tier accumulation, FE v2 vector collapse) in `reports/root_cause_analysis_2/`.
4. **Execute** Recent-Window Retraining — Experiment D (`W = 10_000`) — removing tier dilution but **not** opening the frozen validation F1 gate (0 promotions; mean ΔF1 ≈ **−0.0068**).
5. **Analyse** the stability–plasticity trade-off exposed by D-dev (`reports/root_cause_analysis_3/`): Hard-regime in-sample gains (+0.014 ΔF1) vs validation precision loss (+102 FP).
6. **Pre-register and run** Dual-Distribution Adaptive Promotion — Experiment E-dev — achieving **9 promotions** (deployed **v1.0 → v1.9**) under leakage-free temporal holdout evaluation.

### Headline empirical results

| Experiment | Intervention | Promotions | Primary outcome |
|------------|--------------|----------:|-----------------|
| C sanity | PPAW-Exact, Easy first retrain | 0 | Identities pass; candidate still below deploy F1 |
| C Hard 10k val | PPAW-Exact, Hard cold-start | 0 | Mean candidate F1 **0.9039** vs Exp A **0.9173** |
| D-dev | RWR `W=10_000`, validation gate | 0 | Mean validation ΔF1 ≈ **−0.0068**; paired D−A ≈ **+1.8×10⁻⁵** |
| E-dev | RWR + DDAP (`H=500`, `δ=0.004945`) | **9** | Mean ΔRecent F1 ≈ **+0.00057**; 0 leakage invalidations |

**Official progressive Experiment C (Easy→Medium→Hard with PPAW) was deliberately not run.** The Hard 10k postmortem and Research Completion Strategy (`docs/Research_Completion_Strategy.md`) concluded that RWR targets stronger measured evidence (tier dilution) with a single interpretable knob, while PPAW’s μ-suppression mechanism is hostile to Hard-majority adaptive bags. Experiment E then resolved the promotion gate mismatch without relaxing FE, model family, or drift physics.

### What remained frozen (Experiments C–E)

- Feature Engineering contract: `fe_v2_canonical` / matrix `v2` (18 Approved features)
- Champion learner: XGBoost with Notebook 07 hyperparameters
- Drift: PSI **∧** KS **∧** Performance
- Sliding window / cadence: `WINDOW_SIZE = 500`
- Stream order: Easy → Medium → Hard, no within-tier shuffle
- PPAW targets when enabled: \(\pi^\star \approx 0.0612548\), \(\rho^\star = 0.15\)
- MAGG: disabled in C/D/E-dev runs documented here

**What changed (by experiment):**

| Component | C | D | E |
|-----------|---|---|---|
| Retrain corpus | `O ∪ A`, PPAW weights | `O ∪ tail_W(A)`, unweighted | Same as D |
| Promotion gate | `F1_c > F1_d` (validation) | Same | DDAP dual gate (recent + stability) |

---

## 2. Objectives Completed

1. Implement **PPAW-Exact** in `src/ml/adaptive/ppaw.py` with Brent solve, normalization (E4), safeguards, and fallbacks per `docs/Experiment_C_PPAW_Mathematical_Design.md`.
2. Wire PPAW into `RetrainingEngine` behind `ENABLE_PPAW` (default **off**); log full diagnostics on every weighted retrain.
3. Add **10 unit tests** in `tests/ml/adaptive/test_ppaw.py` covering identities, normalization, edge cases, and fallbacks.
4. Run **PPAW sanity check** (single Easy retrain, `n_A=500`) — all identity checks pass.
5. Run **Hard 10k PPAW validation** (18 retrains, `ppaw_exact` branch 18/18) and author postmortem analysis.
6. Complete **root-cause analysis 2**: adaptive tier accumulation + FE v2 feature-space redundancy investigation.
7. Publish **Research Completion Strategy** — decision-oriented audit selecting RWR as the next causal experiment.
8. Implement **RWR** (`src/ml/adaptive/rwr.py`) with **11 unit tests**; integrate into retraining engine.
9. Execute **Experiment D-dev** (10k/tier, `W=10_000`) with regime diagnostics and matched Experiment A comparison.
10. Complete **post-D stability–plasticity analysis** (`reports/root_cause_analysis_3/`).
11. Implement **DDAP** (`src/ml/adaptive/ddap.py`) with **16 unit tests** and pre-registration (`reports/experiment_e/dev/preregistration.md`).
12. Pre-register **H = 500** and **δ = 0.004945** (bootstrap on deployed validation F1) before E-dev execution.
13. Execute **Experiment E-dev** — 57 valid DDAP evaluations, **9 promotions**, deployed model **v1.9**.
14. Author Notebooks **10** (Experiment D) and **11** (Experiment E) with executed outputs.

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `src/ml/adaptive/ppaw.py` | PPAW-Exact weight solver and diagnostics |
| `src/ml/adaptive/rwr.py` | Recent-window adaptive slice selection |
| `src/ml/adaptive/ddap.py` | Dual-Distribution Adaptive Promotion logic |
| `src/ml/experiment_d.py` | Experiment D orchestration |
| `src/ml/experiment_d_plots.py` | Experiment D figures |
| `src/ml/experiment_e.py` | Experiment E orchestration |
| `src/ml/experiment_e_plots.py` | Experiment E figures |
| `tests/ml/adaptive/test_ppaw.py` | PPAW mathematical identity tests |
| `tests/ml/adaptive/test_rwr.py` | RWR window selection tests |
| `tests/ml/adaptive/test_ddap.py` | DDAP promotion / leakage tests |
| `scripts/run_ppaw_sanity_check.py` | Single-retrain PPAW sanity CLI |
| `scripts/run_experiment_c_hard_validation_10k.py` | Hard-only PPAW validation |
| `scripts/run_experiment_d_dev.py` | Experiment D-dev runner |
| `scripts/run_experiment_e_dev.py` | Experiment E-dev runner (+ smoke) |
| `scripts/build_and_execute_notebook_10.py` | Notebook 10 builder/executor |
| `scripts/build_and_execute_notebook_11.py` | Notebook 11 builder/executor |
| `notebooks/10_experiment_d_recent_window_retraining.ipynb` | Experiment D notebook |
| `notebooks/11_experiment_e_dual_distribution_promotion.ipynb` | Experiment E notebook |
| `docs/Research_Completion_Strategy.md` | Decision audit after PPAW Hard failure |
| `reports/experiment_c/ppaw_sanity/*` | PPAW sanity artefacts |
| `reports/experiment_c/hard_validation_10k/*` | Hard 10k PPAW validation + postmortem |
| `reports/root_cause_analysis_2/*` | Tier accumulation + FE space investigations |
| `reports/experiment_d/dev/*` | Experiment D-dev artefacts |
| `reports/root_cause_analysis_3/*` | Post-D stability–plasticity analysis |
| `reports/experiment_e/dev/*` | E-dev pre-registration, DDAP tables, promotions |
| `models/archive/baseline_v1.1.csv` … `v1.8.csv` | Archived baselines after E-dev promotions |
| `models/archive/metadata_v1.1.json` … `v1.8.json` | Version metadata chain |
| `docs/report-figures/v14/*` | This milestone’s PNG figures |
| `docs/Project_Report_v14.md` / `.pdf` | This report |
| `scripts/generate_project_report_v14.py` | PDF generator |
| `scripts/generate_project_report_v14_figures.py` | Figure generator |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `src/ml/adaptive/config.py` | `ENABLE_PPAW`, PPAW targets, `RWR_WINDOW_SIZE`, DDAP `H`, `δ`, FPR guard flags |
| `src/ml/adaptive/retraining_engine.py` | PPAW sample weights; RWR corpus slice; audit fields |
| `src/ml/adaptive/adaptive_pipeline.py` | Experiment mode hooks; DDAP evaluation scheduling |
| `src/ml/adaptive/model_comparator.py` | DDAP promotion path; historical baseline F1 alignment |
| `src/ml/adaptive/version_manager.py` | Promotion reason metadata (DDAP eval id) |
| `src/ml/adaptive/drift_detector.py` | Experiment recorder integration |
| `src/ml/train_eval.py` | Shared metric helpers for experiments |
| `tests/ml/adaptive/test_adaptive_pipeline.py` | PPAW/RWR/DDAP integration tests |
| `tests/ml/adaptive/test_retraining_engine.py` | Weighted and windowed corpus tests |
| `tests/ml/adaptive/test_version_manager.py` | DDAP promotion metadata tests |
| Other adaptive test modules | Alignment with new audit fields and flows |

**Explicitly not modified:** FE package extractors, `drift_detector` threshold constants, champion XGBoost hyperparameter file, Catalog v2 feature set.

---

## 5. Technical Implementation

### 5.1 PPAW-Exact implementation (Experiment C coding phase)

Project Report v13 froze the mathematics; this milestone implements them in `compute_ppaw_sample_weights()`.

**Weight model (unchanged from design):**

\[
w_i = \lambda_{g_i}\,\mu_{y_i},
\qquad
\lambda_{\mathcal{O}}=1,\;
\mu_{-}=1
\]

**Constraints:**

\[
\frac{W_{+}}{W}=\pi^\star,
\qquad
\frac{W_{\mathcal{A}}}{W}=\rho^\star
\]

**Closed form (E1) and scalar solve (E2):**

\[
\mu(\lambda)
=
r^\star\cdot
\frac{n_{\mathcal{O}}^{-} + \lambda\,n_{\mathcal{A}}^{-}}{n_{\mathcal{O}}^{+} + \lambda\,n_{\mathcal{A}}^{+}},
\qquad
r^\star=\frac{\pi^\star}{1-\pi^\star}
\]

\[
W_{\mathcal{A}}(\lambda)\,(1-\rho^\star)
=
\rho^\star\,W_{\mathcal{O}}(\lambda)
\]

**Normalization (E4):**

\[
\tilde{w}_i
=
\frac{w_i}{\frac{1}{n}\sum_j w_j}
\qquad\Rightarrow\quad
\mathrm{mean}(\tilde{w})=1
\]

**Implementation safeguards (Section 6 of design doc):**

| Safeguard | Purpose |
|-----------|---------|
| `min_adaptive_rows = 500` | Defer PPAW until adaptive bag is non-trivial |
| Brent bracket on \(\lambda \in (0, \lambda_{\max}]\) | Unique positive root of (E2) |
| `weight_dynamism_cap = 10_000` | Reject numerically explosive weights |
| Fallback branches `ppaw_class_only`, `uniform` | Graceful degradation if exact solve fails |

**Why implement before running progressive Exp C.** Unit tests and the sanity check de-risk the solver independently of streaming orchestration. A failed implementation would confound any Exp C outcome.

#### 5.1.1 PPAW sanity check (Easy, first retrain)

Scope: stop at Easy `row_in_tier = 499`, single drift cycle, `n_A = 500`.

| Check | Result |
|-------|--------|
| Branch | `ppaw_exact` |
| \(\lambda^\star\) | 304.32 |
| \(\mu^\star\) | 0.830 |
| \(\|\hat\pi_w - \pi^\star\|\) | 0 (≤ ε) |
| \(\|\hat\rho_w - \rho^\star\|\) | 2.8×10⁻¹⁴ |
| mean(\(w\)) | 1.0 |
| max/min ratio | 366.7 (< κ) |
| Promoted | **No** (candidate F1 0.9164 vs deploy 0.9239) |

**Interpretation.** Implementation is correct; the frozen validation gate still rejects the first PPAW candidate by ≈0.0076 F1 — the same order of deficit as Experiment A.

#### 5.1.2 Hard 10k PPAW validation (non-official)

**Protocol note.** This run starts with an **empty adaptive bag on Hard** (cold start). Experiment A’s Hard window had ≈158k–167k cumulative adaptive rows from Easy+Medium. The validation is a **stress test**, not a matched control for progressive Exp C.

| Metric | Exp A Hard 10k | PPAW Hard val | Δ |
|--------|---------------:|--------------:|--:|
| Retrains | 18 | 18 | 0 |
| Promotions | 0 | 0 | 0 |
| Mean candidate F1 | 0.9173 | 0.9039 | −0.0134 |
| Mean ΔF1 vs deployed | −0.0066 | −0.0201 | −0.0135 |
| Paired mean ΔF1 (PPAW − A) | — | **−0.0135** | — |
| Online stream metrics | identical | identical | 0 |

Online metrics match because neither run promoted (deployed stayed v1.0). Degradation is confined to **candidate training quality**.

**PPAW diagnostics (18/18 retrains):**

- Branch: `ppaw_exact` only (0 fallbacks)
- \(\lambda^\star\): mean 125.7, range 52–377
- \(\mu^\star\): mean **0.136**, range 0.127–0.174
- Identities: \(\hat\pi_w = \pi^\star\), \(\hat\rho_w = \rho^\star\) every cycle

**Postmortem mechanism (why worse despite correct weights).** On Hard-majority adaptive bags, prior preservation forces \(\mu^\star \ll 1\). Per-row effective factors (gauge form):

| Cell | Symbol | Early Hard retrain | Late Hard retrain |
|------|--------|-------------------:|------------------:|
| Original legitimate | 1 | 1 | 1 |
| Original phishing | \(\mu\) | 0.174 | 0.127 |
| Adaptive legitimate | \(\lambda\) | 377 | 52 |
| Adaptive phishing | \(\lambda\mu\) | 65 | 6.6 |

Adaptive phishing retains absolute weight via \(\lambda\mu\), but **relative to adaptive legitimate** phishing is downweighted by \(\mu\). On Hard streams (≈75% adaptive phishing at first retrain), the objective under-emphasises the very patterns the stream injects.

**Decision.** Hard 10k falsifies “PPAW helps immediately on Hard cold-start” but does **not** establish failure on the official progressive protocol. Given μ-suppression physics and Research Completion Strategy priorities, **official progressive Experiment C was deferred** in favour of RWR (Experiment D).

---

### 5.2 Root-cause analysis 2 — structural bottlenecks

Two investigations quantify why unweighted `O ∪ A` fails regardless of weighting tweaks alone.

#### 5.2.1 Tier accumulation (Hypothesis H1)

During **Hard-phase** retrains in Experiment A (22 events):

| Quantity | Value |
|----------|------:|
| Hard-origin share of adaptive bag (mean / max) | **7.0% / 29.9%** |
| Easy + Medium share during Hard retrains | **≈93%** |
| Hard share of **combined** corpus at last Hard retrain | **6.23%** |
| Original rows share of combined corpus | **≥78%** |

Structural cause: progressive protocol permanently retains prior tiers. Hard cannot become an adaptive majority until \(n_h > n_{\mathrm{Easy}} + n_{\mathrm{Medium}}\) (>157,197 rows), exceeding Hard stream size (78,598).

\[
\text{Hard share of combined} = \frac{n_h}{n_O + n_a}
\]

At first Hard retrain: \(1000 / 1{,}009{,}065 \approx 0.10\%\).

#### 5.2.2 FE v2 feature-space collapse (Hypothesis H2)

| Corpus | Rows | Unique feature vectors | Redundancy |
|--------|-----:|-----------------------:|-----------:|
| Original train | 850,868 | **15,685** | **98.16%** |
| Adaptive (Exp A end) | 235,795 | 24,040 | 89.8% |
| Tranco bare domains alone | 552,323 | 176 vectors | 69.1% pattern |

**Why this matters for adaptation.** Many distinct URLs map to identical 18-dimensional vectors. Candidates trained on adaptive rows often revisit feature vectors already saturated in the original corpus — adaptive rows change **counts and priors** more than **support in feature space**.

**Explicit non-claim.** Redundancy is a **design + dataset composition** property, not an extractor bug (`normalize_url` intentionally merges variants).

---

### 5.3 Experiment D — Recent-Window Retraining (RWR)

#### 5.3.1 Intervention

**Change only:** candidate training corpus becomes

\[
\mathcal{D}_{\mathrm{RWR}}
=
\mathcal{O}_{\mathrm{train}}
\;\cup\;
\mathrm{tail}_{W}(\mathcal{A})
\]

with pre-registered **`W = 10_000`** (insertion order, eligible verified samples only).

**Storage unchanged:** full cumulative adaptive history remains for drift, logging, and DDAP holdout scheduling.

**Why RWR over progressive PPAW (Research Completion Strategy).**

| Evidence | RWR response | PPAW concern |
|----------|--------------|--------------|
| Hard rows ≤6.2% of combined corpus | Forgets stale Easy/Medium mass | μ-suppression on Hard bags |
| Tier accumulation mean 93% non-Hard in Hard phase | Emphasises recent regime | Dual-moment complexity |
| corr(ΔF1, adaptive prevalence) ≈ −0.65 | Does not amplify prior via weights | Prior repair can suppress Hard phishing |

#### 5.3.2 RWR window audit

`select_recent_adaptive_window()` returns `(training_frame, audit)` with:

- `rwr_used_count`, `window_start_index`, `window_end_index`
- Tier composition via `tier_counts_in_index_range()`

**11 unit tests** cover empty history, partial windows, boundary indices, and tier counting.

#### 5.3.3 Experiment D-dev results (10k/tier)

| Metric | Value |
|--------|------:|
| Cycles | 60 |
| Drift-positive | 58 |
| Retrains | 58 |
| Promotions (validation gate) | **0** |
| Mean validation ΔF1 | **−0.006797** |
| Median validation ΔF1 | −0.006817 |
| Paired D−A mean candidate F1 | **+1.8×10⁻⁵** |
| Elapsed | ≈779 s |

**Interpretation.** RWR is **neutral** vs Experiment A on the frozen validation promotion metric (paired difference ≈ 0). Removing tier dilution did not repair the ≈0.007 validation deficit.

#### 5.3.4 Regime metrics (Hard-tier diagnostic)

Experiment D also logs **in-sample regime metrics** on the current-tier window `[i−499, i]` at each retrain.

| Tier | Mean candidate ΔF1 (regime window) |
|------|-----------------------------------:|
| Hard (18 retrains) | **+0.0140** |
| Easy / Medium | ≈ 0 |

**Critical caveat (root-cause analysis 3).** Overlap audit: **100%** of regime evaluation rows lie inside the RWR training tail at every retrain. This is **in-sample** evaluation — not leakage of future labels, but **complete train/evaluation overlap**.

Hard +0.014 is therefore an **upper-bound adaptation signal**, not evidence of out-of-sample Hard generalization.

#### 5.3.5 Stability–plasticity decomposition (post-D analysis)

On **static validation** (promotion world, 6.13% phishing):

| Error transition | Deployed → Candidate Δ |
|------------------|----------------------:|
| True positives | +5 |
| True negatives | **−102** |
| False positives | **+102** |
| False negatives | −5 |

Candidates gain a handful of phishing recalls but pay with **precision collapse on legitimate URLs** — classic prior-shift behaviour when Hard-heavy RWR windows (mean phishing ≈55% during Hard phase) meet validation’s 6% world.

**Promotion gate verdict:** behaving as designed — rejects candidates that harm validation F1 even when in-sample Hard metrics improve.

---

### 5.4 Experiment E — Dual-Distribution Adaptive Promotion (DDAP)

Experiment D proved that **changing corpus construction alone** cannot open a single-world validation gate. Experiment E changes **only the promotion rule** (pre-registered) while keeping D’s RWR training corpus.

#### 5.4.1 Research question

Can an adaptively retrained candidate outperform the deployed model on **unseen** samples from the **current shifted distribution** while preserving **acceptable** performance on the **historical validation distribution**?

#### 5.4.2 Temporal protocol

```
[past verified ≤ t]  →  candidate training (RWR eligible rows)
        ↓
   freeze candidate
        ↓
[t+1 … t+H] verified  →  recent holdout (NOT in training)
        ↓
 evaluate deployed + candidate on holdout  ("recent world")
 evaluate deployed + candidate on validation.csv  ("historical world")
        ↓
 DDAP promotion decision
        ↓
 holdout rows become training-eligible for future cycles
```

**Leakage invariant:**

\[
\mathcal{I}_{\mathrm{train}} \cap \mathcal{I}_{\mathrm{holdout}} = \emptyset
\]

If overlap count > 0 → evaluation **INVALID**, no promotion.

#### 5.4.3 Pre-registered constants

| Symbol | Value | Justification |
|--------|------:|---------------|
| \(H\) | **500** | Matches `WINDOW_SIZE` and eval cadence; ≈410 phishing URLs expected at Hard prevalence |
| \(W\) | **10_000** | Same as Experiment D |
| \(\delta\) | **0.004945** | Bootstrap one-sided tolerance: deployed validation F1 point − 2.5th percentile (2000 resamples, seed 42) |
| FPR guard | **omitted** | F1 non-inferiority with \(\delta\) already limits precision/recall trade-offs |

**Bootstrap evidence for \(\delta\):**

| Statistic | Value |
|-----------|------:|
| Deployed validation F1 (point) | 0.917112 |
| Bootstrap std | 0.002558 |
| 2.5th percentile | 0.912167 |
| \(\delta = \mathrm{point} - p_{2.5}\) | **0.004945** |

**Why not use Experiment A rejection margin (~0.0069) for \(\delta\).** That margin confounds adaptive effects with sampling uncertainty; \(\delta\) must characterise **deployed-only** validation variability.

#### 5.4.4 Promotion equations (exact)

For evaluation \(e\) with leakage audit \(A\):

\[
\mathrm{INVALID}(e) \;\Leftrightarrow\; |A.\mathrm{overlap}| \neq 0
\]

\[
\mathrm{recent\_pass}(e)
\;\Leftrightarrow\;
F1^{\mathrm{recent}}_c > F1^{\mathrm{recent}}_d
\]

\[
\mathrm{stability\_pass}(e)
\;\Leftrightarrow\;
F1^{\mathrm{hist}}_c \;\geq\; F1^{\mathrm{hist}}_d - \delta
\]

\[
\mathrm{PROMOTE}(e)
\;\Leftrightarrow\;
\neg\mathrm{INVALID}(e)
\;\land\;
\mathrm{recent\_pass}(e)
\;\land\;
\mathrm{stability\_pass}(e)
\]

Both models scored at threshold **0.5** (frozen). Historical world uses live predictions on `datasets/ml/validation.csv` (106,359 rows).

#### 5.4.5 DDAP implementation and tests

`src/ml/adaptive/ddap.py` provides:

- `VerifiedStreamSample`, `PendingDDAPEvaluation`, `LeakageAuditResult`
- Holdout buffer management across cadence boundaries
- `evaluate_ddap_promotion()` applying the conjunctive rule

**16 unit tests** cover: zero overlap requirement, recent-only pass insufficient, stability-only pass insufficient, dual pass promotes, overlap invalidates, holdout sizing, and training window bookkeeping.

#### 5.4.6 Experiment E-dev results

| Metric | Value |
|--------|------:|
| Stream samples | 30,000 (10k/tier) |
| DDAP evaluations | 57 |
| Valid evaluations | 57 |
| Invalid (leakage) | **0** |
| Promotions | **9** |
| Mean ΔRecent F1 (all evals) | +0.000565 |
| Mean ΔHistorical F1 (all evals) | +8.8×10⁻⁵ |
| Elapsed | ≈1009 s |
| Final deployed version | **v1.9** (from v1.0) |

**Promotions by tier:**

| Tier | Promotions |
|------|----------:|
| Easy | 0 |
| Medium | 1 |
| Hard | 8 |

**Why Easy had zero promotions.** Early holdouts have low phishing prevalence (≈11–27%); at threshold 0.5, both models often predict all-negative, yielding **degenerate near-zero recent F1** where deployed and candidate tie. Recent pass requires strict inequality.

**Promoted-event quality (n=9 means):**

| Metric | Mean |
|--------|-----:|
| ΔRecent F1 | **+0.00411** |
| ΔHistorical F1 | **+2.6×10⁻⁵** |

Historical F1 barely moves — by design \(\delta\) allows at most ≈0.005 degradation; promoted candidates sit near the stability floor while winning on recent holdout.

**Model version chain.** Each promotion archives the prior artefact (`models/archive/`) and updates `models/deployed/current_model.joblib`. Final metadata records DDAP eval id `b68cbe70-…` for the v1.8→v1.9 promotion on Hard cycle 18.

---

## 6. Research Decisions

| Decision | Choice | Why |
|----------|--------|-----|
| Implement PPAW before progressive Exp C | Code + sanity + Hard stress | De-risk solver; Hard stress exposes μ mechanism early |
| Hard 10k protocol | Hard-isolated cold start | Fast stress test; labelled pessimistic in postmortem |
| Skip official progressive PPAW | Defer after Hard failure + strategy doc | RWR targets stronger structural evidence with one knob |
| RWR window \(W\) | 10,000 | Matches dev subset scale; ~20 windows at cadence 500 |
| Regime metrics in D | In-sample tier window | Diagnostic only; overlap documented before interpretation |
| Next gate change | DDAP dual-world | D showed validation-only gate blocks plasticity |
| Holdout \(H\) | 500 | Pre-registered; matches cadence; sufficient Hard mass |
| Stability \(\delta\) | Bootstrap 0.004945 | Deployed-only sampling uncertainty; not adaptive rejection margin |
| FPR guard | Omitted | No independent bootstrap evidence for ε; report FP/FN diagnostically |
| E-dev scope | 10k/tier under `reports/experiment_e/dev/` | Isolated from A/B/C/D; dissertation-close evidence |
| FE / model / drift | Frozen | Causal attribution across experiment chain |

---

## 7. Challenges Encountered

1. **PPAW identities pass but candidates worsen on Hard** — correct mathematics can be hostile to Hard phishing-majority bags via \(\mu \ll 1\).
2. **Hard 10k vs progressive Exp A mismatch** — cold-start protocol pessimistic; easy to over-interpret negative result.
3. **Tier accumulation is structural** — Hard cannot dominate adaptive bag under progressive protocol without exceeding stream size.
4. **FE v2 vector collapse** — 98% training redundancy limits marginal information from adaptive rows.
5. **RWR neutral on validation** — removing dilution insufficient; paired D−A ≈ 0.
6. **Misleading Hard +0.014 in D-dev** — 100% train/evaluation overlap on regime windows; required post-D analysis before any claim.
7. **Easy-tier DDAP degeneracy** — low-prevalence holdouts produce near-zero F1 for both models at threshold 0.5.
8. **Test environment dependency** — adaptive unit tests require `numpy`, `scipy`, `pandas`, `xgboost` in the runtime environment (37 new tests across PPAW/RWR/DDAP modules).

---

## 8. Solutions Implemented

1. **PPAW module** with exact solve, normalization, dynamism cap, and auditable fallbacks; integrated into retraining engine behind feature flag.
2. **PPAW sanity CLI** producing pass/fail identity report before full experiments.
3. **Hard 10k validation runner** isolated under `reports/experiment_c/hard_validation_10k/` with paired Exp A comparison.
4. **Written postmortem** separating evidence, mathematics, and hypothesis tags.
5. **Root-cause analysis 2** quantifying tier shares and FE uniqueness with reproducible CSV derivations.
6. **Research Completion Strategy** documenting decision tree and explicit non-goals.
7. **RWR module** with window audit fields and tier composition helpers.
8. **Experiment D orchestrator** with regime metrics, matched A comparison, and notebook 10.
9. **Post-D analysis** with overlap audit, confusion transitions, and explicit “do not claim” list.
10. **DDAP module** with pre-registration document frozen before execution.
11. **Experiment E orchestrator** with leakage audit CSV, dual-metric tables, promotion event log, and notebook 11.
12. **Version manager extensions** storing DDAP promotion reasons in deployed metadata.

---

## 9. Screenshots / Diagrams

All figures are stored as separate PNGs under `docs/report-figures/v14/` with large fonts and spacing for dissertation readability:

| File | Content |
|------|---------|
| `v14_milestone_timeline.png` | Chronology since Project Report v13 |
| `v14_ppaw_sanity_identities.png` | PPAW identity checks and λ/μ diagnostics |
| `v14_experiment_c_hard_comparison.png` | Exp A vs PPAW Hard candidate F1 |
| `v14_tier_accumulation.png` | Hard-origin share during Hard-phase retrains |
| `v14_rwr_corpus.png` | Full history vs RWR tail corpus |
| `v14_stability_plasticity.png` | D-dev validation ΔF1 vs Hard regime ΔF1 |
| `v14_ddap_protocol.png` | Temporal holdout and dual evaluation |
| `v14_experiment_e_outcomes.png` | E-dev promotions and dual-metric deltas |

---

## 10. Next Development Tasks

1. **Dissertation synthesis chapter** — integrate Experiments A–E as a causal chain: corpus → gate → promotion, with explicit negative and positive results.
2. **Optional full-stream Experiment E** — if production-scale promotion timing evidence is needed (dev run used 10k/tier).
3. **Report within-tier streaming metrics** for E-dev under deployed v1.9 vs static v1.0 counterfactual (NB09 plan metrics).
4. **Do not run official progressive PPAW Exp C** unless explicitly required for completeness — Hard postmortem + strategy doc already document expected μ-suppression risk.
5. **Defer FE v3 / FastAPI** — adaptive research question is scientifically closable on current evidence; FE v3 would reset the baseline.
6. **Archive final model v1.9** with reproducibility manifest (protocol JSON, stream SHA, config snapshot).

---

## 11. Version History

| Version | Milestone |
|---------|-----------|
| v02–v08 | Dataset → FE → baselines → tuning |
| v09 | Notebook 08 test evaluation + SHAP |
| v10 | Adaptive backend foundation |
| v11 | PhiUSIIL RCA + FE v2 decision |
| v12 | FE v2 implementation, NB04–08, deploy bootstrap, pre-NB09 audit |
| v13 | NB09 Experiment A, rejection analysis, MAGG Experiment B (dev), PPAW design |
| **v14** | **PPAW implementation + Hard validation, RCA-2, Experiment D (RWR), RCA-3, Experiment E (DDAP), 9 promotions** |

Previous reports are preserved (not overwritten): `docs/Project_Report_v13.md` / `.pdf`, and earlier versions.

---

## 12. Images

PNG assets for this report live in `docs/report-figures/v14/` and are intentionally separate from the PDF so they can be inserted into the dissertation independently.

---

*End of Project Report v14.*
