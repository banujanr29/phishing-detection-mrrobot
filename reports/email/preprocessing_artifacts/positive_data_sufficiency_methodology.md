# Email Pipeline — Positive-Data Sufficiency Methodology (Design Only)

**Project:** Adaptive Phishing Detection Framework  
**Modality:** Email  
**Status:** Planning / methodology — **not implemented**  
**Date (UTC):** 2026-07-26  
**Author:** Banujan Ravishankar  

---

## Scope boundary

This document designs **Experiment 1: Positive Data Sufficiency** only. It does **not** implement splits, sampling, models, or corpus changes. It is separate from **Experiment 2: Training Class-Ratio / Baseline-Size Study**.

---

## A. Research question

**Primary question (Experiment 1):**

> Given a fixed, leakage-safe validation set and a fixed, untouched final test set, does baseline phishing-detection performance on held-out data **continue to improve materially** as the **independent, campaign-respecting fraction** of the eligible **training positive pool** increases?

**Sub-questions:**

1. Is performance still **strongly data-limited**, **improving toward saturation**, or **effectively plateauing** within the available high-confidence positive universe (~1.5k–1.6k unique eligible records before splits)?
2. Does improvement reflect **independent campaign/mechanism diversity**, or merely **additional variants of already-represented templates**?
3. If performance plateaus, is the plateau at a **credible baseline level** for adaptive-learning follow-up, or at an **unacceptable level** requiring diagnosis before any data acquisition?

**Explicitly not asked here:** whether a specific count (e.g. 1,400 or 1,500) is “enough,” or what the optimal positive:negative ratio should be (Experiment 2).

---

## B. Hypothesis / purpose

**Purpose:** Empirically determine whether the **highest-confidence eligible phishing training pool** (after Corpus v1 freeze, campaign grouping, and leakage-safe partitioning) is **sufficient in quantity and diversity** for a credible static baseline—and therefore a meaningful starting point for adaptive-learning experiments—**without** assuming sufficiency from raw counts alone.

**Working hypotheses (to be tested, not assumed):**

- **H₁ (saturation):** Beyond some fraction of the training positive pool, validation metrics show diminishing returns → existing independent positives may suffice for the current modelling scope.
- **H₂ (data-limited):** Performance increases monotonically (or near-monotonically) through 100% of the training positive pool with no clear saturation → additional **independent** phishing data may improve generalization.
- **H₃ (quality/diversity limit):** Performance plateaus at a **low** level → deficiency is likely representation, shortcuts, label quality, or diversity—not raw count; acquiring more of the same type of data is **not** the first response.

The experiment **does not** seek additional datasets merely because ~1.5k sounds small.

---

## C. Experimental control (fixed across positive fractions)

The following remain **identical** across all positive-data fraction conditions:

| Fixed element | Rationale |
|---------------|-----------|
| **Validation set** (positives and negatives) | Single reference for model/early stopping and fraction comparison |
| **Final test set** (positives and negatives) | Untouched until one final evaluation per fraction condition (or once at end—see F) |
| **Negative training set** (Experiment 1 design) | Isolates effect of positive quantity (see E) |
| **Feature representation & model family** | Same pipeline, hyperparameter search scope, and training budget |
| **Class definition** | Phishing vs non-phishing semantics frozen at Corpus v1 |
| **Campaign/template group integrity** | No fraction breaks leakage-safe groups |
| **Evaluation metrics & reporting protocol** | Comparable curves |

**Varied (independent variable):** fraction or staged expansion of **training positives only**, constructed from the frozen **training positive pool** after campaign-safe grouping.

**Not varied simultaneously:** negative corpus size/ratio (that is Experiment 2).

---

## D. Positive subset strategy

### D.1 Pool definition (prerequisite, not decided here)

Training positives drawn only from **highest-confidence eligible** records after Corpus v1 freeze, e.g.:

- **REAL_PHISHING_POOL:** Nazario canonical eligible (subject to language/artifact approval)
- **SUPPLEMENTARY_PHISHING_POOL:** PhishFuzzer CLEAR_PHISHING, English, synthetic_or_curated, canonical eligible

Exclusions remain: Nazario-derived PhishFuzzer rows, LIKELY_PHISHING quarantine, fraud/spam relabels, non-canonical duplicates, confirmed non-English where policy requires.

### D.2 Campaign/template-aware fractions

**Do not** i.i.d. sample individual emails if near-duplicate/campaign groups exist.

**Recommended construction (nested / cumulative by group):**

1. After human review of near-duplicate sample, assign each training positive to a **`campaign_group_id`** (or singleton).
2. Rank groups by a **deterministic diversity key**, e.g.:
   - primary: `source_dataset` + `provenance_type` (spread Nazario vs PhishFuzzer synthetic)
   - secondary: `phishing_mechanisms` / audit tags where available
   - tertiary: stable hash of group id
3. Define fractions **over groups**, not rows:
   - 25% ≈ first quartile of **groups** by cumulative row count target
   - 50%, 75%, 100% = nested supersets (each larger set contains all groups from smaller sets)

**Interpretation:** Adding data means adding **independent groups/campaigns**, not extra copies of the same template.

### D.3 Fraction set (provisional)

Default candidate: **25%, 50%, 75%, 100%** of training positive **groups** (by row count after group selection).

**Review after Corpus v1:** if training positives ≈ 800–1,200 post-split, consider adding **12.5%** or using **equal group-count steps** (e.g. 5 equal group batches) for finer low-data resolution. Final fractions chosen from **actual** training pool size, not fixed now.

### D.4 Diversity diagnostics (report alongside curve)

For each fraction, report:

- unique campaign groups
- source mix (Nazario vs PhishFuzzer CLEAR)
- mechanism/tag coverage (where available)
- near-duplicate group size distribution

---

## E. Negative control strategy

### E.1 Two experiments must stay separate

| | Experiment 1 | Experiment 2 |
|---|--------------|--------------|
| **Question** | More phishing training data → better? | What negative size/ratio for credible baseline? |
| **Varies** | Positive training amount | Negative training amount / ratio |
| **Fixes** | Negative training set | Positive training set (typically 100%) |

### E.2 Recommended control for Experiment 1: **fixed negative training set**

**Policy:** Use the **same full eligible negative training pool** at every positive fraction.

- Negatives = eligible **legitimate (ham)** + eligible **spam (hard negative)**, canonical, campaign-safe, with **stratified source composition** fixed at Corpus v1 (not CEAS-first-N).
- Positive fraction changes; **negative row count and source mix unchanged**.

**Why:** Isolates the effect of **adding independent phishing campaigns**. Proportional negative downsampling would confound Question A with class-ratio effects (Question B).

**Report class ratio explicitly** at each fraction (e.g. 25% positives with full negatives → imbalanced ratio). Interpret curves as **“performance vs positive training mass,”** not as optimal operating point.

### E.3 Source diversity guard (design for Corpus v1, implement later)

When freezing negative training pool, cap any single source (e.g. CEAS-08) to a **documented maximum share** or use **equal per-source caps** so negatives preserve semantic and source diversity. Exact caps decided at Corpus v1 freeze—not here.

---

## F. Validation / test policy

1. **Partition once:** train / validation / test split performed **after** Corpus v1 freeze and campaign grouping (Notebook sequence: post–Candidate v1 split notebook).
2. **Validation:** fixed for all fraction runs; used for hyperparameter selection, early stopping, and **learning-curve interpretation**.
3. **Test:** fixed and **not** used for fraction selection, hyperparameter tuning, or “pick 100% because test looks best.”
4. **Test usage options (choose one at implementation time):**
   - **Preferred:** evaluate all fractions on validation only; **single final test** evaluation for 1–2 pre-registered conditions (e.g. 75% and 100%) after curve analysis; or
   - evaluate each fraction on test **once** with Bonferroni/clear pre-registration that test is confirmatory only.

**Never:** repeatedly resample test; never choose corpus size from test performance.

---

## G. Metrics

**Primary (phishing-positive class, imbalance-aware):**

- Phishing **precision**
- Phishing **recall**
- Phishing **F1**
- **PR-AUC** (primary ranking metric under imbalance)

**Secondary:**

- ROC-AUC (context only; can be optimistic under imbalance)
- Confusion matrix (TP, FP, FN, TN)
- **False-positive rate** on negatives overall and split by **legitimate vs spam**

**Diagnostic slices (not for sufficiency threshold alone):**

- Metrics by **negative source** (CEAS, SpamAssassin, Ling, Enron ham)
- Metrics by **positive provenance** (Nazario vs PhishFuzzer synthetic)
- Error types: ham→phish vs spam→phish

**Do not** use accuracy alone for sufficiency decisions.

---

## H. Repeated-run strategy

**Goal:** Stable mean and variability without FYP-infeasible compute.

**Recommended:**

- **3–5 random seeds** for model training (not for re-splitting data).
- **1 deterministic group-order seed** for nested positive fractions (campaign ranking tie-breaks).
- Optional: **bootstrap over campaign groups** at each fraction for CIs on validation metrics (if compute allows; 100 bootstrap group resamples max).

**Do not:** re-split train/val/test per seed; do not resample campaign groups independently per seed in a way that breaks nesting.

**Report per fraction:** mean ± std (or 95% CI) for F1, PR-AUC, recall, FPR on **validation**.

---

## I. Sufficiency interpretation

| Pattern on validation | Label | Interpretation |
|----------------------|-------|----------------|
| Large gain 25→50%, smaller 50→75%, negligible 75→100% | **Plateau (Outcome A)** | Current pool may suffice for scope; document diversity evidence |
| Clear monotonic gains through 100%, no elbow | **Still improving (Outcome B)** | Plausible benefit from **independent** additional phishing data |
| Plateau but F1/recall/PR-AUC **unacceptably low** | **Poor plateau (Outcome C)** | Investigate features, shortcuts, labels, diversity **before** buying more data |

**No single magic threshold** (e.g. “F1 ≥ 0.9 means enough”). Sufficiency is **curve shape + absolute level + slice diagnostics + adaptive-learning needs**.

---

## J. More-data trigger

Seek **additional independent, high-confidence, English, phishing-specific** data only if **Outcome B** holds **and**:

- validation gains at 100% remain **practically meaningful** (not noise);
- slice analysis shows failures are **coverage gaps** (new mechanisms/brands/periods), not ham/spam confusion or source shortcuts;
- campaign diversity diagnostics show **under-represented mechanism classes**;
- Outcome C has been **ruled out** (representation/shortcut fixes attempted or assessed).

**Do not acquire** data to inflate counts via spam/fraud relabels, LIKELY_PHISHING, Nazario-derived duplicates, or oversampling.

**Priority for new data:** new campaigns, organizations, mechanisms, time periods, sources—not template variants.

---

## K. Adaptive-learning connection

- A **credible baseline** requires enough positives to learn stable decision boundaries **without** being so large that later adaptive batches are negligible relative to baseline mass.
- The learning curve identifies the **smallest nested fraction** where validation performance **plateaus acceptably**—candidate baseline training size for adaptive experiments.
- **Do not** deliberately weaken baseline (e.g. cap at 25% positives) to inflate adaptive gains.
- **Do** report baseline positive count and campaign diversity alongside adaptive results so reviewers can judge **relative adaptation magnitude** fairly.

Adaptive experiments (Experiment G-style for email, future) should reference the **evidence-based baseline fraction** chosen from this curve, not from arbitrary 1,400/1,500 targets.

---

## L. Future notebook placement

Recommended email notebook sequence (after current stop gate):

| Notebook | Role |
|----------|------|
| `02_preprocessing.ipynb` | ✅ Complete — human review gate |
| `03_corpus_candidate_v1.ipynb` | Freeze Candidate v1 after campaign threshold + language policy |
| `04_leakage_safe_split.ipynb` | Campaign-safe train/val/test partition (frozen manifests) |
| `05_feature_engineering.ipynb` | Email features (frozen spec) |
| `06_baseline_model.ipynb` | Full-pool baseline |
| **`07_positive_data_sufficiency.ipynb`** | **Experiment 1 — learning curve (this design)** |
| `08_class_ratio_baseline_study.ipynb` | Experiment 2 — negative size / ratio (separate) |
| Later | Adaptive-learning email experiments |

**Do not create Notebook 07 yet.**

---

## M. Risks / confounders

| Confounder | Mitigation in design |
|------------|---------------------|
| Campaign/template leakage | Group-aware fractions; nested by campaign_group |
| Source shortcut (CEAS metadata, etc.) | Source-stratified negatives; slice metrics by source |
| Provenance shortcut (Nazario vs PhishFuzzer) | Report by provenance; require mechanism diversity in curve |
| Class ratio shifts | Fixed negatives in Exp 1; document ratio per fraction |
| Language asymmetry | English Corpus v1 policy applied before split |
| Label noise (spam vs ham vs phishing) | Frozen semantics; spam as hard negative not phishing |
| Test peeking | Test untouched for fraction selection |
| Low positive count variance | Group-based fractions; repeated seeds; bootstrap optional |
| Repetitive templates inflating “diversity” | Group diagnostics; prefer new groups in Outcome B acquisition |

---

## N. Decisions that must wait

Cannot finalize until **Corpus v1 frozen** and **leakage-safe partitions** exist:

1. Exact training / validation / test **positive counts**
2. Final **campaign_group_id** assignments and threshold
3. **Language policy** approvals (Nazario, Enron components, Tier B sources)
4. **Negative training pool** composition and per-source caps
5. Learning-curve **fraction values** (may adjust to pool size)
6. **Baseline corpus size** for adaptive learning
7. **Positive:negative ratio** (Experiment 2)
8. Whether to seek **additional phishing datasets**
9. Model family, features, hyperparameters (after NB05–06)
10. Exact repeated-run count (within 3–5 once compute known)

---

## Final confirmation

- **No** assumption that ~1,400 or ~1,500 positives are sufficient  
- **No** decision to seek more phishing data yet  
- **No** dataset modified  
- **Notebook 02 not modified**  
- **No Candidate v1 frozen**  
- **No split created**  
- **No balancing performed**  
- **No feature engineering performed**  
- **No model trained**  
- **URL pipeline untouched**  
- **No experiment implemented**  

**Methodology design only — STOP.**
