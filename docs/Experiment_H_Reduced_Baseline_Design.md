# Experiment H — Reduced Baseline Corpus: Design, Data Audit & Pre-Registration

**Status:** Design + data audit + pre-registration only — **NOT implemented, NOT executed, NOT trained**  
**Date:** 2026-07-25  
**Author:** Research design (derived from repository inspection and live corpus audit)  
**Predecessor:** Experiment G (replay memory) + Post-Experiment Mixed-Distribution Evaluation (Notebook 14)  
**Positioning:** Final controlled URL experiment testing baseline-corpus dominance / adaptive-sample dilution

---

## 0. Document purpose

This document specifies Experiment H mathematically and experimentally. It is based on:

- Live audit of `datasets/ml/train.csv` (850,868 rows)
- Prior FE-v2 redundancy analysis (`reports/root_cause_analysis_2/`)
- Experiment G protocol (`docs/Experiment_G_Replay_Memory_Design.md`)
- Frozen Notebook 14 evaluation sets (`data/final_evaluation/`)
- Frozen DeepURLBench F/G stream (`data/external/deepurlbench/`)

**No models are trained. No January 2023 data is scored. No Experiments A–G artefacts are modified.**

---

## 1. Research motivation

The original supervised training corpus contains **850,868 rows**. Adaptive candidates in Experiments D–G combine:

\[
T_t = O \cup R_t \quad \text{(F)} \qquad \text{or} \qquad T_t = O \cup R_t \cup M_t \quad \text{(G)}
\]

At saturated windows (\(|A_{elig}| \geq W + M\)):

| Component | Rows | Role |
|-----------|-----:|------|
| **O** (original corpus) | 850,868 | Frozen supervised baseline |
| **R** (recent window) | 10,000 | Last eligible adaptive rows |
| **M** (replay memory) | 5,000 | SCR sample from older adaptive pool |

Total candidate corpus at saturation: **865,868 rows**.

The adaptive component (15,000 rows) represents only **1.73%** of the training corpus by row count. The original corpus is **98.27%** of rows and is **93.87% Tranco legitimate URLs** with extreme FE-v2 redundancy (98.16% of rows share only 1,850 benign feature vectors).

**Scientific question:** Does this majority-class baseline numerically dominate adaptive samples in the training corpus, reducing model plasticity toward shifted URL distributions?

**Important caveat:** Row proportion is **training-corpus representation**, not proven XGBoost sample influence. XGBoost has no explicit class weights in the frozen pipeline; tree splits respond to both row counts and feature-target associations. Experiment H tests whether reducing benign redundancy changes the stability–plasticity trade-off when adaptive architecture is held fixed.

---

## 2. Core hypothesis

### H_H (primary)

> Reducing the size of the original baseline training corpus — primarily by reducing redundant majority legitimate examples while retaining phishing information — increases the **relative training-corpus representation** of adaptive recent + replay samples and therefore improves adaptation to shifted URL distributions.

### Competing outcomes (must measure both)

| Dimension | What we measure |
|-----------|-----------------|
| **Plasticity gain** | Recent holdout F1: H-Adaptive vs H-Baseline |
| **Stability cost** | Historical validation F1, precision, legitimate-class coverage |

**We do NOT assume H_H is true.** A valid negative result is equally informative.

---

## 3. Relationship to previous experiments

| Experiment | Causal question | What changes |
|------------|-----------------|--------------|
| **D** | Does recent-window retraining (RWR) improve over full-history adaptive dilution? | Window size W on adaptive history |
| **E** | Does dual-distribution DDAP promotion improve deployed model quality? | Promotion rule + dual evaluation worlds |
| **F** | Does DDAP transfer to external DeepURLBench stream? | External stream + deployment path |
| **G** | Does replay memory (M_t) improve over recent-window-only (F)? | Adds M_t to training corpus |
| **H** | Does reduced baseline dominance increase adaptive sample influence? | **O_full → O_reduced** (single knob) |

Experiment H is a **new causal question**. It does not re-test replay memory (G), external transfer (F), or promotion mechanics (E). It isolates **baseline-corpus dominance / adaptive-sample dilution**.

**Not catastrophic forgetting:** Experiment G already addressed exclusion of older adaptive samples via replay. Experiment H addresses whether the **original** 850k corpus swamps adaptive rows.

---

## 4. Original corpus audit (Section A)

### 4.1 Source data

| Property | Value |
|----------|------:|
| **File** | `datasets/ml/train.csv` |
| **Size** | 70,495,077 bytes (67.23 MB) |
| **Columns** | 21 (`url`, `label`, `source`, 18 FE-v2 features) |
| **Construction notebook** | `notebooks/urls/05_dataset_preparation.ipynb` |
| **Split audit** | `reports/dataset/split_summary.json` (2026-07-21 UTC) |
| **Upstream matrix** | `datasets/processed/urls/url_features_v2.csv` |
| **Split method** | 1,000-row demo hold-out → stratified 80/10/10, `random_state=42` |

### 4.2 Row and class counts (Section B)

| Metric | Count | Percentage |
|--------|------:|-----------:|
| **Total rows** | **850,868** | 100.00% |
| **Legitimate (label=0)** | **798,749** | **93.8746%** |
| **Phishing (label=1)** | **52,119** | **6.1254%** |
| **Legitimate : phishing ratio** | **15.33 : 1** | — |
| **Phishing / total** | — | 6.13% |

### 4.3 Source breakdown (verified, not assumed)

Only **two** sources exist; `source` is **perfectly coupled** to `label`:

| Source | Rows | Benign | Phishing | % of train | Class purity |
|--------|-----:|-------:|---------:|-----------:|:-------------|
| **Tranco** | 798,749 | 798,749 | 0 | **93.8746%** | 100% benign |
| **PhishTank** | 52,119 | 0 | 52,119 | **6.1254%** | 100% phishing |
| **Other sources** | 0 | 0 | 0 | 0% | — |

**Tranco dominance is verified:** 798,749 / 850,868 = 93.87% of all training rows. There are no other sources in the ML split.

Master corpus before split (`reports/dataset/dataset_statistics.json`): Tranco 999,376 + PhishTank 65,210 = 1,064,586 rows → 80% train allocation yields the above counts exactly.

---

## 5. FE-v2 redundancy audit (Section C)

**Primary artefact:** `reports/root_cause_analysis_2/feature_space_analysis.md`  
**Recomputed from live `train.csv` on 2026-07-25** — matches published reports.

### 5.1 Overall redundancy

| Metric | Value |
|--------|------:|
| Total rows | 850,868 |
| Unique URLs | 850,868 |
| **Unique FE-v2 vectors (18-D)** | **15,685** |
| **Feature-vector redundancy** | **98.1566%** |
| Duplicate vector groups (size > 1) | 4,952 |
| Largest collision group | **57,407 URLs** (one vector) |
| Rows in groups ≥ 10 | 827,258 (97.2%) |
| Mean URLs per vector | 54.25 |

### 5.2 Benign vs phishing vectors

| Class | Rows | Unique vectors | Redundancy | Uniqueness rate |
|-------|-----:|---------------:|-----------:|----------------:|
| **Benign** | 798,749 | **1,850** | **99.77%** | 0.23% |
| **Phishing** | 52,119 | **14,285** | **72.59%** | 27.41% |
| **Combined** | 850,868 | **15,685** | **98.16%** | — |

### 5.3 Tranco (majority source) vector stats

| Subset | Rows | Unique vectors | Avg URLs/vector |
|--------|-----:|---------------:|----------------:|
| **All Tranco** | 798,749 | **1,850** | **431.76** |
| **Tranco bare-domain pattern**¹ | 552,323 (64.9% of train) | **176** | — |
| **PhishTank** | 52,119 | **14,285** | — |

¹ Bare-domain pattern: `url_length = domain_length ∧ num_dots = 1 ∧ num_digits = 0 ∧ num_hyphens = 0`.

**Conclusion:** ~835,000 of 850,868 training rows are redundant at the FE-v2 level. The redundancy is almost entirely Tranco benign collision. Phishing vectors are comparatively diverse and must be preserved.

---

## 6. Current adaptive dilution (Section D)

### 6.1 Experiment G saturated training corpus

At \(|A_{elig}| \geq 15{,}000\):

| Component | Rows | Share of total |
|-----------|-----:|---------------:|
| O (original) | 850,868 | **98.2676%** |
| R (recent window) | 10,000 | **1.1549%** |
| M (replay memory) | 5,000 | **0.5775%** |
| **Total** | **865,868** | 100% |
| **R / total** | — | 1.15% |
| **M / total** | — | 0.58% |
| **(R + M) / total** | — | **1.73%** |

### 6.2 Class composition at saturation (approximate)

| Component | Estimated phishing % |
|-----------|---------------------:|
| O (original train) | 6.13% |
| R + M (DeepURLBench Dec 2022 stream) | ~21–22% (from Experiment G holdout prevalence) |
| Combined corpus (row-weighted) | ~6.4% |

Adaptive rows carry higher phishing prevalence but are **1.73% of training rows**. Even with higher per-row phishing density, the original benign mass dominates corpus composition.

### 6.3 Terminology

We report **training-corpus representation** (% of rows). We do **not** claim row proportion equals gradient/tree-split influence.

---

## 7. Design principle

Experiment H must **not** randomly discard data merely to inflate adaptive percentage.

| Target for reduction | Preserve |
|---------------------|----------|
| Redundant majority legitimate (Tranco collision groups) | All phishing rows |
| Extremely frequent benign FE-v2 collision groups | Legitimate FE-v2 diversity |
| Duplicate bare-domain patterns | Source traceability (`source` column) |

**Goal:** Reduce **majority-class redundancy and baseline dominance**.  
**NOT goal:** Artificial class balancing toward 50:50.

**Confound acknowledgment:** Retaining all 52,119 phishing rows while reducing benign rows **necessarily increases phishing prevalence** in O_reduced. This is an intentional trade-off that must be reported and disentangled via error decomposition (§29).

---

## 8. Candidate reduced-baseline analysis (Sections E, F)

### 8.1 Pre-specified candidate sizes (analytical only — no training)

All candidates retain **all 52,119 phishing rows**. Benign budget = candidate_total − 52,119.

Sampling strategy for coverage estimates: **Strategy C (unique-vector-aware)** — see §10.

| Candidate total | Benign rows | Phishing rows | Benign:phishing ratio | O / (O+R+M) | (R+M) / (O+R+M) | R / (O+R+M) | Benign vector coverage | Total vector coverage | Tranco rows retained | Corpus reduction |
|----------------:|------------:|--------------:|----------------------:|------------:|----------------:|------------:|-------------------------:|------------------------:|---------------------:|-----------------:|
| **100,000** | 47,881 | 52,119 | **0.92 : 1** | 86.96% | **13.04%** | 8.70% | 100.0% | 100.0% | 6.0% | 88.2% |
| **150,000** | 97,881 | 52,119 | **1.88 : 1** | 90.91% | **9.09%** | 6.06% | 100.0% | 100.0% | 12.3% | 82.4% |
| **200,000** | 147,881 | 52,119 | **2.84 : 1** | 93.02% | **6.98%** | 4.65% | 100.0% | 100.0% | 18.5% | 76.5% |
| **250,000** | 197,881 | 52,119 | **3.80 : 1** | 94.34% | **5.66%** | 3.77% | 100.0% | 100.0% | 24.8% | 70.6% |
| **300,000** | 247,881 | 52,119 | **4.76 : 1** | 95.24% | **4.76%** | 3.17% | 100.0% | 100.0% | 31.0% | 64.7% |

**Reference (Experiment G):** O/(O+R+M) = 98.27%; (R+M)/(O+R+M) = 1.73%.

**Adaptive representation multiplier (200k vs full):** 6.98% / 1.73% = **4.0×**.

### 8.2 Minimum rows for 100% benign vector coverage

| Metric | Value |
|--------|------:|
| Unique benign FE-v2 vectors | 1,850 |
| Minimum benign rows (1 per vector) | 1,850 |
| + all phishing | 52,119 |
| **Theoretical minimum O_reduced** | **53,969** |

Any candidate ≥ 53,969 can achieve 100% benign vector coverage with vector-aware sampling. Candidates below 100k approach **balanced class ratios** (100k → 0.92:1), which risks appearing as artificial class balancing rather than redundancy reduction.

### 8.3 Strategy comparison at 200k (analytical)

| Strategy | Benign vector coverage at 200k | Total vector coverage |
|----------|-------------------------------:|----------------------:|
| **A. Random benign undersampling** | **55.4%** | 95.5% |
| **B. FE-v2-stratified sampling** | **100.0%** | 100.0% |
| **C. Unique-vector-aware + inverse-frequency fill** | **100.0%** | 100.0% |

**Random undersampling is scientifically unacceptable** at 200k: it retains ~55% of benign vectors while discarding rare patterns — exactly the failure mode §11 warns against.

---

## 9. Recommended reduced baseline (Section F)

### **Pre-registered selection: O_reduced = 200,000 rows**

| Property | Value |
|----------|------:|
| **Total rows** | **200,000** |
| **Benign (Tranco subsample)** | **147,881** |
| **Phishing (PhishTank, all retained)** | **52,119** |
| **Benign : phishing ratio** | **2.84 : 1** |
| **Phishing prevalence** | **26.06%** |
| **Tranco rows retained** | 18.5% of original Tranco |
| **Corpus size reduction** | 76.5% smaller than O_full |
| **Adaptive % at R+M saturation** | **6.98%** (vs 1.73% baseline) |
| **Adaptive representation multiplier** | **4.0×** |

### Justification (one size, no grid search)

1. **100k / 150k rejected:** Benign:phishing ratios 0.92:1 and 1.88:1 are too close to rebalancing; adaptive % (13% / 9%) may confound class-prior shift with dilution.
2. **250k / 300k rejected:** Adaptive % (5.66% / 4.76%) may be insufficient to test H_H — only 3.3× / 2.8× multipliers.
3. **200k selected:** Meaningful 4× adaptive representation increase; 100% vector coverage achievable; benign:phishing ratio 2.84:1 is shifted but not near-balanced; 76.5% corpus reduction targets redundancy not random subsampling.
4. **Not data-snooped:** Selection based on analytical table only; no model scores used.

---

## 10. Benign subsampling strategy (Section G)

### Strategies compared

| ID | Strategy | 200k vector coverage | Complexity | Verdict |
|----|----------|---------------------:|------------|---------|
| A | Deterministic random benign undersampling (`seed=42`) | 55.4% | Low | **Reject** — loses rare vectors |
| B | FE-v2-stratified: sample vectors proportional to group size, then rows | 100% | Medium | Acceptable |
| C | Unique-vector-aware: 1 row per vector guaranteed, then fill | 100% | Medium | **Recommended** |
| D | Source-aware + vector-aware (Tranco-only, so equivalent to C here) | 100% | Medium | Equivalent to C for this corpus |

### **Pre-registered strategy: C — Unique-vector-aware benign sampling**

Because `source` ↔ `label` perfectly, source-aware sampling adds no information beyond class-stratified vector sampling.

**Algorithm (deterministic, seed=42):**

```
Input: benign_df (798,749 Tranco rows), budget B = 147,881

Phase 1 — Coverage guarantee:
  For each of 1,850 benign FE-v2 vectors:
    retain exactly 1 representative row (first by stable sort on url)

Phase 2 — Budget fill (remaining B - 1,850 rows):
  From remaining rows in each vector group:
    sample with probability ∝ 1 / group_size  (inverse collision frequency)
  Use numpy RNG seed=42 for tie-breaking

Output: benign index list → persist to reduced_baseline_indices.csv
```

**Expected collision reduction at 200k:**

| Metric | Full O | O_reduced (200k, Strategy C) |
|--------|-------:|-----------------------------:|
| Max benign collision group | 57,407 | ~1,447 |
| Benign groups with >100 rows | 220 | 220 (but smaller counts) |

Rare benign vectors: **100% retained** (1,850 / 1,850).  
Extremely frequent collision groups: **proportionally reduced** via inverse-frequency fill.

---

## 11. Expected feature-vector retention (Section H)

| Metric | Full O | O_reduced (200k, Strategy C) |
|--------|-------:|-----------------------------:|
| Unique benign FE-v2 vectors | 1,850 | **1,850 (100%)** |
| Unique phishing FE-v2 vectors | 14,285 | **14,285 (100%)** |
| Unique total FE-v2 vectors | 15,685 | **15,685 (100%)** |
| Unique (feature, label) tuples | 16,135 | **16,135 (100%)** |
| Benign row count | 798,749 | 147,881 (18.5%) |

---

## 12. New class ratio and adaptive percentage (Sections I, J)

### O_reduced class composition

| Class | Rows | % |
|-------|-----:|--:|
| Benign | 147,881 | 73.94% |
| Phishing | 52,119 | 26.06% |
| **Ratio** | **2.84 : 1** | — |

*Original O: 15.33:1 — phishing prevalence increases from 6.13% to 26.06%. This is a known confound.*

### Saturated adaptive corpus (H-Adaptive at |A_elig| ≥ 15,000)

| Component | Rows | % of total |
|-----------|-----:|-----------:|
| O_reduced | 200,000 | 93.02% |
| R | 10,000 | 4.65% |
| M | 5,000 | 2.33% |
| **Total** | **215,000** | 100% |

| Metric | Experiment G (O_full) | Experiment H (O_reduced) | Change |
|--------|----------------------:|-------------------------:|-------:|
| (R+M) / total | 1.73% | **6.98%** | **4.0×** |
| O / total | 98.27% | 93.02% | −5.25 pp |
| Combined phishing % (est.)¹ | ~6.4% | ~**25.7%** | +19.3 pp |

¹ Adaptive stream phishing prevalence ~21% (Experiment G holdout mean 22.3%); combined estimate: (52,119 + 15,000 × 0.21) / 215,000.

---

## 13. H-Baseline definition (Section K)

**H-Baseline** is a supervised XGBoost model trained **once** on:

\[
O_{reduced} = \text{Strategy C sample of Tranco} \cup \text{all PhishTank}
\]

| Property | Value |
|----------|-------|
| Rows | 200,000 |
| Features | FE v2 (18 frozen features) |
| Hyperparameters | NB07 champion (unchanged) |
| Training mode | From scratch |
| Threshold | 0.5 |
| Purpose | **Primary control** for H causal comparison |

H-Baseline is **fixed** across all temporal evaluations (O_reduced does not change with stream index t). It represents "what a reduced-corpus supervised model achieves without adaptation."

**Persist as:** `data/experiment_h/reduced_baseline_train.parquet` + `reduced_baseline_manifest.json`

---

## 14. H-Adaptive definition (Section L)

**H-Adaptive** at train-end index t uses Experiment G architecture on O_reduced:

\[
T_t^{H} = O_{reduced} \cup R_t \cup M_t
\]

| Parameter | Frozen value |
|-----------|-------------|
| W (recent window) | 10,000 |
| M (replay memory) | 5,000 |
| SCR seed | 42 |
| Replay algorithm | `select_replay_memory` (SCR) |
| Training mode | From scratch XGBoost |
| Hyperparameters | NB07 champion (unchanged) |
| FE | FE v2 (frozen) |
| Threshold | 0.5 |

**Single knob changed vs G:** O_full (850,868) → O_reduced (200,000).

At each evaluation, H-Adaptive candidate is retrained from scratch on \(T_t^H\).

---

## 15. Stream and protocol (Section M)

### Stream

| Property | Value |
|----------|-------|
| **Stream file** | `data/external/deepurlbench/deepurlbench_external_frozen.parquet` |
| **Rows** | **50,241** |
| **Period** | December 2022 |
| **SHA-256** | `496adde22e57a4f7e5f0e90d5f534f2de4d47b6b701775b5fd6b80fe257e8640` |
| **Rationale** | Same stream as Experiments F/G → controlled comparison |

### Holdout protocol

| Parameter | Value |
|-----------|-------|
| Recent holdout size **H** | 500 |
| Leakage requirement | `overlap_count = 0` for every evaluation |
| Training at t | Must exclude holdout rows t+1…t+H |
| Historical evaluation world | `datasets/ml/validation.csv` (106,359 rows) |
| Recent evaluation world | 500-row temporal holdout blocks |

### January 2023 — ABSOLUTE EXCLUSION

| Dataset | Role |
|---------|------|
| `data/final_evaluation/recent_final_test.parquet` | **TEST ONLY** — never training |
| `data/final_evaluation/historical_final_test.parquet` | Endpoint evaluation only |
| `data/final_evaluation/mmixed_final_test.parquet` | Endpoint evaluation only |

January 2023 data must **not** enter Experiment H training, development, or baseline size selection.

---

## 16. Promotion question (Section M continued)

### Audit: should DDAP deployment be used?

| Option | Description | Factors changed |
|--------|-------------|-----------------|
| **A. Coupled counterfactual** | H-Baseline fixed; H-Adaptive evaluated at each holdout; no deployment | 1 (baseline size) |
| **B. Independent DDAP deployment** | Promote H-Adaptive candidates with existing δ | Baseline size + stability anchor validity |

**Problem with Option B:** DDAP promotion tolerance (δ = 0.004945) was derived under O_full historical validation behaviour. O_reduced changes the historical F1 reference surface. Reusing δ without re-derivation confounds baseline reduction with promotion policy.

### **Pre-registered decision: Option A — Coupled counterfactual evaluation**

- H-Baseline trained once on O_reduced; scored at every holdout.
- H-Adaptive retrained at each evaluation on \(O_{reduced} \cup R_t \cup M_t\).
- **No model deployment.** No promotion count as primary metric.
- Mirrors Experiment G Tier-1 design (G was counterfactual vs F deployment).

Promotion count may be logged as **descriptive secondary** only.

---

## 17. Primary causal comparison (Section N)

### Primary endpoint

**Paired recent holdout F1 difference** across matched saturated-window evaluations (\(|A_{elig}| \geq 10{,}000\)):

\[
\Delta_{Recent}^{H}(t) = F1_{recent}\big(H\text{-Adaptive}_t\big) - F1_{recent}\big(H\text{-Baseline}\big)
\]

**Primary statistic:**

\[
\overline{\Delta}_{Recent}^{H} = \frac{1}{|\mathcal{T}_{sat}|} \sum_{t \in \mathcal{T}_{sat}} \Delta_{Recent}^{H}(t)
\]

**Inference:** Paired bootstrap on holdout rows, B = 2000, seed = 42.

### Secondary exploratory (difference-in-differences) — NOT primary

If protocols align, exploratory comparison:

| Gain | Definition | Source |
|------|------------|--------|
| Gain_H | H-Adaptive − H-Baseline (recent) | Experiment H |
| Gain_G | G − F (recent) | `reports/experiment_g/full/` (persisted) |

**Caution:** Baselines differ (O_reduced vs O_full). DiD is **hypothesis-generating only**, not confirmatory.

---

## 18. Secondary comparisons (Section O)

| Comparison | Purpose | Role |
|------------|---------|------|
| **H-Adaptive vs H-Baseline** | Primary causal test | Primary |
| **H-Baseline vs v1.0** | Detect weakened starting baseline | Secondary (critical) |
| **H-Adaptive vs v1.0** | Absolute supervised reference | Secondary |
| **H-Adaptive vs G counterfactual** | Absolute adaptive reference | Secondary |
| **H-Adaptive vs F deployed** | Production endpoint reference | Secondary |

Existing endpoint models (v1.0, F v1.59, G recovered) scored on Notebook 14 frozen sets provide post-hoc absolute comparison. They are **not** primary controls.

---

## 19. Historical stability measurement (Section P)

Report at every saturated evaluation:

| Metric | H-Baseline | H-Adaptive |
|--------|-------------|------------|
| Historical validation F1 | ✓ | ✓ |
| Historical validation precision | ✓ | ✓ |
| Historical validation recall | ✓ | ✓ |

**Key question:** Does H-Adaptive gain recent performance **without unacceptable historical collapse** relative to H-Baseline?

Also report on frozen **Historical_Final** (`test.csv`) at endpoint evaluation — but only **after** Experiment H completes, using frozen Notebook 14 data.

---

## 20. Class-prior and false-positive risk (Section Q)

Experiment H **explicitly changes majority-class representation**. Required tracking:

| Stage | Metrics |
|-------|---------|
| O_reduced | Class ratio, phishing % |
| T_t^H through time | Adaptive corpus class ratio |
| Recent holdouts | Holdout prevalence (~22%) |
| Historical validation/test | Prevalence (~6.1%) |

Report **precision and recall separately**. Reduced benign corpus may:
- ↑ phishing recall (more phishing-weighted training)
- ↑ false positives (↑ FP, ↓ TN)
- ↓ precision

This trade-off is **central** to interpreting H_H.

---

## 21. Bootstrap plan (Section R)

| Parameter | Value |
|-----------|-------|
| Method | Paired bootstrap on temporal holdout rows |
| B | 2,000 |
| Seed | 42 |
| Primary statistic | Mean ΔRecent F1 (H-Adaptive − H-Baseline) |
| Secondary | Historical F1 difference, precision/recall CIs |

Pre-registered before any training.

---

## 22. Success criteria (Section S)

Experiment H is **NOT successful** merely because H-Adaptive > H-Baseline on recent F1 (H-Baseline may be intentionally weaker on shifted data).

### PRIMARY SUCCESS (all required)

1. **Plasticity:** \(\overline{\Delta}_{Recent}^{H} > 0\) on saturated-window matched holdouts.
2. **Significance:** 95% paired bootstrap CI for \(\overline{\Delta}_{Recent}^{H}\) excludes zero.
3. **Stability guard:** H-Adaptive historical validation F1 ≥ H-Baseline historical validation F1 − **0.03** (pre-registered non-inferiority band; justified by F−v1.0 historical cost of −0.012 in Notebook 14).
4. **No leakage:** `overlap_count = 0` for all evaluations.
5. **Baseline integrity:** H-Baseline historical validation F1 reported vs v1.0; if H-Baseline ≪ v1.0, adaptive gains must be interpreted as recovery from weakened baseline (§32).

### ENDPOINT RELEVANCE (evaluated post-hoc on frozen Notebook 14 sets)

6. H-Adaptive **Recent_Final F1** and **Mixed_Final F1** reported alongside G (0.593 / 0.645 from Notebook 14). Competitive if within pre-registered descriptive band — **not** a confirmatory gate (endpoint sets untouched during development).

### Explicitly NOT success criteria

- Promotion count
- H-Adaptive > v1.0 alone (confounded by baseline change)
- Recent F1 alone without stability guard

---

## 23. Failure criteria (Section T)

### Failure Mode 1 — Plasticity without stability

H-Adaptive > H-Baseline on recent F1, but:
- Historical F1 collapse > 0.03 below H-Baseline, OR
- Precision collapse with FP ↑↑

**Conclusion:** Baseline reduction increases plasticity at unacceptable stability/precision cost. **Valid negative result.**

### Failure Mode 2 — Weakened baseline artefact

H-Baseline ≪ v1.0 on historical validation, and H-Adaptive merely recovers part of that gap on recent data.

**Conclusion:** Apparent adaptive gain is partly attributable to weakened starting baseline, not improved adaptation architecture. **Do not claim H_H supported.**

### Failure Mode 3 — Class-prior shift drives outcome

Score distribution shifts upward; FP ↑ on historical data; recall ↑ on recent data — pattern consistent with "predict phishing more often" rather than genuine distributional adaptation.

**Conclusion:** Report as class-prior / threshold effect; H_H not supported as stated.

### Failure Mode 4 — Null plasticity

Bootstrap CI for \(\overline{\Delta}_{Recent}^{H}\) includes zero.

**Conclusion:** Increasing adaptive training-corpus representation (1.73% → 6.98%) does not improve recent holdout performance. Baseline dominance is **not** the binding constraint. **Valid negative result.**

---

## 24. Endpoint evaluation plan (Section U)

After Experiment H training completes (future work), evaluate endpoint models on **frozen** Notebook 14 sets:

| Model | Historical_Final | Recent_Final | Mixed_Final |
|-------|:----------------:|:------------:|:-----------:|
| H-Baseline | ✓ | ✓ | ✓ |
| H-Adaptive (final) | ✓ | ✓ | ✓ |
| v1.0 (reference) | ✓ | ✓ | ✓ |
| F v1.59 (reference) | ✓ | ✓ | ✓ |
| G counterfactual (reference) | ✓ | ✓ | ✓ |

**Rules:**
- Do NOT modify frozen test sets.
- Do NOT use endpoint scores to choose O_reduced size.
- Do NOT train on January 2023 data.
- Report both within-H causal gain AND absolute comparison vs G/F/v1.0.

---

## 25. Error mechanism (Section 29 requirement)

Require full confusion matrices:

| Evaluation context | Metrics |
|---------------------|---------|
| Temporal recent holdouts | TP, TN, FP, FN for H-Baseline and H-Adaptive |
| Historical_Final | ΔTP, ΔTN, ΔFP, ΔFN (H-Adaptive − H-Baseline) |
| Recent_Final | ΔTP, ΔTN, ΔFP, ΔFN |
| Mixed_Final | ΔTP, ΔTN, ΔFP, ΔFN |

Diagnostic: if ΔFP >> 0 and ΔTP moderate → class-prior shift hypothesis.

---

## 26. Score distribution diagnostic (Section 30)

Without changing threshold (0.5) or recalibrating:
- Plot predicted P(phishing) distributions for H-Baseline vs H-Adaptive on recent and historical holdouts.
- Detect systematic upward score shift.
- Diagnostic only — no threshold tuning.

---

## 27. Threats to validity (Section V)

| Threat | Mitigation / acknowledgment |
|--------|----------------------------|
| O_reduced intentionally altered | Pre-registered size and sampling; H-Baseline as primary control |
| Class prior changes (6% → 26% phishing in O_reduced) | Report precision/recall separately; error decomposition |
| XGBoost responds to prior shift, not just dilution | Score distribution analysis; compare H-Baseline vs v1.0 |
| Row % ≠ model influence | Terminology: "training-corpus representation" |
| FE v2 redundancy | Vector-aware sampling retains 100% vectors at 200k |
| Benign source diversity | Tranco-only benign; source column preserved |
| Same DeepURLBench stream reused | Controlled comparison to G; stream not re-selected |
| January 2023 test untouched | Absolute exclusion from training |
| Weakened baseline exaggerates adaptive gain | H-Baseline vs v1.0 is mandatory secondary |
| Only one O_reduced size tested | Analytical table justifies 200k; no grid search |
| Phishing rows all retained | Shifts class ratio — confound acknowledged |
| H-Baseline trained once vs H-Adaptive retrained | H-Baseline is static reference; appropriate for "no adaptation" control |

---

## 28. Runtime estimate (Section W)

| Reference | Value |
|-----------|------:|
| Experiment G full run | 3,883 s (~65 min) |
| G trainings per eval | 2 candidates × ~865k rows |
| H trainings | 1 H-Baseline (200k) + ~97 H-Adaptive (~215k each) |
| Row-equivalent ratio | H / G ≈ **12.5%** of G row-training load |

**Estimated Experiment H runtime: 15–30 minutes** (coupled counterfactual, no deployment overhead).

Dev smoke (25k prefix, ~49 evals): ~5–8 minutes — recommended before full run.

---

## 29. Notebook plan (Section X)

**Future notebook (NOT created in this task):**

`notebooks/15_experiment_h_reduced_baseline_adaptation.ipynb`

Structure:
1. Load and verify O_reduced manifest
2. Train H-Baseline (once)
3. Run coupled counterfactual stream evaluation
4. Bootstrap and stability analysis
5. Endpoint evaluation on frozen Notebook 14 sets (post-hoc)
6. Embedded figures and summary

---

## 30. Expected artefacts (future)

```
data/experiment_h/
  reduced_baseline_train.parquet
  reduced_baseline_indices.csv
  reduced_baseline_manifest.json     # SHA-256, counts, sampling audit

reports/experiment_h/
  preregistration.md
  configuration.json
  temporal_metrics.csv
  historical_metrics.csv
  candidate_metrics.csv
  class_composition.csv
  bootstrap_results.json
  leakage_audit.csv
  experiment_summary.json
  experiment_summary.md
  figures/
    h_baseline_vs_adaptive_composition.png
    adaptive_corpus_representation.png
    fe_vector_coverage_retained.png
    recent_f1_over_time.png
    h_baseline_vs_adaptive_recent_f1.png
    precision_recall_tradeoff.png
    historical_f1_comparison.png
    fp_fn_decomposition.png
    predicted_probability_distribution.png
    endpoint_three_world_comparison.png
```

**None of these are created during this design task.**

---

## 31. Fixed randomness (Section 12)

| Step | Seed |
|------|-----|
| Benign subsampling (Strategy C) | 42 |
| SCR replay memory | 42 |
| Bootstrap | 42 |
| XGBoost | 42 (existing `RANDOM_STATE`) |

Persist `reduced_baseline_indices.csv` with row indices and/or URL hashes for exact reproduction.

---

## 32. Frozen components (unchanged from G)

| Component | Frozen value |
|-----------|-------------|
| FE contract | FE v2, 18 features |
| URL normalisation | `normalize_url()` |
| Model family | XGBoost NB07 champion hyperparameters |
| W | 10,000 |
| M | 5,000 |
| H | 500 |
| Threshold | 0.5 |
| Stream | DeepURLBench Dec 2022 frozen parquet |
| Drift detector | Unchanged |
| PPAW | OFF |
| PhiUSIIL in training | Excluded |

**Only change:** O_full → O_reduced (200,000 rows, Strategy C).

---

## 33. Terminology (Section 39)

| Preferred | Avoid or qualify |
|-----------|-----------------|
| Baseline-corpus dominance | "Model influence" (unproven) |
| Adaptive-sample dilution | — |
| Majority-class redundancy | — |
| Reduced-baseline adaptation | — |
| Stability–plasticity trade-off | — |
| Training-corpus representation | "Gradient influence" |
| Catastrophic forgetting | Primary frame for H (that's G's question) |

---

## 34. Final recommendation (Section Y)

# **RUN EXPERIMENT H**

### Pre-registered configuration summary

| Parameter | Value |
|-----------|-------|
| **Selected baseline size (O_reduced)** | **200,000 rows** |
| **Benign count** | **147,881** (Tranco, Strategy C subsample) |
| **Phishing count** | **52,119** (all PhishTank rows retained) |
| **Benign : phishing ratio** | **2.84 : 1** |
| **Sampling strategy** | **C — Unique-vector-aware benign sampling** (guarantee 1 row/vector, inverse-frequency fill, seed=42) |
| **Expected FE-v2 vector coverage** | **100%** benign (1,850/1,850), **100%** phishing (14,285/14,285) |
| **Adaptive % at saturation (R+M)** | **6.98%** (4.0× vs Experiment G's 1.73%) |
| **Adaptive architecture** | Experiment G: \(O_{reduced} \cup R_t \cup M_t\), W=10k, M=5k, SCR seed=42 |
| **Stream** | Frozen DeepURLBench Dec 2022 (50,241 rows) — same as F/G |
| **Evaluation protocol** | Coupled counterfactual; H=500 holdout; overlap=0; no deployment |
| **Primary endpoint** | \(\overline{\Delta}_{Recent}^{H}\) = mean paired recent F1 (H-Adaptive − H-Baseline) |
| **Stability guard** | H-Adaptive historical F1 ≥ H-Baseline historical F1 − 0.03 |
| **Bootstrap** | B=2000, seed=42 |
| **Success** | ΔRecent > 0, CI excludes 0, stability guard met, no leakage, H-Baseline vs v1.0 reported |
| **Estimated runtime** | 15–30 min full; 5–8 min dev smoke |
| **Future notebook** | `notebooks/15_experiment_h_reduced_baseline_adaptation.ipynb` |

### Why RUN (not defer)

1. **Hypothesis is untested:** G tested replay memory; H tests baseline dominance — orthogonal causal factor.
2. **Data supports controlled design:** 98.16% FE redundancy permits 76.5% row reduction with 100% vector retention.
3. **Efficient:** ~15–30 min compute; final URL experiment.
4. **Clean causal structure:** H-Baseline vs H-Adaptive with single knob (O size).
5. **Endpoint bridge:** Results directly comparable to Notebook 14 three-world evaluation.
6. **Valid negative results:** Failure modes are scientifically informative for dissertation closure.

### Execution order (when approved)

1. Generate O_reduced + manifest (no model scoring)
2. Pre-register `reports/experiment_h/preregistration.md`
3. H-dev smoke (25k stream prefix)
4. Full H coupled counterfactual run
5. Endpoint evaluation on frozen Notebook 14 sets
6. Notebook 15 + Project Report v18

---

## 35. Return-format index

| Section | Topic | Document § |
|---------|-------|-------------|
| A | Original corpus audit | §4 |
| B | Original class imbalance | §4.2 |
| C | FE-v2 redundancy audit | §5 |
| D | Current adaptive dilution | §6 |
| E | Candidate reduced-baseline table | §8.1 |
| F | Recommended reduced-baseline size | §9 |
| G | Benign sampling strategy | §10 |
| H | Expected feature-vector retention | §11 |
| I | New class ratio | §12 |
| J | New adaptive-data percentage | §12 |
| K | H-Baseline definition | §13 |
| L | H-Adaptive definition | §14 |
| M | Stream/protocol | §15–16 |
| N | Primary causal comparison | §17 |
| O | Secondary comparisons | §18 |
| P | Historical stability measurement | §19 |
| Q | Class-prior/FP risk | §20 |
| R | Bootstrap plan | §21 |
| S | Success criteria | §22 |
| T | Failure criteria | §23 |
| U | Endpoint evaluation plan | §24 |
| V | Threats to validity | §27 |
| W | Runtime estimate | §28 |
| X | Notebook plan | §29 |
| Y | Final recommendation | §34 |

---

*End of Experiment H design document. No models trained. No Notebook 14 data modified.*
