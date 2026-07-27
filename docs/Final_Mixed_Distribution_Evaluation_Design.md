# Final Mixed-Distribution Model Evaluation — Design & Data-Availability Audit

**Project:** Adaptive Phishing Detection Framework  
**Document type:** Pre-execution design + data audit (no training, no scoring, no test-set creation)  
**Date:** 2026-07-25 (UTC)  
**Status:** Design only — awaiting approval before execution  
**Relationship:** Post-experiment evaluation; **not** Experiment H; **not** adaptive learning  

---

## 1. Motivation

Our existing URL adaptive-learning metrics answer **different scientific questions**:

| Metric family | What it measures | Typical data |
|---------------|------------------|--------------|
| **Historical F1** | Stability / performance on the frozen internal reference distribution | `datasets/ml/validation.csv` (106,359 rows) |
| **Recent F1** | Adaptation / temporal generalization on unseen stream holdouts | 500-row holdout windows inside PhiUSIIL (E/D) or DeepURLBench (F/G) streams |

Therefore:

- **Historical F1 ≈ stability / old-distribution performance**
- **Recent F1 ≈ adaptation / current-distribution generalization**

Neither metric alone should be described as the model's complete **"overall F1"**.

### Research question for this evaluation

> How do the original supervised champion and the final adapted models perform when evaluated on a held-out population containing **both** the historical internal distribution and a **new** external recent URL distribution?

This is a **post-experiment, snapshot-only evaluation** of already-trained models. It does not change Experiments A–G, DDAP, replay memory, or any frozen protocol.

---

## 2. Critical Scientific Requirement

The mixed evaluation must **not** simply reuse data that already participated in:

- model training (adaptive or static)
- replay memory construction
- DDAP promotion decisions
- threshold / hyperparameter tuning
- champion selection
- Experiment G architecture or G-dev → full-G continuation decisions

We must distinguish:

| Category | Definition |
|----------|------------|
| **A. Genuinely untouched final-test data** | Never used for training, tuning, promotion, or prior model scoring (except where explicitly disclosed as a one-time static evaluation) |
| **B. Previously used validation/holdout data** | Used during development, adaptive cycles, or prior reporting |

This audit classifies every candidate source before any test-set construction is approved.

---

## 3. Data Inventory — Complete Split Audit

### 3.1 Original supervised data (Tranco + PhishTank master)

**Master corpus:** `datasets/processed/urls/url_dataset_processed.csv`  
**Rows:** 1,064,586 | **Phishing prevalence:** 6.13% (65,210 / 1,064,586)  
**Master SHA-256:** `8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e`  
**Provenance:** Tranco (benign) + PhishTank (phishing); stratified ML splits from FE v2 matrix (`reports/dataset/split_summary.json`, NB05, `random_state=42`).

| Dataset / Split | Path | Rows | Prevalence | Training? | HP / champion selection? | Historical validation? | Promotion use? | Replay use? | Previously inspected? | Eligible for final test? |
|-----------------|------|-----:|-----------:|:---------:|:------------------------:|:----------------------:|:--------------:|:-----------:|:---------------------:|:------------------------:|
| **Train** | `datasets/ml/train.csv` | 850,868 | 6.13% | **Yes** (NB06–07, all adaptive `original_train`) | No (validation used) | No | Indirect (corpus for all retrains) | Indirect (never in M_t directly) | Yes | **No** |
| **Validation** | `datasets/ml/validation.csv` | 106,359 | 6.13% | No | **Yes** (NB06–07 tuning) | **Yes** (DDAP historical world, all E/F/G cycles) | **Yes** (stability gate) | No | Yes | **No** |
| **Test** | `datasets/ml/test.csv` | 106,359 | 6.13% | No | No | No | No | No | **Yes** (NB08 once on static XGBoost champion) | **Conditional — see §4** |
| **Demo stream** | `datasets/ml/demo_stream.csv` | 1,000 | 6.1% | No | No | No | No | No | Yes | **No** (UI/demo only) |
| Tranco raw | `datasets/raw/urls/tranco.csv` | 999,376 | 0% phish | Incorporated into master → train mostly | — | — | — | — | Yes | **No** |
| PhishTank raw | `datasets/raw/urls/phishtank.csv` | 65,210 | 100% phish | Incorporated into master → train mostly | — | — | — | — | Yes | **No** |
| FE v1 archived splits | `datasets/ml_fe_v1/{train,val,test}.csv` | same counts | same | Ablation only | Ablation | No | No | No | Yes | **No** |

**Mutual exclusivity:** Verified at split time (`mutual_exclusivity_verified: true`); enforced in `src/ml/data.py`.

**NB08 prior use of test.csv:** Documented in `reports/evaluation/evaluation_metrics.json` — XGBoost champion scored **once** on test (F1 = 0.923936, threshold = 0.5, `test_passes: 1`). This is **disclosed prior use** for the static v1.0-equivalent champion only. Experiment F (v1.59) and G counterfactual paths **never** scored `test.csv`.

---

### 3.2 PhiUSIIL external streams

| Dataset / Split | Path | Rows | Temporal | Training? | Recent holdout? | Promotion? | Replay? | Inspected? | Eligible for final test? |
|-----------------|------|-----:|----------|:---------:|:---------------:|:----------:|:-------:|:----------:|:------------------------:|
| PhiUSIIL raw | `datasets/raw/urls/PhiUSIIL_Phishing_URL_Dataset.csv` | 235,795 | UCI order (not calendar) | No (external) | No | No | No | Yes | **No** (fully characterised) |
| Easy tier stream | `reports/stream_difficulty/easy_stream.csv` | 78,599 | Fixed tier order | Partial (E/D adaptive corpus) | **Yes** (500-row H within stream) | **Yes** (E) | No | Yes | **No** |
| Medium tier stream | `reports/stream_difficulty/medium_stream.csv` | 78,598 | Fixed tier order | Partial | **Yes** | **Yes** (E) | No | Yes | **No** |
| Hard tier stream | `reports/stream_difficulty/hard_stream.csv` | 78,598 | Fixed tier order | Partial | **Yes** | **Yes** (E) | No | Yes | **No** |
| **NB09 / Experiment A** | All three tiers, full progressive | **235,795** | Tier-ordered | **Yes** (adaptive retrains) | **Yes** | Rejection-only | No | Yes | **No** |
| **Experiment D-dev** | First 10,000 rows × 3 tiers | **30,000** | Tier-ordered | **Yes** | **Yes** | No promotions | No | Yes | **No** |
| **Experiment E-dev (DDAP)** | First 10,000 rows × 3 tiers | **30,000** | Tier-ordered | **Yes** | **Yes** | **Yes** (9 promotions) | No | Yes | **No** |
| PhiUSIIL static baseline | Full raw scored once | 235,795 | — | No | No | No | No | Yes | **No** |

PhiUSIIL streams are **exhaustively used** for adaptive development (A, D, E) and external baseline characterisation. No untouched PhiUSIIL partition remains for a final recent test.

---

### 3.3 DeepURLBench external streams

| Dataset / Split | Path | Rows | Temporal range | Training? | Recent holdout? | Promotion? | Replay? | Inspected? | Eligible for final test? |
|-----------------|------|-----:|----------------|:---------:|:---------------:|:----------:|:-------:|:----------:|:------------------------:|
| Full remote corpus | HuggingFace `DeepInstinct/DeepURLBench` | 22,192,924 | 2010-06-01 → **2023-03-08** | — | — | — | — | Audited only | N/A (remote) |
| Pre-clean 50k slice | `data/external/deepurlbench/deepurlbench_external_50k.parquet` | 50,399 | 2022-12-01 → 2022-12-02 | — | — | — | — | Yes | **No** |
| **Frozen F/G stream** | `data/external/deepurlbench/deepurlbench_external_frozen.parquet` | **50,241** | 2022-12-01 → 2022-12-02 23:59:53 | **Yes** (R_t in retrains) | **Yes** (500-row H_t) | **Yes** (F: 59 promotions) | **Yes** (G: M_t from A_old) | Yes | **No** |
| **Experiment F** | Same frozen stream | 50,241 (full) | Dec 2022 | **Yes** | **Yes** | **Yes** | No | Yes | **No** |
| **Experiment G-dev** | Same frozen stream, prefix | 25,000 | Dec 2022 (prefix) | **Yes** | **Yes** | F-only | **Yes** | Yes | **No** |
| **Experiment G-full** | Same frozen stream | 50,241 (full) | Dec 2022 | **Yes** | **Yes** | F-only | **Yes** | Yes | **No** |
| **2023 unused corpus** | Remote (not extracted) | ~928,758 B+P | 2023-01-01 → 2023-03-08 | **No** | **No** | **No** | **No** | Audit metadata only | **Yes — candidate Recent_Final source** |

**Frozen stream SHA-256:** `496adde22e57a4f7e5f0e90d5f534f2de4d47b6b701775b5fd6b80fe257e8640`

**Important temporal gap:** Experiment F/G consumed **2022-12-01 through 2022-12-02** only. The DeepURLBench source extends to **2023-03-08** with substantial 2023 benign+phishing volume (January 2023 alone: ~532,067 rows at ~16.2% phishing prevalence per `reports/external_validation/deepurlbench_audit_summary.json`). **March 2023 contains zero phishing rows** in the audited corpus and must be excluded from any recent-test slice.

---

## 4. Historical Test Component

### 4.1 Requirement

**Historical_Final** must satisfy:

```
Historical_Final ∩ original_train = ∅
Historical_Final ∩ historical_validation = ∅
```

and must not have influenced hyperparameter selection or adaptive promotion.

### 4.2 Available candidate: `datasets/ml/test.csv`

| Property | Value |
|----------|-------|
| **Path** | `datasets/ml/test.csv` |
| **Rows** | 106,359 |
| **Benign / phishing** | 99,844 / 6,515 |
| **Prevalence** | 6.125% |
| **Provenance** | Stratified 10% hold-out from master (NB05, seed=42), after demo hold-out |
| **∩ train** | ∅ (verified) |
| **∩ validation** | ∅ (verified) |
| **Used for training** | No |
| **Used for HP selection** | No |
| **Used for DDAP promotion** | No |
| **Used for replay** | No |
| **Prior model scoring** | **Yes — once** (NB08, static XGBoost v1.0-equivalent champion, F1 = 0.923936) |

### 4.3 Assessment

`test.csv` is the **designated stratified test split** from the supervised pipeline. It is **not** the historical validation set used by DDAP. Experiment F (v1.59) and any G counterfactual **never** received predictions on this split.

**Strict "genuinely untouched" criterion:** **Fails** for the v1.0 baseline because NB08 already reported test metrics once.

**Practical ML criterion:** **Acceptable** as Historical_Final for comparing **new** models (F v1.59) that never touched test, with **mandatory disclosure** that v1.0 test F1 was previously reported in NB08. Re-scoring v1.0 on the same split is **not** a fresh estimate for v1.0 but enables paired comparison with F on identical rows.

**Recommendation:** Use `datasets/ml/test.csv` as **Historical_Final** — but do **not** describe it as "never-before-seen" for v1.0. Do **not** use `validation.csv` as the historical final component (it was used in every DDAP cycle).

---

## 5. Recent Test Component

### 5.1 Why the F/G frozen stream is ineligible

The 50,241-row DeepURLBench frozen stream participated in:

- F and G candidate training (via R_t and eligible adaptive history)
- 500-row recent holdouts at every drift cycle (97 evaluations full G)
- DDAP promotion decisions (F-track)
- G replay memory M_t sampling from A_old

It **cannot** serve as Recent_Final.

### 5.2 Untouched DeepURLBench period — availability

From the pre-existing corpus audit (`reports/external_validation/deepurlbench_audit_summary.json`):

| Period | Benign + phishing rows | Phishing prevalence | Used in F/G? |
|--------|------------------------:|--------------------:|:------------:|
| 2022-12-01 → 2022-12-02 | 50,399 (pre-clean) | 16.74% | **Yes** |
| 2023-01 (full month) | 532,067 | 16.24% | **No** |
| 2023-02 (full month) | 341,469 | 18.37% | **No** |
| 2023-03 (partial) | 55,222 | **0.00%** | **No** (no phishing — exclude) |

**Conclusion:** A **chronologically later** DeepURLBench slice from **2023-01-01 onward** is available and was **never used** in Experiments F or G, replay memory, or promotion.

### 5.3 Proposed temporal selection rule (pre-registered, model-independent)

Selection must depend **only** on timestamp and row-count protocol — **not** on model performance.

**Proposed Recent_Final extraction window:**

```
Start:  2023-01-01 00:00:00 UTC  (strictly after F/G max timestamp 2022-12-02 23:59:53)
End:    First contiguous chronological window yielding ≥ TARGET_ROWS benign+phishing rows
        before overlap cleaning, using the same row-ordering rule as Experiment F:
        first_seen ascending, then source_row_index ascending.

TARGET_ROWS (pre-clean): 50,000  (matches Experiment F slice scale; not tuned to performance)
```

Based on January 2023 volume (~532k rows/month), the pre-clean window is expected to span approximately **3–4 calendar days** in early January 2023 (exact bounds determined only at extraction time).

**Post-extraction cleaning:** Same policy as Experiment F freeze:

1. Exclude `malware` labels (do not relabel as phishing)
2. Map `benign → 0`, `phishing → 1`
3. Remove rows with raw **or** normalized URL overlap against `train.csv`, `validation.csv`, `test.csv`
4. Remove rows with raw **or** normalized URL overlap against the **frozen F/G stream** (`deepurlbench_external_frozen.parquet`)
5. Flag (but do not necessarily remove) PhiUSIIL overlap — report separately, consistent with F policy
6. Persist SHA-256, row counts, prevalence, and temporal bounds **before** any model scoring

**Expected post-clean size:** ~49,000–50,000 rows (158 rows removed from F slice ≈ 0.31%; similar rate expected).

---

## 6. External Data Acquisition — Design Only

**Do not acquire data during this design task.** When approved, reuse the established remote parquet protocol from `scripts/prepare_deepurlbench_external.py` and `scripts/freeze_deepurlbench_experiment_f.py`.

### Reproducible extraction process (design)

```
Source:   HuggingFace DeepInstinct/DeepURLBench
File:     urls_without_dns.parquet (~1.09 GB — NOT stored locally)
Method:   fsspec HTTP + pyarrow column pruning (row-group reads)
Columns:  url, first_seen, label  (scan pass: first_seen, label only)

Steps:
  1. Pass 1 — temporal scan (already done for audit; repeat for slice bounds confirmation)
  2. Pass 2 — extract rows where:
       first_seen >= 2023-01-01 00:00:00
       AND first_seen <= END_TIMESTAMP (first time cumulative B+P count >= 50,000)
       AND label IN {benign, phishing}
  3. Sort: first_seen ASC, source_row_index ASC
  4. Overlap audit vs train, val, test, frozen F/G stream, PhiUSIIL
  5. Remove internal + F/G stream URL overlaps (raw and normalized)
  6. FE v2 extraction audit (coverage, vector redundancy — report only, no model scoring)
  7. Persist to data/final_evaluation/recent_final_test.parquet (after freeze approval)
  8. Write final_test_metadata.json with SHA-256

Script proposal: scripts/prepare_final_evaluation_recent_test.py
  (new script; does NOT modify prepare_deepurlbench_external.py or F/G artefacts)
```

---

## 7. Leakage Cleaning

Before final evaluation, **Recent_Final** must be checked against all prior corpora.

### 7.1 URL-level leakage (must remove)

| Reference corpus | Check | Policy |
|------------------|-------|--------|
| `datasets/ml/train.csv` | raw + normalized URL | **Remove overlapping rows** |
| `datasets/ml/validation.csv` | raw + normalized URL | **Remove overlapping rows** |
| `datasets/ml/test.csv` | raw + normalized URL | **Remove overlapping rows** |
| PhiUSIIL raw + tier streams | raw + normalized URL | **Flag and report**; same policy as F (retain, disclose) |
| Frozen F/G stream | raw + normalized URL | **Remove overlapping rows** (critical — prevents re-test of adaptive stream) |

Normalization: `src/feature_engineering/utils.normalize_url` (same as Experiment F).

### 7.2 FE v2 vector overlap (report separately — not row leakage)

Many distinct URLs collapse to identical FE v2 vectors. Therefore audit and report:

- `unique_fe_v2_vectors / n_rows`
- `fraction_vectors_seen_in_train`
- `fraction_vectors_seen_in_frozen_f_g_stream`
- Cross-dataset FE label conflicts (if any)

**Policy:** FE-vector overlap does **not** trigger row removal unless accompanied by URL overlap. Report as **feature-space familiarity** — a limitation, not a protocol violation.

### 7.3 Historical_Final leakage

`test.csv` is already disjoint from train and validation by construction. No additional rows enter Historical_Final. Verify no post-split contamination (re-run `assert_no_url_overlap` at freeze time).

---

## 8. No Model-Based Test Selection

**Absolute rule.** The following are **prohibited**:

- Scoring candidate time periods to pick favourable F1
- Choosing class balance based on model performance
- Removing difficult samples or FE conflicts because models perform badly
- Tuning mixture ratios after seeing results

The 2023-01 window, 50,000-row target, and 50:50 mixture are **pre-registered** in this design document before any predictions are generated.

---

## 9. Mixed Evaluation Design

If both components are approved:

```
Mixed_Final = Historical_Final ∪ Recent_Final
```

### 9.1 Pre-registered primary mixture: 50% / 50%

Because Historical_Final (106,359 rows) and Recent_Final (~50,000 rows) differ in size, **equal row contribution** requires deterministic subsampling.

**Rule (seed = 42):**

1. Let `N = min(n_historical_final, n_recent_final)` after cleaning.
2. **Historical_Final_50:** stratified random sample of `N` rows from `test.csv` (preserve ~6.13% prevalence stochastically; seed=42).
3. **Recent_Final_50:** chronological first `N` rows from cleaned Recent_Final (temporal order preserved within component).
4. **Mixed_Final:** concatenate `Historical_Final_50` + `Recent_Final_50` (total `2N` rows).

With `N ≈ 50,000`, Mixed_Final ≈ **100,000 rows** with equal contribution from each distribution.

### 9.2 What 50:50 means scientifically

This is a **controlled balanced-distribution stress test**. It is **not** a claim that production traffic is 50% historical-internal and 50% external-recent. It forces equal weight on:

- internal generalization (historical world)
- external temporal generalization (recent world)

so that neither distribution dominates F1_Mixed.

### 9.3 Full-component secondary reporting

Report metrics on **full** Historical_Final and **full** Recent_Final separately (Sections 10A and 10B). The 50:50 mixture is the **primary** mixed endpoint; full concatenation without equalization is a **secondary sensitivity analysis** (expected to be historical-dominated).

---

## 10. Three Evaluation Worlds

For **every** loadable model, report all three worlds separately.

### A. Historical Final Test (`Historical_Final` = `test.csv`, or stratified subsample for mixed)

- F1_Hfinal, precision, recall, accuracy, confusion matrix

### B. Recent Final Test (`Recent_Final` = new 2023 DeepURLBench slice)

- F1_Rfinal, precision, recall, accuracy, confusion matrix

### C. Mixed Final Test (`Mixed_Final` = 50:50 construction)

- F1_Mixed, precision, recall, accuracy, confusion matrix

This separates:

- historical generalization
- current/external generalization
- controlled combined performance

---

## 11. Do Not Average F1 Scores

**Prohibited:**

```
F1_wrong = (F1_Hfinal + F1_Rfinal) / 2
```

F1 is nonlinear. **Correct mixed metrics:**

1. Generate predictions on Historical_Final_50 and Recent_Final_50 separately.
2. Concatenate predictions and labels.
3. Build **one combined confusion matrix:**

```
TP_total, FP_total, TN_total, FN_total
```

4. Compute:

```
Precision_mixed = TP_total / (TP_total + FP_total)
Recall_mixed    = TP_total / (TP_total + FN_total)
F1_mixed        = 2 * Precision_mixed * Recall_mixed / (Precision_mixed + Recall_mixed)
```

The same rule applies if reporting on full (unsubsampled) components concatenated for sensitivity analysis.

---

## 12. Class Balance

### Expected prevalence

| Component | Expected phishing prevalence |
|-----------|------------------------------:|
| Historical_Final (`test.csv`) | **6.13%** |
| Recent_Final (2023 DeepURLBench, pre-clean est.) | **~16.2%** (Jan 2023 audit) |
| Mixed_Final (50:50 row balance) | **~11.2%** (average of component prevalences, not pooled estimate) |

### Decision: preserve natural prevalence within each component

**Recommended: Option A — preserve natural class prevalence within each 50% component.**

- Historical_Final_50: stratified subsample at ~6.13% phishing
- Recent_Final_50: chronological slice at ~16.2% phishing

**Do not** rebalance phishing prevalence to inflate F1.

### Consequences

- Mixed_Final F1 reflects performance under **deliberate distribution heterogeneity** — realistic for a system serving both legacy internal traffic patterns and newer external phishing campaigns.
- Comparing Mixed F1 across models is fair (same mixture for all models) but **not directly comparable** to either Historical or Recent F1 alone.
- A model strong on recent but weak on historical (or vice versa) will show intermediate Mixed F1 — this is informative, not a flaw.

---

## 13. Models to Evaluate

### 13.1 Persisted model audit

| Label | Description | Path | Version | Loadable? | Notes |
|-------|-------------|------|---------|:---------:|-------|
| **MODEL 1 — v1.0** | Original supervised champion bootstrap | `models/archive/model_v1.0.joblib` | v1.0 | **Yes** | Starting point for F/G; test F1 = 0.924 (NB08) |
| **MODEL 2 — Final F deployed** | Experiment F external DDAP endpoint | `reports/experiment_f/adaptive_models/deployed/current_model.joblib` | **v1.59** | **Yes** | 59 promotions on DeepURLBench; authoritative F final |
| **MODEL 2 alt** | F v1.59 archive copy | `reports/experiment_f/adaptive_models/archive/model_v1.59.joblib` | v1.59 | **Yes** | Byte-identical backup |
| **MODEL 3 — Final G counterfactual** | Last G-candidate at G-full stream end | **Not persisted** | — | **No** | In-memory only during G run |
| **G full F-deployed** | G experiment F-track (identical to MODEL 2) | `reports/experiment_g/full/adaptive_models/deployed/current_model.joblib` | v1.59 | **Yes** | SHA256 identical to F v1.59 |
| **Repo deployed v1.9** | Experiment E PhiUSIIL endpoint | `models/deployed/current_model.joblib` | v1.9 | Yes | **Out of scope** — different starting trajectory |
| **G-dev v1.28** | Half-stream pilot | `reports/experiment_g/dev/adaptive_models/deployed/` | v1.28 | Yes | **Out of scope** — partial stream |

### 13.2 What "final G model" means

Experiment G used **Tier-1 coupled counterfactual** design:

- **F-candidate** drove all promotions → final deployed model is **v1.59** (same as Experiment F).
- **G-candidate** was never promoted and **never saved to disk** (`g_candidates` dict in `src/ml/experiment_g.py` only).

**Correct labelling:**

| Model | Label for dissertation |
|-------|--------------------------|
| v1.0 | Original supervised champion (pre-adaptive) |
| F v1.59 | **Final deployed model** (F external DDAP) |
| G counterfactual | **Final matched G candidate** (replay-augmented, **not deployed**) |

### 13.3 G counterfactual evaluation blocker

Scoring Recent_Final or Mixed_Final with the G counterfactual requires a loadable model artefact. Options:

| Option | Allowed under current "no retraining" rule? | Recommendation |
|--------|:------------------------------------------:|----------------|
| A. One-time **artefact recovery** — re-run `TrainFromScratch(O ∪ R_t ∪ M_t)` for the final G evaluation only, using logged `training_windows.csv` + frozen stream, then persist `model_g_final_counterfactual.joblib` | **Borderline** — deterministic reproduction, not adaptive tuning | Requires **explicit user approval** as artefact recovery, not retraining |
| B. Skip G on new test; compare **v1.0 vs F v1.59 only** | **Yes** | **Default primary plan** until G artefact exists |
| C. Use logged holdout predictions from G-full (`holdout_memory_categories.csv`) | N/A for new test | Only valid for F/G stream holdouts, not Recent_Final |

**Recommendation:** Primary execution compares **MODEL 1 (v1.0)** vs **MODEL 2 (F v1.59)**. Include **MODEL 3 (G counterfactual)** only after optional one-time artefact recovery approved separately.

**F vs G on new test** is scientifically important but blocked until G is persisted.

---

## 14. No Retraining

This evaluation uses **already-persisted model snapshots** only:

- **Do not** retrain v1.0, F, or G
- **Do not** refit on mixed data, fine-tune, or recalibrate
- **Do not** change threshold — use **threshold = 0.5** (frozen across all experiments)

Feature extraction uses existing FE v2 contract (`fe_v2_canonical`) — extraction is not retraining.

---

## 15. Primary Question & Endpoint

### Primary question

> Does adaptive learning (final deployed F model) improve performance on a controlled historical+recent mixed test population relative to the original supervised champion?

### Primary comparison (v1.0 vs F v1.59)

```
ΔF1_Mixed = F1_Mixed(F_v1.59) - F1_Mixed(v1.0)
```

Assessed on the 50:50 Mixed_Final with combined confusion-matrix F1 (Section 11).

### Appropriateness after audit

| Comparison | Appropriate? | Notes |
|------------|:------------:|-------|
| F v1.59 vs v1.0 on Mixed_Final | **Yes** | Both loadable; recent test genuinely new for both |
| G counterfactual vs v1.0 on Mixed_Final | **Blocked** | G not persisted |
| G vs F on Mixed_Final | **Blocked** | G not persisted |
| F v1.59 vs v1.0 on Recent_Final | **Yes** | Strongest fresh-data comparison |
| F v1.59 vs v1.0 on Historical_Final | **Conditional** | Valid paired comparison; v1.0 already reported once |

---

## 16. Secondary Comparisons

When G artefact becomes available, add:

| Comparison | Purpose |
|------------|---------|
| F v1.59 vs v1.0 on Historical_Final | Historical stability cost/gain |
| F v1.59 vs v1.0 on Recent_Final | External temporal generalization |
| G vs v1.0 on Mixed_Final | Replay benefit under balanced mixture |
| G vs v1.0 on Recent_Final | Replay on fresh external data |
| G vs v1.0 on Historical_Final | Replay stability impact |
| G vs F on Mixed_Final | Replay value beyond F alone |
| G vs F on Recent_Final | Where G mechanism should appear |
| G vs F on Historical_Final | Historical trade-off of replay |

Until G is persisted, secondary comparisons are limited to **F v1.59 vs v1.0** across all three worlds.

---

## 17. Paired Statistical Analysis

All models predict the **same** final samples → paired analysis is appropriate.

### Bootstrap protocol (pre-registered)

```
B = 2000
seed = 42
For each bootstrap replicate:
  Sample row indices WITH replacement from Mixed_Final (same indices for both models)
  Compute F1 for model A and model B on resampled rows (combined CM method)
  ΔF1 = F1(B) - F1(A)
Report: mean(ΔF1), 2.5th percentile, 97.5th percentile
```

Apply the same paired bootstrap to Historical_Final and Recent_Final separately for secondary endpoints.

### McNemar's test

Optional for **prediction disagreement** on the same rows (binary correct/incorrect). Useful when F1 differences are small but error patterns differ. **Not required** if bootstrap CIs are sufficient. If reported, treat as supplementary — not a co-primary endpoint.

---

## 18. Model Ranking

**Do not rank models solely by Mixed F1.**

Report the full matrix:

| Model | F1_Hfinal | F1_Rfinal | F1_Mixed |
|-------|----------:|----------:|---------:|
| v1.0 | — | — | — |
| Final F (v1.59) | — | — | — |
| Final G counterfactual | — (if available) | — | — |

Discuss **stability–plasticity trade-off:**

- High F1_Rfinal + stable F1_Hfinal → ideal
- High F1_Rfinal + degraded F1_Hfinal → plasticity with stability cost
- Flat F1_Rfinal → adaptation did not generalize to new external period

---

## 19. Interpretation Examples (Pre-Registered)

Define interpretations **before** results exist.

### Case A
G historical ≈ v1.0, G recent > v1.0, G mixed > v1.0  
→ Strongest evidence adaptation improved current generalization while preserving historical capability.

### Case B
G historical < v1.0, G recent > v1.0, G mixed > v1.0  
→ Adaptation improves mixed/current utility with measurable historical stability cost.

### Case C
G historical < v1.0, G recent > v1.0, G mixed ≈ v1.0  
→ Stability–plasticity trade-off; little net gain under the controlled mixture.

### Case D
G recent > v1.0 but G mixed < v1.0  
→ Recent gains exist but historical cost outweighs them under 50:50 mixture.

### Case E
G recent ≤ v1.0  
→ Adaptive gains during F/G do not generalize to the new untouched recent test period. Important negative result.

*(Substitute F for G when G artefact unavailable; same logic applies to F vs v1.0.)*

---

## 20. Test-Set Freeze Procedure

Execute **before** any model predictions.

### Freeze checklist

1. Finalize Historical_Final path and row list (full test.csv + stratified subsample indices for mixed, seed=42)
2. Extract and clean Recent_Final per Section 6
3. Run overlap audits (Section 7)
4. Construct Mixed_Final per Section 9
5. Persist metadata:

```json
{
  "freeze_timestamp_utc": "...",
  "historical_final": {
    "source": "datasets/ml/test.csv",
    "rows": 106359,
    "subsample_for_mixed": {"n": 50000, "seed": 42, "method": "stratified"},
    "prevalence": 0.06125,
    "prior_nb08_use": true,
    "nb08_f1_v1.0": 0.923936
  },
  "recent_final": {
    "source": "DeepInstinct/DeepURLBench",
    "temporal_start": "2023-01-01T00:00:00",
    "temporal_end": "<determined at extraction>",
    "pre_clean_rows": 50000,
    "post_clean_rows": "<TBD>",
    "prevalence": "<TBD>",
    "sha256": "<TBD>"
  },
  "mixed_final": {
    "construction": "50% stratified historical + 50% chronological recent",
    "n_per_component": "<TBD>",
    "total_rows": "<TBD>",
    "seed": 42
  },
  "overlap_removals": "<TBD>",
  "fe_v2_audit": "<TBD>"
}
```

6. Compute SHA-256 of each persisted parquet
7. **After freeze: DO NOT modify the test set**

---

## 21. Proposed Artefacts (Execution Phase — Not Created Now)

```
data/final_evaluation/
    historical_final_test.parquet          # test.csv features + labels + url
    recent_final_test.parquet              # 2023 slice after cleaning
    mixed_final_test.parquet               # 50:50 concatenation
    historical_subsample_indices.csv       # seed=42 stratified indices
    final_test_metadata.json

reports/final_model_evaluation/
    preregistration.md
    dataset_audit.md
    configuration.json

    model_metrics.csv
    historical_metrics.csv
    recent_metrics.csv
    mixed_metrics.csv

    confusion_matrices.csv
    paired_comparisons.csv
    bootstrap_results.json

    figures/
        confusion_matrix_historical.png
        confusion_matrix_recent.png
        confusion_matrix_mixed.png
        model_comparison_matrix.png
        stability_plasticity_scatter.png
```

---

## 22. Proposed Final Notebook (Not Created Now)

**Path:** `notebooks/14_final_model_evaluation.ipynb`

**Planned sections:**

1. Purpose and distinction (historical / recent / mixed)
2. Relationship to Experiments A–G (post-experiment, not Experiment H)
3. Test-set provenance and freeze metadata
4. Leakage audit results
5. Frozen test-set construction (artefact load only)
6. Models evaluated (paths, versions, labelling)
7. Historical_Final results
8. Recent_Final results
9. Mixed_Final results (combined CM method)
10. Confusion matrices (three worlds)
11. Paired comparisons and bootstrap CIs
12. Stability–plasticity interpretation
13. Limitations (NB08 prior use, FE-vector familiarity, G artefact gap)
14. Final model-performance conclusion

**Protocol:** Load frozen test parquets and persisted models only — no retraining, no test-set modification.

---

## 23. Critical Audit Question — Decision

> Do we actually possess enough genuinely untouched data to call this a **FINAL TEST**?

### Decision

## **PARTIALLY — CAN RUN AS ADDITIONAL EVALUATION, NOT FINAL TEST**

### Rationale

| Component | Verdict | Reason |
|-----------|---------|--------|
| **Recent_Final** | **Genuinely untouched** | 2023 DeepURLBench slice never used in F/G, replay, promotion, or prior scoring |
| **Historical_Final** | **Conditionally valid, not untouched** | Correct designated test split, disjoint from train/val/promotion — but **NB08 already scored v1.0 once** |
| **Mixed_Final** | **Novel evaluation population** | Combines components in a way never previously evaluated; mixture rule pre-registered |
| **G counterfactual** | **Blocked without artefact recovery** | No persisted model; cannot complete 3-way comparison under strict no-retrain rule |

### What this means for the dissertation

- Label this study: **"Post-Experiment Mixed-Distribution Evaluation"**
- Do **not** claim a never-before-seen historical test for v1.0
- **Can** claim a never-before-seen **recent external test** (2023 DeepURLBench)
- Primary scientific value: **F v1.59 vs v1.0 on Recent_Final and Mixed_Final** with frozen threshold

### What additional data would upgrade to YES (full final test)

1. A historical split **never scored by any model** — not available without re-splitting the master corpus (would invalidate all prior experiments)
2. Persisted G counterfactual artefact — recoverable via one-time protocol-faithful reconstruction (requires separate approval)

---

## 24. Relationship to Experiment G

| Experiment G question | This evaluation question |
|-----------------------|--------------------------|
| Does replay improve **recent temporal generalization** relative to F **within the same adaptive stream**? | How do the **resulting endpoint models** perform across historical and new distributions **when tested together**? |
| Paired ΔRecent F1 on stream holdouts | F1_Hfinal, F1_Rfinal, F1_Mixed on frozen post-experiment test sets |
| G is counterfactual | G compared only if artefact recovered |

**Experiment G conclusions are unchanged.** This evaluation does not re-open replay hypothesis testing on the F/G stream.

---

## 25. Threats to Validity

| Threat | Severity | Mitigation |
|--------|----------|------------|
| NB08 prior test use for v1.0 | Medium | Disclose; use paired comparison on identical rows; do not claim fresh v1.0 estimate |
| Prevalence shift (6% vs 16%) | Medium | Report three worlds separately; 50:50 is explicit stress test |
| FE-vector familiarity on recent test | Medium | Audit and report; distinguish from URL leakage |
| PhiUSIIL overlap in recent slice | Low | Flag and report (F policy) |
| G model not persisted | **High** for 3-way comparison | Default to v1.0 vs F; optional artefact recovery |
| F and G deployed identical (v1.59) | N/A for F vs G on deployed | Only G counterfactual differs — must recover G artefact |
| 2023-03 zero phishing | Low | Exclude March; pre-registered |
| Distribution shift between Dec 2022 (F/G) and Jan 2023 (Recent_Final) | Expected | Case E interpretation if F1_Rfinal ≤ v1.0 |

---

## Appendix A — Executive Return Summary

### A. DATA INVENTORY

See Section 3 tables. Key counts: train 850,868 | val 106,359 | test 106,359 | F/G stream 50,241 | PhiUSIIL 235,795 (fully used) | DeepURLBench 2023 unused ~928,758 B+P.

### B. HISTORICAL TEST AVAILABILITY

**Yes — conditional.** `datasets/ml/test.csv` (106,359 rows, 6.13% phishing). Disjoint from train/val/promotion. Prior single NB08 use for v1.0.

### C. RECENT UNTOUCHED TEST AVAILABILITY

**Yes.** DeepURLBench 2023-01+ chronological slice (~50k rows pre-clean). Never used in F/G/replay/promotion.

### D. LEAKAGE RISKS

URL overlap removal vs train/val/test/F-G stream required. FE-vector overlap reported separately. PhiUSIIL overlap flagged not removed.

### E. PROPOSED HISTORICAL COMPONENT

`datasets/ml/test.csv` — full 106,359 rows for Historical_Final; stratified subsample N≈50,000 (seed=42) for mixed component.

### F. PROPOSED RECENT COMPONENT

DeepURLBench remote extract: 2023-01-01 00:00:00 → first 50,000 B+P rows chronologically; post-clean overlap removal; expected ~49k–50k rows at ~16% phishing.

### G. PROPOSED MIXTURE

50% stratified Historical_Final_50 + 50% chronological Recent_Final_50; N = min(n_historical, n_recent); seed=42.

### H. CLASS-BALANCE DECISION

Preserve natural prevalence within each component (Option A). No prevalence manipulation.

### I. MODELS TO EVALUATE

| Priority | Model | Path | Status |
|----------|-------|------|--------|
| 1 | v1.0 champion | `models/archive/model_v1.0.joblib` | Ready |
| 2 | Final F deployed v1.59 | `reports/experiment_f/adaptive_models/deployed/current_model.joblib` | Ready |
| 3 | Final G counterfactual | Not persisted | **Blocked** — artefact recovery optional |

### J. PRIMARY ENDPOINT

ΔF1_Mixed = F1_Mixed(F_v1.59) − F1_Mixed(v1.0) on 50:50 Mixed_Final via combined confusion matrix; paired bootstrap B=2000, seed=42.

### K. SECONDARY ENDPOINTS

F1_Hfinal, F1_Rfinal separately; F vs v1.0 paired bootstrap on each world; G comparisons deferred until artefact exists.

### L. STATISTICAL PLAN

Paired bootstrap (B=2000, seed=42) on same row indices; 95% CI on ΔF1; optional McNemar supplementary.

### M. TEST-FREEZE PROCEDURE

Section 20 — metadata JSON + SHA-256 + no post-freeze modification.

### N. EXPECTED ARTEFACTS

Section 21 — `data/final_evaluation/` and `reports/final_model_evaluation/`.

### O. THREATS TO VALIDITY

Section 25 — NB08 prior use, prevalence shift, G persistence gap, FE familiarity.

### P. DECISION

**PARTIALLY — CAN RUN AS ADDITIONAL EVALUATION, NOT FINAL TEST**

Recent component is genuinely held-out. Historical component is the designated test split with disclosed prior use. Mixed evaluation answers a novel question. Full "final test" label withheld due to NB08 prior scoring and G artefact gap.

### Q. Next Execution Plan (Upon Approval)

**Phase 1 — Test-set construction (no model scoring)**

1. Author `scripts/prepare_final_evaluation_recent_test.py` following Section 6 protocol
2. Extract 2023-01 DeepURLBench slice via remote parquet reads
3. Run overlap cleaning (Section 7) vs train, val, test, frozen F/G stream
4. Copy `test.csv` (+ FE columns) to `historical_final_test.parquet`
5. Generate stratified subsample indices (seed=42, N=min sizes)
6. Construct `mixed_final_test.parquet`
7. Persist `final_test_metadata.json` with SHA-256 hashes
8. **Freeze** — no modifications after this point

**Phase 2 — Optional G artefact recovery (separate approval)**

9. Reconstruct final G counterfactual from `reports/experiment_g/full/training_windows.csv` last row + frozen stream + replay logs
10. Persist to `reports/final_model_evaluation/model_g_final_counterfactual.joblib`
11. Verify byte-level reproducibility against last `matched_f_vs_g.csv` historical F1

**Phase 3 — Evaluation (inference only)**

12. Load v1.0 and F v1.59 (and G if recovered); threshold=0.5
13. Predict on Historical, Recent, Mixed (three worlds)
14. Compute metrics via combined confusion matrix for Mixed
15. Paired bootstrap (B=2000, seed=42)
16. Write artefacts to `reports/final_model_evaluation/`
17. Author and execute `notebooks/14_final_model_evaluation.ipynb`

**Estimated scope:** Phase 1 ~1–2 hours (network extraction); Phase 3 ~30 minutes (inference only, no training).

---

*End of design document. No models were scored, no test sets were created, and no training was performed during this audit.*
