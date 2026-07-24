# Adaptive Retraining Corpus Investigation (Experiment A)

**Date:** 2026-07-23  
**Scope:** Research investigation only — no code changes, no fix recommendations.  
**Experiment:** Notebook 09 / Experiment A (`reports/nb09/`)  
**Protocol (frozen):** Easy → Medium → Hard progressive streaming; retrain corpus = `original_train ∪ entire_adaptive_dataset`; unweighted XGBoost; promotion `candidate_f1 > current_f1`; 336 retraining events, 0 promotions.

---

## Executive Summary

Two hypotheses were tested against implementation code and Experiment A artefacts.

| Hypothesis | One-line finding |
|------------|------------------|
| **H1 — Tier accumulation dominance** | During Hard-phase retrains, Hard-origin samples are a **minority** in the adaptive bag (6.3%–29.9% Hard share; mean **7.0%** across 22 Hard retrains). Easy and Medium together account for **~93%** of the adaptive portion at Hard-phase retrains. Under unweighted concatenation with 850,868 original rows, Hard rows represent **≤6.2%** of the combined retraining corpus at any observed Hard retrain. |
| **H2 — Duplicate / redundant data** | The framework **does not** deduplicate URLs, feature vectors, or rows before retraining. Duplicates **are retained by design** (only `prediction_id` is deduplicated on insert). Adaptive data shows **425 repeated URLs** (0.18% of rows) and **89.8%** feature-vector redundancy; **83.9%** of adaptive rows share an identical (feature, label) vector with the original training set. The original training set itself is **98.1%** feature-vector redundant. |

---

## Data Sources

| Source | Role |
|--------|------|
| `src/ml/adaptive/adaptive_dataset.py` | Adaptive accumulation logic |
| `src/ml/adaptive/retraining_engine.py` | Retrain corpus construction |
| `src/ml/adaptive/adaptive_pipeline.py` | Verify → append → retrain workflow |
| `src/ml/adaptive/prediction_logger.py` | Prediction ID assignment |
| `src/ml/adaptive/sliding_window.py` | Window-level deduplication |
| `src/ml/nb09_experiment.py` | Progressive tier protocol |
| `reports/nb09/experiment_summary.json` | End-of-tier adaptive sizes |
| `reports/nb09/cycles/cycles_all_tiers.csv` | 336 retrain events with `adaptive_dataset_size` |
| `reports/nb09/rejection_analysis/rejection_summary.json` | 336/336 rejections, mean ΔF1 ≈ −0.0069 |
| `reports/stream_difficulty/{easy,medium,hard}_stream.csv` | Tier stream membership |
| `reports/nb09/cache/{easy,medium,hard}_features.csv` | FE v2 feature matrices |
| `datasets/ml/train.csv` | Original training corpus (850,868 rows) |
| `reports/root_cause_analysis_2/_tier_composition_at_retrains.csv` | Per-retrain tier counts (derived; see Methodology) |

**Tier-composition reconstruction method:** For each of 336 retrain events, `adaptive_dataset_size` was taken from `cycles_all_tiers.csv`. Tier-origin counts were assigned under the progressive protocol: samples 1–78,599 → Easy; 78,600–157,197 → Medium; 157,198–235,795 → Hard (stream sizes from `experiment_summary.json` and tier stream CSVs). Prior-tier counts are fixed once a tier completes; only the current tier increments between retrains.

---

# Hypothesis 1 — Easy → Medium → Hard Accumulation Dominance

## Implementation Facts

1. **Progressive accumulation without reset.** `nb09_experiment.py` runs tiers in order Easy → Medium → Hard with comment *"progressive adaptive stream (state carries across tiers)"*. `AdaptiveDatasetManager` appends verified samples in insertion order and exposes no tier-aware pruning between phases.

2. **Every verified stream row is eligible for the adaptive bag.** Each streamed URL is verified (`verify_prediction`) and appended if its `prediction_id` is new. There is no tier quota or decay.

3. **Retrain corpus is unweighted concatenation.** `RetrainingEngine.train_candidate_model` executes `combined = pd.concat([original, adaptive], ignore_index=True)` with documentation: *"Corpus membership is always original ∪ adaptive (no row drops)"*. Experiment A artefacts contain no PPAW fields (`reports/nb09/` has zero `ppaw` references).

4. **Stream partitions are disjoint by URL.** Analysis of the three tier stream CSVs found **0 URLs appearing in more than one tier**.

## Evidence — How the Adaptive Dataset Grows

| Milestone | Adaptive size | Easy-origin | Medium-origin | Hard-origin |
|-----------|---------------|-------------|---------------|-------------|
| Start | 0 | 0 | 0 | 0 |
| End of Easy tier | 78,599 | 78,599 | 0 | 0 |
| End of Medium tier | 157,197 | 78,599 | 78,598 | 0 |
| End of Hard tier (final) | 235,795 | 78,599 | 78,598 | 78,598 |
| **Total** | **235,795** | **33.3%** | **33.3%** | **33.3%** |

Stream sizes: Easy 78,599; Medium 78,598; Hard 78,598 (`experiment_summary.json`).

Growth pattern:
- **Easy phase:** adaptive bag grows from 500 → 78,500 across 157 retrains (cadence: window full + every 500 verified samples). Composition is 100% Easy-origin throughout.
- **Medium phase:** Easy count **fixed at 78,599**; Medium count grows 500 → 78,500. At first Medium retrain (adaptive_n = 79,099): Easy 99.37%, Medium 0.63%. At last Medium retrain (adaptive_n = 157,099): Easy 50.03%, Medium 49.97%.
- **Hard phase:** Easy fixed at 78,599; Medium fixed at 78,598; Hard grows 1,000 → 67,000 at retrains. Final Hard stream completion adds Hard samples up to 78,598 without additional retrains (22 Hard retrains vs 157 Hard cycles).

## Evidence — Per-Phase Retrain Summary (336 events)

| Phase | Retrains | `adaptive_n` at retrain (min → max) | Easy count (range) | Medium count (range) | Hard count (range) | Hard % of adaptive (mean / min / max) |
|-------|----------|--------------------------------------|--------------------|----------------------|--------------------|---------------------------------------|
| Easy | 157 | 500 → 78,500 | 500 → 78,500 | 0 | 0 | 0 / 0 / 0 |
| Medium | 157 | 79,099 → 157,099 | 78,599 (fixed) | 500 → 78,500 | 0 | 0 / 0 / 0 |
| Hard | 22 | 158,197 → 224,197 | 78,599 (fixed) | 78,598 (fixed) | 1,000 → 67,000 | **7.0% / 0.63% / 29.9%** |

Full per-retrain rows: `reports/root_cause_analysis_2/_tier_composition_at_retrains.csv`.

## Evidence — Hard Phase Origin Breakdown

At every Hard-phase retrain, **Hard-origin samples are a minority** (`hard_pct < 0.5` for all 22 events).

| Retrain anchor | `adaptive_n` | Easy | Medium | Hard | Easy % | Medium % | Hard % |
|----------------|--------------|------|--------|------|--------|----------|--------|
| First Hard retrain (`hard`, cycle 2, row 999) | 158,197 | 78,599 | 78,598 | 1,000 | 49.68% | 49.68% | **0.63%** |
| Mid Hard retrain (`hard`, cycle 68, row 33,999) | 191,197 | 78,599 | 78,598 | 34,000 | 41.11% | 41.11% | **17.8%** |
| Last Hard retrain (`hard`, cycle 134, row 66,999) | 224,197 | 78,599 | 78,598 | 67,000 | 35.06% | 35.06% | **29.9%** |
| Final adaptive (post-stream, no retrain) | 235,795 | 78,599 | 78,598 | 78,598 | 33.33% | 33.33% | 33.33% |

**Easy + Medium combined share during Hard-phase retrains:** mean **93.0%** of the adaptive bag (range 70.1% → 99.4%).

## Mathematical Reasoning

Under **unweighted** row-wise training on `combined = original ∪ adaptive`:

1. **Share of Hard-origin rows in the full retraining corpus** at a Hard retrain with `n_o = 850,868` original rows, `n_a` adaptive rows, and `n_h` Hard-origin rows:

   \[
   \text{Hard share of combined} = \frac{n_h}{n_o + n_a}
   \]

   | Event | \(n_h\) | \(n_a\) | Hard share of combined |
   |-------|---------|---------|------------------------|
   | First Hard retrain | 1,000 | 158,197 | **0.10%** |
   | Last Hard retrain | 67,000 | 224,197 | **6.23%** |
   | Final (if retrained at end) | 78,598 | 235,795 | **7.20%** |

2. **Original training dominance:** Original rows constitute **≥78%** of the combined corpus at every Hard retrain (e.g. 850,868 / 1,009,065 = **84.3%** at first Hard retrain).

3. **Within-adaptive dominance of prior tiers during Hard phase:** For all 22 Hard retrains, Easy + Medium ≥ 70.1% of adaptive rows. Hard-origin rows never exceed 29.9% of the adaptive portion during any observed retrain.

4. **Structural cause:** The progressive protocol accumulates entire prior tiers permanently. After Medium completes, 157,197 prior-tier rows precede any Hard sample. Hard rows cannot become an adaptive majority until `n_h > n_easy + n_medium` (requires >157,197 Hard samples), which exceeds the Hard stream size (78,598).

These proportions follow directly from measured counts and the documented unweighted concatenation policy.

---

# Hypothesis 2 — Duplicate and Redundant Data

## Implementation Facts

1. **Retrain = append adaptive to original.** `RetrainingEngine` concatenates frames; no overlap check against original training URLs or features.

2. **No URL / feature / row deduplication before fit.** `_prepare_frame` validates schema and types only. No `drop_duplicates` call exists in the retraining path.

3. **Only deduplication on insert:** `AdaptiveDatasetManager.append_verified_sample` rejects re-insertion of the same `prediction_id` only. `SlidingWindowManager` applies the same `prediction_id` rule for the drift window.

4. **Each prediction receives a new UUID.** `PredictionLogger.create_prediction_record` assigns `prediction_id=str(uuid.uuid4())`. Re-scoring the same URL in a later streaming event produces a **new** prediction record and can create a **new** adaptive row.

5. **Framework intentionally retains all rows.** `retraining_engine.py` documents: *"Corpus membership is always original ∪ adaptive (no row drops)"*. `config.py` states: *"Retraining dataset: original training dataset ∪ entire adaptive dataset."*

6. **PPAW does not deduplicate.** `ppaw.py`: *"This module changes only sample weights. It does not drop, synthesise, or duplicate rows."* Experiment A did not log PPAW diagnostics (unweighted run).

7. **No conflicting-label handling.** No code path resolves label conflicts between original and adaptive corpora at retrain time.

## Evidence — Duplicate Statistics

### Original training set (`datasets/ml/train.csv`, 850,868 rows)

| Metric | Value |
|--------|-------|
| Unique URLs | 850,868 (0 within-train URL duplicates) |
| Unique FE v2 feature vectors (18 features) | 15,685 |
| Extra rows from duplicate feature vectors | 835,183 (**98.16%** of rows) |
| Unique (feature, label) tuples | 16,135 |
| Extra rows from duplicate (feature, label) | 834,733 (**98.10%** of rows) |

### Full Experiment A adaptive corpus (235,795 rows, Easy + Medium + Hard streams)

| Metric | Value |
|--------|-------|
| Unique URLs | 235,370 |
| Repeated adaptive URLs (exact URL duplicates) | **425 URLs**, **425 extra rows** (**0.18%** of adaptive rows) |
| Cross-tier URL overlap | **0 URLs** in more than one tier |
| Unique feature vectors | 24,040 |
| Extra rows from duplicate feature vectors | 211,755 (**89.80%**); 6,253 duplicate groups |
| Unique (feature, label) tuples | 24,618 |
| Extra rows from duplicate (feature, label) | 211,177 (**89.56%**); 6,619 duplicate groups |
| Exact duplicate rows (URL + features + label) | 425 extra rows (**0.18%**) — equals URL-repeat count |

### Overlap between adaptive and original training

| Metric | Value |
|--------|-------|
| Adaptive rows whose URL exists in original train | 1,703 rows (**0.72%**) |
| Unique adaptive URLs also in original train | 1,696 (**0.72%** of adaptive unique URLs) |
| Label conflicts on URL overlap | **0** |
| Adaptive rows whose feature vector exists in original train (label ignored) | 201,557 (**85.48%**) |
| Adaptive rows whose (feature, label) exists in original train | 197,716 (**83.85%**) |

### Combined retraining corpus (original ∪ adaptive, 1,086,663 rows)

| Metric | Value |
|--------|-------|
| Unique (feature, label) tuples | 36,814 |
| Extra duplicate rows (identical feature + label) | 1,049,849 (**96.61%** of combined rows) |

## Evidence — Do Repeated Observations Increase During Streaming?

| Observation | Evidence |
|-------------|----------|
| Same streaming event stored twice | Prevented by `prediction_id` dedup on append |
| Same URL stored twice from separate predictions | **425 cases** (0.18% of adaptive rows); each duplicate URL appears exactly twice (425 groups, 425 extra rows) |
| Same URL across tiers | **0** — tier streams are URL-disjoint |
| Feature-vector collapse | **89.8%** of adaptive rows share a feature vector with at least one other adaptive row; **85.5%** share a feature vector with some original-train row |

The 425 URL repeats cannot be cross-tier (tiers are disjoint); they originate from **within-tier** re-observation of the same URL under distinct `prediction_id` values.

---

# Dataset Investigation (Cross-Corpus)

| Question | Result |
|----------|--------|
| 1. Percentage of adaptive URLs already in original train | **0.72%** of adaptive rows (1,703 / 235,795); **0.72%** of unique adaptive URLs (1,696 / 235,370) |
| 2. Percentage of identical feature vectors (adaptive vs original train) | **85.48%** of adaptive rows have a feature vector present in original train |
| 3. Percentage of exact duplicate adaptive rows | **0.18%** (425 / 235,795) |
| 4. Percentage of repeated adaptive URLs | **0.18%** extra rows from 425 duplicated URLs |
| 5. Do repeats increase naturally during streaming? | **Yes, in two documented forms:** (a) 425 within-tier URL re-insertions via new UUIDs; (b) feature-vector duplication inherent to FE v2 (89.8% adaptive row redundancy), present at even higher rate in original train (98.1%) |

---

# Scientific Assessment

## 1. Is there evidence that Easy accumulation may weaken Hard adaptation?

**Yes — structural and quantitative evidence exists**, but **causal impact on Experiment A outcomes is not directly observed** in this artefact set.

**Evidence supporting structural dilution:**
- Hard-origin rows are a minority at **every** Hard-phase retrain (max 29.9% of adaptive; 6.23% of combined at last retrain).
- Easy and Medium rows are **never discarded**; 157,197 prior-tier rows are present before the first Hard sample enters the adaptive bag.
- Retraining is **unweighted**; row counts directly determine relative exposure in the loss.
- Only **22 of 157** Hard-tier evaluation cycles triggered retraining (`experiment_summary.json`), so most Hard streaming occurred without corpus updates.

**Not established from these artefacts alone:**
- Whether a candidate model trained on these proportions would have improved Hard-stream F1 on validation if promoted (all 336 candidates were rejected with negative ΔF1; no counterfactual tier-balanced corpus was run under Experiment A).

## 2. Is there evidence that duplicate or redundant data exists?

**Yes.**

- URL-level duplicates in adaptive data: **425 rows (0.18%)**.
- Feature-vector redundancy: **89.8%** of adaptive rows; **98.1%** of original train rows.
- Cross-corpus (feature, label) overlap: **83.9%** of adaptive rows already appear in original train feature-label space.
- Combined corpus: **96.6%** row-level redundancy by (feature, label).
- Framework **by design** does not remove duplicates before training.

## 3. Is there evidence that either hypothesis can explain Experiment A?

| Hypothesis | Can explain Experiment A? | Basis |
|------------|---------------------------|-------|
| **H1 — Tier dominance** | **Plausible mechanistic explanation** aligned with protocol and measured corpus composition. Hard-phase retrains expose the learner to ≤6.2% Hard rows in the combined corpus while ≥93% of adaptive rows are Easy/Medium-origin. All 336 candidates underperformed current model on validation F1. | Composition is measured; rejection outcome is measured; direct causal link not isolated. |
| **H2 — Duplicates** | **Insufficient as a standalone explanation.** Redundancy is real and retained, but the **same property is more extreme in the original training set** (98.1% feature-label redundancy). Experiment A already trains on a highly redundant original corpus before any adaptation. URL duplication in adaptive data is **0.18%**. | Duplicates exist; they are not unique to the adaptive path and are small at URL level. |

## 4. Which hypothesis appears stronger?

**Hypothesis 1 (tier accumulation dominance) is stronger** on available evidence because:

1. It is **specific to the progressive Easy → Medium → Hard protocol** and produces **large, tier-dependent skew** (Hard ≤30% of adaptive during all Hard retrains).
2. It interacts directly with the **documented unweighted** retrain policy and **850,868-row original corpus**, yielding Hard shares **≤7.2%** of the combined training set at Hard phase.
3. Hypothesis 2 documents real redundancy, but redundancy at the feature-vector level **predates adaptation** and is **more severe in original train** than in adaptive data; URL duplication is **negligible** (0.18%).

## 5. What additional evidence would be required before accepting either hypothesis?

### Hypothesis 1

- **Counterfactual retraining runs** (not present in Experiment A) holding drift/promotion protocol constant but varying tier composition: e.g. Hard-only adaptive bag, uniform tier subsampling, or tier-reset between phases.
- **Sensitivity analysis** linking measured Hard-row share to candidate validation metrics on Hard-relevant slices (Experiment A evaluates on a **static validation split**, not the Hard stream).
- **Attribution under weighting:** Experiment A is unweighted; PPAW / other weighting experiments are separate and do not retroactively confirm H1 for Experiment A.

### Hypothesis 2

- **Retrain ablation with deduplication** at URL, (feature, label), or row level versus Experiment A baseline, holding all else fixed.
- **Quantification of learner sensitivity** to duplicated (feature, label) rows in XGBoost for this feature space (not inferable from corpus statistics alone).
- **Comparison of candidate gradient contribution** from redundant versus novel adaptive rows (requires training instrumentation not present in current artefacts).

---

# Unknowns

1. **Causal contribution of corpus composition vs other rejection drivers** (e.g. validation-set mismatch, conjunctive drift timing, Hard-phase low retrain frequency) — not decomposed in Experiment A artefacts.
2. **Effect size of 425 URL duplicates** on XGBoost fit — magnitude not measured.
3. **Whether feature-vector redundancy materially changes decision boundaries** given identical redundancy in the original corpus — not testable from static counts alone.
4. **Tier-composition at retrains after row 66,999 in Hard tier** — no further retrains occurred despite 11,598 additional Hard samples being appended (cycles 135–157 evaluated without retrain trigger).
5. **Hard-stream-specific validation performance of candidates** — rejection analysis uses aggregate validation F1, not Hard-tier streaming metrics.

---

# Hypotheses (Restated)

| ID | Statement | Status after investigation |
|----|-----------|----------------------------|
| H1 | Progressive Easy → Medium → Hard causes earlier tiers to dominate the adaptive dataset, reducing Hard influence during Hard-phase retraining. | **Supported by composition evidence and unweighted-concat arithmetic.** Causal link to 0/336 promotions **not proven** without counterfactual runs. |
| H2 | The adaptive retraining corpus contains duplicate or redundant information that may explain adaptive failure. | **Duplicates/redundancy confirmed at feature and minor URL level; framework retains them intentionally.** **Weak as sole explanation** because redundancy is baseline in original train and URL duplication is 0.18%. |

---

*Investigation performed from frozen implementation and Experiment A outputs. No code was modified. No new training experiments were executed as part of this report.*
