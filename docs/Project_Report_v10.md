# Project Report v10

**Project:** Adaptive Phishing Detection Framework  
**Milestone:** Adaptive Learning Backend Foundation (Modules + Orchestration)  
**Date:** 2026-07-21 (UTC)  
**Branch:** `feature/url-adaptive-learning-pipeline` (adaptive work in progress)  
**Author:** Banujan Ravishankar  

---

## 1. Executive Summary

This milestone delivers the **adaptive learning software foundation** for the Final Year Project, building directly on the closed static pipeline documented in Project Report v09.

Work completed since Project Report v09:

1. Created reusable package `src/ml/adaptive/` with eleven independent modules plus orchestration.
2. Implemented prediction logging, verification, adaptive dataset accumulation, and sliding-window memory.
3. Implemented domain-agnostic **PSI** and **KS** calculators and a **PerformanceMonitor**.
4. Implemented **DriftDetector** with a conjunctive decision rule (PSI ∧ KS ∧ performance drop).
5. Implemented **RetrainingEngine** (from-scratch LightGBM candidate training using project utilities).
6. Implemented **ModelComparator** (F1-primary promotion rule) and **VersionManager** (atomic promote + archive + baseline persistence).
7. Completed **AdaptiveLearningPipeline** orchestration (`process_prediction`, `verify_prediction`, `evaluate_adaptive_cycle`, `get_status`).
8. Added **105** adaptive unit/integration tests — all passing.
9. Explicitly deferred Notebook 09 research experiment, champion→deployed bootstrap, FastAPI, and React.

**Master identity unchanged** (SHA-256 `8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e`).

**Phase status:** Adaptive **backend foundation complete**. Next: Notebook 09 adaptive experiment on real ML artefacts.

---

## 2. Objectives Completed

1. Design a clean adaptive architecture independent of notebooks.
2. Implement ingestion → verification → windowed memory.
3. Implement statistical drift signals (PSI, KS) without embedding them in the orchestrator.
4. Implement performance degradation detection for adaptive gating.
5. Implement candidate retraining, comparison, and versioned promotion.
6. Wire all modules through a single orchestration API.
7. Harden VersionManager metadata and atomic deployment semantics.
8. Prove correctness with an automated adaptive test suite.

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `src/ml/adaptive/config.py` | Adaptive thresholds and artefact directories |
| `src/ml/adaptive/models.py` | `PredictionRecord`, `VersionMetadata` |
| `src/ml/adaptive/prediction_logger.py` | In-memory prediction event log |
| `src/ml/adaptive/verification.py` | Simulated / ground-truth verification |
| `src/ml/adaptive/adaptive_dataset.py` | Verified-sample store (deduped) |
| `src/ml/adaptive/sliding_window.py` | Fixed recent window (`deque`) |
| `src/ml/adaptive/psi.py` | Population Stability Index calculator |
| `src/ml/adaptive/ks_test.py` | Two-sample KS calculator |
| `src/ml/adaptive/performance_monitor.py` | Accuracy/precision/recall/F1 + degradation check |
| `src/ml/adaptive/drift_detector.py` | Conjunctive drift decision orchestrator |
| `src/ml/adaptive/retraining_engine.py` | Candidate training (original + adaptive) |
| `src/ml/adaptive/model_comparator.py` | F1-based promotion comparison |
| `src/ml/adaptive/version_manager.py` | Deploy/archive/baseline/version registry |
| `src/ml/adaptive/adaptive_pipeline.py` | End-to-end orchestration facade |
| `src/ml/adaptive/__init__.py` | Public adaptive exports |
| `tests/ml/adaptive/*.py` | 105 adaptive tests |
| `docs/report-figures/v10/*` | Milestone diagrams |
| `docs/Project_Report_v10.md` / `.pdf` | This report |
| `scripts/generate_project_report_v10*.py` | Report generators |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| Existing NB01–08 / frozen `src/ml` training-eval core | **Not modified** for adaptive business logic |
| Adaptive modules only | Built incrementally in this milestone |

No frozen Catalog v2 / master-dataset identity changes.

---

## 5. Technical Implementation

### 5.1 Architecture principle

Each adaptive concern is an independent module. `AdaptiveLearningPipeline` (alias `AdaptivePipeline`) only sequences calls. This preserves research clarity and FastAPI reuse later.

### 5.2 Configuration (research protocol defaults)

| Constant | Value | Role |
|----------|------:|------|
| `WINDOW_SIZE` | 500 | Recent verified samples retained |
| `MIN_VERIFIED_SAMPLES` | 200 | Reserved gate (configured; wiring deferred to NB09) |
| `CONFIDENCE_THRESHOLD` | 0.90 | Reserved gate (configured; wiring deferred to NB09) |
| `PSI_MODERATE_THRESHOLD` | 0.10 | Qualitative PSI band |
| `PSI_THRESHOLD` | 0.25 | Significant PSI / drifted feature cut-off |
| `KS_ALPHA` | 0.05 | KS significance level |
| `PERFORMANCE_DROP_THRESHOLD` | 0.05 | Minimum F1 drop for degradation |
| `INITIAL_MODEL_VERSION` | v1.0 | First promoted adaptive version |

### 5.3 Ingestion and memory

1. `PredictionLogger.create_prediction_record` assigns UUID, UTC timestamp, confidence = max(p, 1−p), status `PENDING`.
2. `VerificationService.verify` sets status `VERIFIED` and stores `verified_label`.
3. `AdaptiveDatasetManager` appends verified samples; duplicates blocked by `prediction_id`.
4. `SlidingWindowManager` mirrors newly appended samples into a `deque(maxlen=WINDOW_SIZE)`.

### 5.4 Drift signals

- **PSI:** equal-width bins from reference; shared edges; ε smoothing; out-of-range clipping.
- **KS:** `scipy.stats.ks_2samp`; significant when `p < KS_ALPHA`.
- **Performance:** sklearn metrics with `zero_division=0`; degradation when baseline F1 − current F1 ≥ threshold.

### 5.5 Drift decision rule

Adaptive retraining is recommended only when **all** are true:

`psi_trigger AND ks_trigger AND performance_trigger`

Reasons returned include: `No drift`, `Distribution shifted`, `Performance degraded`, `Adaptive retraining recommended`.

### 5.6 Retraining and comparison

- Combined training = original training DF + adaptive verified DF.
- Train **from scratch** (default champion LightGBM hyperparameters via `create_lightgbm` / `train_model`).
- Evaluate candidate on validation only.
- Promote only if candidate F1 **strictly greater** than current F1.

### 5.7 Versioning

Atomic promotion:

1. Stage model  
2. Stage metadata  
3. Stage baseline (+ versioned baseline file)  
4. Archive previous deployment  
5. Replace current (metadata last as commit)

Metadata now stores thresholds, sample counts, `previous_version`, and optional `promotion_reason`.

### 5.8 Orchestration API

- `process_prediction(...)`
- `verify_prediction(...)`
- `evaluate_adaptive_cycle(...)`
- `get_status()`

On cycle exceptions, the pipeline returns a structured status with `error` and preserves the currently deployed model.

### 5.9 Verification evidence

Automated adaptive suite: **105 tests OK**.

---

## 6. Research Decisions

1. Keep adaptive logic notebook-independent for FastAPI reuse.
2. Prefer conjunctive drift triggering to avoid unnecessary retrain under ceiling/coupling conditions.
3. Retrain from scratch (not incremental boosting) for reproducibility and clear provenance.
4. Use F1 as the sole promotion metric; secondary metrics are report-only.
5. Persist PSI baselines with each deployment for auditable distribution comparison.
6. Do **not** claim adaptive research completion until Notebook 09 runs on real splits.
7. Continue disclosing source–label coupling from v09 in all adaptive claims.

---

## 7. Challenges Encountered

1. Nested adaptive sample `features` vs flat ML DataFrames required careful bridging in retraining/pipeline helpers.
2. PSI empty-bin / out-of-range current distributions needed clipping + ε to remain finite.
3. Float boundary cases for exact F1-drop thresholds needed robust comparison.
4. Version promotion race/partial-write risk required staging + atomic replace.
5. Constructor wiring initially created separate `PerformanceMonitor` instances for pipeline vs drift detector.
6. Perfect static metrics (v09) make adaptive gains hard to demonstrate without a controlled drift protocol.
7. `ModelBundle` (static) vs raw estimator + metadata (adaptive deploy) creates an artefact dualism for later serving.
8. Config gates `MIN_VERIFIED_SAMPLES` / `CONFIDENCE_THRESHOLD` are defined but not yet enforced in the cycle.

---

## 8. Solutions Implemented

1. RetrainingEngine flattens nested features / maps `verified_label` → target when needed.
2. PSICalculator clips values onto reference edges and adds ε to percentages.
3. PerformanceMonitor uses `math.isclose` for exact threshold equality.
4. VersionManager writes to `.staging`, archives previous, then replaces current.
5. `create_default()` shares one `PerformanceMonitor` (and PSI/KS) with `DriftDetector`.
6. Explicit milestone boundary: software foundation now; NB09 experiment next.
7. Comparator accepts `f1_score` and `f1` aliases for interoperability.
8. Thresholds centralised in `config.py` for reproducible protocol changes.

---

## 9. Screenshots / Diagrams

See `docs/report-figures/v10/`:

- `v10_progress_timeline.png`
- `v10_adaptive_architecture.png`
- `v10_adaptive_cycle_flow.png`
- `v10_drift_decision_rule.png`
- `v10_version_storage.png`
- `v10_test_coverage.png`
- `v10_complete_vs_remaining.png`

---

## 10. Next Development Tasks

1. **Notebook 09:** bootstrap deployed `v1.0` from champion LightGBM `ModelBundle`.
2. Stream `datasets/ml/demo_stream.csv` (and/or controlled drift subset) through the pipeline.
3. Decide and document enforcement of `MIN_VERIFIED_SAMPLES` / `CONFIDENCE_THRESHOLD`.
4. Define retrain scale protocol (full train vs reproducible subsample).
5. Persist adaptive evaluation artefacts under `reports/adaptive/`.
6. Align adaptive deployment artefacts with `ModelBundle` for FastAPI.
7. Only then implement FastAPI + React demo.

---

## 11. Version History

| Version | Milestone |
|---------|-----------|
| v02–v08 | Dataset → FE → baselines → tuning |
| v09 | Notebook 08 test evaluation + SHAP; static pipeline closed |
| **v10** | **Adaptive backend foundation (modules, drift rule, orchestration, 105 tests)** |

---

## 12. Image Assets

All figures are stored as PNG files under `docs/report-figures/v10/` for dissertation inclusion.
