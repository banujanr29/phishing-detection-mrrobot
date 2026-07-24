# Project Report v12

**Project:** Adaptive Phishing Detection Framework  
**Milestone:** FE v2 Canonicalization Implementation, Supervised Retrain (NB04–NB08), Adaptive Deployment Bootstrap v1.0, and Pre–Notebook 09 Audit  
**Date:** 2026-07-21 (UTC)  
**Branch:** `feature/url-adaptive-learning-pipeline-v2`  
**Author:** Banujan Ravishankar  

---

## 1. Executive Summary

This milestone implements the **Feature Engineering v2** decision frozen in Project Report v11, regenerates the full supervised URL pipeline (Notebooks 04–08), re-scores **PhiUSIIL** under the new contract, **bootstraps adaptive deployment v1.0**, and completes a **read-only architectural audit** of `src/ml/adaptive/` before Notebook 09.

Work completed since Project Report v11:

1. Implemented official URL canonicalization in the shared FE layer (`normalize_url`, default `canonicalize=True`).
2. Versioned the feature matrix as `url_features_v2.csv` with contract `fe_v2_canonical`; preserved FE v1 artefacts as ablation.
3. Regenerated NB04→NB08; new production champion is **XGBoost** (validation F1 0.9171 vs LightGBM 0.9168).
4. Honest test F1 ≈ **0.924** (vs FE v1 near-perfect ceiling ≈ 1.0).
5. Re-evaluated PhiUSIIL with FE v2 + XGBoost + polarity remap: Acc **0.811**, F1 **0.719**, ROC-AUC **0.820**.
6. Bootstrapped `models/deployed/` v1.0 from the XGBoost champion (no retrain; VersionManager-compatible).
7. Audited the adaptive framework end-to-end (cycle, conjunctive drift, window, PSI/KS, retrain, promote, gaps).

**Master identity unchanged** (SHA-256 `8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e`).  
**Catalog v2 (18 Approved features) unchanged.**  
**Adaptive business logic not modified** during bootstrap/audit.

**Phase status:** Official FE v2 supervised pipeline closed; adaptive deployment bootstrapped; Notebook 09 ready pending gap decisions.

---

## 2. Objectives Completed

1. Implement FE-layer URL canonicalization without rewriting the master dataset or EDA notebooks.
2. Preserve FE v1 matrices, ML splits, and champion as reproducible ablation baselines.
3. Regenerate feature matrix, ML splits, baselines, tuning, evaluation, and explainability under FE v2.
4. Select and freeze a new production champion under the Notebook 07 validation protocol.
5. Re-score PhiUSIIL under FE v2 with correct project polarity.
6. Bootstrap adaptive deployment artefacts from the FE v2 champion without retraining.
7. Document exact adaptive runtime behaviour and pre–NB09 gaps (audit only).

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `datasets/processed/urls/url_features_v2.csv` | Official FE v2 feature matrix |
| `datasets/ml/*` (regenerated) | FE v2 train/val/test ML splits |
| `datasets/ml_fe_v1/` | Archived FE v1 ML splits |
| `models/archive/fe_v1/tuned/LightGBM/` | Archived FE v1 champion |
| `models/tuned/XGBoost/model_bundle.joblib` | Official FE v2 champion bundle |
| `models/deployed/champion.joblib` | Serving ModelBundle copy |
| `models/deployed/current_model.joblib` | VersionManager estimator |
| `models/deployed/metadata.json` | Deployment metadata v1.0 |
| `models/deployed/baseline_distribution.csv` | PSI baseline (train features) |
| `models/deployed/baseline_v1.0.csv` | Versioned PSI baseline |
| `scripts/migrate_fe_v2_canonical.py` | FE v2 migration helper |
| `scripts/run_url_notebooks_inplace.py` | Reproducible NB04–08 runner |
| `scripts/bootstrap_adaptive_v1.py` | Adaptive deployment bootstrap |
| `reports/evaluation/*`, `reports/tuning/*`, `reports/phiusiil_baseline/*` | Regenerated / re-scored artefacts |
| `docs/report-figures/v12/*` | Milestone diagrams |
| `docs/Project_Report_v12.md` / `.pdf` | This report |
| `scripts/generate_project_report_v12*.py` | Report generators |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `src/feature_engineering/utils.py` | Added `normalize_url`; fixed leading-scheme parse safety |
| `src/feature_engineering/pipeline.py` | Default `canonicalize=True` in extractors |
| `src/feature_engineering/constants.py` | `FEATURE_MATRIX_VERSION=v2`, `FEATURE_ENGINEERING_CONTRACT=fe_v2_canonical` |
| `src/ml/constants.py` | Champion path → XGBoost; FE v2 path exports |
| `src/ml/io.py` / evaluation scripts | FE v2 provenance; champion bundle path |
| `notebooks/urls/04`–`08` | Re-executed on FE v2 (outputs regenerated) |
| `src/ml/adaptive/*` | **Not modified** (bootstrap + audit only) |

---

## 5. Technical Implementation

### 5.1 FE v2 canonicalization

Canonicalization is applied **once** inside `extract_features_single` / `extract_features_batch` when `canonicalize=True` (default):

- lowercase
- strip `http://` / `https://`
- strip leading `www.`
- preserve host, path, query, fragment
- drop explicit ports and userinfo
- IPv6 literals re-wrapped for safe later parsing

`ensure_scheme_for_parsing` was corrected to detect schemes only at the **start** of the string, preventing nested `https://` in query strings from breaking host extraction after scheme strip.

Master CSV and Notebooks 01–03 remain protocol-preserving science; only FE regeneration changes representation for modelling.

### 5.2 Supervised regeneration (NB04–NB08)

| Stage | Result |
|-------|--------|
| NB04 | `url_features_v2.csv` (~1.06M × 21) |
| NB05 | `datasets/ml/` from v2; FE v1 splits archived |
| NB06 | Baselines retrained on FE v2 |
| NB07 | Tuned models; champion **XGBoost** (val F1 **0.9171** > LightGBM **0.9168**) |
| NB08 | Test F1 **0.9239**; SHAP on frozen champion; no retrain in NB08 |

### 5.3 Notebook 08 test metrics (FE v2 XGBoost)

| Metric | Value |
|--------|------:|
| Accuracy | 0.9912 |
| Precision | 0.9771 |
| Recall | 0.8763 |
| F1 | 0.9239 |
| ROC-AUC | 0.9912 |
| PR-AUC | 0.9614 |
| Test n | 106,359 |

Interpretation: FE v2 yields an **honest** in-distribution ceiling (≈0.92 F1) instead of the FE v1 near-perfect artefact that failed externally.

### 5.4 PhiUSIIL re-score (FE v2 + XGBoost + polarity remap)

| Metric | Value |
|--------|------:|
| Accuracy | 0.811 |
| Precision | 0.992 |
| Recall | 0.564 |
| F1 | 0.719 |
| ROC-AUC | 0.820 |
| FP / FN | 479 / 44,047 |
| F1 drop vs NB08 | ≈ 0.205 |

Polarity remap remains mandatory: `y_project = 1 − label_uci`.

### 5.5 Adaptive deployment bootstrap v1.0

Copied / derived from `models/tuned/XGBoost/model_bundle.joblib` without retraining:

- `champion.joblib` — full `ModelBundle`
- `current_model.joblib` — `XGBClassifier` for `VersionManager`
- `metadata.json` — version `v1.0`, contract `fe_v2_canonical`, production status, VersionManager fields
- PSI baselines from `datasets/ml/train.csv` (850,868 × 18)

### 5.6 Adaptive framework audit (behaviour summary)

| Topic | Audited behaviour |
|-------|-------------------|
| Cycle | Caller-driven: `process_prediction` → `verify_prediction` → `evaluate_adaptive_cycle` |
| Retrain gate | Window full (500) **and** PSI ∧ KS ∧ performance |
| PSI trigger | Any feature PSI ≥ 0.25 |
| KS trigger | Any feature p < 0.05 (no p-value combination) |
| Performance | Window F1 drop ≥ 0.05 vs deployed baseline F1 |
| Train data | Original train ∪ **all** adaptive samples (not window-only) |
| Candidate eval | Validation split; promote if candidate F1 > current F1 |
| Promote | Atomic `VersionManager.promote_candidate` (estimator + metadata + baseline CSV) |

---

## 6. Research Decisions

1. Canonicalization lives in the **FE layer**, not the master rewrite (v11 decision executed).
2. FE v1 artefacts retained as **Baseline A** ablation; FE v2 is official.
3. Champion family may change under FE v2 — selected **XGBoost** by validation F1 protocol.
4. Prefer honest in-distribution F1 over artefact ceiling ≈ 1.0.
5. Adaptive bootstrap uses the FE v2 XGBoost champion; **no** adaptive retrain during bootstrap.
6. VersionManager layout is authoritative (`current_model.joblib` + CSV baseline); `champion.joblib` is a serving convenience copy.
7. Audit before NB09 — document gaps rather than silently changing adaptive logic mid-stream.
8. Master SHA remains the scientific identity of the URL corpus.

---

## 7. Challenges Encountered

1. Nested scheme strings after canonicalize broke host parsing until leading-scheme detection was fixed.
2. Jupyter kernel instability on Windows required an in-place notebook runner script.
3. FE v1 LightGBM champion conflicted with FE v2 regeneration — required archive + path updates.
4. Champion flipped from LightGBM → XGBoost; adaptive `RetrainingEngine` still defaults to LightGBM (documented gap).
5. User-facing deploy names (`champion.joblib`) differ from VersionManager (`current_model.joblib`) — both bootstrapped.
6. Config defines `MIN_VERIFIED_SAMPLES` and `CONFIDENCE_THRESHOLD` but the pipeline does not enforce them.
7. PhiUSIIL still shows large false-negative mass (recall 0.564) — adaptive learning remains scientifically justified.
8. Dual artefacts (`champion.joblib` vs promoted estimator) can diverge after future promotions unless NB09 aligns them.

---

## 8. Solutions Implemented

1. Official `normalize_url` + default canonicalize in shared extractors.
2. Versioned FE matrix/contract constants; migration and notebook runner scripts for reproducibility.
3. Archived FE v1 ML data and champion; regenerated NB04–NB08 under FE v2.
4. Selected XGBoost via existing validation-F1 protocol; updated `CHAMPION_BUNDLE_PATH`.
5. Re-scored PhiUSIIL with FE v2 + polarity remap; published metrics under `reports/phiusiil_baseline/`.
6. Bootstrap script writing VersionManager-compatible deploy artefacts + ModelBundle copy.
7. Full adaptive audit documenting conjunctive drift, window semantics, and NB09 gaps (no code change).

---

## 9. Screenshots / Diagrams

See `docs/report-figures/v12/`:

- `v12_progress_timeline.png`
- `v12_fe_v2_architecture.png`
- `v12_regen_pipeline.png`
- `v12_champion_selection.png`
- `v12_test_metrics_fe_v1_vs_v2.png`
- `v12_phiusiil_fe_v2.png`
- `v12_deployment_bootstrap.png`
- `v12_adaptive_cycle_audit.png`
- `v12_nb09_gaps.png`

---

## 10. Next Development Tasks

1. Implement **Notebook 09** adaptive simulation on FE v2 streams.
2. Decide and wire: **XGBoost trainer alignment** for `RetrainingEngine`.
3. Decide whether to enforce `MIN_VERIFIED_SAMPLES` and `CONFIDENCE_THRESHOLD`.
4. Define stream cadence (when `evaluate_adaptive_cycle` is invoked).
5. Clarify train protocol: window-only vs full adaptive history (current = full history).
6. Optionally persist prediction log / adaptive dataset to `datasets/adaptive/`.
7. Keep `champion.joblib` in sync with promotions (or retire dual artefact).
8. Soft / progressive drift modes only if justified by NB09 experiments.
9. FastAPI / React after adaptive simulation evidence is stable.

---

## 11. Version History

| Version | Milestone |
|---------|-----------|
| v02–v08 | Dataset → FE → baselines → tuning |
| v09 | Notebook 08 test evaluation + SHAP; static pipeline closed |
| v10 | Adaptive backend foundation (modules, drift rule, orchestration, 105 tests) |
| v11 | PhiUSIIL external eval, RCA, canonicalization experiment, FE v2 **decision** |
| **v12** | **FE v2 implementation, NB04–NB08 retrain (XGBoost), PhiUSIIL re-score, adaptive deploy v1.0 bootstrap, pre-NB09 audit** |

---

## 12. Image Assets

All milestone figures are stored as PNG files under `docs/report-figures/v12/` for dissertation inclusion. Text and numeric annotations are sized for readability (large labels, spaced layouts, high DPI).
