# Project Report v07

**Project:** Adaptive Phishing Detection Framework  
**Milestone:** src/ml Package v1.0.0 + Notebook 06 Baseline Model Comparison (Validation-Only Freeze)  
**Date:** 2026-07-20 (UTC)  
**Branch:** `feature/url-pipeline`  
**Author:** Banujan Ravishankar  

---

## 1. Executive Summary

This milestone completes the transition from frozen ML-ready splits (Project Report v06) to a **reusable machine-learning package** and the first formal **baseline algorithm comparison**.

Work completed since Project Report v06:

1. **`src/ml` package v1.0.0:** Implemented reusable modules for constants, data loading, baseline factories, metrics, train/evaluate, visualisation, and artefact I/O.
2. **Notebook 06 — Baseline Model Comparison:** Orchestration-only notebook trains six default algorithms on the full training set (`n = 850,868`) and evaluates **validation only**.
3. **Validation-first protocol enforced:** `run_baselines(..., evaluate_splits=("validation",))` by default; the test set is loaded for integrity but **not scored** and **not used for selection**.
4. **Near-ceiling validation metrics:** All six models achieve F1 ≈ 0.999+; ranking differences are tiny absolute gaps (errors counted in single digits on 106,359 validation rows).
5. **Champion by protocol:** **XGBoost** ranks first by validation F1 with PR-AUC / training-time tie-breakers (tied F1 with LightGBM and Random Forest).
6. **Artefacts frozen under** `reports/baselines/`: `metrics.csv`, `metrics.json` (with experiment provenance), classification reports, ROC / PR / confusion figures.
7. **Research honesty retained (first-class limitation):** **Source–label coupling** (Tranco↔legitimate, PhishTank↔phishing) can inflate lexical separability. Near-perfect NB06 scores must **not** be oversold as open-web phishing robustness. Imbalance (~15.326 : 1) was **not** remediated with SMOTE because minority-class failure is absent.
8. **FE package untouched:** `src/feature_engineering/` remains frozen; ML package imports Catalog v2 feature names only.

**Master identity unchanged:** `url_master_v1.0.0`; rows=1,064,586; phishing=65,210; benign=999,376; ratio ≈ 15.326 : 1; SHA-256 `8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e`.

**Phase status:** Baseline comparison **complete** (validation-only). Next phase is Notebook 07 — Hyperparameter Tuning on the selected booster family (not metric inflation).

**Standing limitation to carry forward (NB07–NB09 / dissertation):** source–label coupling remains an active threat to external validity until harder evaluation protocols are introduced.

---

## 2. Objectives Completed

1. Design and implement a maintainable `src/ml` package suitable for Notebooks 06–09 and FastAPI reuse.
2. Keep notebooks as orchestration layers (no duplicated training / plotting / persistence logic).
3. Load frozen splits via `load_ml_datasets(development_mode=False)` using only the 18 Catalog v2 model features as `X`.
4. Instantiate six default baselines via `get_baseline_models()` (library defaults; `random_state = 42`).
5. Train and evaluate with `run_baselines()` on **validation only**.
6. Publish a comparison table (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, train/predict time) sorted by F1.
7. Generate ROC, Precision–Recall, and confusion-matrix figures via `src.ml.visualization`.
8. Persist the experiment with `save_baseline_experiment()` (no model bundles required for NB06).
9. Document imbalance and evaluation decisions: no SMOTE/resampling; validation-first; interpret near-perfect scores cautiously.

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `src/ml/__init__.py` | Public API exports for the ML package |
| `src/ml/constants.py` | Seeds, paths, column contracts, report dirs |
| `src/ml/data.py` | ML CSV loading, validation, `MlDatasetBundle` |
| `src/ml/baselines.py` | Six baseline factories + registry |
| `src/ml/metrics.py` | Binary classification metrics (F1, ROC/PR-AUC, CM) |
| `src/ml/train_eval.py` | `run_model` / `run_baselines` (validation-first) |
| `src/ml/visualization.py` | ROC / PR / confusion plotting helpers |
| `src/ml/io.py` | Metrics, figures, classification reports, model bundles |
| `notebooks/urls/06_baseline_model_comparison.ipynb` | Executed baseline comparison notebook |
| `scripts/generate_notebook_06_baseline_comparison.py` | Notebook 06 generator |
| `reports/baselines/metrics.csv` | Flat validation metrics table |
| `reports/baselines/metrics.json` | Nested metrics + experiment provenance |
| `reports/baselines/classification_reports/*.json` | Per-model classification reports |
| `reports/baselines/roc/*.png` | Per-model + comparison ROC figures |
| `reports/baselines/pr/*.png` | Per-model + comparison PR figures |
| `reports/baselines/confusion_matrices/*.png` | Per-model confusion matrices |
| `docs/report-figures/v07/*.png` | Milestone diagrams for this report |
| `docs/Project_Report_v07.md` / `.pdf` | This report |
| `scripts/generate_project_report_v07*.py` | Figure + PDF generators |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `requirements.txt` | Added runtime dependencies for XGBoost / LightGBM (used by baselines) |
| `src/feature_engineering/*` | **Not modified** (frozen since v05) |
| `datasets/ml/*` | **Not regenerated** (frozen since v06) |
| Feature Catalog / FE Design docs | **Not redefined** (Catalog v2.0.0 remains authority) |

Prior reports (`Project_Report_v02`–`v06`) are retained and not overwritten.

---

## 5. Technical Implementation

### 5.1 `src/ml` package architecture

```text
datasets/ml/{train,validation,test}.csv
        ↓
src.ml.data.load_ml_datasets(development_mode=False)
        ↓
src.ml.baselines.get_baseline_models()
        ↓
src.ml.train_eval.run_baselines(evaluate_splits=("validation",))
        ↓
src.ml.visualization  +  src.ml.io.save_baseline_experiment()
        ↓
reports/baselines/*
```

**Module responsibilities**

| Module | Responsibility |
|--------|----------------|
| `constants` | `RANDOM_STATE=42`, paths, `MODEL_FEATURE_COLUMNS` from FE package |
| `data` | Load/validate ML CSVs; drop `url`/`source` from `X`; optional train subsample |
| `baselines` | Unfitted LR, DT, RF, XGBoost, LightGBM, MLP with default hyperparameters |
| `metrics` | Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, confusion matrix |
| `train_eval` | Fit, predict, evaluate; StandardScaler for LR/MLP only (fit on train) |
| `visualization` | ROC, PR, confusion, comparison overlays |
| `io` | Persist metrics/figures/reports; `ModelBundle` API for later FastAPI use |

**Scaling policy:** only Logistic Regression and MLP use `StandardScaler` fitted on training features inside `train_eval`. Tree/boosting models receive raw numeric features.

**Development mode:** package default `DEVELOPMENT_MODE = False`. Notebooks must opt in explicitly for subsampled training.

### 5.2 Notebook 06 — baseline comparison algorithm

1. Configure `USE_DEVELOPMENT_MODE = False`, `EVALUATE_SPLITS = ("validation",)`.
2. Load ML bundle; assert `url` / `source` / `label` absent from `X`; assert 18 Catalog features.
3. Build six unfitted estimators via `get_baseline_models(random_state=42)`.
4. Run `run_baselines(...)` on the full train set; assert only `validation` metrics exist.
5. Flatten metrics with `results_to_metrics_frame`; sort by F1 ↓, then PR-AUC ↓, then training time ↑.
6. Plot per-model ROC / PR / confusion matrices and comparison overlays.
7. Persist via `save_baseline_experiment` under `reports/baselines/`.
8. Discuss strongest/weakest models and precision/recall trade-offs using **validation only**.

### 5.3 Validation results (production run)

Training used the full stratified train split (`n = 850,868`, `development_mode = false`).  
Evaluation used validation only (`n = 106,359`, phishing rate ≈ 6.125%).

| Rank | Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Train (s) | FP | FN |
|------|-------|----------|-----------|--------|-----|---------|--------|-----------|----|----|
| 1 | XGBoost | 0.999991 | 0.999847 | 1.000000 | 0.999923 | 1.000000 | 1.000000 | 2.05 | 1 | 0 |
| 2 | LightGBM | 0.999991 | 0.999847 | 1.000000 | 0.999923 | 1.000000 | 1.000000 | 2.93 | 1 | 0 |
| 3 | Random Forest | 0.999991 | 1.000000 | 0.999847 | 0.999923 | 1.000000 | 1.000000 | 27.19 | 0 | 1 |
| 4 | MLP | 0.999981 | 0.999693 | 1.000000 | 0.999847 | 1.000000 | 1.000000 | 32.05 | 2 | 0 |
| 5 | Decision Tree | 0.999981 | 0.999847 | 0.999847 | 0.999847 | 0.999918 | 0.999702 | 1.70 | 1 | 1 |
| 6 | Logistic Regression | 0.999906 | 0.998773 | 0.999693 | 0.999233 | 0.999979 | 0.999327 | 1.61 | 8 | 2 |

**Interpretation:** predictive gaps are negligible; training-time differences are the main practical separator. RF offers perfect precision (0 FP) at one missed phishing URL; XGBoost/LightGBM offer perfect recall (0 FN) at one false alarm.

---

## 6. Research Decisions

1. **Validation-only ranking in NB06:** prevents test leakage into algorithm selection; test remains reserved for Notebook 08.
2. **Default hyperparameters only:** NB06 is a fair algorithm-family comparison, not a tuning contest (tuning deferred to NB07).
3. **No SMOTE / undersampling:** class imbalance (~15.326 : 1) is treated as a realistic phishing prior. NB06 shows no majority-class collapse (phishing recall ≈ 1.0; PR-AUC ≈ 1.0). Resampling is therefore not required for remediation.
4. **No class weighting in the mainline experiment:** weighting is deferred; optional later ablation only if needed for dissertation sensitivity analysis.
5. **Imbalance-aware reporting:** F1 and PR-AUC preferred over accuracy alone (majority baseline ≈ 93.9%).
6. **Orchestration-only notebooks:** all reusable logic lives in `src/ml` for FastAPI reuse and maintainability.
7. **Model bundles not saved in NB06:** persistence of scaler+estimator deferred until a champion is selected after tuning.
8. **Source–label coupling documented as a standing limitation (see §6.1):** near-ceiling lexical metrics must be interpreted with this bias in mind; they do not by themselves prove real-world phishing robustness.

### 6.1 Source–label coupling (critical validity threat)

This limitation is elevated to a **named research risk** for all modelling milestones from Notebook 06 onward.

| Corpus source | Assigned label | Coupling |
|---------------|----------------|----------|
| Tranco top-domain list | `label = 0` (legitimate) | source ≡ legitimate by construction |
| PhishTank verified URLs | `label = 1` (phishing) | source ≡ phishing by construction |

**What is true**
- Models do **not** receive `source` as an input feature (`url` / `source` are excluded from `X`).
- Under Catalog v2 lexical/domain/keyword/statistical features, classes are highly separable on this frozen corpus.
- NB06 therefore demonstrates strong performance **under this dataset construction**.

**What must not be claimed**
- That F1 ≈ 0.999+ proves a general open-web phishing detector.
- That algorithm choice alone explains the ceiling (construction bias can dominate).
- That imbalance handling (SMOTE/weights) is the missing novelty when the real issue is validity.

**Dissertation / future-notebook contract**
- Disclose coupling in every results chapter that cites NB06–NB08 metrics.
- Prefer harder protocols later (temporal holdouts, cross-source stress tests, error audits) over vanity tuning.
- Notebook 08 must include an explicit limitations subsection on source–label coupling.

---

## 7. Challenges Encountered

1. **Ceiling effect:** all models saturate validation metrics, making algorithm ranking scientifically soft if judged only by F1.
2. **F1 ties among boosters/RF:** identical F1 values required deterministic secondary sort keys (PR-AUC, training time).
3. **Notebook discussion typo during first execute:** `DataFrame.assign[:, ...]` raised `TypeError`; fixed to `.loc` and re-executed.
4. **Imbalance narrative pressure:** common practice suggests SMOTE/class weights, but empirical evidence did not show minority failure — risk of ritual methodology without hypothesis.
5. **Source–label coupling (primary scientific challenge):** Tranco↔legitimate and PhishTank↔phishing are coupled by construction. Lexical models can learn corpus-style separation that co-occurs with label, producing near-perfect metrics that overstate real-world difficulty. This is a **threat to external validity**, not a training bug.
6. **Dependency management:** XGBoost/LightGBM required as first-class baseline libraries alongside scikit-learn.

---

## 8. Solutions Implemented

1. Built `src/ml` with clear module boundaries and a validation-first `run_baselines` default.
2. Enforced feature contract by importing `APPROVED_MODEL_FEATURES` from the frozen FE package.
3. Ranked models by F1 with mergesort + PR-AUC / training-time tie-breakers for reproducibility.
4. Saved full provenance in `metrics.json` (`development_mode`, `training_sample_size`, `evaluate_splits`, framework versions).
5. Documented imbalance decision explicitly: preserve natural prior; use imbalance-aware metrics; reject SMOTE for this corpus unless a harder evaluation later shows minority failure.
6. **Documented source–label coupling as a standing limitation** in this milestone report (dedicated section §6.1 + figure), to be restated in Notebooks 07–08 and the dissertation limitations chapter.
7. Kept FE/data freezes intact; NB06 consumes frozen ML CSVs only.
8. Generated dissertation-ready figures under `docs/report-figures/v07/` and baseline plots under `reports/baselines/`.

---

## 9. Screenshots / Diagrams

Milestone diagrams (`docs/report-figures/v07/`):

- `v07_progress_timeline.png`
- `v07_ml_package_architecture.png`
- `v07_notebook06_flow.png`
- `v07_validation_f1_ranking.png`
- `v07_training_time.png`
- `v07_error_counts.png`
- `v07_pipeline_status.png`
- `v07_research_decisions.png`
- `v07_source_label_coupling.png` **(critical limitation figure)**

Experiment figures (`reports/baselines/`):

- `roc/*.png`, `pr/*.png`, `confusion_matrices/*.png`

Selected figures are embedded in the PDF edition of this report.

---

## 10. Next Development Tasks

1. Implement **Notebook 07 — Hyperparameter Tuning** for the primary champion family (**XGBoost**; LightGBM as alternate).
2. Keep success criteria for NB07 as **stability / efficiency / threshold behaviour**, not vanity metric inflation beyond 0.9999.
3. Retain Logistic Regression as an untuned linear reference for later explainability.
4. Optional short ablation: class-weighted vs unweighted on LR + XGBoost (sensitivity only).
5. Optional validation threshold / operating-point study (cost-sensitive phishing trade-offs).
6. Implement **Notebook 08 — Final Evaluation & Explainability** with a single frozen test evaluation + SHAP + **mandatory source–label coupling limitations subsection**.
7. Implement **Notebook 09 — Adaptive Learning** using temporal/protocol metadata retained upstream.
8. Optionally remove/rename unused `05_model_training.ipynb` placeholder.
9. **Carry-forward documentation rule:** every future milestone report that cites NB06+ metrics must restate source–label coupling as a validity threat.
10. Issue Project Report v08 after tuning completes.

---

## 11. Version History

| Version | Location | Milestone |
|---------|----------|-----------|
| v01 | `progress-report/…v1.pdf` | Initial progress snapshot |
| v02 | `docs/Project_Report_v02.pdf` | Dataset Study + scaffolding |
| v03 | `docs/Project_Report_v03.pdf` | Preprocessing + Catalog v1 + master |
| v04 | `docs/Project_Report_v04.pdf` | EDA + Catalog v2 + FE Design freeze |
| v05 | `docs/Project_Report_v05.pdf` | FE package implementation + V&V freeze |
| v06 | `docs/Project_Report_v06.pdf` | NB04 feature matrix + NB05 ML splits freeze |
| **v07** | `docs/Project_Report_v07.pdf` (this document) | `src/ml` package + NB06 baseline comparison |

---

## 12. Images (separate PNG assets)

All newly generated milestone diagrams for this report are stored under:

`docs/report-figures/v07/`

Including the dedicated critical-limitation asset:

`docs/report-figures/v07/v07_source_label_coupling.png`

Prior report figures under `docs/report-figures/v04/`, `v05/`, and `v06/` are retained.  
Baseline experiment figures under `reports/baselines/` are retained as scientific evidence artefacts.

---

*Generated for the Adaptive Phishing Detection Framework final-year research project. Previous reports are retained and not overwritten. Suitable for dissertation methodology / progress / results chapters.*
