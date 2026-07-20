# Project Report v06

**Project:** Adaptive Phishing Detection Framework  
**Milestone:** Notebook 04 Feature Matrix Export + Notebook 05 Dataset Preparation & Stratified Splitting (ML-Ready Freeze)  
**Date:** 2026-07-20 (UTC)  
**Branch:** `feature/url-pipeline`  
**Author:** Banujan Ravishankar  

---

## 1. Executive Summary

This milestone completes the operational hand-off from the frozen Feature Engineering **package** (Project Report v05) to **ML-ready datasets**.

Work completed since Project Report v05:

1. **Notebook 04 — Feature Engineering (production):** Orchestration-only notebook loads the master dataset, calls the frozen FE package, validates the in-memory matrix, and exports `url_features_v1.csv` (**1,064,586 × 21**).
2. **Production verification:** Schema validation **PASS**, value validation **PASS**, **0** nulls, Catalog v2 alignment confirmed; extraction ≈ 32.7 s, validation ≈ 27.3 s.
3. **Notebook 05 — Dataset Preparation & Splitting:** Loads the frozen feature matrix (never regenerates features), converts nine boolean columns to `0`/`1`, holds out a stratified **demo_stream** (n = 1,000, `random_state = 42`), then stratified **80% / 10% / 10%** train / validation / test on the remainder.
4. **Mutual exclusivity verified:** No URL appears in more than one of train, validation, test, or demo_stream.
5. **Reports exported:** `reports/feature-engineering/*` and `reports/dataset/*` for V&V and dissertation evidence.
6. **FE package untouched:** `src/feature_engineering/` remains frozen; Notebook 04 only consumes it; Notebook 05 only consumes `url_features_v1.csv`.

**Master identity unchanged:** `url_master_v1.0.0`; rows=1,064,586; phishing=65,210; benign=999,376; ratio ≈ 15.326 : 1; SHA-256 `8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e`.

**Phase status:** Feature Engineering **matrix** and **ML splits** are frozen. Next phase is Notebook 06 — Baseline Model Comparison (**no training in this milestone**).

**Pipeline numbering note:** Notebook 05 is now **Dataset Preparation & Splitting** (not model training). An empty legacy placeholder `05_model_training.ipynb` remains unused; baseline training belongs in Notebook 06.

---

## 2. Objectives Completed

1. Execute production feature extraction over the full master dataset without modifying FE package code.
2. Export a validated, frozen feature matrix suitable for all downstream ML notebooks.
3. Convert boolean features to integer `0`/`1` for sklearn compatibility.
4. Create a stratified demo stream for FastAPI/React demonstration only (excluded from training).
5. Produce reproducible stratified train / validation / test splits (`random_state = 42`).
6. Prove mutual URL exclusivity and preserve class rates (~6.13% phishing).
7. Generate machine-readable statistics and split summaries under `reports/`.
8. Document readiness for baseline model comparison without scaling, SMOTE, or feature selection.

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `notebooks/urls/04_feature_engineering.ipynb` | Production FE orchestration (dev + prod modes) |
| `notebooks/urls/05_dataset_preparation.ipynb` | Dataset prep, boolean conversion, stratified splits |
| `scripts/generate_notebook_04_feature_engineering.py` | Notebook 04 generator |
| `scripts/generate_notebook_05_dataset_preparation.py` | Notebook 05 generator |
| `datasets/processed/urls/url_features_v1.csv` | Frozen feature matrix (1,064,586 × 21) |
| `datasets/processed/urls/url_features_sample.csv` | Dev-mode sample matrix |
| `datasets/ml/train.csv` | Stratified training set (850,868) |
| `datasets/ml/validation.csv` | Stratified validation set (106,359) |
| `datasets/ml/test.csv` | Stratified test set (106,359) |
| `datasets/ml/demo_stream.csv` | Demo hold-out (1,000) for API/UI only |
| `reports/feature-engineering/validation_report.json` | Production schema/value gate result |
| `reports/feature-engineering/feature_statistics.json` | Feature descriptive statistics |
| `reports/feature-engineering/extraction_summary.json` | Timing and I/O provenance |
| `reports/dataset/split_summary.json` | Split method, sizes, class rates |
| `reports/dataset/dataset_statistics.json` | Global dataset statistics |
| `docs/report-figures/v06/*.png` | Milestone diagrams |
| `docs/Project_Report_v06.md` / `.pdf` | This report |
| `scripts/generate_project_report_v06*.py` | Figure + PDF generators |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `notebooks/urls/04_feature_engineering.ipynb` | Implemented and executed (replaced empty placeholder) |
| FE package (`src/feature_engineering/*`) | **Not modified** (frozen since v05) |
| Feature Catalog / FE Design docs | **Not redefined** (still Catalog v2 authority) |

Prior reports (`Project_Report_v02`–`v05`) are retained and not overwritten.

---

## 5. Technical Implementation

### 5.1 Notebook 04 — Feature matrix export

```text
url_dataset_processed.csv (master)
        ↓
build_feature_matrix()  [frozen FE package]
        ↓
validate schema + values (in-memory)
        ↓
url_features_v1.csv  +  reports/feature-engineering/*
```

**Production outcomes**

| Metric | Value |
|--------|------:|
| Rows | 1,064,586 |
| Columns | 21 (3 identity + 18 model features) |
| Schema validation | PASS |
| Value validation | PASS |
| Null counts | 0 (all columns) |
| Extraction time | ≈ 32.7 s |
| Validation time | ≈ 27.3 s |
| Output size | ≈ 126.7 MB |

**Identity columns:** `url`, `label`, `source`  
**Model features (18):** Catalog v2 Approved set only (lexical 7, domain 1, keyword 8, statistical 2).

Development mode exports `url_features_sample.csv` for fast iteration; production sets `DEVELOPMENT_MODE = False`.

### 5.2 Notebook 05 — Dataset preparation algorithm

1. Load `url_features_v1.csv` (no feature regeneration).
2. Fail-fast validation: 21 columns, expected names, no missing values, no duplicate URLs, labels ∈ {0, 1}.
3. Convert booleans to integers: `has_at_symbol`, `has_ip_address`, `kw_login`, `kw_verify`, `kw_secure`, `kw_account`, `kw_update`, `kw_bank`, `kw_password`.
4. Stratified demo hold-out: n = 1,000, `random_state = 42`, shuffle.
5. Remove demo rows from the pool.
6. Stratified split of remainder: train 80% → then split the 20% hold-out into validation 50% / test 50% (overall 10% / 10%), `random_state = 42`.
7. Verify mutual URL exclusivity across all four exports.
8. Write CSVs under `datasets/ml/` and JSON reports under `reports/dataset/`.

### 5.3 Final ML dataset sizes

| Dataset | Rows | Legitimate | Phishing | Phishing % |
|---------|-----:|----------:|---------:|-----------:|
| Original matrix | 1,064,586 | 999,376 | 65,210 | 6.125% |
| demo_stream | 1,000 | 939 | 61 | 6.100% |
| train | 850,868 | 798,749 | 52,119 | 6.125% |
| validation | 106,359 | 99,844 | 6,515 | 6.125% |
| test | 106,359 | 99,844 | 6,515 | 6.125% |

**Mutual exclusivity:** verified `true` (zero URL overlap).

### 5.4 Column roles for future notebooks

| Role | Columns | Rule |
|------|---------|------|
| Metadata | `url`, `source` | Never model inputs; retained for audit, FastAPI responses, React demo |
| Target | `label` | Supervised learning target |
| Model features | 18 engineered features | Sole predictive inputs for Notebooks 06+ |

### 5.5 Explicitly out of scope (this milestone)

No scaling / normalisation / standardisation; no feature selection; no SMOTE or resampling; no model training, comparison, tuning, cross-validation, or SHAP.

---

## 6. Research Decisions

1. **Consume frozen package only:** Notebook 04 must not re-implement extractors; Notebook 05 must not regenerate features.
2. **Validate before export (NB04):** schema/value gates run in-memory so defective matrices never become the frozen CSV.
3. **Boolean → int conversion in NB05:** ensures sklearn-friendly dtypes after CSV round-trips without changing FE package contracts.
4. **Demo hold-out first:** demonstration traffic cannot leak into train/val/test; demo is not a drift simulator (drift deferred to adaptive learning).
5. **Stratified splits with fixed seed:** `random_state = 42` for dissertation reproducibility.
6. **Preserve class imbalance:** no oversampling/undersampling at prep time; imbalance handling (if any) is a modelling decision in later notebooks.
7. **Retain metadata in ML CSVs:** supports explainability, API payloads, and audit trails without feeding `url`/`source` to models.
8. **Pipeline renumbering:** Dataset Preparation is Notebook 05; baseline models start at Notebook 06.

---

## 7. Challenges Encountered

1. Empty Notebook 04 placeholder after package freeze required a full orchestration notebook without touching FE code.
2. CSV round-trip risk for boolean dtypes (package may emit bool; sklearn prefers 0/1 integers).
3. Need to exclude demo URLs from learning sets without breaking stratification.
4. Legacy empty `05_model_training.ipynb` conflicts with the updated pipeline naming for Notebook 05.
5. Extremely large feature matrix (~127 MB / ~1.06M rows) requires timed production execution and clear progress logging.
6. Research honesty: Tranco↔legitimate and PhishTank↔phishing coupling means lexical features can be highly separable — metrics in Notebook 06 must be interpreted carefully (documented for later evaluation discussion).

---

## 8. Solutions Implemented

1. Built production-quality Notebook 04 with development/production modes, logging, fail-fast validation, and reproducible reports.
2. Converted nine boolean columns to `0`/`1` in Notebook 05 after load validation.
3. Stratified demo sample (n = 1,000) removed before train/val/test splitting; exclusivity asserted programmatically.
4. Named the active notebook `05_dataset_preparation.ipynb`; left legacy placeholder unused (cleanup optional later).
5. Captured timings and validation evidence in JSON reports for V&V.
6. Confirmed ML readiness checks: numeric features, no nulls, mutually exclusive splits, preserved class rates — without claiming real-world universality of future model scores.

---

## 9. Screenshots / Diagrams

Milestone diagrams (`docs/report-figures/v06/`):

- `v06_progress_timeline.png`
- `v06_notebook04_flow.png`
- `v06_notebook05_split_flow.png`
- `v06_split_sizes.png`
- `v06_class_balance.png`
- `v06_pipeline_status.png`

Selected figures are embedded in the PDF edition of this report.

---

## 10. Next Development Tasks

1. Implement **Notebook 06 — Baseline Model Comparison** using `datasets/ml/train.csv` / `validation.csv` / `test.csv`.
2. Train baselines only on the **18 model features** (drop `url`, `source` from `X`).
3. Compare Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, and MLP.
4. Prefer **PR-AUC, F1, recall/precision** over accuracy alone (majority baseline ≈ 93.9%).
5. Document source–label coupling limitations when interpreting strong lexical separation.
6. Proceed to Notebook 07 (selection + hyperparameter tuning) after baselines are frozen.
7. Optionally remove or rename unused `05_model_training.ipynb` placeholder to avoid confusion.
8. Issue Project Report v07 after baseline comparison completes.

---

## 11. Version History

| Version | Location | Milestone |
|---------|----------|-----------|
| v01 | `progress-report/…v1.pdf` | Initial progress snapshot |
| v02 | `docs/Project_Report_v02.pdf` | Dataset Study + scaffolding |
| v03 | `docs/Project_Report_v03.pdf` | Preprocessing + Catalog v1 + master |
| v04 | `docs/Project_Report_v04.pdf` | EDA + Catalog v2 + FE Design freeze |
| v05 | `docs/Project_Report_v05.pdf` | FE package implementation + V&V freeze |
| **v06** | `docs/Project_Report_v06.pdf` (this document) | NB04 feature matrix + NB05 ML splits freeze |

---

## 12. Images (separate PNG assets)

All newly generated milestone diagrams for this report are stored under:

`docs/report-figures/v06/`

Prior report figures under `docs/report-figures/v04/` and `v05/` are retained.

---

*Generated for the Adaptive Phishing Detection Framework final-year research project. Previous reports are retained and not overwritten. Suitable for dissertation methodology / progress chapters.*
