# Project Report v09

**Project:** Adaptive Phishing Detection Framework  
**Milestone:** Notebook 08 Final Test Evaluation & Explainability (Static Pipeline Closure)  
**Date:** 2026-07-21 (UTC)  
**Branch:** `feature/url-pipeline`  
**Author:** Banujan Ravishankar  

---

## 1. Executive Summary

This milestone closes the **static** supervised URL phishing pipeline.

Work completed since Project Report v08:

1. Implemented `src/ml/evaluation.py` and `src/ml/explainability.py` for reusable Notebook 08 logic.
2. Executed **Notebook 08** — loaded frozen LightGBM `ModelBundle`, evaluated **once** on `datasets/ml/test.csv` (n = 106,359).
3. **Test metrics:** Accuracy = Precision = Recall = F1 = ROC-AUC = PR-AUC = **1.000000** (FP = 0, FN = 0).
4. Generated confusion matrix, ROC, PR curves, SHAP summary/bar/waterfall/dependence plots.
5. Validated deployment reload parity for the champion bundle.
6. Documented near-ceiling performance, **source–label coupling**, and the transition to Notebook 09 adaptive learning.
7. Persisted artefacts under `reports/evaluation/`.

**Master identity unchanged** (SHA-256 `8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e`).

**Phase status:** Static pipeline **closed**. Next: Notebook 09 — Adaptive Learning.

---

## 2. Objectives Completed

1. Evaluate the Notebook 07 champion once on the reserved test set (no retrain/tune/select).
2. Report full metric suite including PR-AUC.
3. Produce error analysis and SHAP explainability artefacts.
4. Validate ModelBundle reload inference parity.
5. State limitations and adaptive-learning motivation for the dissertation.

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `src/ml/evaluation.py` | Bundle validation, one-shot evaluation, error analysis, reload parity |
| `src/ml/explainability.py` | TreeSHAP helpers and figure builders |
| `notebooks/urls/08_final_evaluation_explainability.ipynb` | Executed NB08 |
| `scripts/generate_notebook_08_final_evaluation.py` | Notebook generator |
| `reports/evaluation/*` | Metrics, plots, SHAP, error analysis, evaluation_report.md |
| `docs/report-figures/v09/*` | Milestone diagrams |
| `docs/Project_Report_v09.md` / `.pdf` | This report |
| `scripts/generate_project_report_v09*.py` | Report generators |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `src/ml/io.py` | `save_evaluation_experiment`, `ensure_evaluation_report_dirs` |
| `src/ml/__init__.py` | Export evaluation/explainability APIs |
| `requirements.txt` | Added `shap==0.52.0`; numpy pin updated for SHAP compatibility |
| FE package / datasets / NB01–07 | **Not modified** |

---

## 5. Technical Implementation

### 5.1 Protocol

```text
ModelBundle (LightGBM)
        ↓
validate feature contract
        ↓
predict once on frozen test
        ↓
metrics + CM/ROC/PR + error table
        ↓
SHAP on stratified test sample (n=1500)
        ↓
reload parity check
        ↓
reports/evaluation/*
```

### 5.2 Final test results

| Metric | Value |
|--------|------:|
| Accuracy | 1.000000 |
| Precision | 1.000000 |
| Recall | 1.000000 |
| F1 | 1.000000 |
| ROC-AUC | 1.000000 |
| PR-AUC | 1.000000 |
| FP / FN | 0 / 0 |

### 5.3 Explainability findings

Top SHAP features (mean |impact| on the explanation sample): **url_length**, **alpha_ratio**, **domain_length**, then structural/keyword signals. This aligns with known phishing URL heuristics and confirms the model uses Catalog v2 features (not `url`/`source` identity leakage).

### 5.4 Error analysis

No false positives or false negatives on the frozen test set. The absence of mistakes is scientifically notable but must be interpreted under source–label coupling rather than as open-web invulnerability.

---

## 6. Research Decisions

1. Test evaluated exactly once; no selection/tuning on test.
2. SHAP computed on a stratified sample for tractability; waterfalls from confident correct examples.
3. Limitations elevated as first-class dissertation content.
4. Adaptive learning deferred exclusively to Notebook 09.

---

## 7. Challenges Encountered

1. Perfect test metrics leave little classical error-case material — discussion must shift to validity threats.
2. Nested triple-quote bug in the notebook generator (fixed before successful execute).
3. SHAP/numpy dependency alignment required installing `shap` and adjusting the numpy pin.
4. External validity remains dominated by source–label coupling, not by residual test error.

---

## 8. Solutions Implemented

1. Modular evaluation/explainability package APIs + orchestration notebook.
2. Full artefact export under `reports/evaluation/`.
3. Explicit limitations + adaptive-learning transition narrative.
4. Milestone figures for dissertation inclusion.

---

## 9. Screenshots / Diagrams

`docs/report-figures/v09/`:

- `v09_progress_timeline.png`
- `v09_notebook08_flow.png`
- `v09_test_metrics.png`
- `v09_shap_top_features.png`
- `v09_limitations_transition.png`

Plus experiment plots under `reports/evaluation/`.

---

## 10. Next Development Tasks

1. Implement **Notebook 09 — Adaptive Learning** against this frozen static baseline.
2. Do not reopen test-set model selection.
3. Restate source–label coupling in every adaptive experiment report.
4. Proceed later to FastAPI/React using the validated ModelBundle.

---

## 11. Version History

| Version | Milestone |
|---------|-----------|
| v07 | src/ml + NB06 baselines |
| v08 | NB07 tuning + LightGBM champion |
| **v09** | NB08 test evaluation + SHAP + static closure (this) |

---

## 12. Images

New figures: `docs/report-figures/v09/`. Prior figures retained.

---

*Generated for the Adaptive Phishing Detection Framework. Previous reports are not overwritten.*
