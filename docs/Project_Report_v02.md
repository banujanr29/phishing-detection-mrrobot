# Project Report v02

**Project:** Adaptive Phishing Detection Framework  
**Milestone:** URL Dataset Study (Notebook 01)  
**Date:** 2026-07-20 (UTC)  
**Branch:** `feature/url-pipeline`  
**Author:** Banujan Ravishankar  

---

## 1. Executive Summary

This milestone completed a research-grade, read-only **Dataset Study** for the URL phishing detection pipeline. The notebook `notebooks/urls/01_dataset_study.ipynb` analyses PhishTank verified phishing URLs and the Tranco top-domain list without modifying source files, without feature engineering, and without model training. The study establishes dataset quality, comparative structure, temporal suitability for adaptive learning, and an explicit preprocessing agenda for Notebook 02.

Supporting project foundations delivered in the same development window include Cursor research/coding rules, a comprehensive `.gitignore`, repository directory scaffolding with `.gitkeep` placeholders, and a pinned `requirements.txt`.

## 2. Objectives Completed

1. Implement a dissertation-suitable URL dataset study notebook with formal academic narrative.
2. Profile `datasets/raw/urls/phishtank.csv` and `datasets/raw/urls/tranco.csv` using modular helper functions.
3. Produce schema, quality, statistical, and timestamp analyses with evidence-backed findings.
4. Add research metadata, objectives, research questions, comparative tables, key findings, and next steps.
5. Generate reproducible figures under `reports/dataset-study/`.
6. Establish project governance artefacts (rules, ignore rules, folder layout, dependency pin file).

## 3. Files Added

| Path | Purpose |
|------|---------|
| `requirements.txt` | Pinned Python/scientific stack for reproducible notebook execution |
| `artifacts/.gitkeep` | Track empty artefacts directory |
| `backend/.gitkeep`, `frontend/.gitkeep` | Reserved application layers |
| `docs/.gitkeep` | Documentation root (this report supersedes placeholder-only state) |
| `experiments/.gitkeep`, `models/.gitkeep`, `scripts/.gitkeep`, `tests/.gitkeep` | Research/engineering layout |
| `notebooks/urls/01_dataset_study.ipynb` | URL Dataset Study (substantive content in this milestone) |
| `notebooks/urls/02_preprocessing.ipynb` … `05_model_training.ipynb` | Sequential pipeline placeholders |
| `notebooks/emails/01_dataset_study.ipynb` … `05_model_training.ipynb` | Email-modality pipeline placeholders |
| `.cursor/rules/*.mdc`, `.cursor/rules/project.md` | Research methodology, coding, ML, and git standards |
| `.gitignore` | Exclude datasets, models, venv, and generated binaries |
| `reports/dataset-study/*.png` | Dataset-study figures (local artefacts; typically gitignored) |
| `docs/Project_Report_v02.md` / `.pdf` | This milestone report |

## 4. Files Modified

| Path | Change |
|------|--------|
| `notebooks/urls/01_dataset_study.ipynb` | Expanded from placeholder to a 40-cell publication-oriented study (v1.1.0), including metadata, RQs, comparison table, visualisations, key findings, and Notebook 02 next steps |

## 5. Technical Implementation

### 5.1 Notebook architecture

The URL dataset study is organised into twenty numbered sections spanning research framing, configuration, modular helpers, dual-corpus loading, overview, comparative profiling, schema analysis, inspection, data-quality assessment, statistics, timestamps, strengths/limitations, observations, preprocessing recommendations, key findings, and next steps.

Helper functions centralise repeated logic for:

- corpus loading (`load_phishtank`, `load_tranco`);
- schema documentation and missingness;
- URL/domain validity heuristics;
- uniqueness and timestamp analysis;
- comparative profiling (`compare_url_corpora`);
- figure generation (missingness, dtypes, duplicates, class composition, length histograms, timelines).

### 5.2 Analytical method

- **Read-only I/O:** source CSVs are loaded into memory; no writes to `datasets/raw/`.
- **Evidence discipline:** quantitative claims are computed from the loaded frames.
- **Phase separation:** preprocessing, feature engineering, and training are explicitly excluded.
- **Path handling:** repository root discovery uses `pathlib` so the notebook runs from the repo root or `notebooks/urls/`.

### 5.3 Dependencies

`requirements.txt` pins pandas, numpy, matplotlib, scikit-learn, Jupyter, and related tooling to support reproducible execution of the URL pipeline notebooks.

## 6. Research Decisions

1. **Dual-corpus design:** PhishTank supplies verified phishing positives with timestamps; Tranco supplies a large benign-domain prior. This pairing matches the binary detection goal while acknowledging representation mismatch (URL vs domain).
2. **No preprocessing in Notebook 01:** preserves an immutable raw baseline for dissertation auditability.
3. **Adaptive-learning criterion:** chronological suitability is judged from PhishTank timestamp span and volume; Tranco is treated as a static prior because it lacks timestamps.
4. **Imbalance treated as design input, not a bug:** extreme raw row imbalance is documented and deferred to sampling strategy in preprocessing.
5. **Governance-first repository:** Cursor rules encode phase separation (Dataset Study → … → Documentation) before modelling work begins.

## 7. Challenges Encountered

1. Tranco ships without a header and stores domains rather than full URLs, complicating direct comparison with PhishTank.
2. Raw class composition is heavily skewed toward Tranco rows, risking naïve merge bias.
3. PhishTank contains duplicate URL strings that could leak across splits if ignored.
4. Large notebook outputs and figure generation required careful modularisation to remain maintainable and executable end-to-end.
5. PDF tooling was not initially present in the environment and had to be introduced for milestone documentation.

## 8. Solutions Implemented

1. Explicit column naming for Tranco (`rank`, `domain`) at load time, with a formal comparative profile table.
2. Documented sampling/alignment requirements for Notebook 02 rather than silently merging corpora.
3. Uniqueness reporting and duplicate visualisations for URL/domain keys.
4. Shared plotting/helpers API and automated notebook execution to validate top-to-bottom reproducibility.
5. ReportLab-based versioned PDF generation under `docs/`, preserving prior progress artefacts.

## 9. Screenshots / Diagrams

Figures generated by Notebook 01 (stored under `reports/dataset-study/`):

- `url_dataset_scale_comparison.png`
- `url_phishtank_missingness.png` / `url_tranco_missingness.png`
- `url_phishtank_dtypes.png` / `url_tranco_dtypes.png`
- `url_duplicate_summary.png`
- `url_implied_class_composition.png`
- `url_string_length_histograms.png`
- `url_phishtank_top_targets.png`
- `url_phishtank_monthly_submissions.png`

## 10. Next Development Tasks

1. Implement `notebooks/urls/02_preprocessing.ipynb`:
   - deduplicate PhishTank URLs;
   - parse/normalise UTC timestamps and categorical flags;
   - validate URL/domain strings;
   - define URL↔domain alignment policy for Tranco;
   - construct a leakage-aware, imbalance-aware modelling table under `datasets/processed/` while keeping `datasets/raw/` immutable;
   - record dataset version hashes.
2. Proceed to URL EDA (`03_eda.ipynb`) only after preprocessing completes.
3. Parallel track: begin email-modality dataset study when email raw corpora are finalised.
4. Continue versioned milestone reports under `docs/` after each completed phase.

## 11. Version History

| Version | Location | Milestone |
|---------|----------|-----------|
| v01 | `progress-report/Project_Progress_Report_v1.pdf` | Initial project progress snapshot |
| **v02** | `docs/Project_Report_v02.pdf` (this document) | URL Dataset Study complete; project scaffolding and dependency pin |

---

*Generated for the Adaptive Phishing Detection Framework final-year research project. Previous reports are retained and not overwritten.*
