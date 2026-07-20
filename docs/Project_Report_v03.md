# Project Report v03

**Project:** Adaptive Phishing Detection Framework  
**Milestone:** Cumulative URL Pipeline Progress: Dataset Study + Preprocessing + Feature Catalog + Master Dataset  
**Date:** 2026-07-20 (UTC)  
**Branch:** `feature/url-pipeline`  
**Author:** Banujan Ravishankar  

---

## 1. Executive Summary

This report consolidates **all URL-modality research progress to date** for the Adaptive Phishing Detection Framework, intended as a reusable chapter-level artefact for the final dissertation / project report.

Work completed spans four coherent deliverables:

1. **Project governance and scaffolding** — research methodology rules, coding/ML standards, repository layout, pinned dependencies, and `.gitignore` policies that keep raw/processed data out of version control while preserving reproducibility artefacts.
2. **Notebook 01 — Dataset Study** — a read-only, evidence-based characterisation of PhishTank (verified phishing URLs) and Tranco (benign domain prior), establishing quality findings, temporal suitability for adaptive learning, and an explicit preprocessing agenda.
3. **Notebook 02 — Data Preprocessing** — an auditable cleaning, schema-standardisation, merge, validation, and export pipeline that produces the **master URL dataset** (`url_master_v1.0.0`, 1,064,586 rows × 9 columns).
4. **Research design documents** — a Feature Catalog (design only; no extraction) and a Master Dataset specification for downstream citation.

A critical methodological revision was applied after the first preprocessing export: **Tranco domains are stored without synthetic `http://` / `https://` schemes**, so that fabricated protocol information cannot bias later HTTPS-related features. PhishTank URLs remain unchanged. Temporary scheme injection is allowed only inside parser helpers and is never written back to disk.

**Current master snapshot:** version `url_master_v1.0.0`; SHA-256 `8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e`; generated 2026-07-20 09:30:43 UTC; phishing=65,210, benign=999,376; class ratio ≈ 15.326 : 1 (benign:phishing).

**Phase status:** Dataset Study and Data Preprocessing for the URL modality are complete. EDA, feature extraction, feature selection, and model training have **not** begun.

---

## 2. Objectives Completed

### 2.1 Project foundations

1. Encode phase separation (Dataset Study → Preprocessing → EDA → Feature Engineering → … → Documentation) in Cursor rules.
2. Pin a reproducible scientific Python stack in `requirements.txt`.
3. Establish clean directory layout (`datasets/`, `notebooks/`, `docs/`, `reports/`, `models/`, …).
4. Exclude large/sensitive artefacts via `.gitignore` while keeping notebook and documentation history.

### 2.2 Dataset Study (Notebook 01)

1. Deliver a dissertation-suitable URL dataset study notebook with research metadata, objectives, and research questions.
2. Profile PhishTank and Tranco with modular helpers and computed statistics only.
3. Assess completeness, duplicates, validity heuristics, and PhishTank temporal coverage for adaptive learning.
4. Publish comparative tables, key findings, preprocessing recommendations, and figures under `reports/dataset-study/`.

### 2.3 Preprocessing (Notebook 02)

1. Clean PhishTank and Tranco **independently** under documented policies.
2. Standardise to a common nine-column master schema without inventing Tranco protocols.
3. Merge, validate (duplicates, labels, identifier validity, schema), and export the master CSV with SHA-256.
4. Persist preprocessing statistics, decision log, and validation figures under `reports/preprocessing/`.
5. Document Protocol Handling and regenerate the master after the no-synthetic-scheme revision.

### 2.4 Research documentation

1. Author `docs/research/feature_catalog.md` (candidate/approved/rejected feature design inventory).
2. Author `docs/research/master_dataset.md` (dataset identity, schema, limitations, downstream use).
3. Produce versioned milestone reports under `docs/` without overwriting prior versions.

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `requirements.txt` | Pinned scientific / Jupyter stack |
| `.cursor/rules/*.mdc`, `.cursor/rules/project.md` | Research methodology, coding, ML, git standards |
| `.gitignore` | Exclude datasets, models, venv, secrets |
| `notebooks/urls/01_dataset_study.ipynb` | URL Dataset Study (complete) |
| `notebooks/urls/02_preprocessing.ipynb` | URL Preprocessing (complete; protocol-preserving) |
| `notebooks/urls/03_eda.ipynb` … `05_model_training.ipynb` | Sequential placeholders |
| `notebooks/emails/01_…05_*.ipynb` | Email-modality placeholders |
| `docs/research/feature_catalog.md` | Feature design catalog (no extraction) |
| `docs/research/master_dataset.md` | Master dataset identity record |
| `datasets/processed/urls/url_dataset_processed.csv` | Master URL table (local; gitignored) |
| `reports/dataset-study/*.png` | Dataset-study figures |
| `reports/preprocessing/*.png|json|csv` | Preprocessing figures and statistics |
| `docs/Project_Report_v02.md` / `.pdf` | Prior milestone report (retained) |
| `docs/Project_Report_v03.md` / `.pdf` | This cumulative report |
| `scripts/generate_project_report_v02.py` | v02 PDF generator (retained) |
| `scripts/generate_project_report_v03.py` | v03 PDF generator |
| Various `*/.gitkeep` | Track empty research directories |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `notebooks/urls/01_dataset_study.ipynb` | Expanded to publication-oriented Dataset Study (v1.1.0) |
| `notebooks/urls/02_preprocessing.ipynb` | Implemented full preprocessing pipeline; revised Tranco protocol handling to preserve bare domains |
| `docs/research/master_dataset.md` | Refresh to match protocol-preserving master export (`url_master_v1.0.0`) |
| `datasets/processed/urls/url_dataset_processed.csv` | Regenerated after protocol revision |
| `reports/preprocessing/*` | Regenerated statistics, decisions, and figures |

---

## 5. Technical Implementation

### 5.1 Research pipeline architecture

```text
datasets/raw/urls/phishtank.csv  ──►  01_dataset_study (read-only)
datasets/raw/urls/tranco.csv     ──►         │
                                             ▼
                                      02_preprocessing
                                             │
                                             ▼
                    datasets/processed/urls/url_dataset_processed.csv
                                             │
                    docs/research/feature_catalog.md (design only)
                    docs/research/master_dataset.md (identity)
                                             │
                                             ▼
                                      03_eda (next)
                                      04_feature_engineering
                                      05_model_training
```

Phase separation is enforced: no feature extraction or training occurs before EDA and catalog approval.

### 5.2 Notebook 01 — Dataset Study method

- **Read-only I/O** on raw CSVs; no writes under `datasets/raw/`.
- Modular helpers for loading, schema, missingness, uniqueness, timestamps, comparison, and plotting.
- Evidence discipline: quantitative claims computed from loaded frames.
- Adaptive-learning suitability assessed from PhishTank chronological span and volume; Tranco treated as a static benign prior.

### 5.3 Notebook 02 — Preprocessing pipeline

Independent cleaning policies:

| Corpus | Key actions |
|--------|-------------|
| PhishTank | Drop missing/invalid URLs; parse UTC timestamps; deduplicate URLs (keep most recent verification); drop `phish_id` / `phish_detail_url`; keep adaptive metadata; `label=1`, `source=PhishTank` |
| Tranco | Drop missing/invalid domains; lowercase/strip; deduplicate by domain (keep lowest rank); keep `domain`/`rank`; `label=0`, `source=Tranco`; timestamps = `NaT` |

**Master schema (order preserved):**  
`url`, `label`, `source`, `submission_time`, `verification_time`, `target`, `verified`, `online`, `rank`

**Protocol Handling (revision):** Tranco domains are stored **as bare domains** in `url` (e.g. `google.com`). No synthetic scheme is prepended. Helper `ensure_scheme_for_parsing()` may temporarily add a scheme for parsers such as `urlparse` but must not mutate the stored dataset. Validation accepts either a valid HTTP(S) URL (PhishTank) or a valid domain (Tranco) via `is_valid_master_url_field()`.

**Merge policy:** exact identifier collisions across sources prefer PhishTank (verified phishing evidence). After the protocol revision, this build recorded **0** such collisions.

**Export & audit:** CSV written to `datasets/processed/urls/url_dataset_processed.csv` with SHA-256, plus JSON/CSV statistics and a decision log (D01–D12).

### 5.4 Quantitative cleaning outcomes (current build)

| Metric | Value |
|--------|------:|
| PhishTank input → output | 65,213 → 65,210 (3 duplicate URLs removed) |
| Tranco input → output | 1,000,000 → 999,376 (624 invalid domains removed) |
| Master rows × columns | 1,064,586 × 9 |
| Label 1 (phishing) | 65,210 |
| Label 0 (benign) | 999,376 |
| Benign:phishing ratio | ≈ 15.326 : 1 |
| Validation | Passed (0 duplicate identifiers, 0 missing labels, 0 invalid identifiers) |
| Master SHA-256 | `8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e` |

### 5.5 Feature Catalog (design only)

`docs/research/feature_catalog.md` classifies candidate handcrafted features into Lexical, Domain, Path, Keyword, Statistical, Host/Content (external), and Metadata categories. Each entry records name, category, description, motivation, source (`UCI Inspired` / `Literature` / `Proposed`), and status (`Candidate` / `Approved` / `Rejected`).

Initial inventory: **40 Candidate**, **0 Approved**, **9 Rejected** (external/host/content features requiring live network or HTML inspection — deferred for offline reproducibility). UCI is inspiration only; it is **not** used as training data.

### 5.6 Algorithms and helpers (implementation detail)

- URL validity: `urllib.parse.urlparse` requiring `http`/`https` + non-empty host (PhishTank).
- Domain validity: ASCII DNS label regex (Tranco).
- Deduplication: stable mergesort ordering; PhishTank keeps latest `verification_time`; Tranco keeps lowest `rank`.
- Timestamp parsing: `pandas.to_datetime(..., utc=True, errors="coerce")`.
- Flag normalisation: yes/no → nullable boolean.
- Integrity: SHA-256 digests of raw and processed files for dissertation audit trails.
- Logging preferred over informal printing throughout notebooks.

---

## 6. Research Decisions

1. **Dual-corpus supervision:** PhishTank = phishing positives with timestamps; Tranco = large benign-domain prior.
2. **Immutable raw archive:** all mutations occur only in processed outputs.
3. **Independent cleaning before merge:** avoids obscuring source-specific failure modes.
4. **No synthetic Tranco protocol:** preserves source fidelity; HTTPS/HTTP is not a reliable cross-source predictive signal.
5. **UCI excluded from training:** used only to inspire handcrafted feature ideas.
6. **Metadata retention for adaptive learning:** keep timestamps, verification flags, brand targets, and Tranco rank even when currently homogeneous or sparse.
7. **No balancing in preprocessing:** extreme imbalance is archived honestly; sampling belongs to EDA/modelling design.
8. **Feature design before extraction:** catalog statuses must be reviewed before Notebook 04 implements features.
9. **Collision policy:** prefer PhishTank on exact identifier collisions so verified phishing is never labelled benign.
10. **Versioned documentation:** milestone reports accumulate; prior PDFs are never overwritten.

---

## 7. Challenges Encountered

1. Tranco provides domains without headers or timestamps, while PhishTank provides full URLs with chronology — representation mismatch.
2. Extreme raw/processed class imbalance (~15:1) risks naïve modelling bias.
3. PhishTank duplicate URLs threaten leakage across chronological or random splits.
4. First preprocessing draft invented `http://{domain}/` for schema uniformity, risking **protocol feature bias**.
5. Exact cross-source collisions under the synthetic-scheme design required a prefer-PhishTank resolution rule.
6. Master CSV round-trips may coerce dtypes (timestamps as strings; nullable rank as float) — downstream notebooks must re-parse types.
7. Large corpora (~1M Tranco rows) require efficient pandas pipelines and long notebook execution timeouts.
8. Keeping dissertation documentation synchronised with evolving preprocessing decisions (catalog + master identity + milestone PDFs).

---

## 8. Solutions Implemented

1. Explicit Tranco load schema (`rank`, `domain`) and formal comparative profiling in Notebook 01.
2. Documented imbalance as an experimental-design input rather than silently downsampling in preprocessing.
3. URL deduplication with most-recent-verification retention; uniqueness validation on the master table.
4. Protocol Handling revision: store bare Tranco domains; add `ensure_scheme_for_parsing` for ephemeral parser use only; regenerate master CSV and audit hashes.
5. Prefer-PhishTank collision resolution with logged counts (0 collisions after protocol revision).
6. Master Dataset specification documenting dtype reload caveats and intended downstream use.
7. Modular helpers, logging, pathlib configuration, automated `nbconvert` execution for reproducibility.
8. Versioned ReportLab PDF + Markdown reports under `docs/` (v02 retained; v03 cumulative).

---

## 9. Screenshots / Diagrams

### Dataset Study (`reports/dataset-study/`)

- `url_dataset_scale_comparison.png`
- `url_implied_class_composition.png`
- `url_duplicate_summary.png`
- `url_phishtank_monthly_submissions.png`
- `url_phishtank_missingness.png` / `url_tranco_missingness.png`
- `url_phishtank_dtypes.png` / `url_tranco_dtypes.png`
- `url_string_length_histograms.png`
- `url_phishtank_top_targets.png`

### Preprocessing (`reports/preprocessing/`)

- `url_preprocessing_funnel.png`
- `url_master_label_composition.png`

Selected figures are embedded in the PDF edition of this report.

---

## 10. Next Development Tasks

1. **Refresh citation docs if needed** — ensure any external drafts cite `url_master_v1.0.0` and SHA-256 `8455bf5fc4fc37f2…`.
2. **Review Feature Catalog** — promote a minimal Approved subset (prefer offline lexical/path/keyword features); keep Rejected host/content features deferred.
3. **Implement `notebooks/urls/03_eda.ipynb`** on `url_dataset_processed.csv`:
   - class imbalance characterisation;
   - lexical contrasts by source/label;
   - PhishTank temporal structure;
   - implications of bare-domain benign rows for scheme-based analyses.
4. **Design sampling / leakage controls** for modelling (stratification, chronological splits, benign pairing rules for adaptive learning).
5. **Feature engineering (`04_feature_engineering.ipynb`)** — extract only Approved catalog features; use `ensure_scheme_for_parsing` where parsers require a scheme; never invent stored protocols.
6. **Baseline modelling (`05_model_training.ipynb`)** only after feature analysis and selection.
7. **Email modality** — begin `notebooks/emails/01_dataset_study.ipynb` when email corpora are ready.
8. Continue versioned milestone reports after each completed phase.

---

## 11. Version History

| Version | Location | Milestone |
|---------|----------|-----------|
| v01 | `progress-report/Project_Progress_Report_v1.pdf` | Initial project progress snapshot |
| v02 | `docs/Project_Report_v02.pdf` | URL Dataset Study complete; scaffolding & dependencies |
| **v03** | `docs/Project_Report_v03.pdf` (this document) | Cumulative: Dataset Study + Preprocessing (protocol-preserving) + Feature Catalog + Master Dataset |

---

*Generated for the Adaptive Phishing Detection Framework final-year research project. Previous reports are retained and not overwritten. This document is suitable for inclusion or adaptation in the final dissertation methodology / progress chapters.*
