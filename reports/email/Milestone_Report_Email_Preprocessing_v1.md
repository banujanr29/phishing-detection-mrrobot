# Email Pipeline Milestone Report v1

**Project:** Adaptive Phishing Detection Framework  
**Milestone:** Email modality — Dataset Study (NB01), PhishFuzzer forensic audit, Preprocessing (NB02)  
**Date (UTC):** 2026-07-25  
**Author:** Banujan Ravishankar  
**Status:** WAITING_FOR HUMAN REVIEW

---

## 1. Executive Summary

This milestone establishes the **email modality** as a parallel research pipeline, independent of the completed URL adaptive-learning arc (Experiments A–G, Notebook 14). Work spans three controlled phases:

1. **Notebook 01** — Read-only inventory of eight canonical email sources (87,786 rows total), native label semantics, field availability, and Nazario ↔ PhishFuzzer overlap measurement.
2. **PhishFuzzer forensic audit** — Manual semantic review of 111 non-Nazario `Type=Phishing` rows; decisions frozen in `email_phishfuzzer_audit_manifest_v1.csv` (SHA-256 verified, 111/111 content-hash matches).
3. **Notebook 02** — Leakage-safe corpus construction: canonical record manifest, duplicate analysis, near-duplicate candidate generation, and human-review artefacts. **Stops before** campaign threshold selection and **does not freeze** Email Corpus Candidate v1.

### Headline outcomes

| Metric | Value |
|--------|------:|
| Canonical working records | 87,786 |
| PhishFuzzer audit manifest hash matches | 111/111 |
| Supplementary phishing pool (ELIGIBLE, English CLEAR) | 56 |
| Records REVIEW_REQUIRED (language unknown) | 78,601 |
| Within-source near-dup candidate pairs | 34,575 |
| Cross-source near-dup review pairs | 3,251 |
| Human review sample pairs | 56 |

---

## 2. Objectives Completed

1. Inventory and SHA-256 fingerprint all eight full-analysis email sources (Notebook 01).
2. Measure PhishFuzzer Nazario attribution (`conservative_normalize(Source).startswith('nazario')`).
3. Complete forensic audit of 111 non-Nazario PhishFuzzer phishing rows with frozen manifest.
4. Implement Notebook 02 preprocessing pipeline with deterministic fail-fast validation.
5. Construct canonical working manifest with provenance, semantics, quality flags, and duplicate metadata.
6. Generate near-duplicate candidates and stratified human-review sample (seed=42).
7. Produce source-shortcut and balance diagnostics without class balancing or train/test splits.

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `notebooks/emails/01_dataset_study.ipynb` | Dataset study (frozen) |
| `notebooks/emails/02_preprocessing.ipynb` | Preprocessing pipeline (executed) |
| `scripts/build_email_notebook_01_dataset_study.py` | NB01 builder |
| `scripts/build_email_notebook_02_preprocessing.py` | NB02 builder |
| `src/email_pipeline/preprocessing.py` | Email-only preprocessing logic |
| `datasets/processed/emails/email_phishfuzzer_audit_manifest_v1.csv` | Frozen PhishFuzzer audit |
| `datasets/processed/emails/email_record_manifest_v1_working.csv` | Working record manifest |
| `datasets/processed/emails/email_duplicate_groups_v1_working.csv` | Duplicate relationships |
| `datasets/processed/emails/email_cross_source_review_v1.csv` | Cross-source review cases |
| `datasets/processed/emails/email_near_duplicate_review_sample_v1.csv` | Human threshold-validation sample |
| `reports/email_dataset_study/*` | NB01 analytical reports |
| `reports/email_preprocessing/*` | NB02 summary reports |
| `reports/email/Milestone_Report_Email_Preprocessing_v1.md` | This milestone report |
| `reports/email/figures/*.png` | Milestone figures |
| `docs/Project_Report_v18.md` / `.pdf` | Versioned project report |
| `docs/report-figures/email/*.png` | Dissertation-ready figures |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| *(none in URL pipeline)* | URL notebooks, models, FE, DDAP, and adaptive-learning code **untouched** |

Raw files under `datasets/raw/emails/` remain **immutable**.

---

## 5. Technical Implementation

### 5.1 Pipeline order (Notebook 02)

Raw verification → audit manifest validation → canonical records → semantic mapping → quality flags → language evidence → exact/normalized duplicates → cross-source conflict quarantine → safe canonicalization → near-duplicate candidates → diagnostics → **STOP**.

### 5.2 Canonical record schema

Each record preserves original text and carries: `email_id`, `source_dataset`, `semantic_class`, `candidate_binary_label`, `provenance_type`, `language` + evidence source, `quality_flags` (JSON array), content hashes, duplicate group IDs, and disposition fields.

### 5.3 Duplicate normalization (`email_dup_norm_v1`)

NFKC → casefold → CRLF normalize → collapse whitespace → strip. Applied only for duplicate analysis; original text unchanged.

### 5.4 Near-duplicate candidate generation (`email_near_dup_candidates_v1`)

- 5-word shingle sets on normalized subject+body
- Rare-shingle inverted index (document frequency ≤ 8)
- Jaccard similarity; candidate floor **0.30** (not final campaign threshold)
- Cross-source fuzzy matches: **REVIEW ONLY** (`CROSS_SOURCE_NEAR_DUP_REVIEW`)
- No additional dependencies beyond pandas/numpy/matplotlib

### 5.5 PhishFuzzer audit manifest

| Category | Count |
|----------|------:|
| CLEAR_PHISHING | 63 |
| LIKELY_PHISHING | 11 |
| GENERIC_SCAM_OR_FRAUD | 23 |
| GENERIC_SPAM | 13 |
| LEGITIMATE_OR_ARTIFACT | 1 |

File SHA-256: `68e976356660bcf3eaf7e7657806bb472c1f11f810c5d67442de46dca30913b5`

---

## 6. Research Decisions

1. **Evidence-based provenance** — No blanket `real_world` labels; Nazario-derived PhishFuzzer rows marked `derived_from_source` and excluded as non-independent.
2. **Conservative language policy** — No language-detection package; PhishFuzzer uses explicit `Language` metadata; other sources default to `und` + `REVIEW_REQUIRED`.
3. **Cross-source semantic conflicts** — Mandatory quarantine for incompatible semantics; zero normalized-hash conflicts observed in current corpus.
4. **No balancing** — Natural eligible counts reported; no undersampling, SMOTE, or synthetic duplication.
5. **Human-review gate** — Campaign threshold and Candidate v1 freeze deferred until near-duplicate sample is labelled.

---

## 7. Challenges Encountered

1. **Near-duplicate scalability** — Initial MinHash block all-pairs approach hung on 87k records (CEAS-08).
2. **Memory pressure** — Early `iterrows()` on large CSVs triggered allocation failures on Windows.
3. **Language uncertainty at scale** — 84,491 records lack defensible English evidence under current project documentation.
4. **Stdlib naming conflict** — Initial `src/email/` package collided with Python's built-in `email` module.

---

## 8. Solutions Implemented

1. Replaced blocking with **rare-shingle inverted index** + pair cap; runtime ~173s end-to-end.
2. Switched record construction to **`to_dict('records')`** iteration.
3. Documented language gap as explicit **REVIEW_REQUIRED** rather than heuristic guessing.
4. Renamed package to **`src/email_pipeline/`**.

---

## 9. Figures

Figures stored in `reports/email/figures/` and `docs/report-figures/email/`:

- `email_balance_diagnostics.png`
- `email_disposition_summary.png`
- `email_language_und_by_source.png`
- `email_near_dup_similarity.png`
- `email_phishfuzzer_audit_categories.png`
- `email_pipeline_flow.png`
- `email_provisional_pools.png`
- `email_record_counts_by_source.png`

---

## 10. Next Development Tasks

1. **Human review:** Label `email_near_duplicate_review_sample_v1.csv` (`human_review_label` column).
2. **Select campaign threshold** from empirical similarity distributions.
3. **Resolve language policy** for English-negative corpora (source documentation or approved detector).
4. **Approve/reject** Nazario artifact rule (`nazario_artifact_v1_dont_delete_folder`, 2 matches).
5. **Freeze Email Corpus Candidate v1** after above decisions (Notebook 03 scope).
6. Feature engineering and baseline model development (subsequent notebooks).

---

## 11. Version History

| Report | Scope |
|--------|-------|
| NB01 + audit | Dataset study + PhishFuzzer forensic audit manifest v1 |
| NB02 | Preprocessing working artefacts + human-review stop |
| `Milestone_Report_Email_Preprocessing_v1` | This document |
| `Project_Report_v18` | Versioned PDF milestone (email modality) |

---

## 12. Stop Condition (Notebook 02)

```
DETERMINISTIC PREPROCESSING STAGES: COMPLETE
NEAR-DUPLICATE CANDIDATES: GENERATED
HUMAN REVIEW SAMPLE: GENERATED
FINAL CAMPAIGN THRESHOLD: NOT_SELECTED
FINAL CAMPAIGN GROUPING: NOT_FROZEN
EMAIL CORPUS CANDIDATE V1: NOT_FROZEN
STATUS: WAITING_FOR HUMAN REVIEW
```
