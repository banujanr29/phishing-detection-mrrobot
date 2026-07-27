# Email Pipeline Milestone Report v2

**Project:** Adaptive Phishing Detection Framework  
**Milestone:** EXP01 Nazario language validation, Notebook 02 language policy integration, EXP02 campaign grouping pair annotation  
**Date (UTC):** 2026-07-26  
**Author:** Banujan Ravishankar  
**Status:** PAIR_REVIEW_COMPLETE_THRESHOLD_PENDING

---

## 1. Executive Summary

Since **Project Report v18** (Notebook 01 dataset study, PhishFuzzer audit, initial Notebook 02 preprocessing), the email modality advanced through four controlled stages without modifying the URL pipeline or freezing Email Corpus v1:

1. **EXP_EMAIL_01** — Validated Lingua 2.1.1 on 1,565 Nazario records; quality-control review of flagged cases; frozen language manifest.
2. **Notebook 02 language policy v2** — Integrated frozen EXP01 manifest and source-level English policies; reduced `REVIEW_REQUIRED` from 78,601 to **1** (system-artifact record only).
3. **EXP_EMAIL_02 (phase 1)** — Generated 600 near-duplicate candidate pairs among 1,493 provisional positives; froze stratified 142-pair review sample (seed=42).
4. **EXP_EMAIL_02 (annotation)** — Applied content-based reference labels to all 142 pairs; **no campaign threshold selected**.

### Headline outcomes

| Metric | Value |
|--------|------:|
| Nazario language manifest (frozen) | 1,565 rows |
| Nazario ENGLISH / NON_ENGLISH / UNRESOLVED | 1451 / 108 / 6 |
| REVIEW_REQUIRED (before → after policy v2) | 78,601 → 1 |
| Provisional positives (real + supplementary) | 1,493 |
| Eligible negatives (legitimate + spam hard-negative) | 63,099 |
| Provisional P:N ratio | 0.0237 |
| EXP02 candidate pairs (Jaccard ≥ 0.30) | 600 |
| Annotated reference pairs | 142 |
| SAME_TEMPLATE_STRONG / RELATED / AMBIGUOUS | 114 / 21 / 7 |

---

## 2. Objectives Completed

1. Validate and freeze Nazario language evidence (EXP01: detector validation, QC review, pending-case resolution, manifest freeze).
2. Integrate `email_language_policy_v2` into Notebook 02 without altering raw data or PhishFuzzer audit manifest.
3. Regenerate working manifest with updated language evidence and pool accounting.
4. Run EXP02 candidate generation on provisional positive population only.
5. Freeze stratified 142-pair review sample for independent reference annotation.
6. Annotate all 142 pairs with content-based template-relationship labels (Jaccard retained but not used as ground truth).
7. Document system-artifact review for `nazario:000069` (recommendation: EXCLUDE_SYSTEM_ARTIFACT).

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `src/email_pipeline/experiments/exp01_nazario_language.py` | EXP01 detector validation |
| `src/email_pipeline/experiments/exp01_nazario_review.py` | EXP01 QC review stage |
| `src/email_pipeline/experiments/exp01_nazario_finalize.py` | EXP01 manifest freeze |
| `src/email_pipeline/experiments/exp02_campaign_grouping.py` | EXP02 candidate generation + sampling |
| `src/email_pipeline/experiments/exp02_pair_annotation.py` | EXP02 reference annotation stage |
| `notebooks/emails/experiments/exp01_nazario_language_validation.ipynb` | EXP01 notebook |
| `notebooks/emails/experiments/exp02_campaign_grouping_validation.ipynb` | EXP02 notebook |
| `scripts/build_email_notebook_exp01_nazario_language.py` | EXP01 notebook builder |
| `scripts/build_email_notebook_exp02_campaign_grouping.py` | EXP02 notebook builder |
| `reports/email_preprocessing/experiments/exp01_nazario_language/*` | EXP01 artefacts |
| `reports/email_preprocessing/experiments/exp02_campaign_grouping/*` | EXP02 artefacts |
| `reports/email_preprocessing/language_policy_integration_summary.md` | NB02 integration report |
| `reports/email/Milestone_Report_Email_Language_and_EXP02_v2.md` | This milestone report |
| `docs/Project_Report_v19.md` / `.pdf` | Versioned project report |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `src/email_pipeline/preprocessing.py` | `email_language_policy_v2`, EXP01 manifest join, pool accounting |
| `notebooks/emails/02_preprocessing.ipynb` | Re-executed after language integration |
| `datasets/processed/emails/email_record_manifest_v1_working.csv` | Regenerated (SHA-256: `dbe88fbca66c21dcfdde7c7b2140223278d9fe5da15ca43a6571b51eedc2403a`) |
| `reports/email_preprocessing/preprocessing_working_summary.json` | Updated pool counts and stop condition |
| `reports/email_preprocessing/experiments/exp02_campaign_grouping/experiment_summary.json` | Annotation stage metadata |
| `reports/email_preprocessing/experiments/exp02_campaign_grouping/methodology.md` | Annotation criteria section |

**Untouched:** URL pipeline, raw email files, PhishFuzzer audit manifest, EXP01 frozen manifest content, Notebook 01.

---

## 5. Technical Implementation

### 5.1 EXP_EMAIL_01 — Nazario language validation

- **Detector:** Lingua 2.1.1 (`lingua-language-detector`)
- **Input preprocessing:** `exp01_detector_input_v1` (RFC2047 decode, conservative normalization)
- **Policy:** `exp01_policy_v1` — English if confidence ≥ 0.70
- **Stages:** input verification → dependency gate → detector run → confidence policy analysis → QC review (105 flagged) → pending resolution (29 cases) → manifest freeze
- **Frozen manifest:** `nazario_language_manifest_v1.csv` (SHA-256: `34c0ff455db4630aa915ed36564cd96021fed3b802d41a9840ce59cc532ac06a`)

### 5.2 Notebook 02 language policy integration

| Source | Policy |
|--------|--------|
| Nazario | Per-record EXP01 frozen manifest |
| PhishFuzzer | Explicit `Language` metadata |
| SpamAssassin, CEAS-08, Ling, Enron ham | Source-level English (documented) |
| Enron spam | Blocked (`ENRON_SPAM_LANGUAGE_NOT_APPROVED`) |

Working manifest SHA-256: `dbe88fbca66c21dcfdde7c7b2140223278d9fe5da15ca43a6571b51eedc2403a`

### 5.3 EXP_EMAIL_02 — Campaign grouping validation

**Phase 1 — Candidate generation (positive universe n = 1,493):**

- Same near-duplicate method as Notebook 02 (`email_near_dup_candidates_v1`)
- 600 candidate pairs at Jaccard ≥ 0.30; median 0.625; max 1.0
- Stratified 142-pair frozen sample (`pair_review_sample.csv`, seed=42)

**Phase 2 — Reference annotation (`exp02_pair_annotation_v1`):**

| Label | Count |
|-------|------:|
| SAME_TEMPLATE_STRONG | 114 |
| RELATED_TEMPLATE | 21 |
| NOT_RELATED | 0 |
| AMBIGUOUS | 7 |

- Full subject/body loaded from working manifest
- Jaccard score preserved for blind threshold evaluation only
- Annotated artefact SHA-256: `c5b607e295dd0487776c7ddc1bb042802e110c4cd22b4cf7aae853d7e89b9af2`

---

## 6. Research Decisions

1. **Separate experiment from production** — EXP01/EXP02 live under `reports/email_preprocessing/experiments/`; production Notebook 02 logic updated only after EXP01 freeze authorization.
2. **Conservative language resolution** — No heuristic English assignment; 6 Nazario records remain UNRESOLVED and are excluded.
3. **Threshold-blind annotation** — Reference labels derived from content structure; prevents circular threshold validation.
4. **LEAKAGE_GROUP terminology** — Proposed for validated template groups; no real-world campaign attribution claimed.
5. **System artifact deferred** — `nazario:000069` flagged; integration deferred to post-threshold stage.

---

## 7. Challenges Encountered

1. **Scale of language uncertainty** — 78,601 records lacked defensible English evidence under v18 policy.
2. **RFC2047-encoded subjects** — 136 Nazario subjects required deterministic decoding before detection.
3. **Circular validation risk** — Stratified Jaccard bands required content-blind annotation discipline for EXP02.
4. **Short-template pairs** — Repeated password-expiry blocks showed low Jaccard despite identical template skeleton.
5. **Prior label detection bug** — NaN handling in prior-review inspection falsely reported threshold validation.

---

## 8. Solutions Implemented

1. Frozen EXP01 manifest + source-level policies reduced REVIEW_REQUIRED to a single system-artifact record.
2. Deterministic RFC2047 decoding under `exp01_detector_input_v1`; QC sample validated decoding quality.
3. Annotation module uses structural/content features (shared phrases, opening similarity) independent of Jaccard threshold.
4. Added same-subject + high opening-similarity rule for short repeated-block templates.
5. Fixed `inspect_prior_review_labels()` NaN handling in EXP02 module.

---

## 9. Figures

New figures in `reports/email/figures/` and `docs/report-figures/email/`:

- `email_milestone_timeline_v19.png`
- `email_exp01_language_decisions.png`
- `email_review_required_reduction.png`
- `email_provisional_pools_v2.png`
- `email_exp02_similarity_distribution.png`
- `email_exp02_annotation_labels.png`
- `email_exp02_annotation_by_band.png`
- `email_exp02_annotation_workflow.png`

Prior v18 figures retained unchanged.

---

## 10. Next Development Tasks

1. **Quantitative threshold validation** — Evaluate candidate Jaccard thresholds against 142 reference annotations.
2. **False-merge / false-split analysis** — Especially lower-control SAME_TEMPLATE_STRONG pairs (29 pairs with Jaccard < 0.70).
3. **Transitive chaining review** — Connected-component risk under candidate thresholds.
4. **System artifact resolution** — Apply `EXCLUDE_SYSTEM_ARTIFACT` for `nazario:000069`.
5. **Leakage-group construction** — Only if threshold empirically supported.
6. **Email Corpus v1 freeze** — Separate authorization after grouping validation.
7. **Feature engineering and baseline training** — Subsequent notebooks only.

---

## 11. Version History

| Report | Scope |
|--------|-------|
| `Project_Report_v18` | NB01, PhishFuzzer audit, initial NB02 preprocessing |
| `Milestone_Report_Email_Preprocessing_v1` | v18 email milestone (preserved) |
| `Milestone_Report_Email_Language_and_EXP02_v2` | This document |
| `Project_Report_v19` | Versioned PDF milestone |

---

## 12. Stop Condition

```
EXP01_STATUS: COMPLETE
NAZARIO_LANGUAGE_POLICY: READY_FOR_INTEGRATION (integrated)
NOTEBOOK02_STATUS: LANGUAGE_POLICY_INTEGRATED
EXP02_STATUS: PAIR_REVIEW_COMPLETE_THRESHOLD_PENDING
FINAL_CAMPAIGN_THRESHOLD: NOT_SELECTED
LEAKAGE_GROUPS: NOT_CONSTRUCTED
EMAIL CORPUS V1: NOT_FROZEN
```
