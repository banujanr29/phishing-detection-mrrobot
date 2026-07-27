# Language Policy Integration Summary

**Project:** Adaptive Phishing Detection Framework  
**Pipeline stage:** Notebook 02 working preprocessing  
**Execution timestamp (UTC):** 2026-07-27T08:10:38.714602+00:00  
**Language policy version:** email_language_policy_v2

## 1. Purpose

This report documents integration of approved language-evidence policies into Notebook 02.
The working manifest now reflects frozen experiment evidence and source-level documentation
decisions rather than provisional `LANGUAGE_UNKNOWN` review states.

## 2. Frozen evidence consumed

| Evidence artifact | SHA-256 | Rows |
|-------------------|---------|-----:|
| Nazario language manifest | `34c0ff455db4630aa915ed36564cd96021fed3b802d41a9840ce59cc532ac06a` | 1565 |
| PhishFuzzer audit manifest | `68e976356660bcf3eaf7e7657806bb472c1f11f810c5d67442de46dca30913b5` | 111 |

EXP01 policy references:

- Detector: `lingua-language-detector==2.1.1`
- Preprocessing: `exp01_detector_input_v1`
- Policy: `exp01_policy_v1`

## 3. Source-level language policy

| Source | Language policy | Evidence source |
|--------|-----------------|-----------------|
| Nazario | Per-record EXP01 manifest | VALIDATED_LANGUAGE_DETECTOR / MANUAL_REVIEW |
| PhishFuzzer | Explicit `Language` metadata | EXPLICIT_RECORD_METADATA |
| SpamAssassin | Source-level English | SOURCE_LEVEL_DOCUMENTATION |
| CEAS-08 | Source-level English | SOURCE_LEVEL_DOCUMENTATION |
| Ling | Source-level English | SOURCE_LEVEL_DOCUMENTATION |
| Enron ham (`label=0`) | Source-level English | SOURCE_LEVEL_DOCUMENTATION |
| Enron spam (`label=1`) | `und` / not approved | UNKNOWN |
| Nigerian Fraud | Unchanged | UNKNOWN (HOLDOUT_OOD) |
| Phishing validation | Unchanged | UNKNOWN (AUXILIARY_ONLY) |

## 4. Nazario EXP01 integration

| Metric | Count |
|--------|------:|
| Raw Nazario records | 1565 |
| Manifest matched | 1565 |
| Manifest unmatched | 0 |
| ENGLISH | 1451 |
| NON_ENGLISH | 108 |
| UNRESOLVED | 6 |
| Language-eligible Nazario | 1451 |
| Provisionally positive-eligible Nazario | 1437 |

## 5. Language evidence distribution

EXPLICIT_RECORD_METADATA        3295
MANUAL_REVIEW                     45
SOURCE_LEVEL_DOCUMENTATION     63613
UNKNOWN                        19313
VALIDATED_LANGUAGE_DETECTOR     1520

## 6. Provisional positive pools

| Pool | Count |
|------|------:|
| REAL_PHISHING_POOL | 1437 |
| SUPPLEMENTARY_PHISHING_POOL | 56 |
| **Total provisional positives** | **1493** |

Nazario positive-eligible after all Notebook 02 rules: **1437** of 1,451 language-eligible Nazario records.

## 7. Provisional negative pools

| Component | Count |
|-----------|------:|
| Eligible legitimate total | 39255 |
| Eligible spam hard-negative total | 23844 |
| **Total eligible negatives** | **63099** |
| Enron spam blocked | 13950 |

## 8. Class distribution (provisional, unbalanced)

| Metric | Value |
|--------|------:|
| Provisional positives | 1493 |
| Provisional negatives | 63099 |
| Positive:negative ratio | 0.0237 |

No balancing, undersampling, oversampling, or SMOTE was applied.

## 9. REVIEW_REQUIRED audit

| Metric | Count |
|--------|------:|
| Previous REVIEW_REQUIRED | 78601 |
| New REVIEW_REQUIRED | 0 |

Remaining reasons:

- None


## 10. Exclusions

- **CONFIRMED_NON_ENGLISH:** 113 — nazario (107), phishfuzzer_original_seed_v1 (6)
- **ENRON_SPAM_LANGUAGE_NOT_APPROVED:** 13976 — enron_csv (13976)
- **GENERIC_SCAM_OR_FRAUD:** 23 — phishfuzzer_original_seed_v1 (23)
- **GENERIC_SPAM:** 13 — phishfuzzer_original_seed_v1 (13)
- **LANGUAGE_UNRESOLVED:** 6 — nazario (6)
- **LEGITIMATE_OR_ARTIFACT:** 1 — phishfuzzer_original_seed_v1 (1)
- **NAZARIO_DERIVED_NOT_INDEPENDENT:** 1015 — phishfuzzer_original_seed_v1 (1015)
- **NON_CANONICAL_DUPLICATE:** 527 — ceas_08 (190), enron_csv (317), nazario (12), phishfuzzer_original_seed_v1 (1), spamassassin (7)
- **PHISHFUZZER_SPAM_NOT_IN_V1_SCOPE:** 1074 — phishfuzzer_original_seed_v1 (1074)
- **PHISHFUZZER_VALID_NOT_IN_V1_SCOPE:** 1100 — phishfuzzer_original_seed_v1 (1100)
- **SYSTEM_ARTIFACT:** 2 — nazario (2)


## 11. Unresolved methodological blockers

- Final near-duplicate campaign threshold: **NOT_SELECTED**
- Final campaign grouping: **NOT_FROZEN**
- Email Corpus v1: **NOT_FROZEN**
- Positive-data sufficiency experiment: **NOT_RUN**

## 12. Readiness assessment

**Status:** `NOTEBOOK02_READY_FOR_CORPUS_V1_DESIGN`

Approved language policies are integrated; remaining statuses are documented. Corpus v1 design may proceed subject to separate authorization.
