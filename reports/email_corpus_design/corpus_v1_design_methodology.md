# Email Corpus v1 — Design Methodology

**Design version:** `corpus_v1_design_v1`  
**Status:** Read-only composition audit — **Corpus v1 NOT frozen**

## Definition of Email Corpus v1

Email Corpus v1 is the frozen, provenance-preserving set of canonical English records approved for supervised baseline phishing-vs-non-phishing research after preprocessing, language validation, artifact handling, duplicate canonicalization, and leakage-group assignment. Corpus membership defines the defensible eligible research universe; it does not define train/validation/test partitions, class-balanced training subsets, or model feature sets.

## Corpus membership vs training subset

| Concept | Meaning |
|---------|---------|
| **Corpus v1 membership** | Defensible eligible research universe after Notebook 02 preprocessing |
| **Training subset / class-ratio policy** | Decided in later experiments (positive sufficiency, negative/class-ratio baseline) |

Corpus v1 is **not** a balanced training set, SMOTE dataset, or train/validation/test split.

## Binary target semantics

| binary_label | Source |
|--------------|--------|
| `PHISHING` | REAL_PHISHING_POOL + SUPPLEMENTARY_PHISHING_POOL |
| `NON_PHISHING` | Eligible English negatives from approved sources (HAM and SPAM both NON_PHISHING) |

## Input working manifest

| Field | Value |
|-------|------:|
| Path | `datasets/processed/emails/email_record_manifest_v1_working.csv` |
| SHA-256 | `8427ad3425cf7b9836e61beab32c982f1f1a7af22b901ba971cc66f87d4aff5a` |
| Rows | 87786 |

## Candidate composition (natural, not balanced)

| Class | Count |
|-------|------:|
| Positive (PHISHING) | 1493 |
| Negative (NON_PHISHING) | 63099 |
| **Total candidates** | **64592** |
| Natural P:N ratio | 1 : 42.26 |

### Positive breakdown

- REAL_PHISHING_POOL: 1437
- SUPPLEMENTARY_PHISHING_POOL: 56

### Negative breakdown

- HAM: 39255
- SPAM: 23844

## HAM/SPAM semantic-conflict assessment

- Conflict pairs documented: 6
- Unique affected records: 8
- EXP03 relabelling authorised: **No**
- Recommendation: **KEEP_IN_BINARY_CORPUS_SUBTYPE_CONFLICT_DIAGNOSTIC_ONLY**

## Leakage-group partition rule (future Notebook 04)

All members of a `leakage_group_id` must remain in the **same** train/validation/test partition.

## Readiness

**CORPUS_V1_DESIGN_READY_FOR_REVIEW**

- No blockers identified

## Explicit exclusions from this task

- No Corpus v1 freeze
- No train/validation/test splits
- No undersampling, oversampling, or SMOTE
- No feature engineering or model training
