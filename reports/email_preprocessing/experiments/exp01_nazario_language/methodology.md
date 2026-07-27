# EXP_EMAIL_01 — Nazario Language Validation Methodology

## Research question

Can a validated, reproducible **per-record language identification** procedure
reliably distinguish English from confirmed non-English Nazario records well enough
to support English Corpus v1 eligibility decisions?

This experiment produces **evidence only**. It does **not** mutate Notebook 02,
manifests, or eligibility.

## Detector

- **Package:** `lingua-language-detector`
- **Pinned version:** `2.1.1`
- **Installed version:** `2.1.1`
- **Configuration:** `{
  "builder": "LanguageDetectorBuilder.from_all_languages()",
  "languages_enabled": "all supported Lingua languages",
  "languages_restricted": false,
  "low_accuracy_mode": false,
  "minimum_relative_distance": null,
  "confidence_api": "compute_language_confidence(text, language)",
  "ranking_api": "compute_language_confidence_values(text)",
  "detection_api": "detect_language_of(text)"
}`

## Input verification

| Source | SHA-256 match | Rows |
|--------|---------------|-----:|
| Nazario.csv | True | 1565 |
| PhishFuzzer seed JSON | True | 3300 |
| PhishFuzzer audit manifest | True | 111 |

## Detector-input preprocessing

Version: **`exp01_detector_input_v1`**

Deterministic subject/body representation with RFC2047 decoding and conservative HTML stripping.

## Validation population

| Split | Rows |
|-------|-----:|
| Validation-eligible | 3295 |
| **Primary independent (non-Nazario lineage)** | **2281** |
| Supplementary Nazario-lineage | 1014 |

## Selected abstention policy

- **Policy version:** `exp01_policy_v1`
- **Policy name:** `english_conf_ge_0.70`
- **English min confidence:** `0.7`
- **Non-English min confidence:** `0.0`

Selection reason: Selected english_conf_ge_0.70 because it limits false-English admissions to 0 while maintaining English precision 1.0000, English recall 0.9923, and abstention rate 0.0026.

## Primary independent validation (English eligibility)

| Metric | Value |
|--------|------:|
| Overall accuracy (secondary) | 0.9951648351648351 |
| English precision | 1.0 |
| English recall | 0.9923457901846016 |
| English F1 | 0.9961581920903955 |
| Non-English precision | 0.8450704225352113 |
| Non-English recall | 1.0 |
| Non-English F1 | 0.916030534351145 |
| False-English count | 0 |
| False-non-English count | 11 |
| Abstention rate | 0.00263042525208242 |

## Validation gate

**VALIDATION_ACCEPTED**

Validated procedure is sufficiently conservative for Nazario English eligibility (false_english=0, english_precision=1.0000, english_recall=0.9923, non_english_recall=1.0000, abstention_rate=0.0026).

## Nazario experiment outputs (if accepted)

| Decision | Count |
|----------|------:|
| ENGLISH | 1461 |
| CONFIRMED_NON_ENGLISH | 92 |
| UNCERTAIN | 12 |
| Language-eligible (ENGLISH) | 1461 |

## Execution status

**COMPLETED_VALIDATION_AND_NAZARIO_CLASSIFICATION**

## Quality-control review stage

Following detector validation, a structured review stage examined the 105
records flagged in `nazario_language_review.csv`. The review applied deterministic
content inspection to script-contradiction cases, uncertain abstentions,
low-confidence boundary cases, RFC2047-encoded subjects, and very-short messages.

Review outputs:

- `nazario_language_review_assessment.csv` — per-record `review_assessment` and `review_basis`
- `review_summary.json` — aggregated review outcomes
- `nazario_language_final_proposal.csv` — consolidated proposed language decision for all 1,565 records

### Review artifact audit

| Check | Result |
|-------|--------|
| UNCERTAIN records included | 12 / 12 |
| SCRIPT_CONTRADICTION_ENGLISH included | 38 / 38 |
| Duplicate review rows | 0 |
| RFC2047 rows in review | 20 (sampled subset of 136 RFC2047-flagged corpus rows) |

### Script-contradiction outcomes (n=38)

| Assessment | Count |
|------------|------:|
| NON_ENGLISH_SUPPORTED | 16 |
| AMBIGUOUS | 12 |
| ENGLISH_SUPPORTED | 10 |

### Final language proposal (all 1,565 records)

| Proposed decision | Count |
|-------------------|------:|
| ENGLISH | 1,431 |
| NON_ENGLISH | 105 |
| REVIEW_PENDING | 29 |

### Review status

- **EXP01 review:** `EXP01_REVIEW_COMPLETE`
- **Policy readiness:** `NAZARIO_LANGUAGE_POLICY_NOT_READY` — 29 records remain `REVIEW_PENDING`, including ambiguous script-contradiction and abstention cases that require resolution before production adoption.

The validated detector result (`VALIDATION_ACCEPTED`) is preserved; review is a subsequent quality-control stage.

## Pending-case resolution and frozen manifest

The 29 records initially marked `REVIEW_PENDING` in `nazario_language_final_proposal.csv`
received a final evidence-based disposition under conservative rules. Records with
insufficient linguistic evidence were assigned `UNRESOLVED` rather than forced into
English or non-English classes.

### Pending resolution outcomes (n=29)

| Final decision | Count |
|----------------|------:|
| ENGLISH | 20 |
| NON_ENGLISH | 3 |
| UNRESOLVED | 6 |

| Pending subgroup | ENGLISH | NON_ENGLISH | UNRESOLVED |
|------------------|--------:|------------:|-----------:|
| SCRIPT_CONTRADICTION_ENGLISH (ambiguous) | 12 | 0 | 0 |
| UNCERTAIN | 7 | 0 | 5 |
| VERY_SHORT_TEXT | 1 | 3 | 1 |

Script-contradiction cases were resolved as English where CJK characters were WeTransfer
template separators or otherwise incidental within English-dominant phishing content.
Uncertain cases with identifiable English prose were resolved as English; cases with
empty bodies, HTML coordinate artifacts, or obfuscated zero-width content remained
`UNRESOLVED`. Very-short non-English detector decisions with sustained CJK/Japanese text
were confirmed as `NON_ENGLISH`.

### Frozen language manifest

- **File:** `nazario_language_manifest_v1.csv`
- **Rows:** 1,565 (one per Nazario record)
- **Policy:** `exp01_policy_v1` / English confidence ≥ 0.70 (unchanged)

| Final language decision | Count | Corpus language eligibility |
|-------------------------|------:|----------------------------|
| ENGLISH | 1,451 | LANGUAGE_ELIGIBLE |
| NON_ENGLISH | 108 | NOT_LANGUAGE_ELIGIBLE |
| UNRESOLVED | 6 | NOT_LANGUAGE_ELIGIBLE |

Language eligibility is one dimension only. Final phishing-corpus membership (`REAL_PHISHING_POOL`)
still requires artifact policy, deduplication, and other Notebook 02 eligibility rules.

### RFC2047 limitation

Quality-control review examined 20 of 136 RFC2047-decoded subjects. Decoding under
`exp01_detector_input_v1` is deterministic; the sampled review did not reveal systematic
decoding failures. Full review of all 136 records was not performed.

### EXP01 final status

- **EXP01 status:** `COMPLETE`
- **Nazario language policy:** `READY_FOR_INTEGRATION` (evidence only; Notebook 02 integration requires separate authorization)

## Safety

No changes to Notebook 01/02, raw datasets, working manifest, eligibility, or Corpus v1 freeze.
