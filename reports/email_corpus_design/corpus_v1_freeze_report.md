# Email Corpus v1 — Freeze Report

**Corpus version:** `email_corpus_v1`  
**Freeze status:** `FROZEN`  
**Created (UTC):** 2026-07-27T08:40:42.539192+00:00

## Purpose

Email Corpus v1 freezes the approved Notebook 03 candidate research universe as an immutable,
provenance-preserving dataset for supervised baseline phishing-vs-non-phishing research.

Corpus v1 defines **membership** only. It is not a balanced training set, not a train/validation/test
partition, and not a feature-engineered modelling matrix.

## Inclusion criteria

Membership reproduces Notebook 03 without new eligibility rules:

- **PHISHING (1,493):** REAL_PHISHING_POOL (Nazario eligible English phishing) +
  SUPPLEMENTARY_PHISHING_POOL (PhishFuzzer CLEAR_PHISHING eligible English)
- **NON_PHISHING (63,099):** eligible English canonical negatives from CEAS-08, Enron, SpamAssassin, Ling

## Exclusion boundaries

Not included in Corpus v1:

| Category | Approx. count |
|----------|--------------:|
| HOLDOUT_OOD (Nigerian Fraud) | 3332 |
| AUXILIARY_ONLY (Phishing Validation) | 2000 |
| EXCLUDED / QUARANTINED / non-canonical duplicates | per Notebook 02 disposition |

## Composition

| Class | Count |
|-------|------:|
| PHISHING | 1493 |
| NON_PHISHING | 63099 |
| **Total** | **64592** |

Natural positive:negative ratio ≈ **1 : 42.2632**

## Leakage-group preservation

Existing production `leakage_group_id` assignments are preserved unchanged.

| Class | Groups | Largest group |
|-------|-------:|--------------:|
| Positive | 1144 | 26 |
| Negative | 51555 | 237 |

Future partitions (Notebook 04) must keep all members of each leakage group in the same split.

## CEAS HAM/SPAM subtype diagnostic

8 CEAS-08 records involved in documented HAM/SPAM
subtype conflicts remain in Corpus v1. Both HAM and SPAM map to NON_PHISHING; this is a subtype-level
diagnostic issue, not a binary-target contradiction. Labels were not changed at freeze.

## Source-shortcut risk

Corpus v1 retains strong source/class association (Nazario/PhishFuzzer → PHISHING;
CEAS/Enron/SpamAssassin/Ling → NON_PHISHING). This is documented as a modelling risk for Notebook 04
split and evaluation design. No correction was applied during freeze.

## Schema and model-feature boundaries

| Role | Fields |
|------|--------|
| MODEL_INPUT | `subject_original`, `body_original` |
| TARGET | `binary_label` |
| SPLIT_CONTROL | `leakage_group_id`, `leakage_group_class`, `leakage_group_size`, `leakage_policy_version` |
| PROVENANCE_ONLY | source, pool, language evidence, eligibility metadata |
| DIAGNOSTIC_ONLY | `negative_subtype`, `ham_spam_subtype_conflict_diagnostic` |

Provenance/control fields must not be used as predictive features without explicit methodological justification.

## Reproducibility

| Artifact | SHA-256 |
|----------|---------|
| Input working manifest | `8427ad3425cf7b9836e61beab32c982f1f1a7af22b901ba971cc66f87d4aff5a` |
| Frozen corpus | `6568ce10c53f65b1a41fb654828ba212ef2d2a6596e6da06beb46a7bdae5e614` |
| Freeze manifest | `727bab7fe2513a895b72a7613c98e1eb5fbe5dcda718e6ada6087bdc3e42579e` |
| Notebook 03 design summary | `2f6c398cbab7275caf1aa801a232b620467f2038c993079960d05824057624fb` |

## Immutability policy

`email_corpus_v1.csv` is immutable after this freeze. Compatible minor metadata corrections may
create **Corpus v1.1**; membership or policy changes require **Corpus v2**.

## Known limitations

- Natural class imbalance (~1:42) preserved by design
- Positive-data sufficiency not yet evaluated
- Training-subset / class-ratio policy deferred to later experiments
- Source-shortcut risk requires split/evaluation-aware mitigation
- HAM/SPAM subtype conflicts retained with diagnostic flag only

## What Corpus v1 represents

- Approved eligible research universe after Notebook 02 preprocessing and validated leakage policies
- Basis for leakage-safe partition design in Notebook 04

## What Corpus v1 does not represent

- Balanced training set
- Final model training matrix
- Positive-sufficiency or class-ratio experimental outcome
