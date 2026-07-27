# Leakage Policy Integration Summary

**Integration version:** `leakage_policy_integration_v1`  
**Execution (UTC):** 2026-07-27T08:15:13.710064+00:00

## Leakage group semantics

LEAKAGE_GROUP denotes partition-safety grouping under validated content/template similarity policies. Groups are not claims of real-world campaign attribution.

## Pre-integration manifest verification

| Field | Value |
|-------|------:|
| Path | `datasets/processed/emails/email_record_manifest_v1_working.csv` |
| Rows | 87786 |
| Unique source_record_id | 87786 |
| SHA-256 | `8427ad3425cf7b9836e61beab32c982f1f1a7af22b901ba971cc66f87d4aff5a` |
| Matches documented prior | False |

## A. EXP02 positive policy integrated

| Parameter | Value |
|-----------|-------|
| Relationship threshold (Jaccard) | **0.3** |
| Candidate mechanism | `combined_relaxed` |
| Candidate parameters | `{"min_shared_shingles": 2, "max_rare_df": 16, "max_posting_list": 24}` |
| EXP02 recall status | `CANDIDATE_GENERATION_EXTENSION_SUPPORTED` |

## D. EXP03 negative policy integrated

| Parameter | Value |
|-----------|-------|
| Relationship threshold (Jaccard) | **0.403439** |
| Candidate mechanism | `combined_relaxed` |
| Candidate parameters | `{"min_shared_shingles": 2, "max_rare_df": 16, "max_posting_list": 24}` |
| EXP03 recall status | `CURRENT_MECHANISM_SUPPORTED` |

## G. Nazario system-artifact resolution

Record `nazario:000069` excluded with reason
`SYSTEM_ARTIFACT` per EXP02
`reports/email_preprocessing/experiments/exp02_campaign_grouping/system_artifact_review.md`.

## Pool counts after integration

| Pool | Count |
|------|------:|
| Positive eligible (REAL + SUPPLEMENTARY) | 1493 |
| REAL_PHISHING_POOL (Nazario) | 1437 |
| SUPPLEMENTARY_PHISHING_POOL (PhishFuzzer CLEAR) | 56 |
| Negative eligible | 63099 |

## Leakage group statistics

### Positive

| Metric | Value |
|--------|------:|
| Leakage groups | 1144 |
| Singleton groups | 976 |
| Non-singleton groups | 168 |
| Largest group | 26 |
| Median group size | 1.0 |

### Negative

| Metric | Value |
|--------|------:|
| Leakage groups | 51555 |
| Singleton groups | 46926 |
| Non-singleton groups | 4629 |
| Largest group | 237 |
| Median group size | 1.0 |

## Largest positive groups (top 5)

```
       leakage_group_id  group_size source_distribution          pool_distribution
POS_LG_e33c9b4958fd9fb4          26     {"nazario": 26} {"REAL_PHISHING_POOL": 26}
POS_LG_1bfadfd6361e2417          24     {"nazario": 24} {"REAL_PHISHING_POOL": 24}
POS_LG_aaf3845b42d08519          11     {"nazario": 11} {"REAL_PHISHING_POOL": 11}
POS_LG_c9eb2373adaf7fd2          11     {"nazario": 11} {"REAL_PHISHING_POOL": 11}
POS_LG_21118bd020966796          10     {"nazario": 10} {"REAL_PHISHING_POOL": 10}
```

## Largest negative groups (top 5)

```
       leakage_group_id  group_size source_distribution subtype_distribution
NEG_LG_d6353e9fae31a7fe         237    {"ceas_08": 237}        {"SPAM": 237}
NEG_LG_496865c32c8611f9         141    {"ceas_08": 141}        {"SPAM": 141}
NEG_LG_9c288c92e76fdda5         114    {"ceas_08": 114}        {"SPAM": 114}
NEG_LG_b22d764d31bcf7a4         109    {"ceas_08": 109}        {"SPAM": 109}
NEG_LG_9e73f147a3d000cb          98     {"ceas_08": 98}         {"SPAM": 98}
```

## N. Remaining REVIEW_REQUIRED

Count: **0**

## O. Methodological blockers

- HAM/SPAM semantic conflicts documented at negative relationship threshold; labels not relabelled — review before Corpus v1 design

## P. Corpus v1 readiness

**Status:** `NOTEBOOK02_INTEGRATION_COMPLETE_WITH_DOCUMENTED_BLOCKERS`

Corpus v1 freeze and train/validation/test splits were **not** created in this integration stage.
