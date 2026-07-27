# EXP_EMAIL_03 — Negative-Class Leakage and Redundancy Audit

Experiment ID: `EXP_EMAIL_03`  
Version: `1.0.0`

## Research question

Do eligible negative emails contain within-source or cross-source near-duplicate or
template families large enough to create meaningful train/validation/test leakage if
records are partitioned independently?

## Population

Eligible negative audit population from Notebook 02 working manifest:

- sources: spamassassin, ceas_08, enron_csv, ling
- English, canonical, `ELIGIBLE` only
- Enron spam excluded upstream
- total eligible negatives: **63099**

## Methods

1. Audit existing exact/normalized duplicate evidence from Notebook 02 (no re-canonicalization).
2. Describe negative source/subtype composition.
3. Generate near-duplicate candidates using exploratory `combined_relaxed` blocking
   (min_shared_shingles>=2, max_rare_df<=16, max_posting_list<=24) for candidate discovery only.
4. Compute conservative normalized word-5-gram Jaccard on candidates.
5. Construct experiment-only graph diagnostics at exploratory cutoffs.
6. Prepare stratified frozen pair-review sample (seed=44).

## Threshold policy

EXP02 positive relationship threshold = **0.30** (frozen).  
EXP03 does **not** adopt 0.30 for negative grouping without negative-specific reference review.

## Status

**NEGATIVE_PAIR_REVIEW_REQUIRED**

Near-duplicate candidate families, cross-source overlap, and/or HAM/SPAM high-similarity pairs were observed. Manual content review of the frozen pair sample is required before any negative leakage threshold is selected.

## Next gate

Complete manual content review of `negative_pair_review_sample.csv`, then evaluate whether a
negative leakage grouping threshold is supported independently of the positive-class rule.
## Negative pair-review annotation stage

Reference annotations were applied to the frozen 150-pair negative leakage probe sample
(`negative_pair_review_sample.csv`, seed=44) using full subject/body content
from the working manifest. Annotation version: `exp03_negative_pair_annotation_v1`.

Labels assess partition-leakage risk from content/template relationships, not HAM/SPAM relabelling.

| Label | Count |
|-------|------:|
| SAME_CONTENT_OR_TEMPLATE_STRONG | 116 |
| RELATED_CONTENT_OR_TEMPLATE | 12 |
| NOT_RELATED | 1 |
| AMBIGUOUS | 21 |

No negative leakage threshold was selected. The positive EXP02 threshold (0.30) was not transferred.

### Next gate

Threshold validation against these reference annotations.
## Negative-control reference design and annotation

The primary 150-pair reference sample contained only one NOT_RELATED label, which is insufficient
for defensible false-merge estimation. A separate deterministic false-merge probe sample
(`negative_control_pair_sample.csv`, seed=45) was constructed across
lower-boundary, same-source, same-subtype, boilerplate, same-theme, cross-source, HAM/SPAM conflict,
and relaxed-blocking strata without overlap with the frozen primary sample.

Historical SHA provenance for the primary review sample is preserved:
documented prior SHA `2d8c110c57ad8ba2b95d08196cfbcf8a77b23768fc141cf6eb723d738265ca5d`; on-disk artifact used by the
completed primary annotation stage `af25a67209257f196004f8ce30a362ed7fe81c42469ffac519eae0e16a2b9d24`.

Annotation version: `exp03_negative_control_annotation_v1`.

| Label | Count |
|-------|------:|
| SAME_CONTENT_OR_TEMPLATE_STRONG | 17 |
| RELATED_CONTENT_OR_TEMPLATE | 8 |
| NOT_RELATED | 33 |
| AMBIGUOUS | 12 |

Combined negative reference adequacy: **READY_FOR_THRESHOLD_ANALYSIS**.

No negative leakage threshold was selected.

### Next gate

Combined threshold validation against primary and control reference annotations.
## Combined negative threshold validation stage

Combined validation version: `exp03_combined_negative_threshold_validation_v1`.

Frozen primary (`negative_pair_review_annotated_v1.csv`, 150 rows) and negative-control
(`negative_control_pair_annotated_v1.csv`, 70 rows) reference annotations were evaluated jointly.
`AMBIGUOUS` pairs (n=33) were excluded from binary scoring.

### Combined reference counts

| Label | Count |
|-------|------:|
| SAME_CONTENT_OR_TEMPLATE_STRONG | 133 |
| RELATED_CONTENT_OR_TEMPLATE | 20 |
| NOT_RELATED | 34 |
| AMBIGUOUS | 33 |
| **Total** | **220** |

The combined 220-pair evidence is not a random sample of all eligible negative pairs.
Threshold selection prioritised reviewed false-merge control, STRONG retention, RELATED behaviour,
ambiguous uncertainty, and graph chaining — not F1 or accuracy alone.

EXP02 positive threshold (0.30) was evaluated as reference only and not transferred.

### Decision

Status: **VALIDATED**

Negative leakage threshold: **0.403439**

Reviewed NOT_RELATED similarity ceiling (0.402) overlaps the STRONG similarity floor (0.264); no threshold can simultaneously achieve perfect reviewed false-merge control and full STRONG retention. Above NOT_RELATED ceiling (> 0.402), maximum strict recall is 0.827 with threshold 0.403. Best-supported region for reviewed false-merge control: 0.400–0.993 (<=3% reviewed NOT_RELATED false-merge rate). Selected experimental threshold 0.403: strict recall=0.827, false-merge rate=0.000, broad recall=0.771, related retention=0.400. At selected threshold: ambiguous merge rate=0.455; largest graph component=237 nodes. EXP02 positive reference threshold (0.30) was evaluated but not transferred automatically. Candidate-generation recall limitations remain: some leakage-relevant reviewed pairs fall below the 0.30 blocking floor or outside generated candidates. Threshold freeze does not substitute for recall audit before production grouping.

### Remaining step

Threshold freeze remains EXP03 experiment evidence only. Production leakage grouping,
Corpus v1, and partition design require separate authorization after Notebook 02
system-artifact review and any candidate-generation recall audit.
## Negative candidate-generation recall audit

Audit version: `exp03_negative_candidate_generation_recall_audit_v1`.

Frozen negative relationship threshold remains **0.403439** (unchanged).
Candidate-generation floor remains **0.30**.

### Reviewed-reference candidate recall

| Scope | Recovered | Total | Recall |
|-------|----------:|------:|-------:|
| STRONG | 131 | 133 | 98.5% |
| RELATED | 16 | 20 | 80.0% |
| Combined leakage-relevant | 147 | 153 | 96.1% |

### Threshold-eligible reference recall (Jaccard >= 0.403439)

| Scope | Recovered | Eligible | Recall |
|-------|----------:|---------:|-------:|
| Combined | 118 | 118 | 100.0% |

Threshold-eligible blocking misses: **0**.

### Decision

Status: **CURRENT_MECHANISM_SUPPORTED**

Recommended mechanism: **combined_relaxed**

Baseline combined_relaxed blocking recovers 147/153 reviewed leakage-relevant pairs (96.1%). Threshold-eligible reference recall (Jaccard >= 0.403439) is 118/118 (100.0%). 6 reviewed leakage-relevant pairs fall below the 0.30 candidate floor; these would not link at the frozen relationship threshold even if recovered. No evaluated extension materially improves threshold-eligible recall without unacceptable candidate growth or graph chaining. Score-level audits: ling (EXACT): recall=0.732143; spamassassin (HIGH_COVERAGE_ESTIMATE): recall=0.934699; enron_csv (REFERENCE_ONLY): recall=None; ceas_08 (REFERENCE_ONLY): recall=None.

