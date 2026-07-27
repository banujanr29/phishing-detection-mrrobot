# Email Corpus v1 — Partition v1 Freeze Report

**Partition version:** `email_partition_v1`  
**Corpus version:** `email_corpus_v1`  
**Freeze status:** `FROZEN`  
**Created (UTC):** 2026-07-27T10:00:11.573572+00:00

## Purpose

This freeze materialises the approved Notebook 04 leakage-safe partition design as immutable
train/validation/test artifacts. The split is for evaluation integrity, not class balancing.

## Selected design

| Parameter | Value |
|-----------|-------|
| Strategy | 70_15_15 (70 / 15 / 15) |
| Seed | 42 |
| Atomic unit | `leakage_group_id` |
| Mechanism | leakage_group_atomic_stratified |

### Why 70/15/15

Strategy 70_15_15 selected because it balances target-size deviation (total deviation=0.0000), evaluation-positive counts (validation=224, test=224), and seed stability (mean phishing count std=0.8684) relative to alternatives. Larger validation/test fractions improve positive evaluation reliability at the cost of fewer training positives.

This proportion was selected for Email Corpus v1 based on Notebook 04 empirical evaluation.
It is not claimed to be universally optimal.

### Why seed 42

Seed 42 was the primary design seed in Notebook 04 and produced stable partition metrics across
the evaluated seed range (42–46). Multiple seeds were assessed for stability before freezing
this assignment.

### Why leakage groups are atomic

Template- and campaign-level similarity can cause near-duplicate messages to share predictive
signal. Splitting individual records while keeping related messages in different partitions would
inflate evaluation metrics. All members of each `leakage_group_id` therefore remain in the same
partition.

## Record and class counts

| Partition | Total | PHISHING | NON_PHISHING | P:N ratio |
|-----------|------:|---------:|-------------:|----------:|
| TRAIN | 45214 | 1045 | 44169 | 42.267 |
| VALIDATION | 9689 | 224 | 9465 | 42.2545 |
| TEST | 9689 | 224 | 9465 | 42.2545 |

## Leakage-group distribution

| Partition | Positive groups | Negative groups |
|-----------|----------------:|----------------:|
| TRAIN | 795 | 35886 |
| VALIDATION | 182 | 7976 |
| TEST | 167 | 7693 |

Leakage-group intersections across partitions: all zero.

## Source composition (diagnostic)

Each partition preserves the natural negative-source mix (CEAS-08, Enron, SpamAssassin, Ling)
and positive-source mix (Nazario, PhishFuzzer). See `partition_v1_composition.csv`.

## Positive-pool composition

REAL_PHISHING_POOL and SUPPLEMENTARY_PHISHING_POOL appear in all partitions proportionally.
No leakage group was broken to force pool representation.

## Negative HAM/SPAM composition

HAM/SPAM subtype proportions remain diagnostic only and are preserved approximately across
partitions. See `partition_v1_composition.csv`.

## Test-set isolation policy

The frozen **TEST** partition is untouched final evaluation data. It must not be used for:

- model selection
- feature selection
- hyperparameter tuning
- decision-threshold tuning
- class-ratio selection
- adaptive-learning retraining decisions

**VALIDATION** supports model-selection decisions. **TRAIN** supports fitting and TRAIN-only
experiments (class-ratio and positive-data sufficiency studies).

## Source-shortcut risk

Corpus v1 retains strong source/class association (Nazario/PhishFuzzer → PHISHING;
CEAS/Enron/SpamAssassin/Ling → NON_PHISHING). Leakage-safe partitioning does not remove this
risk. See `source_shortcut_analysis.md`.

## Reproducibility

| Artifact | SHA-256 |
|----------|---------|
| Frozen corpus | `6568ce10c53f65b1a41fb654828ba212ef2d2a6596e6da06beb46a7bdae5e614` |
| Proposed assignment (Notebook 04) | `4dc000a11cc73e8b5eafbca763931db8621673a3759df514d7ff5db8f8b16e0e` |
| Frozen partition assignment | `2907c8a5c6c77065d0685b2a5e118852f627f0c9080fea7610aba0c6dc4726e6` |
| Train split | `f2a2cda61fab88f5af8931964e664073702ec1b963b2242afe4b15a5117e0751` |
| Validation split | `f30a31dae66d5811b826083d650b595253e6b5cf02360d2e32cc4c5286b0c7fe` |
| Test split | `d417b5e5a9c422b53fb518df6b043174b0aed15b0c7336e6648c3aea4dc8bd0d` |

Reproducibility check status: **PASS**

## Immutability policy

`email_partition_v1` is immutable after this freeze. Future changes to membership, seed,
proportions, or leakage grouping require a new partition version (e.g. `email_partition_v1_1`
or `email_partition_v2`).

## Known limitations

- Natural class imbalance (~1:42) preserved by design
- Source-shortcut risk remains
- Exact target percentages approximate due to discrete leakage-group sizes
- Positive evaluation subsets (224 per eval partition) support diagnostic evaluation but not
  strong subgroup inference
- Class-ratio and positive-sufficiency experiments deferred to TRAIN-only future stages

## What this freeze represents

- Approved leakage-safe train/validation/test membership for Email Corpus v1
- Basis for feature engineering and baseline model development in later notebooks

## What this freeze does not represent

- Balanced training set
- Final model outcome
- Source-independent evaluation guarantee
