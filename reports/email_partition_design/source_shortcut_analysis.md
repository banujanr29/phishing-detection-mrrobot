# Source-Shortcut Analysis — Email Corpus v1 Partition Design

## Core limitation

Email Corpus v1 exhibits strong source/class association:

| Class | Dominant sources |
|-------|------------------|
| PHISHING | Nazario, PhishFuzzer |
| NON_PHISHING | CEAS-08, Enron, SpamAssassin, Ling |

## Question 1: Can the main split be leakage-safe and source-independent?

**No.** Leakage-safe splitting operates on `leakage_group_id` and preserves source composition
within each class. Ordinary stratified train/validation/test assignment cannot remove source shortcut
risk while also preserving template/leakage integrity.

## Question 2: Source presence by class

Every positive record originates from Nazario or PhishFuzzer. Every negative record originates
from CEAS-08, Enron, SpamAssassin, or Ling. There is no within-corpus source that appears in both
binary classes.

## Question 3: Source-held-out evaluation without changing class composition?

Holding out an entire negative source (e.g. CEAS-08) removes a large fraction of NON_PHISHING
records and changes class composition unless the held-out set is used only for external evaluation,
not as part of the main three-way split.

Holding out Nazario for positives would remove 1,437 of 1,493 PHISHING records (96.2%), leaving
only 56 supplementary PhishFuzzer positives for training. This is not viable as the primary
training partition.

## Question 4: Nazario held-out feasibility

Not supported as the main partition design. Nazario constitutes the REAL_PHISHING_POOL and the
majority of phishing supervision.

## Question 5: PhishFuzzer held-out feasibility

PhishFuzzer contributes only 56 supplementary positives. A PhishFuzzer-held-out evaluation could
test supplementary-pool generalization, but it is too small to serve as the primary test set for
phishing detection performance.

## Question 6: Reasonable future source-generalization evaluation

A future **source-robustness protocol** (separate from the main frozen split) could include:

1. **Nazario-train / PhishFuzzer-eval** probe within TRAIN-only experiments (not replacing TEST)
2. **Negative source-held-out** evaluation on CEAS-08 or Enron as an external NON_PHISHING stress test
3. **HOLDOUT_OOD** Nigerian Fraud for out-of-distribution robustness (already excluded from Corpus v1)

These are evaluation protocols, not reasons to redesign Corpus v1 membership or break leakage groups.

## Implication for Notebook 04

The recommended partition optimizes leakage integrity, class representation, and evaluation-positive
counts. Source shortcut risk must be addressed transparently in model evaluation and interpretation,
not by artificial source balancing during partition design.
