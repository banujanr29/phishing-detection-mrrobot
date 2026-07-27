# EXP_EMAIL_02 — Campaign Grouping Validation Methodology

## Research question

What similarity rule provides a defensible grouping of related phishing emails into
template/leakage groups without incorrectly merging independent phishing campaigns?

## Conceptual distinction

| Term | Meaning in this experiment |
|------|----------------------------|
| TEXT_NEAR_DUPLICATE | Candidate pair linked by shingle Jaccard similarity |
| TEMPLATE_GROUP | Connected component under a validated similarity threshold (not claimed as real-world campaign attribution) |
| CAMPAIGN_RELATED | Reserved for evidence-supported attacker-campaign identity (not inferred here) |

Near-duplicate similarity does **not** automatically imply a real-world campaign. If validated,
the preferred downstream terminology is **LEAKAGE_GROUP** (partition-safe template grouping).

## Input verification

| Check | Result |
|-------|--------|
| Working manifest SHA-256 | `dbe88fbca66c21dcfdde7c7b2140223278d9fe5da15ca43a6571b51eedc2403a` |
| Rows | 87786 |
| Unique email_id | 87786 |

## Positive study population

Provisional positive universe = REAL_PHISHING_POOL + SUPPLEMENTARY_PHISHING_POOL (canonical, language-eligible).

| Source | Count |
|--------|------:|
| Nazario | 1437 |
| PhishFuzzer CLEAR | 56 |
| **Total** | **1493** |

Exact/normalized duplicates were handled by existing Notebook 02 canonicalization and are not redesigned here.

## Existing near-duplicate method (Notebook 02)

| Component | Implementation |
|-----------|----------------|
| Text representation | `conservative_normalize(subject) + "\n" + conservative_normalize(body)` |
| Tokenization | Word-level 5-grams (`word_shingles`, k=5); short texts collapse to single `__token__` shingle |
| Similarity | Jaccard index over shingle sets (symmetric) |
| Blocking | Rare-shingle inverted index (`1 < df <= 8`), max 48 blocking shingles per record |
| Candidate gate | ≥3 shared blocking shingles, then Jaccard ≥ `0.3` |
| Candidate generation version | `email_near_dup_candidates_v1` |
| Empty/short handling | Empty text → empty shingle set; very short text → single token shingle |
| Scope in EXP02 | Provisional positives only; negatives excluded from campaign study |

## Threshold evaluation rule (for future labelled review)

| review_label | Intended use |
|--------------|--------------|
| SAME_TEMPLATE_STRONG | Grouping positive |
| RELATED_TEMPLATE | Analyse separately |
| NOT_RELATED | Grouping negative |
| AMBIGUOUS | Exclude from threshold scoring |

## False merge vs false split

- **False merge:** unrelated emails grouped together (reduces apparent diversity).
- **False split:** related templates left separate (allows partition leakage).

Threshold selection must balance both; optimizing only for merge reduction risks partition leakage.

## Transitive chaining

Connected components under pairwise edges can chain A–B–C even when A and C are weakly related.
EXP02 documents this risk; complete-linkage or stricter constraints require validated evidence before adoption.

## Future use

- **EXP03 positive-data sufficiency:** nested positive fractions must select whole leakage/template groups.
- **Future splits:** one leakage/template group must belong to only one partition.

## Experiment status

**PAIR_REVIEW_REQUIRED**

Candidate generation and stratified pair sampling succeeded. Genuine pair-review labels are required before selecting a campaign/template threshold.
## Pair-review annotation stage

Reference annotations were applied to the frozen 142-pair stratified sample
(`pair_review_sample.csv`, seed=42) using full subject/body content
from the working manifest. Annotation version: `exp02_pair_annotation_v1`.

### Annotation criteria

| Label | Criterion |
|-------|-----------|
| SAME_TEMPLATE_STRONG | Same underlying template or very close mutation; shared paragraph skeleton and distinctive prose |
| RELATED_TEMPLATE | Related template family with substantial shared structure but meaningful rewrites |
| NOT_RELATED | Independent narratives/templates; overlap limited to generic phishing language or boilerplate |
| AMBIGUOUS | Insufficient or conflicting evidence for a defensible content-based judgment |

Brand impersonation, attack goal, or generic phishing vocabulary alone are insufficient
for SAME_TEMPLATE_STRONG or RELATED_TEMPLATE.

The precomputed Jaccard score was **not** used as annotation ground truth. Labels were
assigned from content structure and shared distinctive prose; similarity scores are
retained only for later blind threshold evaluation.

### Annotation counts

| Label | Count |
|-------|------:|
| SAME_TEMPLATE_STRONG | 114 |
| RELATED_TEMPLATE | 21 |
| NOT_RELATED | 0 |
| AMBIGUOUS | 7 |

### Remaining step

Quantitative threshold validation against these reference labels, followed by
false-merge/false-split analysis, transitive-chaining review, and leakage-group
construction only if a threshold is empirically supported.
## Threshold validation stage

Threshold analysis version: `exp02_threshold_analysis_v1`.

Frozen reference annotations (`pair_review_annotated_v1.csv`, SHA-256 `c5b607e295dd0487776c7ddc1bb042802e110c4cd22b4cf7aae853d7e89b9af2`) were evaluated at descriptive candidate thresholds only. **No final campaign/leakage threshold was selected.**

### Reference-set limitation

The frozen 142-pair reference sample contains **0 NOT_RELATED** labels. Binary specificity / false-merge metrics are therefore **not interpretable** from this sample alone. This absence of negative reference evidence is treated as an experimental finding, not corrected by relabelling.

### Strict same-template retention (Target A)

Positive reference: `SAME_TEMPLATE_STRONG` only (`AMBIGUOUS` excluded from scoring).

At threshold 0.70: retained 81.0 / 114.0 (71.1%); false-split rate 28.9%.

At threshold 0.60: retention 91.2%.

### Broad leakage retention (Target B)

Positive reference: `SAME_TEMPLATE_STRONG` + `RELATED_TEMPLATE`.

At threshold 0.70: combined retention 61.5%.

### Jaccard adequacy

Word-5-gram Jaccard on conservative-normalized subject+body is useful for ranking many same-template pairs, but it under-recalls content-identified strong templates at moderate thresholds. Low scores persist because of subject rewrites, tokenization sensitivity to URL/recipient substitutions, HTML/plain-text variation, and structural similarity not fully captured by 5-gram shingle overlap.

### Candidate-generation scope

Analysis applies to the **600 blocking-generated candidate pairs** among 1,493 provisional positives. It does not prove recall of all related pairs in the full positive universe.

### Negative-reference evidence

Status: **INSUFFICIENT**.

With zero NOT_RELATED reference labels, false-merge rate, precision, specificity, and F1 cannot be interpreted from the frozen 142-pair sample.

### Negative-control sample

If prepared: `reports/email_preprocessing/experiments/exp02_campaign_grouping/negative_control_pair_sample.csv` (seed=43). Pairs are **false-merge probes**, not negative ground truth. Content review remains pending.

### Remaining step

Complete negative-control content review, then re-evaluate candidate thresholds with both positive and negative reference evidence before selecting a final leakage-group threshold.
## Negative-control annotation stage

A separate 102-pair false-merge probe sample (`negative_control_pair_sample.csv`, seed=43)
was annotated using the same four-class schema as the primary 142-pair reference set.
Annotation version: `exp02_negative_control_annotation_v1`.

### Why a second sample was needed

The primary reference sample contained zero NOT_RELATED labels, preventing defensible false-merge
estimation. Negative-control probes were sampled across lower-similarity, same-brand, boilerplate,
generic-security, relaxed-blocking, and below-threshold regions to obtain independent negative
reference evidence without altering the frozen primary sample.

### Annotation counts

| Label | Count |
|-------|------:|
| SAME_TEMPLATE_STRONG | 6 |
| RELATED_TEMPLATE | 19 |
| NOT_RELATED | 50 |
| AMBIGUOUS | 27 |

### Negative-reference readiness

Status: **READY_FOR_THRESHOLD_ANALYSIS**

Sufficient genuine NOT_RELATED reference evidence exists across multiple probe strata, including similarity regions where false merges are most plausible.

### Remaining step

Combined threshold validation against the 142-pair primary reference set and this negative-control
annotation set. No final threshold has been selected.
## Combined threshold validation stage

Combined validation version: `exp02_combined_threshold_validation_v1`.

Frozen primary (`pair_review_annotated_v1.csv`, 142 rows) and negative-control
(`negative_control_pair_annotated_v1.csv`, 102 rows) reference annotations were evaluated jointly.
`AMBIGUOUS` pairs (n=34) were excluded from binary scoring and analysed separately.

### Reference-set counts

| Label | Count |
|-------|------:|
| SAME_TEMPLATE_STRONG | 120 |
| RELATED_TEMPLATE | 40 |
| NOT_RELATED | 50 |
| AMBIGUOUS | 34 |
| **Total** | **244** |

The combined 244-pair evidence is **not** a random sample of all positive-email pairs.
Threshold selection emphasised false-merge control, same-template retention, related-template
behaviour, ambiguous-pair uncertainty, and graph chaining — not overall accuracy alone.

### Decision

Status: **CANDIDATE_GENERATION_RECALL_AUDIT_REQUIRED**

Final threshold: **0.3**

Among false-merge-safe thresholds, 0.30 aligns with the current candidate-generation floor while retaining all reviewed SAME_TEMPLATE_STRONG pairs. Reviewed NOT_RELATED pairs span similarity <= 0.235; reviewed SAME_TEMPLATE_STRONG minimum=0.303. At threshold 0.300: strict recall=1.000, false-split rate=0.000, false-merge rate=0.000. Broad leakage recall=0.988; related-template retention=0.950. Ambiguous merge rate=0.676 (23/34 pairs). Local stability: strict-recall delta=0.000, FPR delta=0.000. Graph at threshold: 600 edges, largest component=26. A substantial fraction of ambiguous reviewed pairs would merge at this threshold; residual template-identity uncertainty remains documented. Reviewed leakage-relevant pairs exist below the 0.30 blocking floor or outside blocking-generated candidates (including relaxed-blocking RELATED_TEMPLATE probes). The relationship threshold is supported by combined reference evidence, but production grouping requires candidate-generation recall audit before integration.

Negative-control sample provenance: on-disk SHA `b1f2ac9237e9e2413a3f010074b58ced413b2afdaec1fdedc389f27ac7a20b58` differs from earlier documented SHA `a700e1252e826ac0e4d88c343fb0b7c50fa869a521337195b044ad13b5e9c8d6`; the frozen sample was preserved without regeneration.

### Remaining step

If status is `THRESHOLD_VALIDATED`, integrate only after Notebook 02 system-artifact review and Corpus v1 design.
If status is `CANDIDATE_GENERATION_RECALL_AUDIT_REQUIRED`, complete recall audit before production leakage grouping.
## Candidate-generation recall audit

Audit version: `exp02_candidate_generation_recall_audit_v1`.

Frozen relationship threshold remains **0.30** (unchanged).

### Reviewed-reference candidate recall

| Scope | Recovered | Total | Recall |
|-------|----------:|------:|-------:|
| SAME_TEMPLATE_STRONG | 120 | 120 | 100.0% |
| RELATED_TEMPLATE | 35 | 40 | 87.5% |
| Combined leakage-relevant | 155 | 160 | 96.9% |

Blocking misses: **3**. Below-threshold reviewed pairs: **2**.

### Decision

Status: **CANDIDATE_GENERATION_EXTENSION_SUPPORTED**

Recommended mechanism: **combined_relaxed**

Baseline blocking is strong but does not recover all score-eligible reviewed leakage-relevant pairs. Variant 'combined_relaxed' recovers 158/160 reviewed leakage-relevant pairs with +270 candidates. 2 reviewed pairs are BELOW_THRESHOLD_RELATED_OR_STRONG (Jaccard < 0.30); these are not recoverable without changing the frozen threshold.

Score-level recall (exact within-source oracle, Jaccard >= 0.30): 0.667408.

