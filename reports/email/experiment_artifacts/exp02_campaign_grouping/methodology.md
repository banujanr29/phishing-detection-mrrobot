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

