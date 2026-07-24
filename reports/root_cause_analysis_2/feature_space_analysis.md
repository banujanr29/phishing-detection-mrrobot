# Feature Engineering v2 — Feature Space Analysis

**Date:** 2026-07-23  
**Scope:** Research investigation only — no code changes, no fix recommendations.  
**Question:** Why does FE v2 map 850,868 training URLs to only 15,685 unique feature vectors (98.16% redundancy)?  
**Corpus analysed:** `datasets/ml/train.csv` (850,868 rows, 18 FE v2 features), adaptive reconstruction (235,795 rows, 24,040 unique vectors), implementation under `src/feature_engineering/`.

---

## Executive Summary

FE v2 produces few unique feature vectors because:

1. **The approved feature set is small (18) and predominantly low-resolution** — seven binary flags, small integer counts, and two ratios derived from those counts.
2. **93.87% of training rows are Tranco bare domains** with no path; for them `url_length == domain_length` holds for **100%** of rows, collapsing two features into one effective dimension.
3. **A dominant structural pattern** (`num_dots=1`, zero digits/hyphens, bare hostname) covers **552,323 Tranco rows (69.1%)** with only **176** distinct feature vectors among them.
4. **Several features are functionally redundant** in the extracted matrix (`digit_ratio` ↔ `num_digits`/`url_length`; `keyword_hit_count` ↔ sum of `kw_*` flags; `has_ip_address` adds zero leave-one-out uniqueness).
5. **`normalize_url` intentionally merges URL variants** (case, scheme, `www.`, ports) before extraction — 1,056 URL pairs collapse to the same canonical string.
6. **High-cardinality features were deliberately deferred** in Catalog v2 (`url_entropy`, path/query length, TLD, subdomains) — entropy is not part of FE v2.

The observed 15,685 combinations is **far below** the naive cross-product of observed marginal cardinalities (~10²¹), but **consistent with** the frozen design, dataset composition, and deterministic string-level extractors.

---

# Part 1 — Feature Engineering v2 Pipeline

## Implementation Facts

### Pipeline order (`src/feature_engineering/pipeline.py`)

1. `validate_url`
2. **`normalize_url`** (FE v2 canonicalization; default `canonicalize=True`)
3. `extract_lexical_features`
4. `extract_domain_features`
5. `extract_keyword_features`
6. `extract_statistical_features` (reuses lexical outputs)

Output: exactly **18 features** in frozen order (`APPROVED_MODEL_FEATURES` in `src/feature_engineering/constants.py`). No rounding, clipping, hashing, bucketization, or normalization is applied to feature values after extraction.

### Canonicalization (`src/feature_engineering/utils.py::normalize_url`)

Applied **before** all extractors. Documented rules:

- Lowercase entire string
- Remove `http://` / `https://`
- Remove leading `www.` from hostname
- Preserve hostname, path, query, fragment
- Drop explicit ports; strip userinfo
- Drop lone `/` when no query/fragment

This is **intentional information reduction** at the URL-string level, not an extractor bug.

---

## Evidence — Complete Feature Inventory

| # | Feature | Group | Python type | Stored CSV dtype | Classification | Possible / observed range (train.csv) | Resolution |
|---|---------|-------|-------------|------------------|----------------|---------------------------------------|------------|
| 1 | `url_length` | Lexical | `int` | int64 | Integer count | [2, 25,515]; **512** distinct | Medium |
| 2 | `num_dots` | Lexical | `int` | int64 | Integer count | [0, 58]; **19** distinct | Very low |
| 3 | `num_digits` | Lexical | `int` | int64 | Integer count | [0, 3,413]; **182** distinct | Medium |
| 4 | `num_hyphens` | Lexical | `int` | int64 | Integer count | [0, 50]; **35** distinct | Very low |
| 5 | `num_underscores` | Lexical | `int` | int64 | Integer count | [0, 99]; **28** distinct | Very low |
| 6 | `has_at_symbol` | Lexical | `bool` → 0/1 | int64 | **Binary** | {0, 1}; **2** distinct | Very low |
| 7 | `has_ip_address` | Lexical | `bool` → 0/1 | int64 | **Binary** | {0, 1}; **2** distinct (86 positives) | Very low |
| 8 | `domain_length` | Domain | `int` | int64 | Integer count | [2, 109]; **85** distinct | Low |
| 9 | `kw_login` | Keyword | `bool` → 0/1 | int64 | **Binary** | {0, 1} | Very low |
| 10 | `kw_verify` | Keyword | `bool` → 0/1 | int64 | **Binary** | {0, 1} | Very low |
| 11 | `kw_secure` | Keyword | `bool` → 0/1 | int64 | **Binary** | {0, 1} | Very low |
| 12 | `kw_account` | Keyword | `bool` → 0/1 | int64 | **Binary** | {0, 1} | Very low |
| 13 | `kw_update` | Keyword | `bool` → 0/1 | int64 | **Binary** | {0, 1} | Very low |
| 14 | `kw_bank` | Keyword | `bool` → 0/1 | int64 | **Binary** | {0, 1} | Very low |
| 15 | `kw_password` | Keyword | `bool` → 0/1 | int64 | **Binary** | {0, 1} | Very low |
| 16 | `keyword_hit_count` | Keyword | `int` | int64 | Integer (derived) | [0, 3]; **4** distinct | Very low |
| 17 | `digit_ratio` | Statistical | `float` | float64 | Continuous ratio | [0, 0.862]; **2,532** distinct | Medium |
| 18 | `alpha_ratio` | Statistical | `float` | float64 | Continuous ratio | [0, 1]; **2,702** distinct | Medium |

**Notes on types:** Extractors return native Python `bool`/`int`/`float` (`validator.py` contracts). ML CSVs store booleans as 0/1 integers. No categorical one-hot features are in the approved set (deferred `tld` is categorical but not implemented).

**Features explicitly not in FE v2** (Catalog v2 status ⚠ Evaluate Later or ❌ Rejected): `url_entropy`, `path_length`, `query_length`, `num_subdomains`, `tld`, `is_https`, and all external/WHOIS/DNS/HTML features.

---

# Part 2 — Feature Resolution

## Resolution taxonomy

| Tier | Definition | Features |
|------|------------|----------|
| **Very low** | ≤35 distinct values, or binary | `num_dots`, `num_hyphens`, `num_underscores`, `has_at_symbol`, `has_ip_address`, all `kw_*`, `keyword_hit_count`, `domain_length` |
| **Medium** | Hundreds–thousands of distinct values | `url_length`, `num_digits`, `digit_ratio`, `alpha_ratio` |
| **High** | Would be thousands+ with fine granularity | *None in the approved 18* |

## Observations — Features driving collapse

### Leave-one-out uniqueness impact (train.csv)

Removing one feature and recounting unique 18-D vectors (full set = **15,685**):

| Feature removed | Unique vectors after removal | Uniqueness lost |
|-----------------|------------------------------|-----------------|
| `domain_length` | 13,697 | **1,988** |
| `alpha_ratio` | 15,123 | 562 |
| `num_hyphens` | 15,468 | 217 |
| `num_dots` | 15,497 | 188 |
| `url_length` | 15,531 | 154 |
| `num_underscores` | 15,664 | 21 |
| `has_at_symbol` | 15,677 | 8 |
| `num_digits`, `digit_ratio`, `has_ip_address`, all `kw_*`, `keyword_hit_count` | 15,685 | **0** |

**Interpretation:** `domain_length`, `alpha_ratio`, `url_length`, and delimiter counts contribute most to distinguishing vectors. Binary keyword flags and derived/redundant numeric features contribute **nothing** to uniqueness beyond the remaining 17 features on this corpus.

### Greedy cumulative uniqueness (train.csv)

| Step (feature added) | Cumulative unique vectors |
|----------------------|---------------------------|
| `alpha_ratio` alone | 2,702 |
| + `domain_length` | 8,213 |
| + `digit_ratio` | 12,109 |
| + `num_hyphens` | 14,033 |
| + `keyword_hit_count` | 14,675 |
| + `url_length` | 15,033 |
| … remaining 12 features | 15,685 |

Four features (`alpha_ratio`, `domain_length`, `digit_ratio`, `num_hyphens`) already yield **14,033** of 15,685 combinations (~89.5%).

### Group-level combination counts (train.csv)

| Group | Features | Unique group vectors | Product of marginal cardinalities |
|-------|----------|----------------------|-----------------------------------|
| Lexical (7) | length, dots, digits, hyphens, underscores, @, IP | **10,267** | 6.94 × 10⁹ |
| Domain (1) | `domain_length` | **85** | 85 |
| Keyword (8) | 7 flags + hit count | **29** | 512 |
| Statistical (2) | ratios | **7,202** | 6.84 × 10⁶ |

Keyword combinations alone can only produce **29** distinct patterns — a hard ceiling on lure-token discrimination.

---

# Part 3 — Information Loss

## Implementation Facts — Preprocessing that reduces uniqueness

| Mechanism | Location | Effect |
|-----------|----------|--------|
| **`normalize_url`** | `utils.py`, called in `pipeline.py` before extractors | Merges URLs differing only by scheme, case, `www.`, port, userinfo |
| **`safe_divide`** | `statistical.py` | Returns `0.0` when `url_length=0` (edge case only) |
| **Temporary scheme injection** | `ensure_scheme_for_parsing` | Used only for hostname parsing; **not** written as a feature (`is_https` rejected in Catalog v2) |
| **Case folding for keywords** | `keyword.py` (`casefold()`) | Merges case variants of lure tokens |

## Evidence — No post-extraction quantization

Inspecting all extractors and `validator.py`:

- **No rounding** of ratios (full IEEE float division)
- **No integer casting** beyond natural counts
- **No clipping** of feature values (validator enforces ranges but extractors do not clip)
- **No hashing or bucketization**
- **No discretization** of continuous ratios

`digit_ratio` and `alpha_ratio` are computed as raw floating-point quotients. Their finite cardinality (2,532 and 2,702) arises from the finite set of `(num_digits, url_length)` and `(num_alpha, url_length)` pairs, not from explicit rounding.

## Evidence — Functional redundancy (information loss between features)

| Relationship | Verification on train.csv |
|--------------|---------------------------|
| `digit_ratio = num_digits / url_length` (with `safe_divide`) | **100%** exact match when recomputed |
| `num_digits = round(digit_ratio × url_length)` | **100%** match |
| `keyword_hit_count = Σ kw_*` | **100%** match |
| Tranco: `url_length == domain_length` | **100%** of 798,749 Tranco rows |
| PhishTank: `url_length == domain_length` | **32.6%**; **67.4%** have path/query (`url_length > domain_length`) |

Removing **both** `num_digits` and `digit_ratio` leaves **15,429** unique vectors (only 256 fewer than full 18). Removing all `kw_*` flags while keeping `keyword_hit_count` leaves **15,270** unique vectors.

## Observations

Information is lost in three **documented, intentional** ways:

1. **URL canonicalization** before feature computation (Catalog FE v2 contract).
2. **Coarse feature design** — counts and binary substring flags discard hostname identity, path structure, query parameters, TLD identity, and character-sequence detail.
3. **Approved derived features** that duplicate information already encoded in other columns.

There is **no evidence of accidental rounding, clipping, or hashing** reducing cardinality beyond these design choices.

---

# Part 4 — Feature Combination Analysis

## Evidence — Observed vs theoretical combinations

| Quantity | Value |
|----------|-------|
| Training URLs | 850,868 |
| Unique URLs | 850,868 |
| Unique normalized URLs (`normalize_url`) | 849,812 (**1,056** URL pairs merged by canonicalization) |
| **Unique 18-D feature vectors** | **15,685** |
| Row redundancy | **98.16%** |
| Duplicate feature-vector groups | 4,952 |
| Largest single collision group | **57,407 URLs** share one identical vector |
| Rows in groups of size ≥ 10 | 827,258 (**97.2%** of training set) |
| Mean distinct URLs per colliding vector | 169.7 |

### Naive upper bound (independence assumption)

Product of observed marginal cardinalities:

\[
\prod_{i=1}^{18} |\text{values}(f_i)| \approx 2.07 \times 10^{21} \quad (\log_{10} \approx 21.3)
\]

**Observed / theoretical ≈ 15,685 / 2.07×10²¹ ≈ 7.6×10⁻¹⁸**

The gap is explained by **strong inter-feature correlation** and **dataset structure**, not by a bug reducing cardinality below extractor outputs.

### Dominant collision pattern (train.csv)

Top collision vector (57,407 URLs):

```
url_length=12, num_dots=1, num_digits=0, num_hyphens=0, num_underscores=0,
has_at_symbol=0, has_ip_address=0, domain_length=12, all kw_*=0,
keyword_hit_count=0, digit_ratio=0.0, alpha_ratio=1.0
```

**Tranco bare-domain subset:** 552,323 rows (69.1% of Tranco; 64.9% of full train) match  
`url_length = domain_length ∧ num_dots = 1 ∧ num_digits = 0 ∧ num_hyphens = 0`.  
This subset has only **176** unique feature vectors.

### Source-stratified uniqueness (train.csv)

| Source | Rows | Share of train | Unique feature vectors | Vector uniqueness rate |
|--------|------|----------------|------------------------|------------------------|
| **Tranco** | 798,749 | 93.87% | **1,850** | **0.23%** |
| **PhishTank** | 52,119 | 6.13% | **14,285** | **27.4%** |

**93.87%** of rows contain no `/` character (bare-domain form). For Tranco, `domain_length` and `url_length` are **perfectly correlated** (r = 1.0).

### Adaptive corpus (Experiment A streams, 235,795 rows)

| Metric | Value |
|--------|-------|
| Unique feature vectors | 24,040 |
| Redundancy | 89.80% |
| Highest single-feature cardinality | `alpha_ratio` (3,234) |

Adaptive streams are phishing-heavy with longer URLs; redundancy is lower than Tranco-dominated train but still high.

## Mathematical Reasoning — Is 15,685 expected?

**Yes, given the constraints.**

1. **Effective dimensionality is far below 18.** At least three features (`domain_length` vs `url_length` on Tranco, `digit_ratio` vs `num_digits`, `keyword_hit_count` vs flags) do not add independent dimensions on large subsets.

2. **Keyword space caps at 29 patterns** (7 binary flags + derived count).

3. **Tranco bare domains** map hostname length + TLD dot pattern into a small lattice: for simple domains, `num_dots=1`, zero digits/hyphens, and `alpha_ratio≈1` leave **`domain_length` (≈ `url_length`) as the primary discriminator** — yielding O(length) distinct vectors per simple pattern, not O(URL count).

4. Many distinct hostnames (`google.com`, `amazon.com`, …) share identical lexical signatures when only length and dot count are measured.

\[
850{,}868 \text{ URLs} \rightarrow 15{,}685 \text{ vectors} \implies \text{average } \approx 54.2 \text{ URLs per vector}
\]

For Tranco-only rows the average is **431 URLs per vector** (798,749 / 1,850).

---

# Part 5 — Importance Analysis (Uniqueness Perspective)

## Features ranked by contribution to unique vectors

| Rank | Feature | Role |
|------|---------|------|
| 1 | `alpha_ratio` | Highest single-feature cardinality (2,702); largest first step in greedy build |
| 2 | `domain_length` | Largest leave-one-out loss (1,988); distinguishes hostname lengths |
| 3 | `digit_ratio` | Adds ~3,900 combinations after domain+alpha; functionally tied to `num_digits` |
| 4 | `num_hyphens` | Adds ~1,900 combinations in greedy order |
| 5 | `url_length` | Adds ~358 combinations once domain_length present; **redundant with domain_length on 100% of Tranco** |
| 6 | `num_dots` | Modest marginal gain (~188 LOO) |
| 7–18 | Remaining | Marginal or **zero** LOO gain (`kw_*`, `keyword_hit_count`, `num_digits`, `has_ip_address`) |

## Features contributing very little uniqueness

- **All seven `kw_*` flags** — 0 LOO impact (keyword space already summarized by ratios/length on this corpus).
- **`keyword_hit_count`** — derivable from flags; 0 LOO impact.
- **`num_digits`** — 0 LOO impact (encoded via `digit_ratio` + `url_length`).
- **`has_ip_address`** — 0 LOO impact (86 positive rows; pattern captured by other features).
- **`domain_length` on Tranco** — perfectly collinear with `url_length` (798,749 rows).

## Observations — Uniqueness vs predictive importance

This analysis measures **representation uniqueness only**, not SHAP/importance for classification. A feature can be predictive with low uniqueness (e.g. rare `has_ip_address`) or high uniqueness with weak label separation. Catalog v2 and Notebook 07 treat the 18 features as a **joint** predictive set; uniqueness analysis explains collision rate, not F1 contribution.

---

# Part 6 — Scientific Assessment

### 1. Is FE v2 intentionally designed to compress URLs into a relatively small feature space?

**Yes.** Catalog v2 (`docs/research/feature_catalog_v2.md`) explicitly approved **18 cheap, interpretable, offline lexical/domain/keyword/statistical features** and deferred high-cardinality candidates (`url_entropy`, `path_length`, `query_length`, `tld`, `num_subdomains`, etc.). The design prioritizes:

- Offline reproducibility
- Interpretability
- O(n) string scans at ~1M rows
- Avoidance of representation artefacts (e.g. rejected `is_https` for bare Tranco domains)

FE v2 canonicalization (`normalize_url`) is a **documented contract** that further merges URL variants before counting. Compression into a small feature space is an **architectural consequence**, not an accidental side effect.

### 2. Is the observed redundancy expected?

**Yes.** Given:

- 93.87% Tranco bare domains → **1,850** vectors for **798,749** rows
- ≤29 keyword patterns
- Functional dependencies among approved features
- 18 dimensions with many binary/low-cardinality components

98.16% redundancy on train and 89.80% on adaptive streams are **quantitatively consistent** with the frozen feature set and corpus composition. The full feature matrix audit (`reports/feature-engineering/feature_statistics.csv`, ~1.06M master rows) shows the same order of cardinality per feature.

### 3. Does the investigation reveal any implementation mistakes?

**No implementation errors were identified** that incorrectly reduce uniqueness beyond the published FE v2 contract.

Observed redundancies align with:

- Documented `normalize_url` rules
- Deterministic extractor definitions in `lexical.py`, `domain.py`, `keyword.py`, `statistical.py`
- Catalog-approved inclusion of derived features (`digit_ratio`, `keyword_hit_count`) despite known redundancy risk (Catalog §Research Discussion: *"Feature Analysis must drop redundant columns before modelling"* — a modelling note, not an extractor bug)

**Construct note (not a coding error):** `domain_length` duplicates `url_length` for all Tranco rows because bare domains contain no path. This is a **dataset–feature interaction** documented in Catalog v2 (representation confounding, RQ9).

### 4. Does the investigation reveal unnecessary information loss?

**Partially — by design, not by mistake.**

| Loss mechanism | Necessary? | Evidence |
|----------------|------------|----------|
| URL canonicalization | **Intentional** (FE v2 contract) | Documented in `utils.py`, `feature_engineering_design.md` |
| Exclusion of path/query/TLD/entropy features | **Intentional** (Catalog freeze) | 34 of 52 reviewed candidates not approved |
| Derived redundant columns in the 18-vector | **Catalog-approved**; flagged for later redundancy analysis | `digit_ratio`, `keyword_hit_count` |
| Float division | **Not lossy** beyond machine float | Ratios recover underlying counts exactly on train |

There is **no evidence of unnecessary loss from rounding, clipping, or hashing inside extractors**.

### 5. Would adding more features likely increase feature-space uniqueness? (Theoretical only)

**Yes — in principle.** Features deferred in Catalog v2 would add dimensions that FE v2 currently ignores:

| Deferred feature | Why uniqueness would increase |
|------------------|-------------------------------|
| `path_length`, `query_length`, `path_depth` | Distinguish URLs with identical hostname lexical counts |
| `tld` / `is_suspicious_tld` | Split bare domains sharing length/dot patterns |
| `url_entropy`, `host_entropy` | Capture character-sequence diversity within fixed lengths |
| `num_subdomains` | Finer structure than `num_dots` alone |

PhishTank rows (67.4% with `url_length > domain_length`) already show **27.4%** vector uniqueness vs **0.23%** for Tranco — demonstrating that **URL structure not captured by hostname-level counts** is where collisions concentrate.

**Theoretical caveat:** More features increase uniqueness only if they encode aspects **not deterministically implied** by existing features on the corpus. Replacing `num_dots` with `num_subdomains` might add less than path/TLD features for bare domains.

---

# Unknowns

1. **Exact collision rate on the full 1.06M-row master matrix** vs ML train split — train.csv statistics used here; full-matrix `feature_statistics.csv` shows similar per-feature cardinalities but was not recomputed for global unique-vector count in this investigation.

2. **Whether Notebook 07 / XGBoost training deduplicated** feature-identical rows — outside FE v2; training uses all rows in `train.csv`.

3. **Predictive (not uniqueness) value** of collision-heavy vectors — many URLs sharing a vector may still share the same label; collision ≠ label conflict (confirmed 0 label conflicts on URL overlap in prior adaptive investigation).

4. **FE v1 ablation cardinality** — not recomputed; FE v2 adds canonicalization which merges an additional 1,056 URL pairs beyond FE v1.

---

# Conclusions

| Question | Conclusion |
|----------|------------|
| **Why so few unique vectors?** | FE v2 uses 18 mostly low-resolution features on a corpus dominated by structurally similar Tranco bare domains; several features are functionally redundant; URL canonicalization merges variants; high-cardinality features were deliberately excluded. |
| **Expected?** | **Yes** — redundancy is a predictable property of the frozen catalog and dataset mix. |
| **Implementation mistakes?** | **None identified** beyond documented design. |
| **Unnecessary information loss?** | **No extractor-level loss**; intentional loss from canonicalization and coarse feature selection. |
| **Would richer features increase uniqueness?** | **Theoretically yes** — path, query, TLD, and entropy dimensions would distinguish many URLs that currently share hostname-length signatures. |

**Primary mechanistic account:** For ~65% of the training set, URLs differ only in hostname characters while FE v2 records essentially **`(hostname_length, num_dots=1, alpha_ratio≈1, no lure keywords)`** — mapping hundreds of thousands of distinct domains into hundreds of feature vectors. The adaptive corpus is more diverse (24,040 unique vectors / 235,795 rows) but operates under the same 18-feature contract.

---

*Investigation performed from frozen FE v2 implementation (`src/feature_engineering/`), Catalog v2 documentation, and `datasets/ml/train.csv`. No code was modified. No new features were proposed or implemented.*
