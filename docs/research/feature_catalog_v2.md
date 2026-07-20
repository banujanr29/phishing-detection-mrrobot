# Feature Catalog v2: Frozen Feature Engineering Specification

**Project:** Adaptive Phishing Detection Framework  
**Document type:** Official feature freeze for Notebook 04  
**Version:** `2.0.0`  
**Date:** 2026-07-20  
**Replaces:** `docs/research/feature_catalog.md` (v1.0.0)  
**Evidence sources:** `notebooks/urls/03_eda.ipynb`, `reports/eda/*`  
**Master dataset:** `url_master_v1.0.0` (`datasets/processed/urls/url_dataset_processed.csv`)

---

## 1. Purpose

This document freezes every feature decision before implementation.

No feature may be implemented in Notebook 04 unless its Decision here is **Approved**.

Features marked **Evaluate Later** are deferred pending further analysis after the first feature matrix exists.  
Features marked **Rejected** must not be implemented in the offline URL pipeline.

All decisions below are supported by Notebook 03 EDA and/or Catalog v1 constraints confirmed by EDA (RQ8–RQ10, RQ9 biases).

---

## 2. Status Codes

| Status | Symbol | Meaning |
|--------|--------|---------|
| Approved | ✅ | Implement in Notebook 04 |
| Evaluate Later | ⚠ | Defer; do not implement in the first Feature Engineering pass |
| Rejected | ❌ | Do not implement in the offline URL modality |

---

## 3. Binding Constraints (from Master Dataset + EDA)

1. Features must be computable from the master row, primarily `url`, without mutating labels.
2. Tranco `url` values are **bare domains** (no scheme). Protocol cannot be compared fairly across classes.
3. `source` and `label` must never be used as predictive inputs (leakage).
4. Metadata may support evaluation and adaptive learning protocols, but not raw prediction.
5. Temporary scheme injection is allowed only inside parsers (`ensure_scheme_for_parsing`) and must never be written to the feature matrix as a claimed protocol observation.
6. Notebook 04 must not introduce features absent from this document.

---

## 4. Decision Legend (Field Definitions)

For every feature below:

| Field | Meaning |
|-------|---------|
| Literature Motivation | Why literature / UCI / project theory suggests usefulness |
| EDA Evidence | Empirical support from Notebook 03 / `reports/eda` |
| Implementation Complexity | Low / Medium / High |
| Expected Data Type | Boolean / Integer / Float / Categorical |
| Dependencies | Libraries or assets required |
| Computational Cost | Relative cost at ~1.06M rows |
| Leakage Risk | Risk of encoding label/provenance improperly |
| Offline Reproducibility | Deterministic without live network |
| Adaptive Learning Relevance | Value for temporal / adaptive protocols |
| Decision | ✅ / ⚠ / ❌ |
| Justification | Why this decision was frozen |

---

# 1. Lexical Features

### `url_length`

| Field | Value |
|-------|-------|
| Feature Name | `url_length` |
| Category | Lexical |
| Description | Character length of the stored `url` string. |
| Literature Motivation | Phishing URLs are often longer due to obfuscation and nested paths (UCI `URL_Length`). |
| EDA Evidence | Full-data means: phishing **58.0** vs legitimate **13.8**. Mann–Whitney significant; Cliff's δ ≈ **-0.975** (large). (`reports/eda`, RQ3) |
| Implementation Complexity | Low |
| Expected Data Type | Integer |
| Dependencies | None (string length) |
| Computational Cost | Low |
| Leakage Risk | Low (string property); medium interpretability risk due to URL-vs-domain confounding |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low (static lexical) |
| Decision | ✅ Approved |
| Justification | Strong, reproducible separation; core Priority-1 feature. Document representation confounding. |

### `num_dots`

| Field | Value |
|-------|-------|
| Feature Name | `num_dots` |
| Category | Lexical |
| Description | Count of `.` characters in the stored identifier. |
| Literature Motivation | Deep subdomain / label chains associated with phishing hosting. |
| EDA Evidence | Supported; large MWU effect magnitude (`rq8_candidate_evidence.csv`). |
| Implementation Complexity | Low |
| Expected Data Type | Integer |
| Dependencies | `re` or string count |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ✅ Approved |
| Justification | Clear lexical difference; cheap and deterministic. |

### `num_digits`

| Field | Value |
|-------|-------|
| Feature Name | `num_digits` |
| Category | Lexical |
| Description | Count of digit characters in the stored identifier. |
| Literature Motivation | Randomised hosts, campaign IDs, digit-heavy obfuscation. |
| EDA Evidence | Supported; large MWU effect (`rq8`, RQ4). |
| Implementation Complexity | Low |
| Expected Data Type | Integer |
| Dependencies | `re` |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ✅ Approved |
| Justification | Strong phishing skew; Priority-1 core lexical feature. |

### `num_hyphens`

| Field | Value |
|-------|-------|
| Feature Name | `num_hyphens` |
| Category | Lexical |
| Description | Count of `-` characters. |
| Literature Motivation | Hyphenated brand look-alikes (UCI `Prefix_Suffix`). |
| EDA Evidence | Supported; medium MWU effect (`rq8`, RQ4). |
| Implementation Complexity | Low |
| Expected Data Type | Integer |
| Dependencies | String count |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ✅ Approved |
| Justification | Medium but consistent separation; inexpensive. |

### `num_underscores`

| Field | Value |
|-------|-------|
| Feature Name | `num_underscores` |
| Category | Lexical |
| Description | Count of `_` characters. |
| Literature Motivation | Underscores uncommon in clean hostnames; may signal generated paths. |
| EDA Evidence | Supported; sparse but class-skewed (`rq8`, RQ4). |
| Implementation Complexity | Low |
| Expected Data Type | Integer |
| Dependencies | String count |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ✅ Approved |
| Justification | Sparse signal retained because cost is negligible and literature-aligned. |

### `num_special_chars`

| Field | Value |
|-------|-------|
| Feature Name | `num_special_chars` |
| Category | Lexical |
| Description | Count of non-alphanumeric characters excluding a frozen delimiter set. |
| Literature Motivation | Obfuscation / encoding abuse. |
| EDA Evidence | Likely aligned with lexical obfuscation; light dedicated stress-testing (`rq10`). |
| Implementation Complexity | Low |
| Expected Data Type | Integer |
| Dependencies | `re` |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ⚠ Evaluate Later |
| Justification | Definition of “special” must be frozen; defer until after core lexical set is stable. |

### `num_subdomains`

| Field | Value |
|-------|-------|
| Feature Name | `num_subdomains` |
| Category | Lexical |
| Description | Subdomain label count excluding registrable domain (PSL-aware). |
| Literature Motivation | UCI `having_Sub_Domain`; deep nesting linked to abuse. |
| EDA Evidence | Partial; needs PSL-aware parsing; `num_dots` is only a proxy (`rq8`). |
| Implementation Complexity | Medium |
| Expected Data Type | Integer |
| Dependencies | `tldextract` |
| Computational Cost | Medium |
| Leakage Risk | Low |
| Offline Reproducibility | Yes (with pinned public-suffix data) |
| Adaptive Learning Relevance | Low |
| Decision | ⚠ Evaluate Later |
| Justification | Correct extraction needs PSL; Priority-5 until suffix list versioning is fixed. |

### `is_https`

| Field | Value |
|-------|-------|
| Feature Name | `is_https` |
| Category | Lexical / Protocol |
| Description | Binary indicator that the stored scheme is `https`. |
| Literature Motivation | UCI SSL / HTTPS cues historically used in phishing detection. |
| EDA Evidence | Not reliable. Observed HTTPS rate ~0 for Tranco because domains have no scheme (`rq8`, RQ9). |
| Implementation Complexity | Low |
| Expected Data Type | Boolean |
| Dependencies | `urllib.parse` |
| Computational Cost | Low |
| Leakage Risk | High construct-validity risk (encodes data-construction artefact for Tranco) |
| Offline Reproducibility | Yes, but scientifically invalid across classes |
| Adaptive Learning Relevance | None for cross-source prediction |
| Decision | ❌ Rejected |
| Justification | **Special decision:** Preprocessing intentionally preserves original Tranco domains without assigning artificial HTTP or HTTPS. Protocol therefore cannot be consistently evaluated across all samples. Implementing `is_https` would teach the model a false protocol signal. |

### `has_ip_address`

| Field | Value |
|-------|-------|
| Feature Name | `has_ip_address` |
| Category | Lexical |
| Description | Host is an IPv4/IPv6 literal. |
| Literature Motivation | UCI `having_IP_Address`. |
| EDA Evidence | Sparse; phishing presence rate ≈ **0.0015** (`rq8`). Still a classic cue. |
| Implementation Complexity | Low–Medium |
| Expected Data Type | Boolean |
| Dependencies | `urllib.parse`, `re` |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ✅ Approved |
| Justification | Rare but high-precision cue; cheap to compute; no external dependency. |

### `has_at_symbol`

| Field | Value |
|-------|-------|
| Feature Name | `has_at_symbol` |
| Category | Lexical |
| Description | Presence of `@` in the identifier. |
| Literature Motivation | UCI `having_At_Symbol`; host obfuscation. |
| EDA Evidence | Sparse; phishing presence rate ≈ **0.0074** (`rq8`). |
| Implementation Complexity | Low |
| Expected Data Type | Boolean |
| Dependencies | String search |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ✅ Approved |
| Justification | Classic, offline-computable obfuscation indicator. |

### `has_double_slash_redirect`

| Field | Value |
|-------|-------|
| Feature Name | `has_double_slash_redirect` |
| Category | Lexical |
| Description | `//` appearing beyond the scheme delimiter. |
| Literature Motivation | UCI `double_slash_redirecting`. |
| EDA Evidence | Literature-supported; light dedicated EDA coverage (`rq10`). |
| Implementation Complexity | Low |
| Expected Data Type | Boolean |
| Dependencies | `urllib.parse` / `re` |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ⚠ Evaluate Later |
| Justification | Promising but under-tested in Notebook 03; Priority-5 experimental. |

### `is_shortened`

| Field | Value |
|-------|-------|
| Feature Name | `is_shortened` |
| Category | Lexical |
| Description | Host matches a curated URL-shortener list. |
| Literature Motivation | UCI `Shortining_Service`. |
| EDA Evidence | Literature-supported; light EDA coverage (`rq10`). |
| Implementation Complexity | Medium |
| Expected Data Type | Boolean |
| Dependencies | Versioned shortener host list |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes (if list is pinned in-repo) |
| Adaptive Learning Relevance | Medium (shortener ecosystems drift) |
| Decision | ⚠ Evaluate Later |
| Justification | Requires a frozen shortener list; defer to experimental pass. |

---

# 2. Domain Features

### `tld`

| Field | Value |
|-------|-------|
| Feature Name | `tld` |
| Category | Domain |
| Description | Public suffix / TLD via PSL-aware extraction. |
| Literature Motivation | TLD abuse patterns in phishing literature. |
| EDA Evidence | Promising; needs curated handling + PSL (`rq10`). |
| Implementation Complexity | Medium |
| Expected Data Type | Categorical |
| Dependencies | `tldextract` |
| Computational Cost | Medium |
| Leakage Risk | Low–Medium (high cardinality encoding choices) |
| Offline Reproducibility | Yes with pinned suffix list |
| Adaptive Learning Relevance | Medium (TLD abuse drifts over time) |
| Decision | ⚠ Evaluate Later |
| Justification | Priority-2 candidate after lexical core; encoding strategy must be frozen first. |

### `domain_length`

| Field | Value |
|-------|-------|
| Feature Name | `domain_length` |
| Category | Domain |
| Description | Character length of host / registrable domain. |
| Literature Motivation | Long concatenated brand+noise domains. |
| EDA Evidence | Host-length differs across classes; parse carefully for bare domains (`rq10`, RQ4). |
| Implementation Complexity | Low–Medium |
| Expected Data Type | Integer |
| Dependencies | `urllib.parse` (+ optional `tldextract`) |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ✅ Approved |
| Justification | Offline-computable domain signal with EDA support. |

### `is_suspicious_tld`

| Field | Value |
|-------|-------|
| Feature Name | `is_suspicious_tld` |
| Category | Domain |
| Description | Membership of TLD in a versioned high-abuse list. |
| Literature Motivation | Proposed abuse-prior feature. |
| EDA Evidence | Promising; depends on curated list + PSL (`rq10`). |
| Implementation Complexity | Medium |
| Expected Data Type | Boolean |
| Dependencies | `tldextract` + versioned TLD list |
| Computational Cost | Low–Medium |
| Leakage Risk | Low |
| Offline Reproducibility | Yes if list is pinned |
| Adaptive Learning Relevance | High (abuse lists drift; good for adaptive refresh) |
| Decision | ⚠ Evaluate Later |
| Justification | Deferred until TLD list versioning policy is defined. |

### `domain_token_count`

| Field | Value |
|-------|-------|
| Feature Name | `domain_token_count` |
| Category | Domain |
| Description | Number of host labels split on `.`. |
| Literature Motivation | Parser-light complement to subdomain count. |
| EDA Evidence | Related to `num_dots`; light dedicated stress-testing. |
| Implementation Complexity | Low |
| Expected Data Type | Integer |
| Dependencies | `urllib.parse` |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ⚠ Evaluate Later |
| Justification | Likely redundant with `num_dots` / `num_subdomains`; Priority-5. |

### `has_https_token_in_domain`

| Field | Value |
|-------|-------|
| Feature Name | `has_https_token_in_domain` |
| Category | Domain |
| Description | Literal token `https` appears deceptively in host/path text. |
| Literature Motivation | UCI `HTTPS_token` (string cue, not TLS state). |
| EDA Evidence | Computable from text without claiming TLS (`rq8`/`rq10`). |
| Implementation Complexity | Low |
| Expected Data Type | Boolean |
| Dependencies | `re` |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ⚠ Evaluate Later |
| Justification | Distinct from rejected `is_https`; defer to experimental pass after core lexical set. |

---

# 3. Path Features

### `path_length`

| Field | Value |
|-------|-------|
| Feature Name | `path_length` |
| Category | Path |
| Description | Character length of URL path. |
| Literature Motivation | Nested phishing kit paths. |
| EDA Evidence | Strong raw separation; near-zero on Tranco by construction (`rq8`, RQ4). |
| Implementation Complexity | Low–Medium |
| Expected Data Type | Integer |
| Dependencies | `urllib.parse` (+ temporary scheme helper) |
| Computational Cost | Medium at full scale |
| Leakage Risk | Medium (may encode representation artefact) |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ⚠ Evaluate Later |
| Justification | Confounded by bare-domain benign rows; Priority-2 experimental after core lexical features. |

### `query_length`

| Field | Value |
|-------|-------|
| Feature Name | `query_length` |
| Category | Path |
| Description | Character length of query string. |
| Literature Motivation | Tracking / payload-bearing queries. |
| EDA Evidence | Mostly phishing-only signal in this merge (`rq10`). |
| Implementation Complexity | Low–Medium |
| Expected Data Type | Integer |
| Dependencies | `urllib.parse` |
| Computational Cost | Medium |
| Leakage Risk | Medium (representation confounding) |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ⚠ Evaluate Later |
| Justification | Useful within phishing URLs; unfair vs Tranco domains in v1 matrix. |

### `num_params`

| Field | Value |
|-------|-------|
| Feature Name | `num_params` |
| Category | Path |
| Description | Count of query key-value pairs. |
| Literature Motivation | Complex application vs apex landing pages. |
| EDA Evidence | Sparse; phishing-skewed (`rq10`). |
| Implementation Complexity | Medium |
| Expected Data Type | Integer |
| Dependencies | `urllib.parse.parse_qs` |
| Computational Cost | Medium |
| Leakage Risk | Medium |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ⚠ Evaluate Later |
| Justification | Same confounding as other path features; defer. |

### `path_depth`

| Field | Value |
|-------|-------|
| Feature Name | `path_depth` |
| Category | Path |
| Description | Number of non-empty path segments. |
| Literature Motivation | Deep cloned site trees / phishing kits. |
| EDA Evidence | Full-data phishing mean path_depth ≈ **1.21** vs legitimate **0.00**; confounded (`rq4` outputs). |
| Implementation Complexity | Low–Medium |
| Expected Data Type | Integer |
| Dependencies | `urllib.parse` |
| Computational Cost | Medium |
| Leakage Risk | Medium–High (construction artefact risk) |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ⚠ Evaluate Later |
| Justification | Strong raw separation is not clean scientific evidence of phishing mechanism across this merge. |

### `has_fragment`

| Field | Value |
|-------|-------|
| Feature Name | `has_fragment` |
| Category | Path |
| Description | Non-empty URL fragment present. |
| Literature Motivation | Client-side phishing routers. |
| EDA Evidence | Light dedicated EDA coverage; Tranco typically fragment-free. |
| Implementation Complexity | Low |
| Expected Data Type | Boolean |
| Dependencies | `urllib.parse` |
| Computational Cost | Low |
| Leakage Risk | Medium |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ⚠ Evaluate Later |
| Justification | Priority-5 experimental; not required for first feature matrix. |

---

# 4. Keyword Features

### Core Keywords (✅ Approved)

EDA RQ5 tested lure keywords and found higher phishing presence with significant χ² tests; practical rates are modest, so features are retained as sparse binary indicators.

#### `kw_login`

| Field | Value |
|-------|-------|
| Feature Name | `kw_login` |
| Category | Keyword (Core) |
| Description | Case-insensitive presence of `login`. |
| Literature Motivation | Credential-harvesting lure token. |
| EDA Evidence | Higher phishing rates; group χ² support (RQ5). |
| Implementation Complexity | Low |
| Expected Data Type | Boolean |
| Dependencies | String search |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Medium (lure lexicon may drift) |
| Decision | ✅ Approved |
| Justification | Core lure token with EDA support; Priority-3. |

#### `kw_verify`

| Field | Value |
|-------|-------|
| Feature Name | `kw_verify` |
| Category | Keyword (Core) |
| Description | Presence of `verify`. |
| Literature Motivation | Urgency / verification narratives. |
| EDA Evidence | Higher phishing rates (RQ5). |
| Implementation Complexity | Low |
| Expected Data Type | Boolean |
| Dependencies | String search |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Medium |
| Decision | ✅ Approved |
| Justification | Core lure token; EDA-supported. |

#### `kw_secure`

| Field | Value |
|-------|-------|
| Feature Name | `kw_secure` |
| Category | Keyword (Core) |
| Description | Presence of `secure`. |
| Literature Motivation | False security signalling. |
| EDA Evidence | Higher phishing rates (RQ5). |
| Implementation Complexity | Low |
| Expected Data Type | Boolean |
| Dependencies | String search |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Medium |
| Decision | ✅ Approved |
| Justification | Core lure token; EDA-supported. |

#### `kw_account`

| Field | Value |
|-------|-------|
| Feature Name | `kw_account` |
| Category | Keyword (Core) |
| Description | Presence of `account`. |
| Literature Motivation | Account-centric social engineering. |
| EDA Evidence | Higher phishing rates (RQ5). |
| Implementation Complexity | Low |
| Expected Data Type | Boolean |
| Dependencies | String search |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Medium |
| Decision | ✅ Approved |
| Justification | Core lure token; EDA-supported. |

#### `kw_update`

| Field | Value |
|-------|-------|
| Feature Name | `kw_update` |
| Category | Keyword (Core) |
| Description | Presence of `update`. |
| Literature Motivation | “Update your details” narratives. |
| EDA Evidence | Included in EDA keyword battery with phishing-skewed rates (RQ5 / RQ10). |
| Implementation Complexity | Low |
| Expected Data Type | Boolean |
| Dependencies | String search |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Medium |
| Decision | ✅ Approved |
| Justification | Catalog v1 core lure set; EDA group support. |

#### `kw_bank`

| Field | Value |
|-------|-------|
| Feature Name | `kw_bank` |
| Category | Keyword (Core) |
| Description | Presence of `bank`. |
| Literature Motivation | Financial impersonation. |
| EDA Evidence | Included in EDA keyword battery (RQ5 / RQ10). |
| Implementation Complexity | Low |
| Expected Data Type | Boolean |
| Dependencies | String search |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Medium |
| Decision | ✅ Approved |
| Justification | Core financial lure token; offline and cheap. |

#### `kw_password`

| Field | Value |
|-------|-------|
| Feature Name | `kw_password` |
| Category | Keyword (Core) |
| Description | Presence of `password`. |
| Literature Motivation | Credential-reset phishing cues. |
| EDA Evidence | Included in EDA keyword battery (RQ5 / RQ10). |
| Implementation Complexity | Low |
| Expected Data Type | Boolean |
| Dependencies | String search |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Medium |
| Decision | ✅ Approved |
| Justification | Core credential lure token. |

#### `keyword_hit_count`

| Field | Value |
|-------|-------|
| Feature Name | `keyword_hit_count` |
| Category | Keyword (Core) |
| Description | Count of matched core lure keywords. |
| Literature Motivation | Aggregate intensity of weak individual cues. |
| EDA Evidence | Aggregate intensity useful; MWU support (RQ5 / RQ10). |
| Implementation Complexity | Low |
| Expected Data Type | Integer |
| Dependencies | Core keyword extractors |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Medium |
| Decision | ✅ Approved |
| Justification | Compact summary of core lexicon; Approve. |

### Experimental Keywords (⚠ Evaluate Later)

EDA tested additional tokens beyond Catalog v1 core set. These remain experimental until per-token lift is reviewed in Feature Analysis.

#### `kw_signin`

| Field | Value |
|-------|-------|
| Feature Name | `kw_signin` |
| Category | Keyword (Experimental) |
| Description | Presence of `signin`. |
| Literature Motivation | Login-variant lure token. |
| EDA Evidence | Included in EDA battery; weaker documentation than core tokens. |
| Implementation Complexity | Low |
| Expected Data Type | Boolean |
| Dependencies | String search |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Medium |
| Decision | ⚠ Evaluate Later |
| Justification | Experimental keyword; Priority-5 until Feature Analysis ranks token utility. |

#### `kw_confirm`

| Field | Value |
|-------|-------|
| Feature Name | `kw_confirm` |
| Category | Keyword (Experimental) |
| Description | Presence of `confirm`. |
| Literature Motivation | Confirmation / urgency narratives. |
| EDA Evidence | Included in EDA battery; weaker standalone documentation. |
| Implementation Complexity | Low |
| Expected Data Type | Boolean |
| Dependencies | String search |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Medium |
| Decision | ⚠ Evaluate Later |
| Justification | Experimental keyword; defer to Priority-5. |

---

# 5. Statistical Features

### `url_entropy`

| Field | Value |
|-------|-------|
| Feature Name | `url_entropy` |
| Category | Statistical |
| Description | Shannon entropy of characters over the stored identifier. |
| Literature Motivation | Randomised tokens / DGA-like strings. |
| EDA Evidence | Mean phishing **4.338** vs legitimate **3.241**; Cliff's δ ≈ **-0.983** (large). Pearson r(length, entropy): phishing **0.321**, legitimate **0.742** (RQ6). |
| Implementation Complexity | Medium |
| Expected Data Type | Float |
| Dependencies | `collections.Counter`, `math` |
| Computational Cost | Medium–High at full scale |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low–Medium |
| Decision | ⚠ Evaluate Later |
| Justification | Strong raw separation but high length correlation on legitimate rows; evaluate redundancy before approval. |

### `host_entropy`

| Field | Value |
|-------|-------|
| Feature Name | `host_entropy` |
| Category | Statistical |
| Description | Shannon entropy on host component only. |
| Literature Motivation | Isolate hostname randomness from path noise. |
| EDA Evidence | Plausible; not fully stress-tested in Notebook 03 (`rq10`). |
| Implementation Complexity | Medium |
| Expected Data Type | Float |
| Dependencies | `urllib.parse`, `math`, `collections` |
| Computational Cost | Medium–High |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ⚠ Evaluate Later |
| Justification | Priority-4/5 experimental until redundancy analysis vs `url_entropy`. |

### `digit_ratio`

| Field | Value |
|-------|-------|
| Feature Name | `digit_ratio` |
| Category | Statistical |
| Description | `num_digits / url_length` with safe division. |
| Literature Motivation | Length-normalised digit intensity. |
| EDA Evidence | Likely useful derivative of approved counts (`rq8`/`rq10`). |
| Implementation Complexity | Low |
| Expected Data Type | Float |
| Dependencies | Approved lexical counters |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ✅ Approved |
| Justification | Cheap normalised signal; Approve with redundancy checks later. |

### `alpha_ratio`

| Field | Value |
|-------|-------|
| Feature Name | `alpha_ratio` |
| Category | Statistical |
| Description | Proportion of alphabetic characters. |
| Literature Motivation | Complements digit ratio. |
| EDA Evidence | Likely useful normalised lexical intensity (`rq8`/`rq10`). |
| Implementation Complexity | Low |
| Expected Data Type | Float |
| Dependencies | String character class counts |
| Computational Cost | Low |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ✅ Approved |
| Justification | Complements digit ratio; offline and deterministic. |

### `vowel_consonant_ratio`

| Field | Value |
|-------|-------|
| Feature Name | `vowel_consonant_ratio` |
| Category | Statistical |
| Description | Vowels/consonants ratio on host alphanumerics. |
| Literature Motivation | Proposed non-linguistic hostname detector. |
| EDA Evidence | Plausible; not fully stress-tested (`rq10`). |
| Implementation Complexity | Medium |
| Expected Data Type | Float |
| Dependencies | `urllib.parse`, character class logic |
| Computational Cost | Medium |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ⚠ Evaluate Later |
| Justification | Experimental Priority-4/5. |

### `char_continuity_rate`

| Field | Value |
|-------|-------|
| Feature Name | `char_continuity_rate` |
| Category | Statistical |
| Description | Longest identical-character run / length. |
| Literature Motivation | Padding / repeated separators. |
| EDA Evidence | Plausible; not fully stress-tested (`rq10`). |
| Implementation Complexity | Medium |
| Expected Data Type | Float |
| Dependencies | String scan |
| Computational Cost | Medium |
| Leakage Risk | Low |
| Offline Reproducibility | Yes |
| Adaptive Learning Relevance | Low |
| Decision | ⚠ Evaluate Later |
| Justification | Experimental; defer until core set exists. |

---

# 6. Metadata Features

Metadata is **not approved as prediction variables**.  
Classification for remaining project use:

### Evaluation Support

| Feature Name | Role | Decision |
|--------------|------|----------|
| `phish_target_brand` (`target`) | Brand-stratified error analysis / reporting | ⚠ Evaluate Later (non-predictive) |
| `verified` | Data-quality filter for future PhishTank refreshes | Protocol Metadata |
| `online` | Liveness snapshot filter | Protocol Metadata |

### Adaptive Learning Support

| Feature Name | Role | Decision |
|--------------|------|----------|
| `submission_time` | Chronological splits / drift protocols | Adaptive Learning Support (non-predictive) |
| `verification_time` | Ordering / latency diagnostics | Adaptive Learning Support (non-predictive) |
| `verification_latency_hours` | Process/quality diagnostic | ⚠ Evaluate Later (non-predictive) |

### Protocol Metadata

| Feature Name | Role | Decision |
|--------------|------|----------|
| `source` | Provenance stratification; **never** a model input | Protocol Metadata |
| `tranco_rank` (`rank`) | Benign sampling weights / popularity prior | Adaptive Learning / Sampling Support (non-predictive) |

### Explicit predictive rejection

| Feature Name | Category | Decision | Justification |
|--------------|----------|----------|---------------|
| `submission_time` as predictor | Metadata | ❌ Rejected (predictive use) | Temporal leakage / collection-window correlation (RQ7, RQ9) |
| `verification_time` as predictor | Metadata | ❌ Rejected (predictive use) | Same as above |
| `tranco_rank` as predictor | Metadata | ❌ Rejected (predictive use) | Missing for phishing; popularity artefact (RQ7, RQ9) |
| `phish_target_brand` as predictor | Metadata | ❌ Rejected (predictive use) | High cardinality / phishing-only; leakage risk (RQ7) |

---

# 7. Rejected External Features

All remain ❌ Rejected for the offline URL modality (Catalog v1 + EDA RQ8/RQ9/RQ10).

| Feature Name | Category | Description | Literature Motivation | EDA Evidence | Implementation Complexity | Expected Data Type | Dependencies | Computational Cost | Leakage Risk | Offline Reproducibility | Adaptive Learning Relevance | Decision | Justification |
|--------------|----------|-------------|----------------------|--------------|---------------------------|--------------------|--------------|---------------------|--------------|-------------------------|-----------------------------|----------|---------------|
| `domain_registration_length` | Host | WHOIS registration duration | UCI tenure prior | Out of scope | High | Float | WHOIS service | High | Medium | No | Medium | ❌ Rejected | Live WHOIS violates offline reproducibility |
| `age_of_domain` | Host | Domain age | Young domains over-represent phishing | Out of scope | High | Float | WHOIS | High | Medium | No | High | ❌ Rejected | External dependency |
| `dns_record_present` | Host | DNS resolution success | Missing DNS cue | Out of scope | High | Boolean | Live DNS | High | Medium | No | Medium | ❌ Rejected | Non-deterministic live network |
| `web_traffic_proxy` | Host | External traffic score | Popularity beyond Tranco | Out of scope | High | Float | Third-party API | High | Medium | No | Medium | ❌ Rejected | External API |
| `page_rank_proxy` | Host | Authority score | Graph authority | Out of scope | High | Float | Third-party | High | Medium | No | Low | ❌ Rejected | External API |
| `google_index` | Host | Index membership | Ephemeral phishing hosts | Out of scope | High | Boolean | Search API | High | Medium | No | Medium | ❌ Rejected | External API |
| `favicon_brand_match` | Content | Favicon consistency | Brand spoofing | Out of scope | High | Boolean | HTTP fetch + image logic | High | Low | No | Low | ❌ Rejected | Live content required |
| `iframe_present` | Content | HTML iframe usage | Hidden framing | Out of scope | High | Boolean | HTML fetch/parse | High | Low | No | Low | ❌ Rejected | Live content required |
| `right_click_disabled` | Content | Scripted UI restriction | Anti-inspection | Out of scope | High | Boolean | HTML/JS fetch | High | Low | No | Low | ❌ Rejected | Live content required |

---

## Implementation Priority

### Priority 1 — Core lexical features
`url_length`, `num_dots`, `num_digits`, `num_hyphens`, `num_underscores`, `has_at_symbol`, `has_ip_address`

### Priority 2 — Domain and path features
**Approved now:** `domain_length`  
**Evaluate Later:** `tld`, `is_suspicious_tld`, `domain_token_count`, `has_https_token_in_domain`, `path_length`, `path_depth`, `query_length`, `num_params`, `has_fragment`

### Priority 3 — Keyword features
**Core Approved:** `kw_login`, `kw_verify`, `kw_secure`, `kw_account`, `kw_update`, `kw_bank`, `kw_password`, `keyword_hit_count`  
**Experimental Evaluate Later:** `kw_signin`, `kw_confirm`

### Priority 4 — Statistical features
**Approved now:** `digit_ratio`, `alpha_ratio`  
**Evaluate Later:** `url_entropy`, `host_entropy`, `vowel_consonant_ratio`, `char_continuity_rate`

### Priority 5 — Experimental features
`num_special_chars`, `is_shortened`, `has_double_slash_redirect`, `num_subdomains`, experimental keywords, deferred path/TLD features after Priority 1–3 stabilise.

---

## Summary Table

| Category | Candidate (v1 reviewed) | Approved | Evaluate Later | Rejected | Total |
|----------|------------------------:|---------:|---------------:|---------:|------:|
| Lexical | 13 | 7 | 5 | 1 | 13 |
| Domain | 5 | 1 | 4 | 0 | 5 |
| Path | 5 | 0 | 5 | 0 | 5 |
| Keyword | 10 | 8 | 2 | 0 | 10 |
| Statistical | 6 | 2 | 4 | 0 | 6 |
| Metadata (predictive) | 4 | 0 | 0 | 4 | 4 |
| Rejected External Features | 9 | 0 | 0 | 9 | 9 |
| **Total** | **52*** | **18** | **20** | **14** | **52** |

\*Includes Catalog v1 features plus EDA-tested experimental keywords (`kw_signin`, `kw_confirm`) and `url_entropy` counted under Statistical. Metadata predictive uses are counted under Rejected even though the same fields remain available as protocol/evaluation supports.

### Output Feature Set Estimate

```text
Catalog v1 + EDA extensions
        ↓
   Reviewed features (52 accounted above)
        ↓
   Approved for Notebook 04 first pass: 18
        ↓
   Final expected feature count (first matrix): ~18
   (+ identity columns url/label/source retained for join/audit, not as model inputs)
```

---

## Research Discussion

### Why some features were rejected
HTTPS was rejected because protocol cannot be consistently measured after preserving bare Tranco domains. WHOIS/DNS/HTML features were rejected because they violate offline reproducibility. Raw metadata predictors were rejected for leakage and construct-validity risks, while remaining available for evaluation and adaptive-learning protocols.

### Trade-offs
Approving only cheap lexical/keyword features maximises reproducibility and interpretability but may under-represent host reputation. Keeping path features in Evaluate Later avoids over-claiming discriminative power that is partly an artefact of dataset construction.

### Feature redundancy
`url_entropy` correlates with length (legitimate Pearson r ≈ 0.742; phishing ≈ 0.321). `digit_ratio`/`alpha_ratio` derive from counts and length. Feature Analysis must drop redundant columns before modelling.

### Offline reproducibility
Approved features depend only on local string parsing and pinned optional assets (`tldextract` data, shortener lists) when Evaluate features are later promoted.

### Interpretability
All Approved features are human-readable counts/ratios/flags — suitable for dissertation explanation and later explainability work.

### Computational efficiency and scalability
Priority-1 lexical features are O(n) string scans and scale cleanly to ~1.06M rows. Entropy and full URL parses are more expensive and remain Evaluate/controlled.

### Adaptive learning compatibility
Rejected predictive metadata still enables chronological protocols. Approved lexical features are timestamp-agnostic and remain stable under temporal splits; keyword lexicons may need adaptive refresh.

### Expected usefulness during model training
The Approve set should provide a strong, interpretable baseline under imbalance-aware metrics. Evaluate path features may inflate offline metrics via representation artefacts; treat with ablation studies.

---

## Document Authority

This catalog is the **official freeze** for Notebook 04.

- No new features may be introduced during implementation.
- Feature definitions here are binding.
- Status changes require a new catalog version (v2.x) with EDA/FE evidence.

**Document status:** Frozen for Feature Engineering blueprint use. No feature values extracted in this document.

---

## Project Freeze Status

| Artefact | Status |
|----------|--------|
| Notebook 03 | Frozen |
| Feature Catalog v2 | Frozen |
| Feature Engineering Design | Frozen |
| Notebook 04 | Pending Implementation |

No new features may be introduced without updating Feature Catalog v2.
