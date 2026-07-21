# Feature Engineering Design Specification

**Project:** Adaptive Phishing Detection Framework  
**Document type:** Software architecture / Notebook 04 blueprint  
**Version:** `1.0.0`  
**Date:** 2026-07-20  
**Authority:** Must be followed by Notebook 04 without introducing new features or redefining Approved features  
**Governing catalog:** `docs/research/feature_catalog_v2.md`  
**Evidence basis:** `notebooks/urls/03_eda.ipynb`, `reports/eda/*`  
**Master dataset:** `url_master_v1.0.0` — `datasets/processed/urls/url_dataset_processed.csv`

---

## 1. Purpose

This document designs Notebook 04 (**Feature Engineering**) before any implementation.

It is an architecture and process specification only.

- No Python code  
- No pseudocode  
- No feature extraction  
- No machine learning  
- No model training  

Notebook 04 must implement **only** features marked ✅ Approved in Feature Catalog v2, unless a later catalog revision explicitly promotes Evaluate Later items.

---

## 2. Objectives

| Objective | Description |
|-----------|-------------|
| Goals | Transform each master-dataset row into a deterministic, offline, auditable feature vector composed solely of Approved features. |
| Scope | URL modality only; offline string/domain parsing; no live network; no HTML/WHOIS/DNS fetches. |
| Inputs | Master CSV + Feature Catalog v2 Approved set + this design document. |
| Outputs | Versioned feature matrix CSV, validation report, feature statistics, extraction summary. |
| Constraints | No new features; no definition drift; no label mutation; no balancing; no model fitting. |
| Validation | Row-level and column-level checks for nulls, types, ranges, parser failures, and schema lock. |
| Reproducibility | Pure, deterministic extractors; pinned dependencies; recorded dataset and catalog versions; fixed random seed only if sampling appears (sampling is not required for extraction). |

---

## 3. Goals

1. Materialise the frozen Approved feature set into a machine-readable matrix.
2. Preserve join keys (`url`, `label`, `source`) for audit and stratified evaluation — **not** as model inputs.
3. Guarantee offline, deterministic, dissertation-reproducible extraction at full master scale (~1.06M rows).
4. Emit validation and summary artefacts sufficient for Notebook 05 preparation.
5. Keep extractor modules backend-compatible for a future inference service.

---

## 4. Scope

### In scope
- Approved lexical, domain, keyword, and statistical features from Catalog v2 Priority 1–4 Approved items.
- Temporary scheme injection **inside parsers only** for bare domains.
- Feature matrix export and quality reports.

### Out of scope
- Evaluate Later features (unless a new catalog version promotes them).
- Rejected protocol, metadata-predictive, and external host/content features.
- EDA re-runs as a substitute for FE.
- Feature selection, model training, SHAP, resampling.

---

## 5. Inputs

| Input | Path / Reference | Requirement |
|-------|------------------|-------------|
| Master dataset | `datasets/processed/urls/url_dataset_processed.csv` | Read-only; verify SHA-256 against `master_dataset.md` |
| Feature freeze | `docs/research/feature_catalog_v2.md` | Only ✅ Approved features |
| This blueprint | `docs/research/feature_engineering_design.md` | Architecture authority |
| Optional pinned assets | In-repo lists only if an Approved feature needs them | Versioned; no network download at runtime |

**Approved feature set for first pass (18 features):**

**Priority 1 — Lexical (7)**  
`url_length`, `num_dots`, `num_digits`, `num_hyphens`, `num_underscores`, `has_at_symbol`, `has_ip_address`

**Priority 2 — Domain (1)**  
`domain_length`

**Priority 3 — Keywords (8)**  
`kw_login`, `kw_verify`, `kw_secure`, `kw_account`, `kw_update`, `kw_bank`, `kw_password`, `keyword_hit_count`

**Priority 4 — Statistical (2)**  
`digit_ratio`, `alpha_ratio`

---

## 6. Outputs

| Output | Intended path | Description |
|--------|---------------|-------------|
| Engineered feature matrix (FE v2, current) | `datasets/processed/urls/url_features_v2.csv` | One row per master row; identity + Approved features after URL canonicalization |
| Engineered feature matrix (FE v1, historical) | `datasets/processed/urls/url_features_v1.csv` | Ablation baseline; do not overwrite |
| Validation report | `reports/feature-engineering/feature_validation_report.json` | Pass/fail checks |
| Feature statistics | `reports/feature-engineering/feature_statistics.csv` | Per-feature descriptives |
| Extraction summary | `reports/feature-engineering/extraction_summary.json` | Counts, versions, hashes, timings |
| Optional decision mirror | `reports/feature-engineering/approved_features.csv` | Frozen name/type list actually extracted |

### FE v2 addendum (2026-07-21)

Official Feature Engineering contract `fe_v2_canonical`:

- Shared `normalize_url` runs inside `extract_features_single` before Catalog extractors.
- Rules: lowercase; strip `http://`/`https://`; strip leading `www.`; preserve host/path/query/fragment; drop ports; strip userinfo.
- Master dataset and NB01–NB03 remain protocol-preserving and unchanged.
- The 18 Approved feature **names** are unchanged; only input string representation changes.
- Pass `canonicalize=False` only for historical FE v1 ablation experiments.

---

## 7. Constraints

1. **Catalog lock:** no feature absent from Catalog v2; no Approved definition changes.
2. **Read-only master:** never write back to the master CSV.
3. **Offline only:** no live HTTP, DNS, WHOIS, or search APIs.
4. **Determinism:** identical inputs + catalog version ⇒ identical matrix (bit-stable where floating policy allows).
5. **No label transformation:** `label` copied through for supervised learning later; never used inside extractors.
6. **No resampling:** retain all master rows; imbalance handling is Notebook 05 territory.
7. **Parser purity:** `ensure_scheme_for_parsing` may be used internally; resulting synthetic schemes must not become exported protocol features.
8. **PEP8 / typing / logging:** implementation quality standards from project rules apply in Notebook 04 (not in this design doc).

---

## 8. High-Level Architecture

```text
Raw URLs (from master.url)
        ↓
   Validation
        ↓
   Feature Extraction
        ↓
   Feature Validation
        ↓
   Feature Statistics
        ↓
   Distribution Verification
        ↓
   Feature Matrix
        ↓
   CSV Export
```

Expanded view (Notebook 04 primary implementation):

```text
Master Row
   │
   ├─► Identity projection (url, label, source) ──────────────┐
   │                                                         │
   └─► FeatureExtractor                                      │
           │                                                 │
           ├─ LexicalFeatureExtractor                        │
           ├─ DomainFeatureExtractor                         │
           ├─ KeywordFeatureExtractor                        │
           └─ StatisticalFeatureExtractor                    │
                     │                                       │
                     ▼                                       │
              Feature Validator ◄────────────────────────────┤
                     │                                       │
                     ▼                                       │
              Feature Statistics + Distribution Verification │
                     │                                       │
                     ▼                                       │
              Feature Vector  +  Identity Columns ───────────┘
                     │
                     ▼
              Append to Feature Matrix → Export
```

> **Note:** Catalog v2 approves **zero** Path features. `PathFeatureExtractor` is therefore omitted from the primary Notebook 04 architecture and documented only under Future Extension Modules.

---

## 9. Module Design

### 9.1 FeatureExtractor (orchestrator)

| Aspect | Specification |
|--------|----------------|
| Responsibilities | Coordinate per-row extraction order; assemble the final vector; enforce Approved-only schema lock. |
| Inputs | Single master row (or batch of rows); catalog version identifier. |
| Outputs | Ordered feature vector + identity fields. |
| Dependencies | All specialist extractors; shared URL normalisation utility. |
| Validation | Output arity and names match frozen Approved list. |
| Error handling | On extractor failure: record row error, apply missing-value policy, continue batch if recoverable; fail hard on schema drift. |

### 9.2 LexicalFeatureExtractor

| Aspect | Specification |
|--------|----------------|
| Responsibilities | Compute Priority-1 lexical features from the stored `url` string without inventing schemes. |
| Inputs | Stored `url` string. |
| Outputs | `url_length`, `num_dots`, `num_digits`, `num_hyphens`, `num_underscores`, `has_at_symbol`, `has_ip_address`. |
| Dependencies | String ops; `re`; host parse via shared temporary-scheme helper for IP-literal checks only. |
| Validation | Non-negative integers; booleans in {0,1} or {False,True}; length ≥ 0. |
| Error handling | Empty URL should be impossible post-integrity; if encountered, mark row invalid. |

### 9.3 DomainFeatureExtractor

| Aspect | Specification |
|--------|----------------|
| Responsibilities | Compute Approved domain features from host component. |
| Inputs | Stored `url` (URL or bare domain). |
| Outputs | First pass: `domain_length` only. |
| Dependencies | Shared parser helper; optional `tldextract` only if later Approved domain features are promoted. |
| Validation | `domain_length` ≥ 0; host extractable after temporary scheme injection for bare domains. |
| Error handling | Parser failure → null per missing-value policy + validation flag. |

### 9.4 KeywordFeatureExtractor

| Aspect | Specification |
|--------|----------------|
| Responsibilities | Case-insensitive substring presence for Core Approved keywords; aggregate hit count. |
| Inputs | Stored `url` string. |
| Outputs | `kw_login`, `kw_verify`, `kw_secure`, `kw_account`, `kw_update`, `kw_bank`, `kw_password`, `keyword_hit_count`. |
| Dependencies | Frozen keyword list from Catalog v2 (no experimental tokens in first pass). |
| Validation | Booleans binary; hit count ∈ [0, 7] for core lexicon size. |
| Error handling | Missing URL → invalid row; never raise on non-match. |

### 9.5 StatisticalFeatureExtractor

| Aspect | Specification |
|--------|----------------|
| Responsibilities | Length-normalised ratios from lexical counts. |
| Inputs | Outputs of LexicalFeatureExtractor (or shared counters). |
| Outputs | `digit_ratio`, `alpha_ratio`. |
| Dependencies | Lexical counts; safe division policy. |
| Validation | Ratios in [0, 1]; define exact behaviour when length = 0 (should not occur). |
| Error handling | Division by zero → defined sentinel (document as 0.0) + validation warning. |

### 9.6 Shared parsing utility (non-feature)

| Aspect | Specification |
|--------|----------------|
| Responsibilities | Provide temporary scheme normalisation for parsers; never emit protocol features. |
| Inputs | Stored identifier string. |
| Outputs | Parse-ready string (ephemeral). |
| Dependencies | `urllib.parse`. |
| Validation | Must not alter persisted `url`. |
| Error handling | Empty input returns empty; callers decide invalidity. |

### 9.7 Future Extension Modules

The following module is **intentionally omitted** from Notebook 04 implementation because Feature Catalog v2 approves zero Path features. It remains part of the extensible architecture for a future catalog revision.

#### PathFeatureExtractor (reserved)

| Aspect | Specification |
|--------|----------------|
| Responsibilities | Reserved module for path/query features when Catalog status becomes Approved. |
| Inputs | Stored `url`. |
| Outputs | None in the current freeze; future outputs may include `path_length`, `path_depth`, `query_length`, `num_params`, `has_fragment` only after ✅ promotion. |
| Dependencies | `urllib.parse`, temporary scheme helper. |
| Validation | Defined only after Catalog promotion. |
| Error handling | Must not be invoked by Notebook 04 v1 orchestration. |
| Status | Future extension only — not part of the primary FeatureExtractor tree for Notebook 04. |

**Rationale for omission:** Including an empty path extractor in the primary tree would imply path features are in scope. Keeping the module under Future Extension Modules preserves extensibility without misleading implementers.

---

## 10. Feature Extraction Order

```text
Validate URL / identifier present
        ↓
Parse URL (temporary scheme if absent)
        ↓
Extract lexical features
        ↓
Extract domain features
        ↓
Extract keyword features
        ↓
Extract statistical features
        ↓
Validate outputs
        ↓
Compute feature statistics
        ↓
Verify distributions
        ↓
Create feature vector
        ↓
Append row (identity + model features)
```

Batch mode follows the same order per row (or vectorised equivalents that preserve semantics). Path extraction is absent from this order until Catalog v2 promotes path features.

---

## 11. Validation Strategy

| Failure mode | Detection | Response |
|--------------|-----------|----------|
| Missing URLs | Null/empty `url` | Fail integrity; do not extract |
| Malformed URLs | Parser exceptions / invalid host after temporary scheme | Apply missing-value policy; count in validation report |
| Null feature values | Any Approved feature null | Fail quality gate unless policy explicitly allows |
| Encoding issues | Non-decodable / unexpected dtypes on reload | Re-parse; fail if unresolved |
| Division by zero | `url_length == 0` for ratios | Defined sentinel + warning |
| Parser failures | `urlparse` / host extraction errors | Safe defaults + error counter |
| Unexpected TLDs | Only when TLD features later Approved | Map to `unknown` categorical bucket |
| IP parsing | Ambiguous host literals | Conservative `False` unless pattern matches frozen regex |

Quality gates before export:

1. Row count == master row count  
2. Column set == identity columns + Approved feature names (exact order frozen)  
3. No unexpected nulls in Approved features  
4. Boolean/integer/float dtype conformance  
5. Hash of output recorded  

---

## 12. Output Feature Matrix

| Property | Specification |
|----------|---------------|
| Rows | One per master row ≈ **1,064,586** |
| Expected shape | ≈ **(1,064,586 × 21)** including identity columns |
| Data types | Integers for counts/lengths; Booleans for indicators; Floats for ratios |
| CSV format | UTF-8, header row, comma-separated, no index column |
| Missing value policy | Approved features must be non-null after successful extraction; failed rows counted and either dropped only under documented quarantine policy or filled with frozen sentinels — default for v1: **fail hard on unexpected nulls** after extractors apply defined safe defaults |
| Versioning | See § Feature Matrix Versioning |

### Identity Columns

| Column | Purpose |
|--------|---------|
| `url` | Traceability to the master identifier |
| `label` | Supervised target for later modelling (not an engineered feature) |
| `source` | Provenance for stratified evaluation and audit |

**Purpose of identity columns:** audit, dataset joins, and traceability.

Identity columns must **never** be used as predictive inputs.

### Model Feature Columns

The 18 Approved engineered features (Catalog v2):

```text
url_length, num_dots, num_digits, num_hyphens, num_underscores,
has_at_symbol, has_ip_address,
domain_length,
kw_login, kw_verify, kw_secure, kw_account, kw_update, kw_bank, kw_password,
keyword_hit_count,
digit_ratio, alpha_ratio
```

### Expected Column Order (first pass)

```text
url, label, source,
url_length, num_dots, num_digits, num_hyphens, num_underscores,
has_at_symbol, has_ip_address,
domain_length,
kw_login, kw_verify, kw_secure, kw_account, kw_update, kw_bank, kw_password,
keyword_hit_count,
digit_ratio, alpha_ratio
```

---

## 13. Software Engineering Requirements

Every extractor must be:

| Property | Meaning |
|----------|---------|
| Pure | No hidden global mutation |
| Deterministic | Same input → same output |
| Offline | No network |
| Reproducible | Pinned logic and assets |
| Independent | Modules composable; limited shared parse utility allowed |
| Stateless | No cross-row memory inside extractors |
| Idempotent | Re-running extraction on the same inputs yields the same matrix |
| Thread-safe where practical | Safe for concurrent single-URL calls in a future service |
| Testable | Unit-testable with fixture URLs/domains |
| Easy to unit test | Small pure functions with explicit fixtures and expected vectors |
| Easy to benchmark | Timed batch extraction on fixed subsets for scalability evidence |
| Well documented | Google-style docstrings and module responsibility notes |
| Typed | Python type hints on public extractor interfaces |
| Reusable | Importable beyond the notebook |
| Future backend compatible | Suitable for API inference without retraining logic |
| Future deployment compatible | Same logic usable in batch jobs, notebooks, and services |

---

## 14. Feature Naming Standards

All engineered feature names must follow:

| Rule | Requirement |
|------|-------------|
| Case | `snake_case`, lowercase |
| Characters | No spaces; no special characters beyond underscore |
| Stability | Never rename after a matrix version is released |
| Clarity | Avoid ambiguous abbreviations |
| Derived names | Use descriptive names (e.g. `digit_ratio`, not `dr`) |

**Examples:** `url_length`, `digit_ratio`, `keyword_hit_count`

**Why stable names matter:** feature importance tables, SHAP explanations, model comparison across experiments, backend API contracts, and adaptive-learning iteration logs all depend on immutable column identities. Renaming after release breaks auditability.

---

## 15. Metadata Handling

Protocol metadata from the master dataset may be preserved in a separate **audit / protocol dataset** joined by `url`, but is **not** part of the model feature matrix.

### Protocol Metadata fields

| Field | Master column | Allowed use |
|-------|---------------|-------------|
| Submission time | `submission_time` | Chronological splits; drift protocols |
| Verification time | `verification_time` | Ordering / latency diagnostics |
| Brand target | `target` | Stratified evaluation reporting |
| Tranco rank | `rank` | Benign sampling weights / popularity prior |

**Clarifications:**

1. These fields must not appear among Model Feature Columns.
2. Adaptive learning experiments may reuse these fields later for protocols, not as raw predictors.
3. Identity columns (`url`, `label`, `source`) remain in the feature matrix for join/audit only; metadata listed above stays outside the predictive matrix unless a future catalog explicitly redesigns that boundary.

---

## 16. Feature Matrix Versioning

| Versioned file | Role |
|----------------|------|
| `url_features_v1.csv` | First Feature Engineering output (Catalog v2 Approved set) |
| `url_features_v2.csv` | Future feature revisions after Catalog promotions |
| `url_features_v3.csv` | Adaptive learning iterations / refreshed feature definitions |

Versioning guarantees reproducibility: every model experiment must cite the exact feature-matrix filename and its SHA-256. Prior versions are retained and never overwritten.

---

## 17. Feature Quality Verification

Notebook 04 must execute the following validation stage before declaring extraction complete:

```text
Feature Extraction
        ↓
Feature Validation
        ↓
Feature Statistics
        ↓
Distribution Verification
        ↓
Export
```

For **every** engineered model feature, verify and record:

| Check | Purpose |
|-------|---------|
| Minimum | Detect impossible negative counts / ratios |
| Maximum | Detect overflow or parser blow-ups |
| Mean | Sanity-check central tendency vs EDA expectations |
| Standard deviation | Detect collapsed or constant columns |
| Missing values | Ensure Approved features are populated |
| Unique values | Detect stuck constants or encoding bugs |
| Data type | Enforce Integer / Boolean / Float contracts |

These checks detect extraction bugs **before** Notebook 05 consumes the matrix.

---

## 18. Future Backend Compatibility

Every extractor must support:

| Mode | Consumer | Description |
|------|----------|-------------|
| Single URL extraction | Future REST APIs | One identifier → one feature vector |
| Batch extraction | Notebook 04 | Full master table → feature matrix |
| Streaming extraction | Adaptive learning loops | Incremental rows / windows over time |

Notebook 04 performs **batch extraction**. Future REST APIs perform **single URL extraction**. Adaptive learning performs **streaming extraction**. The extraction logic must therefore be reusable across all three modes without redefining features.

---

## 19. Notebook 04 Structure

Designed section order:

1. Introduction  
2. Objectives  
3. Imports  
4. Configuration  
5. Utilities (including temporary scheme helper)  
6. Feature Extractors (modular classes/functions per §9 primary tree)  
7. Feature Validation  
8. Feature Matrix Construction  
9. Feature Statistics & Distribution Verification  
10. Quality Checks  
11. Export  
12. Notebook Summary / Next Steps for Notebook 05  

---

## 20. Deliverables of Notebook 04

| Deliverable | Description |
|-------------|-------------|
| Notebook Output | Executed `04_feature_engineering.ipynb` with audit logs |
| Engineered Feature Matrix | `url_features_v1.csv` |
| Validation Report | Machine-readable pass/fail summary |
| Feature Statistics | Per-column descriptives on the extracted matrix |
| Extraction Summary | Versions, hashes, row/column counts, timings, error counts |

---

## 21. Notebook 05 Preparation

Notebook 05 (and/or a dedicated Feature Analysis notebook, if split) will consume `url_features_v1.csv`.

Notebook 05 must evaluate feature usefulness **before** model development.

Expected pipeline:

```text
Feature Matrix
      ↓
Quality Verification
      ↓
Correlation Analysis
      ↓
Redundancy Detection
      ↓
Mutual Information
      ↓
Model-based Feature Importance
      ↓
Feature Selection
      ↓
Final Training Dataset
```

Preparation rules:

1. Drop identity columns from model inputs (`url`, `source`); keep `label` as target only.  
2. Correlate Evaluate-holdouts only if promoted in a revised catalog.  
3. Watch redundancy between `url_length` and entropy/ratios.  
4. Use imbalance-aware metrics from the start.  
5. Chronological protocols must use PhishTank timestamps from the master join, not from invented benign times.  
6. Do not treat Feature Engineering export as automatically model-ready; selection is mandatory.

---

## 22. Validation (Notebook 04 Process Gate)

Before declaring Feature Engineering complete:

1. Master SHA matches `master_dataset.md`.  
2. Catalog version is `2.0.0` (or newer explicit freeze).  
3. Extracted columns match Approved list exactly.  
4. Row count matches master.  
5. Validation report shows zero unexpected nulls.  
6. Feature statistics and distribution verification completed for every model feature.  
7. Extraction summary written and versioned.

---

## 23. Reproducibility

| Control | Requirement |
|---------|-------------|
| Dataset identity | Verify master SHA-256 before extraction |
| Catalog identity | Record Feature Catalog v2 version in summary |
| Determinism | No randomness in Approved extractors |
| Environment | Use project virtualenv / `requirements.txt` |
| Artefact retention | Keep feature matrix + reports alongside notebook outputs |
| Auditability | Log extractor versions and error counts |

---

## 24. Pipeline After Feature Engineering

```text
url_dataset_processed.csv
        ↓
04_feature_engineering.ipynb
        ↓
url_features_v1.csv
        ↓
Feature Analysis & Selection (Notebook 05 preparation pipeline)
        ↓
Final Training Dataset
        ↓
05_model_training.ipynb (baselines)
        ↓
Adaptive Learning experiments (timestamp-aware protocols)
        ↓
Evaluation + Dissertation write-up
```

---

## 25. Expected Shape (First Feature Matrix)

| Item | Expectation |
|------|-------------|
| Rows | ≈ 1,064,586 |
| Identity columns | 3 (`url`, `label`, `source`) — audit/join only |
| Model feature columns | 18 Approved features |
| Total columns | ≈ 21 |
| File | `datasets/processed/urls/url_features_v1.csv` |

Identity columns must never be used as predictive inputs.

---

## Document Authority

This design document, together with Feature Catalog v2, is the **official blueprint** for all remaining URL-modality notebooks.

Notebook 04 must not:

- invent features,  
- change Approved definitions,  
- implement Rejected protocol/external/metadata predictors,  
- or silently promote Evaluate Later items.

Status promotions require Catalog v2.x revision with justification.

**Document status:** Architecture frozen for Feature Engineering implementation.

---

## Project Freeze Status

| Artefact | Status |
|----------|--------|
| Notebook 03 | Frozen |
| Feature Catalog v2 | Frozen |
| Feature Engineering Design | Frozen |
| Notebook 04 | Pending Implementation |

No new features may be introduced without updating Feature Catalog v2.
