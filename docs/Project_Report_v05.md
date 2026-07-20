# Project Report v05

**Project:** Adaptive Phishing Detection Framework  
**Milestone:** Feature Engineering Package Implementation: 18 Approved Features + Validator + Pipeline + V&V Freeze  
**Date:** 2026-07-20 (UTC)  
**Branch:** `feature/url-pipeline`  
**Author:** Banujan Ravishankar  

---

## 1. Executive Summary

This milestone implements and freezes the URL Feature Engineering software package that materialises Feature Catalog v2 Approved features in reusable Python modules.

Work completed since Project Report v04 (EDA + Catalog v2 + FE Design freeze):

1. **Package scaffold** under `src/feature_engineering/` with constants, utils, extractors, validator, and pipeline.
2. **Production extractors** for all **18 Approved** features: Lexical (7), Domain (1), Keyword (8), Statistical (2).
3. **Quality gate** (`validator.py`) for schema lock, dtypes, ranges, and cross-feature consistency — without computing or repairing features.
4. **Orchestration pipeline** with fail-fast policy: Lexical → Domain → Keyword → Statistical (lexical reuse), ordered to `APPROVED_MODEL_FEATURES`.
5. **Shared helpers refactor** into `utils.py` (scheme injection, hostname extraction, IP checks, safe division, URL validation).
6. **Catalog alignment fixes:** statistical features restored to `digit_ratio` / `alpha_ratio`; `has_ip_address` extended to IPv4 **and** IPv6 via `ipaddress.ip_address()`.
7. **Full V&V audit** of the package against Catalog v2, FE Design, Master Dataset Spec, and `constants.py` (overall compliance **8.7 / 10**; **0 critical defects**).

**Master identity unchanged:** `url_master_v1.0.0`; rows=1,064,586; phishing=65,210; benign=999,376; ratio ≈ 15.326 : 1; SHA-256 `8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e`.

**Phase status:** Feature Engineering **package** is frozen and ready for Notebook 04. Notebook 04 I/O (load master → matrix → `url_features_v1.csv`) remains pending.

---

## 2. Objectives Completed

1. Create a research-grade Feature Engineering package aligned to Catalog v2 / FE Design.
2. Implement exactly the 18 Approved engineered features (no Evaluate Later / Rejected items).
3. Support single-URL and batch extraction for notebooks, future REST inference, and adaptive learning reuse.
4. Enforce schema and value quality gates without mutating features.
5. Document fail-fast orchestration (no partial vectors, sentinels, or skipped rows).
6. Complete an internal V&V audit before freezing the package for Notebook 04.

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `src/feature_engineering/__init__.py` | Public package API |
| `src/feature_engineering/constants.py` | Catalog v2 schema lock (18 features + identity) |
| `src/feature_engineering/utils.py` | Shared helpers |
| `src/feature_engineering/lexical.py` | Priority-1 lexical extractor |
| `src/feature_engineering/domain.py` | Priority-2 domain extractor |
| `src/feature_engineering/keyword.py` | Priority-3 keyword extractor |
| `src/feature_engineering/statistical.py` | Priority-4 statistical extractor |
| `src/feature_engineering/validator.py` | Quality gate |
| `src/feature_engineering/pipeline.py` | Orchestration (fail-fast) |
| `src/__init__.py` | Namespace package root |
| `docs/report-figures/v05/*.png` | Milestone diagrams |
| `docs/Project_Report_v05.md` / `.pdf` | This report |
| `scripts/generate_project_report_v05*.py` | Figure + PDF generators |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `lexical.py` | Implemented 7 features; refined validation/logging; IPv4+IPv6 IP detection; utils imports |
| `domain.py` | Implemented `domain_length`; re-exports `ensure_scheme_for_parsing` |
| `keyword.py` | Implemented 7 flags + `keyword_hit_count` from `CORE_KEYWORDS` |
| `statistical.py` | Implemented `digit_ratio` / `alpha_ratio` with optional lexical reuse |
| `validator.py` | Full schema/value/cross-check quality gate |
| `pipeline.py` | Orchestration + fail-fast documentation |
| `utils.py` | Shared helpers extracted from duplicated private functions |
| Research docs (v04 era) | Catalog v2 / FE Design already frozen; not redefined in this milestone |

Prior reports (`Project_Report_v02`–`v04`) are retained and not overwritten.

---

## 5. Technical Implementation

### 5.1 Package architecture

```text
constants.py / utils.py
        ↓
lexical → domain → keyword → statistical
        ↓
pipeline.py (orchestrate, order, optional validate)
        ↓
validator.py (quality gate only)
```

Path extraction remains omitted (zero Approved path features).

### 5.2 Approved feature inventory (implemented)

**Lexical (7):** `url_length`, `num_dots`, `num_digits`, `num_hyphens`, `num_underscores`, `has_at_symbol`, `has_ip_address`  
**Domain (1):** `domain_length`  
**Keyword (8):** `kw_login`, `kw_verify`, `kw_secure`, `kw_account`, `kw_update`, `kw_bank`, `kw_password`, `keyword_hit_count`  
**Statistical (2):** `digit_ratio`, `alpha_ratio`

Identity columns retained for audit/joins only: `url`, `label`, `source`.

### 5.3 Algorithms and helpers

| Concern | Approach |
|---------|----------|
| Temporary scheme | `ensure_scheme_for_parsing` injects `http://` only when scheme missing (never a protocol feature) |
| Hostname | `urllib.parse.urlparse(...).hostname` (excludes userinfo/port) |
| IP literals | `ipaddress.ip_address` for IPv4 and IPv6 |
| Keywords | Case-insensitive substring match; hit count = distinct matches |
| Ratios | `safe_divide` with `0.0` sentinel + warning on zero length |
| Validation | Exact schema; int/bool/float contracts; ranges; keyword sum; ratio sum ≤ 1 |

### 5.4 Public orchestration APIs

- `extract_features_single(url, *, validate=False)`
- `extract_features_batch(urls, *, validate=False)` → DataFrame
- `build_feature_matrix(master_frame, *, validate=False)` → identity + 18 features
- `run_feature_engineering_pipeline(...)` intentionally raises `NotImplementedError` (CSV I/O deferred to Notebook 04)

### 5.5 V&V audit outcome

| Dimension | Score |
|-----------|------:|
| Architecture | 9.0 |
| Feature definitions | 9.5 |
| Integration | 8.5 |
| Code quality | 8.5 |
| Research alignment | 9.0 |
| Overall compliance | 8.7 |

Critical defects: **0**. Package judged ready to freeze for Notebook 04.

---

## 6. Research Decisions

1. Implement **only** Catalog v2 Approved features; never invent Evaluate Later items in code.
2. Statistical freeze remains `digit_ratio` + `alpha_ratio` (temporary prompt drift to other ratios was reverted).
3. `has_ip_address` must match Catalog: IPv4 **and** IPv6 host literals.
4. Pipeline is fail-fast: preprocessing-valid URLs expected; extractor exceptions propagate.
5. Validator never repairs features; Notebook 04 owns load/export and dtype restoration after CSV.
6. Identity columns are never predictive inputs.
7. Shared helpers consolidated in `utils.py` without behaviour change.
8. End-to-end CSV export remains outside the orchestration module by design.

---

## 7. Challenges Encountered

1. Prompt/catalog mismatch on statistical features (`special_char_ratio` / `average_token_length` vs frozen `alpha_ratio`).
2. Initial `has_ip_address` implemented as IPv4-only while Catalog required IPv4/IPv6.
3. Duplicated private helpers across extractors before `utils.py` refactor.
4. Cross-extractor failure modes (lexical can succeed where domain cannot parse a host) requiring an explicit fail-fast policy.
5. Empty `04_feature_engineering.ipynb` placeholder vs implemented package (notebook still pending).
6. Strict bool validation vs potential CSV round-trip coercion (operational risk for Notebook 04).

---

## 8. Solutions Implemented

1. Restored statistical extractor to Catalog v2 Approved pair; documented authority order.
2. Upgraded IP detection to `ipaddress.ip_address()`.
3. Refactored shared helpers into `utils.py`; kept `ensure_scheme_for_parsing` re-export for public API stability.
4. Documented fail-fast contract in pipeline module and function docstrings.
5. Built validator schema/value/cross-check gate with machine-readable reports.
6. Completed package V&V audit with scored dimensions and freeze recommendation.

---

## 9. Screenshots / Diagrams

Milestone diagrams (`docs/report-figures/v05/`):

- `v05_progress_timeline.png`
- `v05_package_architecture.png`
- `v05_approved_feature_set.png`
- `v05_pipeline_failfast_flow.png`
- `v05_vv_audit_scores.png`

Selected figures are embedded in the PDF edition of this report.

---

## 10. Next Development Tasks

1. Implement `notebooks/urls/04_feature_engineering.ipynb` (replace empty placeholder).
2. Load `url_master_v1.0.0` master CSV; verify SHA-256 `8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e`.
3. Call `build_feature_matrix` / batch extraction at full scale (~1,064,586 rows).
4. Run `validate_feature_schema` + `validate_feature_values` **in-memory before export**.
5. Export `datasets/processed/urls/url_features_v1.csv` plus validation/statistics reports under `reports/feature-engineering/`.
6. Proceed to Feature Analysis & Selection (Notebook 05 preparation pipeline).
7. Optionally tidy package exports / remove unused `utils` placeholders in a maintenance pass.
8. Issue Project Report v06 after Notebook 04 feature-matrix export completes.

---

## 11. Version History

| Version | Location | Milestone |
|---------|----------|-----------|
| v01 | `progress-report/…v1.pdf` | Initial progress snapshot |
| v02 | `docs/Project_Report_v02.pdf` | Dataset Study + scaffolding |
| v03 | `docs/Project_Report_v03.pdf` | Preprocessing + Catalog v1 + master |
| v04 | `docs/Project_Report_v04.pdf` | EDA + Catalog v2 + FE Design freeze |
| **v05** | `docs/Project_Report_v05.pdf` (this document) | FE package implementation + V&V freeze |

---

## 12. Images (separate PNG assets)

All newly generated milestone diagrams for this report are stored under:

`docs/report-figures/v05/`

Prior report figures under `docs/report-figures/v04/` and `reports/eda/` are retained.

---

*Generated for the Adaptive Phishing Detection Framework final-year research project. Previous reports are retained and not overwritten. Suitable for dissertation methodology / progress chapters.*
