# Project Report v04

**Project:** Adaptive Phishing Detection Framework  
**Milestone:** Exploratory Data Analysis + Feature Catalog v2 Freeze + Feature Engineering Design Blueprint  
**Date:** 2026-07-20 (UTC)  
**Branch:** `feature/url-pipeline`  
**Author:** Banujan Ravishankar  

---

## 1. Executive Summary

This milestone freezes the empirical and architectural foundation required before Feature Engineering begins.

Work completed since Project Report v03:

1. **Notebook 03 — Exploratory Data Analysis (EDA)** on the protocol-preserving master dataset (`url_master_v1.0.0`), answering RQ1–RQ10 with full-data statistics, controlled plot sampling (n=15,000, seed=42), Mann–Whitney U + Cliff’s δ, and χ² + Cramer’s V where appropriate.
2. **Feature Catalog v2 (`2.0.0`)** — official feature freeze translating EDA evidence into **18 Approved**, **20 Evaluate Later**, and **14 Rejected** decisions.
3. **Feature Engineering Design Specification** — Notebook 04 software architecture and process blueprint (no extraction yet), refined for maintainability: primary extractors exclude Path (zero Approved path features), identity vs model columns, metadata handling, matrix versioning, quality verification, backend compatibility, naming standards, and Project Freeze Status.

**Master identity unchanged:** rows=1,064,586; phishing=65,210; benign=999,376; ratio ≈ 15.326 : 1; SHA-256 `8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e`.

**Phase status:** Dataset Study, Preprocessing, EDA, Feature Catalog v2, and FE Design are **Frozen**. Notebook 04 Feature Engineering is **Pending Implementation**. No new features may be introduced without updating Feature Catalog v2.

---

## 2. Objectives Completed

### 2.1 Exploratory Data Analysis (Notebook 03)

1. Characterise class imbalance and source–label structure on the full master table.
2. Quantify lexical and structural contrasts (length, dots, digits, hyphens, underscores, symbols, IP literals).
3. Measure phishing keyword presence rates and aggregate hit intensity.
4. Assess statistical candidates (entropy; ratios deferred/approved per Catalog v2).
5. Profile PhishTank chronology, brand targets, and Tranco rank distribution for adaptive-learning protocols.
6. Produce candidate evidence (RQ8), bias/limitation register (RQ9), and FE recommendations (RQ10).
7. Export reproducible artefacts under `reports/eda/` without modifying the master CSV.

### 2.2 Feature Catalog v2 Freeze

1. Replace Catalog v1 candidate inventory with binding ✅ / ⚠ / ❌ decisions grounded in EDA.
2. Approve a minimal, offline, interpretable first-pass set of **18** features.
3. Defer path/TLD/experimental items that are promising but confounded or under-specified.
4. Reject HTTPS-as-feature, live WHOIS/DNS/HTML, and raw metadata predictors.
5. Record Project Freeze Status so Notebook 04 cannot invent features.

### 2.3 Feature Engineering Design Blueprint

1. Specify Notebook 04 inputs, outputs, constraints, and high-level architecture.
2. Define modular extractors aligned to Approved categories (Lexical, Domain, Keyword, Statistical).
3. Reserve `PathFeatureExtractor` under Future Extension Modules (not implemented in Notebook 04).
4. Separate Identity Columns from Model Feature Columns; forbid identity leakage.
5. Document metadata handling, feature-matrix versioning (`url_features_v1/v2/v3.csv`), quality verification, naming standards, SE requirements, backend single/batch/streaming compatibility, and Notebook 05 preparation pipeline.

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `notebooks/urls/03_eda.ipynb` | Full EDA notebook (executed; frozen) |
| `reports/eda/*.png` | RQ1–RQ7 visualisation figures |
| `reports/eda/eda_summary.json` | EDA run identity and artefact index |
| `reports/eda/rq8_candidate_evidence.csv` | Candidate-level statistical evidence |
| `reports/eda/rq9_biases_limitations.csv` | Bias and limitation register |
| `reports/eda/rq10_fe_recommendations.csv` | Approve / Evaluate / Reject recommendations |
| `docs/research/feature_catalog_v2.md` | Official feature freeze (`2.0.0`) |
| `docs/research/feature_engineering_design.md` | Notebook 04 architecture blueprint |
| `docs/report-figures/v04/*.png` | Milestone diagrams for this report |
| `docs/Project_Report_v04.md` / `.pdf` | This milestone report |
| `scripts/generate_project_report_v04_figures.py` | Diagram generator |
| `scripts/generate_project_report_v04.py` | Markdown + PDF report generator |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `docs/research/feature_catalog_v2.md` | Added Project Freeze Status (Notebook 03 / Catalog / FE Design frozen; Notebook 04 pending) |
| `docs/research/feature_engineering_design.md` | Architecture refinements: Path extractor deferred; identity vs model columns; metadata; versioning; quality gates; naming; SE requirements; Notebook 05 pipeline; freeze status |
| `notebooks/urls/03_eda.ipynb` | Completed and executed EDA (frozen artefact; not further edited in this documentation pass) |

Prior reports (`Project_Report_v02`, `v03`) and Catalog v1 (`feature_catalog.md`) are retained unchanged.

---

## 5. Technical Implementation

### 5.1 Research pipeline (current)

```text
Master CSV (url_master_v1.0.0)
        ↓
03_eda.ipynb  →  reports/eda/*
        ↓
Feature Catalog v2 (freeze)  +  Feature Engineering Design
        ↓
04_feature_engineering.ipynb  (PENDING)
        ↓
url_features_v1.csv
        ↓
Feature Analysis & Selection → Baseline models → Adaptive learning
```

### 5.2 Notebook 03 — EDA method

| Control | Setting |
|---------|---------|
| Master SHA verified | `8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e` |
| Full-data statistics | All 1,064,586 rows |
| Plot sample | n=15,000, seed=42 |
| MWU subsample cap | ≤ 50,000 per class |
| Generated (UTC) | 2026-07-20 10:20:58 UTC |
| Notebook version | 1.0.0 |

Research questions covered RQ1 (source/label), RQ2 (imbalance), RQ3 (URL length), RQ4 (structural lexical), RQ5 (keywords), RQ6 (entropy), RQ7 (temporal/metadata), RQ8 (candidate evidence), RQ9 (biases), RQ10 (FE recommendations).

### 5.3 Feature Catalog v2 — Approved first pass (18 features)

**Lexical (7):** `url_length`, `num_dots`, `num_digits`, `num_hyphens`, `num_underscores`, `has_at_symbol`, `has_ip_address`  
**Domain (1):** `domain_length`  
**Keywords (8):** `kw_login`, `kw_verify`, `kw_secure`, `kw_account`, `kw_update`, `kw_bank`, `kw_password`, `keyword_hit_count`  
**Statistical (2):** `digit_ratio`, `alpha_ratio`  
**Path Approved:** 0 (all path features Evaluate Later)

### 5.4 Feature Engineering Design — architecture highlights

Primary `FeatureExtractor` modules:

- `LexicalFeatureExtractor`
- `DomainFeatureExtractor`
- `KeywordFeatureExtractor`
- `StatisticalFeatureExtractor`

`PathFeatureExtractor` is documented only under **Future Extension Modules** because Catalog v2 approves zero path features. Notebook 04 must not implement it.

Expected first matrix: ≈ 1,064,586 × 21 (3 identity + 18 model features). Identity columns (`url`, `label`, `source`) are for audit/joins/traceability and must never be used as predictive inputs. Protocol metadata may be retained in an audit dataset for adaptive-learning protocols.

Quality gate before export:

```text
Feature Extraction → Feature Validation → Feature Statistics
→ Distribution Verification → Export
```

Every engineered feature must record min, max, mean, std, missing, unique counts, and dtype.

### 5.5 Algorithms and statistical tools (EDA)

- Mann–Whitney U with Cliff’s δ for continuous/count contrasts.
- χ² and Cramer’s V for keyword / categorical presence rates.
- Shannon entropy exploratory analysis for URL strings.
- Temporary scheme injection only inside parsers for bare Tranco domains (never written as protocol features).

---

## 6. Research Decisions

1. **Freeze before extract:** Catalog v2 decisions are binding for Notebook 04.
2. **Reject HTTPS feature:** bare Tranco domains make protocol non-comparable across classes.
3. **Defer all path features:** strong raw separation is confounded by URL-vs-domain representation.
4. **Approve core lexical + keyword + ratios first:** offline, cheap, interpretable baseline.
5. **Reject live WHOIS/DNS/HTML:** violates offline reproducibility.
6. **Reject raw metadata predictors:** leakage / construct-validity risks; keep fields for protocols.
7. **Identity ≠ features:** `url`/`source` never enter models; `label` is target only.
8. **Omit empty Path extractor from primary tree:** avoids implying path features are in scope.
9. **Version feature matrices:** `url_features_v1.csv` then v2/v3 for reproducibility.
10. **Evaluate usefulness before modelling:** Notebook 05 must run correlation / MI / importance / selection before baselines.

---

## 7. Challenges Encountered

1. Representation confounding: phishing rows are full URLs; benign rows are bare domains — path/query signals inflate class separation artificially.
2. Extreme imbalance (~15.326 : 1) complicates plot readability and naive accuracy interpretation.
3. HTTPS and other protocol cues cannot be measured fairly after the protocol-preserving preprocessing revision.
4. Catalog v1 listed many Candidates; promoting without EDA would have produced an overfitted feature wishlist.
5. Early FE architecture included `PathFeatureExtractor` despite zero Approved path features — risk of scope creep.
6. Need to keep identity, protocol metadata, and model features conceptually separated for dissertation auditability.
7. Large master scale (~1.06M rows) requires sampled plots but full-data summary statistics for claims.
8. Documentation must freeze without rewriting EDA evidence or changing Approved/Evaluate/Rejected lists.

---

## 8. Solutions Implemented

1. Explicit RQ9 bias register documenting URL-vs-domain and protocol limitations.
2. Imbalance-aware reporting and controlled MWU/plot sampling with fixed seed.
3. Catalog Reject decision for `is_https` with justification tied to master protocol policy.
4. EDA-driven Catalog v2 with 18/20/14 totals and Priority 1–4 Approved set.
5. Architecture revision: Path module moved to Future Extension Modules only.
6. Design sections for Identity vs Model columns, Metadata Handling, and matrix versioning.
7. EDA performance controls (`PLOT_SAMPLE_N`, `MWU_MAX_PER_CLASS`) documented in `eda_summary.json`.
8. Surgical refinements to frozen docs plus Project Freeze Status on both Catalog v2 and FE Design.

---

## 9. Screenshots / Diagrams

### Milestone diagrams (`docs/report-figures/v04/`)

- `v04_pipeline_freeze_status.png`
- `v04_catalog_decision_counts.png`
- `v04_extractor_architecture.png`
- `v04_feature_matrix_layout.png`
- `v04_quality_and_selection_pipelines.png`

### EDA figures (`reports/eda/`)

- `rq1_source_label_distribution.png`
- `rq2_class_imbalance.png`
- `rq3_url_length_*.png`
- `rq4_structural_boxplots.png`
- `rq5_keyword_rates.png`
- `rq6_url_entropy_*.png`
- `rq7_submission_timeline.png`, `rq7_top_targets.png`, `rq7_tranco_rank_hist.png`

Selected figures are embedded in the PDF edition of this report.

---

## 10. Next Development Tasks

1. **Implement `notebooks/urls/04_feature_engineering.ipynb`** strictly per Catalog v2 Approved set and FE Design.
2. Export `datasets/processed/urls/url_features_v1.csv` with validation report, feature statistics, and extraction summary.
3. Support single-URL and batch extraction APIs in extractor modules (batch used now; single/streaming later).
4. **Notebook 05 preparation:** quality verification → correlation → redundancy → mutual information → model-based importance → feature selection → final training dataset.
5. Only then proceed to baseline model training with imbalance-aware metrics.
6. Promote Evaluate Later features only via Catalog v2.x revision with evidence.
7. Continue versioned milestone reports after Feature Engineering completes.
8. Email modality remains deferred until URL FE/modelling baselines exist.

---

## 11. Version History

| Version | Location | Milestone |
|---------|----------|-----------|
| v01 | `progress-report/Project_Progress_Report_v1.pdf` | Initial project progress snapshot |
| v02 | `docs/Project_Report_v02.pdf` | URL Dataset Study complete; scaffolding |
| v03 | `docs/Project_Report_v03.pdf` | Dataset Study + Preprocessing + Catalog v1 + Master Dataset |
| **v04** | `docs/Project_Report_v04.pdf` (this document) | EDA + Feature Catalog v2 + Feature Engineering Design freeze |

---

## 12. Images (separate PNG assets)

All newly generated milestone diagrams for this report are stored under:

`docs/report-figures/v04/`

EDA PNGs used as evidence visuals remain under `reports/eda/` and are not overwritten.

---

*Generated for the Adaptive Phishing Detection Framework final-year research project. Previous reports are retained and not overwritten. Suitable for dissertation methodology / progress chapters.*
