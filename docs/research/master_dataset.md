# Master Dataset Specification: URL Modality

**Project:** Adaptive Phishing Detection Framework  
**Document type:** Dataset identity / reproducibility record  
**Related notebook:** `notebooks/urls/02_preprocessing.ipynb`  
**Feature design companion:** `docs/research/feature_catalog.md`

---

## Dataset Version

| Field | Value |
|-------|-------|
| **Dataset version** | `url_master_v1.0.0` |
| **Export path** | `datasets/processed/urls/url_dataset_processed.csv` |
| **SHA-256** | `8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e` |
| **File size** | 43.779 MiB |
| **Preprocessing notebook version** | `1.0.0` |

This version identifier should be cited in all subsequent EDA, feature-engineering, and modelling notebooks. Re-running Notebook 02 after raw-data refreshes must produce a new version string and a new hash.

**Protocol note (v1.0.0):** Tranco domains are stored as bare domains in the `url` column (no synthetic `http://` or `https://`). PhishTank URLs remain as supplied by PhishTank.

---

## Number of Rows

**1,064,586**

| Source contribution | Rows |
|---------------------|------|
| PhishTank (after cleaning) | 65,210 |
| Tranco (after cleaning) | 999,376 |
| **Total** | **1,064,586** |

---

## Number of Columns

**9**

---

## Data Sources

| Source | Raw path | Role | Raw SHA-256 (prefix) |
|--------|----------|------|----------------------|
| PhishTank verified phishing URLs | `datasets/raw/urls/phishtank.csv` | Positive class (`label = 1`) | `0181b478f50477bb…` |
| Tranco top-domain list | `datasets/raw/urls/tranco.csv` | Benign class (`label = 0`) | `8e0abc942d962a7e…` |

The UCI Phishing Websites dataset is **not** included in this master table. It is used only as inspiration for handcrafted feature design (`docs/research/feature_catalog.md`).

---

## Schema

| Column | In-memory dtype (Notebook 02) | Description | Availability |
|--------|-------------------------------|-------------|--------------|
| `url` | string | Primary identifier. PhishTank: native reported URL. Tranco: original domain string (no scheme). | All rows |
| `label` | int64 | Binary class: `1` = phishing, `0` = benign. | All rows |
| `source` | string | Provenance: `PhishTank` or `Tranco`. | All rows |
| `submission_time` | datetime64[ns, UTC] | PhishTank submission timestamp (UTC). | PhishTank only; `NaT` for Tranco |
| `verification_time` | datetime64[ns, UTC] | PhishTank verification timestamp (UTC). | PhishTank only; `NaT` for Tranco |
| `target` | string | PhishTank brand / target label. | PhishTank only; `<NA>` for Tranco |
| `verified` | boolean | PhishTank verification flag (normalised from yes/no). | PhishTank only; `<NA>` for Tranco |
| `online` | boolean | PhishTank online flag (normalised from yes/no). | PhishTank only; `<NA>` for Tranco |
| `rank` | Int64 | Tranco popularity rank (lower = more popular). | Tranco only; `<NA>` for PhishTank |

Column order in the CSV matches the table above.

---

## Label Distribution

| Label | Meaning | Count | Share |
|-------|---------|------:|------:|
| `1` | Phishing (PhishTank) | 65,210 | 6.13% |
| `0` | Benign (Tranco) | 999,376 | 93.87% |
| **Total** | | **1,064,586** | **100%** |

| Source | Count |
|--------|------:|
| PhishTank | 65,210 |
| Tranco | 999,376 |

**Class ratio (benign : phishing):** approximately **15.326 : 1**.

No class balancing or downsampling was applied when constructing this master archive.

---

## Preprocessing Notebook Used

| Field | Value |
|-------|-------|
| **Notebook** | `notebooks/urls/02_preprocessing.ipynb` |
| **Notebook version** | `1.0.0` |
| **Upstream study** | `notebooks/urls/01_dataset_study.ipynb` |
| **Statistics artefact** | `reports/preprocessing/preprocessing_statistics.json` |
| **Decision log** | `reports/preprocessing/preprocessing_decisions.csv` |

Principal preprocessing actions (see decision log D01–D12):

1. Independent cleaning of PhishTank and Tranco  
2. URL / domain validation and deduplication  
3. UTC timestamp parsing for PhishTank  
4. Schema standardisation to the nine-column master form **without inventing Tranco protocols**  
5. Merge with exact identifier collision resolution (prefer PhishTank; 0 collisions in this build)  
6. Validation (duplicates, labels, identifier validity, schema) before export  

---

## Date Generated

| Field | Value |
|-------|-------|
| **Generated at (UTC)** | 2026-07-20 09:30:43 UTC |

---

## Known Limitations

1. **Extreme class imbalance** (~15:1 benign:phishing). Modelling must not treat the raw master table as a balanced training set without an explicit sampling policy.
2. **Heterogeneous identifier representations.** PhishTank rows are full URLs; Tranco rows are bare domains. Scheme-sensitive features (e.g. HTTPS) are **not** defined for Tranco and must not be fabricated.
3. **Missing temporal metadata for benign rows.** Tranco timestamps are intentionally `NaT`. Chronological / adaptive-learning splits can use PhishTank times only; benign pairing requires a separate protocol.
4. **Source-specific metadata sparsity.** `target`, `verified`, `online` are PhishTank-only; `rank` is Tranco-only.
5. **Invalid Tranco domains removed.** 624 domains failed ASCII DNS validation and were excluded.
6. **PhishTank duplicates collapsed.** Three duplicate URL strings were removed (most recently verified retained).
7. **CSV round-trip typing.** On reload, pandas may infer timestamps as strings and `rank` as float because of missing values; notebooks must re-parse dtypes explicitly.
8. **No feature values.** This file is the cleaned identity table only. Features are designed in `feature_catalog.md` and extracted later.
9. **Raw archives are authoritative for provenance.** This processed CSV must not overwrite `datasets/raw/`.

---

## Intended Downstream Use

| Phase | Notebook / artefact | Use of this master dataset |
|-------|---------------------|----------------------------|
| Exploratory data analysis | `notebooks/urls/03_eda.ipynb` | Distributions, imbalance, temporal coverage, source contrasts |
| Feature engineering | `notebooks/urls/04_feature_engineering.ipynb` | Extract only catalog features marked Approved after review |
| Feature analysis & selection | Later research phase | Correlation, importance, leakage checks on engineered matrices |
| Baseline modelling | `notebooks/urls/05_model_training.ipynb` (after features) | Train/evaluate on engineered features derived from this table |
| Adaptive learning | Future experiments | Chronological protocols using PhishTank timestamps + explicit benign pairing |
| Dissertation documentation | Data / methodology chapters | Cite version `url_master_v1.0.0` and SHA-256 above |

**Not intended for:** direct training on raw `url` strings without feature engineering; silent use of UCI instances mixed into this table; fabrication of Tranco observation times or protocols.

---

**Document status:** Describes the Notebook 02 protocol-preserving export of 2026-07-20 09:30:43 UTC. Update this file whenever a new master CSV version is produced.
