"""Generate notebooks/urls/04_feature_engineering.ipynb (orchestration only)."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "urls" / "04_feature_engineering.ipynb"


def md(text: str):
    return new_markdown_cell(text)


def code(text: str):
    return new_code_cell(text)


cells = [
    md(
        """# Feature Engineering: URL Phishing Detection Pipeline

This notebook constitutes **Notebook 04 – Feature Engineering** for the *Adaptive Phishing Detection Framework*.

It orchestrates the **frozen** Feature Engineering package to produce the engineered feature matrix. It does **not** redefine feature calculations.

## Authority (highest to lowest)

1. Feature Catalog v2 (`docs/research/feature_catalog_v2.md`)
2. Feature Engineering Design (`docs/research/feature_engineering_design.md`)
3. Master Dataset Specification (`docs/research/master_dataset.md`)
4. Frozen package `src/feature_engineering/`

## Scope

| Artefact | Path | Role |
|----------|------|------|
| Master dataset (read-only) | `datasets/processed/urls/url_dataset_processed.csv` | Input |
| Feature package | `src/feature_engineering/` | Extraction + validation |
| Output (production) | `datasets/processed/urls/url_features_v1.csv` | 3 identity + 18 Approved features |
| Output (development) | `datasets/processed/urls/url_features_sample.csv` | Sample export |
| Reports | `reports/feature-engineering/` | Validation + statistics |

## Constraints

1. No feature engineering logic in this notebook — only orchestration.
2. Do not modify `src/feature_engineering/`.
3. Preserve only identity columns `url`, `label`, `source` plus Approved engineered features.
4. No feature selection, scaling, train/test split, or model training.
5. Validate **before** export; fail fast on validation failure.
"""
    ),
    md(
        """## Research Metadata

| Field | Value |
|-------|-------|
| Project | Adaptive Phishing Detection Framework |
| Notebook | `04_feature_engineering.ipynb` |
| Version | `1.0.0` |
| Catalog | Feature Catalog v2 (`2.0.0`) |
| Feature matrix | `url_features_v1` |
| Upstream | `03_eda.ipynb` (frozen) |
| Downstream | Feature analysis / `05_model_training.ipynb` |
"""
    ),
    md(
        """## 1. Imports & Configuration

Import scientific stack libraries and the frozen Feature Engineering package. Resolve the repository root so imports work when the working directory is either the repo root or `notebooks/urls/`."""
    ),
    code(
        '''from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

# Repository root resolution (works when cwd is repo root or notebooks/urls)
PROJECT_ROOT = Path.cwd().resolve()
if PROJECT_ROOT.name == "urls":
    PROJECT_ROOT = PROJECT_ROOT.parents[1]
elif not (PROJECT_ROOT / "datasets").exists():
    for candidate in [Path.cwd().resolve(), *Path.cwd().resolve().parents]:
        if (candidate / "datasets").exists() and (candidate / "src").exists():
            PROJECT_ROOT = candidate
            break

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_engineering.constants import (
    APPROVED_MODEL_FEATURES,
    CATALOG_VERSION,
    EXPECTED_FEATURE_MATRIX_COLUMNS,
    FEATURE_MATRIX_FILENAME,
    FEATURE_MATRIX_VERSION,
    IDENTITY_COLUMNS,
)
from src.feature_engineering.pipeline import build_feature_matrix
from src.feature_engineering.validator import (
    compute_feature_statistics,
    validate_feature_schema,
    validate_feature_values,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MASTER_CSV_PATH = PROJECT_ROOT / "datasets" / "processed" / "urls" / "url_dataset_processed.csv"
PROCESSED_URL_DIR = PROJECT_ROOT / "datasets" / "processed" / "urls"
REPORT_DIR = PROJECT_ROOT / "reports" / "feature-engineering"

PROCESSED_URL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)
logger = logging.getLogger("notebook04_feature_engineering")

logger.info("PROJECT_ROOT = %s", PROJECT_ROOT)
logger.info("Catalog version = %s", CATALOG_VERSION)
logger.info("Expected matrix columns = %d", len(EXPECTED_FEATURE_MATRIX_COLUMNS))
logger.info("Approved model features = %d", len(APPROVED_MODEL_FEATURES))
'''
    ),
    md(
        """## 2. Load Dataset

Load the processed master dataset **read-only**. Do not mutate the on-disk CSV."""
    ),
    code(
        '''if not MASTER_CSV_PATH.exists():
    raise FileNotFoundError(
        f"Master dataset not found: {MASTER_CSV_PATH}. "
        "Run Notebook 02 preprocessing first."
    )

t_load_start = time.perf_counter()
master_df = pd.read_csv(MASTER_CSV_PATH, low_memory=False)
t_load_s = time.perf_counter() - t_load_start

logger.info("Loaded master dataset in %.2f s", t_load_s)
print("Shape:", master_df.shape)
print("Columns:", list(master_df.columns))
print("Memory usage (MB):", round(master_df.memory_usage(deep=True).sum() / (1024 ** 2), 3))
display(master_df.head())
'''
    ),
    md(
        """## 2.5 Execution Mode

- **Development Mode** (`DEVELOPMENT_MODE = True`): process only the first `SAMPLE_SIZE` rows and export a sample CSV.
- **Production Mode** (`DEVELOPMENT_MODE = False`): process the full master dataset and export `url_features_v1.csv`.

Feature extraction logic is identical in both modes; only the row subset and output filename differ."""
    ),
    code(
        '''# =============================================================================
# EXECUTION MODE CONFIGURATION (change only these variables)
# =============================================================================
DEVELOPMENT_MODE = False
SAMPLE_SIZE = 1000
# =============================================================================

INPUT_ROW_COUNT = len(master_df)

if DEVELOPMENT_MODE:
    if SAMPLE_SIZE < 1:
        raise ValueError("SAMPLE_SIZE must be >= 1 in Development Mode")
    work_df = master_df.iloc[:SAMPLE_SIZE].copy()
    OUTPUT_FEATURES_CSV = PROCESSED_URL_DIR / "url_features_sample.csv"
    MODE_NAME = "DEVELOPMENT"
    logger.warning(
        "Development Mode ACTIVE: processing first %d of %d rows. Sample export -> %s",
        len(work_df),
        INPUT_ROW_COUNT,
        OUTPUT_FEATURES_CSV.name,
    )
    print(
        "*** DEVELOPMENT MODE ACTIVE: using first "
        + f"{len(work_df)} / {INPUT_ROW_COUNT} rows ***"
    )
else:
    work_df = master_df
    OUTPUT_FEATURES_CSV = PROCESSED_URL_DIR / FEATURE_MATRIX_FILENAME
    MODE_NAME = "PRODUCTION"
    logger.info(
        "Production Mode: processing full dataset (%d rows). Export -> %s",
        len(work_df),
        OUTPUT_FEATURES_CSV.name,
    )
    print(f"*** PRODUCTION MODE: processing full dataset ({len(work_df)} rows) ***")

VALIDATION_REPORT_PATH = REPORT_DIR / (
    "validation_report_sample.json" if DEVELOPMENT_MODE else "validation_report.json"
)
FEATURE_STATS_PATH = REPORT_DIR / (
    "feature_statistics_sample.json" if DEVELOPMENT_MODE else "feature_statistics.json"
)
EXTRACTION_SUMMARY_PATH = REPORT_DIR / (
    "extraction_summary_sample.json" if DEVELOPMENT_MODE else "extraction_summary.json"
)

print("Working shape:", work_df.shape)
print("Output CSV:", OUTPUT_FEATURES_CSV)
'''
    ),
    md(
        """## 3. Dataset Integrity Checks

Verify identity columns required by the Feature Engineering Design / Master Dataset Spec. Abort if required columns are missing."""
    ),
    code(
        '''REQUIRED_IDENTITY_COLUMNS = list(IDENTITY_COLUMNS)

missing_required = [c for c in REQUIRED_IDENTITY_COLUMNS if c not in work_df.columns]
if missing_required:
    raise KeyError(
        f"Required identity columns missing from dataset: {missing_required}. "
        f"Available columns: {list(work_df.columns)}"
    )

missing_urls = int(work_df["url"].isna().sum()) + int(
    (work_df["url"].astype(str).str.strip() == "").sum()
)
missing_labels = int(work_df["label"].isna().sum())
duplicate_urls = int(work_df["url"].duplicated().sum())
label_dist = work_df["label"].value_counts(dropna=False).to_dict()

integrity_summary = {
    "rows": int(len(work_df)),
    "columns": int(work_df.shape[1]),
    "required_identity_columns": REQUIRED_IDENTITY_COLUMNS,
    "missing_required_columns": missing_required,
    "missing_urls": missing_urls,
    "missing_labels": missing_labels,
    "duplicate_url_count": duplicate_urls,
    "label_distribution": {str(k): int(v) for k, v in label_dist.items()},
}

print("Integrity summary:")
for key, value in integrity_summary.items():
    print(f"  {key}: {value}")

if missing_urls > 0:
    raise ValueError(
        f"Found {missing_urls} missing/empty URLs — aborting (fail-fast)."
    )
if missing_labels > 0:
    raise ValueError(
        f"Found {missing_labels} missing labels — aborting (fail-fast)."
    )

logger.info("Dataset integrity checks passed.")
'''
    ),
    md(
        """## 4. Generate Feature Matrix

Call the frozen pipeline only. No manual feature computation.

Expected schema from `constants.EXPECTED_FEATURE_MATRIX_COLUMNS`:

- Identity (3): `url`, `label`, `source`
- Approved engineered features (18): lexical (7) + domain (1) + keyword (8) + statistical (2)

> **Catalog note:** Feature names follow Feature Catalog v2 / `constants.py` (includes `kw_password`; does **not** include Evaluate Later tokens such as `kw_confirm` / `kw_signin`)."""
    ),
    code(
        '''t_extract_start = time.perf_counter()

# Pipeline builds identity + Approved features in frozen column order.
# validate=False here; Section 5 runs the full matrix quality gate before export.
feature_matrix = build_feature_matrix(work_df, validate=False)

t_extract_s = time.perf_counter() - t_extract_start
logger.info("Feature matrix built in %.2f s", t_extract_s)

print("Feature matrix shape:", feature_matrix.shape)
print("Column count:", feature_matrix.shape[1])
print("Columns:", list(feature_matrix.columns))

expected_cols = list(EXPECTED_FEATURE_MATRIX_COLUMNS)
actual_cols = list(feature_matrix.columns)

if actual_cols != expected_cols:
    raise ValueError(
        "Feature matrix columns/order do not match "
        "constants.EXPECTED_FEATURE_MATRIX_COLUMNS.\\n"
        f"Expected ({len(expected_cols)}): {expected_cols}\\n"
        f"Actual ({len(actual_cols)}): {actual_cols}"
    )

n_identity = len(IDENTITY_COLUMNS)
n_engineered = len(APPROVED_MODEL_FEATURES)
n_total = len(EXPECTED_FEATURE_MATRIX_COLUMNS)

assert n_identity == 3
assert n_engineered == 18
assert n_total == 21
assert feature_matrix.shape[1] == 21

print(
    f"Schema lock OK: {n_identity} identity + {n_engineered} engineered = {n_total} columns"
)
display(feature_matrix.head())
'''
    ),
    md(
        """## 5. Validate Feature Matrix

Run the frozen validator **before** any export. Fail fast if validation fails."""
    ),
    code(
        '''t_val_start = time.perf_counter()

schema_report = validate_feature_schema(feature_matrix)
values_report = validate_feature_values(feature_matrix)

t_val_s = time.perf_counter() - t_val_start

validation_passed = bool(schema_report.get("passed")) and bool(
    values_report.get("passed")
)

validation_payload = {
    "catalog_version": CATALOG_VERSION,
    "feature_matrix_version": FEATURE_MATRIX_VERSION,
    "mode": MODE_NAME,
    "rows_validated": int(len(feature_matrix)),
    "schema_report": {
        "passed": schema_report.get("passed"),
        "errors": schema_report.get("errors", []),
        "warnings": schema_report.get("warnings", []),
        "checks": schema_report.get("checks", {}),
    },
    "values_report": {
        "passed": values_report.get("passed"),
        "errors": values_report.get("errors", [])[:50],
        "warnings": values_report.get("warnings", []),
        "checks": {
            k: values_report.get("checks", {}).get(k)
            for k in ("failed_row_count", "null_counts")
            if k in values_report.get("checks", {})
        },
    },
    "validation_seconds": t_val_s,
}

print("Schema passed:", schema_report.get("passed"))
print("Values passed:", values_report.get("passed"))
print("Validation time (s):", round(t_val_s, 3))

if not validation_passed:
    print("Schema errors:", schema_report.get("errors", [])[:10])
    print("Value errors (sample):", values_report.get("errors", [])[:10])
    raise RuntimeError(
        "Feature matrix validation FAILED. Export aborted (fail-fast). "
        "See validation errors above / validation_report JSON."
    )

logger.info("Feature matrix validation PASSED.")
print("Validation PASSED — safe to proceed to statistics and export.")
'''
    ),
    md(
        """## 6. Feature Statistics

Quality summaries only. No selection, scaling, splitting, or modelling."""
    ),
    code(
        '''stats_df = compute_feature_statistics(feature_matrix)

dtype_summary = feature_matrix.dtypes.astype(str).to_dict()
missing_summary = feature_matrix.isna().sum().astype(int).to_dict()
label_distribution = (
    feature_matrix["label"].value_counts(dropna=False).sort_index().astype(int).to_dict()
)

print("Shape:", feature_matrix.shape)
print(
    "Memory usage (MB):",
    round(feature_matrix.memory_usage(deep=True).sum() / (1024 ** 2), 3),
)
print("Label distribution:", label_distribution)
print("\\nDtype summary:")
for col, dtype in dtype_summary.items():
    print(f"  {col}: {dtype}")

print("\\nMissing values (non-zero only):")
nonzero_missing = {k: v for k, v in missing_summary.items() if v}
print(nonzero_missing if nonzero_missing else "  none")

display(stats_df)

feature_stats_payload = {
    "shape": {
        "rows": int(feature_matrix.shape[0]),
        "columns": int(feature_matrix.shape[1]),
    },
    "dtypes": dtype_summary,
    "missing_values": missing_summary,
    "label_distribution": {str(k): int(v) for k, v in label_distribution.items()},
    "descriptive_statistics": stats_df.to_dict(orient="records"),
}
'''
    ),
    md(
        """## 7. Export Outputs

Export only after successful validation. Warn if an existing output file would be overwritten."""
    ),
    code(
        '''def _warn_if_exists(path: Path) -> None:
    if path.exists():
        logger.warning("Output already exists and will be overwritten: %s", path)
        print(f"WARNING: overwriting existing file -> {path}")


elapsed_total_s = time.perf_counter() - t_load_start

print("Execution mode:", MODE_NAME)
print("Execution time since load start (s):", round(elapsed_total_s, 3))
print("Feature matrix shape:", feature_matrix.shape)
print(
    "Feature matrix memory (MB):",
    round(feature_matrix.memory_usage(deep=True).sum() / (1024 ** 2), 3),
)

if not validation_passed:
    raise RuntimeError("Refusing to export: validation_passed is False")

_warn_if_exists(OUTPUT_FEATURES_CSV)
_warn_if_exists(VALIDATION_REPORT_PATH)
_warn_if_exists(FEATURE_STATS_PATH)
_warn_if_exists(EXTRACTION_SUMMARY_PATH)

feature_matrix.to_csv(OUTPUT_FEATURES_CSV, index=False)

VALIDATION_REPORT_PATH.write_text(
    json.dumps(validation_payload, indent=2, default=str),
    encoding="utf-8",
)
FEATURE_STATS_PATH.write_text(
    json.dumps(feature_stats_payload, indent=2, default=str),
    encoding="utf-8",
)

extraction_summary = {
    "notebook": "04_feature_engineering.ipynb",
    "notebook_version": "1.0.0",
    "mode": MODE_NAME,
    "development_mode": DEVELOPMENT_MODE,
    "sample_size": SAMPLE_SIZE if DEVELOPMENT_MODE else None,
    "catalog_version": CATALOG_VERSION,
    "feature_matrix_version": FEATURE_MATRIX_VERSION,
    "master_csv": str(MASTER_CSV_PATH.relative_to(PROJECT_ROOT)),
    "input_rows_full_master": INPUT_ROW_COUNT,
    "processed_rows": int(len(feature_matrix)),
    "output_columns": int(feature_matrix.shape[1]),
    "identity_columns": list(IDENTITY_COLUMNS),
    "approved_model_features": list(APPROVED_MODEL_FEATURES),
    "expected_columns": list(EXPECTED_FEATURE_MATRIX_COLUMNS),
    "validation_passed": validation_passed,
    "timings_seconds": {
        "load": t_load_s,
        "extraction": t_extract_s,
        "validation": t_val_s,
        "total_since_load": elapsed_total_s,
    },
    "outputs": {
        "feature_matrix_csv": str(OUTPUT_FEATURES_CSV.relative_to(PROJECT_ROOT)),
        "validation_report": str(VALIDATION_REPORT_PATH.relative_to(PROJECT_ROOT)),
        "feature_statistics": str(FEATURE_STATS_PATH.relative_to(PROJECT_ROOT)),
    },
}

EXTRACTION_SUMMARY_PATH.write_text(
    json.dumps(extraction_summary, indent=2, default=str),
    encoding="utf-8",
)

logger.info("Exported feature matrix -> %s", OUTPUT_FEATURES_CSV)
logger.info("Exported validation report -> %s", VALIDATION_REPORT_PATH)
logger.info("Exported feature statistics -> %s", FEATURE_STATS_PATH)
logger.info("Exported extraction summary -> %s", EXTRACTION_SUMMARY_PATH)

print("\\nExports complete:")
print("  Features:", OUTPUT_FEATURES_CSV)
print("  Validation:", VALIDATION_REPORT_PATH)
print("  Statistics:", FEATURE_STATS_PATH)
print("  Summary:", EXTRACTION_SUMMARY_PATH)
'''
    ),
    md(
        """## 8. Notebook Summary

Concise execution summary for dissertation reproducibility."""
    ),
    code(
        '''print("=" * 72)
print("NOTEBOOK 04 — FEATURE ENGINEERING SUMMARY")
print("=" * 72)
print(f"Execution mode          : {MODE_NAME}")
print(f"Development mode        : {DEVELOPMENT_MODE}")
print(f"Input master rows       : {INPUT_ROW_COUNT}")
print(f"Processed rows          : {len(feature_matrix)}")
print(f"Output dataframe shape  : {feature_matrix.shape}")
print(f"Identity columns        : {len(IDENTITY_COLUMNS)}")
print(f"Engineered features     : {len(APPROVED_MODEL_FEATURES)}")
print(f"Total columns           : {feature_matrix.shape[1]}")
print(f"Validation status       : {'PASSED' if validation_passed else 'FAILED'}")
print(f"Extraction time (s)     : {t_extract_s:.3f}")
print(f"Validation time (s)     : {t_val_s:.3f}")
print(f"Total since load (s)    : {elapsed_total_s:.3f}")
print(f"Feature CSV             : {OUTPUT_FEATURES_CSV}")
print(f"Validation report       : {VALIDATION_REPORT_PATH}")
print(f"Feature statistics      : {FEATURE_STATS_PATH}")
print(f"Extraction summary      : {EXTRACTION_SUMMARY_PATH}")
print("=" * 72)

if validation_passed and OUTPUT_FEATURES_CSV.exists():
    print("SUCCESS: Feature Engineering completed successfully.")
    if DEVELOPMENT_MODE:
        print(
            "Reminder: set DEVELOPMENT_MODE = False to generate production "
            f"{FEATURE_MATRIX_FILENAME}."
        )
else:
    raise RuntimeError("Notebook 04 did not complete successfully.")
'''
    ),
]


def main() -> None:
    nb = new_notebook(cells=cells)
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    OUT.write_text(nbformat.writes(nb), encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
