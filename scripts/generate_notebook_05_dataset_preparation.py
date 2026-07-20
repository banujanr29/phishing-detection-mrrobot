"""Generate notebooks/urls/05_dataset_preparation.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "urls" / "05_dataset_preparation.ipynb"


def md(text: str):
    return new_markdown_cell(text)


def code(text: str):
    return new_code_cell(text)


cells = [
    md(
        """# Dataset Preparation & Splitting (URL Modality)

This notebook constitutes **Notebook 05 – Dataset Preparation & Splitting** for the *Adaptive Phishing Detection Framework*.

It prepares machine-learning datasets from the **frozen** Feature Engineering output. It does **not** regenerate features, train models, or apply resampling/scaling.

## Pipeline position

| Stage | Notebook | Status |
|-------|----------|--------|
| Feature Engineering | `04_feature_engineering.ipynb` | Frozen |
| **Dataset Preparation & Splitting** | **`05_dataset_preparation.ipynb`** | **Current** |
| Baseline Model Comparison | `06` (next) | Pending |

## Authority

1. Feature Catalog v2 / `constants.py` (schema identity)
2. Feature Engineering Design (identity vs model features)
3. Frozen artefact `datasets/processed/urls/url_features_v1.csv`

## Outputs

| Artefact | Path |
|----------|------|
| Train | `datasets/ml/train.csv` |
| Validation | `datasets/ml/validation.csv` |
| Test | `datasets/ml/test.csv` |
| Demo stream | `datasets/ml/demo_stream.csv` |
| Split summary | `reports/dataset/split_summary.json` |
| Dataset statistics | `reports/dataset/dataset_statistics.json` |

## Constraints

1. Never regenerate or modify engineered feature definitions.
2. Never use `url` or `source` as model inputs (preserved for audit / API / demo only).
3. No scaling, SMOTE, feature selection, CV, SHAP, or model training.
4. Reproducible stratified splits with `random_state = 42`.
"""
    ),
    md(
        """## Research Metadata

| Field | Value |
|-------|-------|
| Project | Adaptive Phishing Detection Framework |
| Notebook | `05_dataset_preparation.ipynb` |
| Version | `1.0.0` |
| Input | `url_features_v1.csv` |
| Random state | `42` |
| Split ratios (after demo hold-out) | Train 80% / Validation 10% / Test 10% |
| Demo stream size | 1,000 (stratified) |
| Upstream | `04_feature_engineering.ipynb` |
| Downstream | Baseline modelling (Notebook 06) |
"""
    ),
    md(
        """## 1. Imports & Configuration

Resolve the repository root, configure logging, and define frozen schema constants used for validation (read-only; features are not recomputed)."""
    ),
    code(
        '''from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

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
    EXPECTED_FEATURE_MATRIX_COLUMNS,
    FEATURE_MATRIX_FILENAME,
    IDENTITY_COLUMNS,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
FEATURES_CSV_PATH = (
    PROJECT_ROOT / "datasets" / "processed" / "urls" / FEATURE_MATRIX_FILENAME
)
ML_DIR = PROJECT_ROOT / "datasets" / "ml"
REPORT_DIR = PROJECT_ROOT / "reports" / "dataset"

ML_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_CSV_PATH = ML_DIR / "train.csv"
VALIDATION_CSV_PATH = ML_DIR / "validation.csv"
TEST_CSV_PATH = ML_DIR / "test.csv"
DEMO_CSV_PATH = ML_DIR / "demo_stream.csv"
SPLIT_SUMMARY_PATH = REPORT_DIR / "split_summary.json"
DATASET_STATS_PATH = REPORT_DIR / "dataset_statistics.json"

# ---------------------------------------------------------------------------
# Split configuration (frozen for reproducibility)
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
DEMO_SIZE = 1000
TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10

BOOLEAN_FEATURE_COLUMNS: tuple[str, ...] = (
    "has_at_symbol",
    "has_ip_address",
    "kw_login",
    "kw_verify",
    "kw_secure",
    "kw_account",
    "kw_update",
    "kw_bank",
    "kw_password",
)

METADATA_COLUMNS: tuple[str, ...] = ("url", "source")
TARGET_COLUMN = "label"
MODEL_FEATURE_COLUMNS: tuple[str, ...] = APPROVED_MODEL_FEATURES

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("notebook05_dataset_preparation")

logger.info("PROJECT_ROOT = %s", PROJECT_ROOT)
logger.info("Input features CSV = %s", FEATURES_CSV_PATH)
logger.info("ML output directory = %s", ML_DIR)
logger.info("Random state = %s", RANDOM_STATE)
'''
    ),
    md(
        """## 2. Helper Functions

Reusable helpers for validation, boolean conversion, class summaries, and exclusivity checks."""
    ),
    code(
        '''def validate_feature_matrix(frame: pd.DataFrame) -> dict[str, Any]:
    """Validate the frozen feature matrix before splitting.

    Args:
        frame: Loaded ``url_features_v1`` dataframe.

    Returns:
        Machine-readable validation summary.

    Raises:
        ValueError: If any integrity check fails.
    """
    expected_columns = list(EXPECTED_FEATURE_MATRIX_COLUMNS)
    actual_columns = list(frame.columns)
    summary: dict[str, Any] = {
        "n_rows": int(len(frame)),
        "n_columns": int(frame.shape[1]),
        "expected_columns": expected_columns,
        "actual_columns": actual_columns,
    }

    if frame.shape[1] != 21:
        raise ValueError(
            f"Expected exactly 21 columns, found {frame.shape[1]}."
        )
    if actual_columns != expected_columns:
        raise ValueError(
            "Column names/order do not match EXPECTED_FEATURE_MATRIX_COLUMNS.\\n"
            f"Expected: {expected_columns}\\n"
            f"Actual: {actual_columns}"
        )

    missing_total = int(frame.isna().sum().sum())
    summary["missing_total"] = missing_total
    if missing_total > 0:
        raise ValueError(f"Found {missing_total} missing values — aborting.")

    duplicate_urls = int(frame["url"].duplicated().sum())
    summary["duplicate_urls"] = duplicate_urls
    if duplicate_urls > 0:
        raise ValueError(f"Found {duplicate_urls} duplicate URLs — aborting.")

    labels = sorted(frame["label"].dropna().unique().tolist())
    summary["unique_labels"] = labels
    if labels != [0, 1]:
        raise ValueError(f"label must contain only 0 and 1, found {labels}.")

    logger.info("Feature matrix validation PASSED.")
    return summary


def convert_boolean_features(
    frame: pd.DataFrame,
    boolean_columns: tuple[str, ...],
) -> pd.DataFrame:
    """Convert specified boolean columns to integer 0/1.

    Args:
        frame: Input dataframe.
        boolean_columns: Columns to convert.

    Returns:
        Copy of ``frame`` with boolean columns as int64 (False→0, True→1).
    """
    converted = frame.copy()
    missing = [c for c in boolean_columns if c not in converted.columns]
    if missing:
        raise KeyError(f"Boolean columns missing from dataframe: {missing}")

    for column in boolean_columns:
        converted[column] = converted[column].astype(bool).astype("int64")
        logger.info("Converted boolean column '%s' to int64 0/1", column)
    return converted


def class_distribution(frame: pd.DataFrame) -> dict[str, Any]:
    """Return absolute and relative class counts for ``label``."""
    counts = frame["label"].value_counts(dropna=False).sort_index()
    total = int(len(frame))
    return {
        "counts": {str(int(k)): int(v) for k, v in counts.items()},
        "percentages": {
            str(int(k)): (float(v) / total * 100.0 if total else 0.0)
            for k, v in counts.items()
        },
        "n_legitimate": int(counts.get(0, 0)),
        "n_phishing": int(counts.get(1, 0)),
        "total": total,
    }


def assert_mutually_exclusive_urls(
    named_frames: dict[str, pd.DataFrame],
) -> dict[str, int]:
    """Assert no URL appears in more than one dataset.

    Args:
        named_frames: Mapping of split name → dataframe containing ``url``.

    Returns:
        Per-split URL counts.

    Raises:
        ValueError: If any URL overlap is detected.
    """
    seen: dict[str, str] = {}
    overlaps: list[str] = []
    counts: dict[str, int] = {}

    for name, frame in named_frames.items():
        urls = frame["url"].astype(str)
        counts[name] = int(urls.nunique())
        for url in urls:
            if url in seen:
                overlaps.append(f"{url!r} in {seen[url]} and {name}")
            else:
                seen[url] = name

    if overlaps:
        preview = "; ".join(overlaps[:10])
        raise ValueError(
            f"URL exclusivity violated ({len(overlaps)} overlaps). "
            f"Examples: {preview}"
        )

    logger.info("URL mutual exclusivity verified across %s", list(named_frames))
    return counts
'''
    ),
    md(
        """## 3. Load Dataset

Load the verified production feature matrix. **Do not regenerate features.**"""
    ),
    code(
        '''if not FEATURES_CSV_PATH.exists():
    raise FileNotFoundError(
        f"Feature matrix not found: {FEATURES_CSV_PATH}. "
        "Run Notebook 04 (production mode) first."
    )

t0 = time.perf_counter()
features_df = pd.read_csv(FEATURES_CSV_PATH, low_memory=False)
load_seconds = time.perf_counter() - t0

logger.info("Loaded feature matrix in %.2f s", load_seconds)
print("Shape:", features_df.shape)
print("Memory usage (MB):", round(features_df.memory_usage(deep=True).sum() / (1024 ** 2), 3))
print("\\nDtypes:")
print(features_df.dtypes)
display(features_df.head())
'''
    ),
    md(
        """## 4. Validation

Fail immediately if schema, missingness, duplicates, or label domain checks fail."""
    ),
    code(
        '''validation_summary = validate_feature_matrix(features_df)
print("Validation summary:")
for key, value in validation_summary.items():
    if key in {"expected_columns", "actual_columns"}:
        print(f"  {key}: {len(value)} columns")
    else:
        print(f"  {key}: {value}")
'''
    ),
    md(
        """## 5. Boolean Conversion

Convert only the Catalog boolean flags to integers (`False→0`, `True→1`). Leave all other columns unchanged."""
    ),
    code(
        '''features_df = convert_boolean_features(features_df, BOOLEAN_FEATURE_COLUMNS)

print("Boolean columns after conversion:")
display(features_df.loc[:, list(BOOLEAN_FEATURE_COLUMNS)].head())
print("\\nDtypes (boolean columns):")
print(features_df.loc[:, list(BOOLEAN_FEATURE_COLUMNS)].dtypes)
'''
    ),
    md(
        """## 6. Dataset Statistics

Compute class/source/boolean summaries for reporting (no modelling)."""
    ),
    code(
        '''full_class_dist = class_distribution(features_df)
source_dist = (
    features_df["source"].value_counts(dropna=False).astype(int).to_dict()
)
boolean_distributions = {
    column: {
        str(int(k)): int(v)
        for k, v in features_df[column].value_counts().sort_index().items()
    }
    for column in BOOLEAN_FEATURE_COLUMNS
}

dataset_statistics: dict[str, Any] = {
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "input_path": str(FEATURES_CSV_PATH.relative_to(PROJECT_ROOT)),
    "total_rows": int(len(features_df)),
    "total_columns": int(features_df.shape[1]),
    "identity_columns": list(IDENTITY_COLUMNS),
    "metadata_columns": list(METADATA_COLUMNS),
    "target_column": TARGET_COLUMN,
    "model_feature_columns": list(MODEL_FEATURE_COLUMNS),
    "n_model_features": len(MODEL_FEATURE_COLUMNS),
    "class_distribution": full_class_dist,
    "source_distribution": {str(k): int(v) for k, v in source_dist.items()},
    "boolean_feature_distributions": boolean_distributions,
}

print("Total rows:", dataset_statistics["total_rows"])
print("Total columns:", dataset_statistics["total_columns"])
print("Model features:", dataset_statistics["n_model_features"])
print("Legitimate count:", full_class_dist["n_legitimate"])
print("Phishing count:", full_class_dist["n_phishing"])
print("Class percentages:", full_class_dist["percentages"])
print("Source distribution:", dataset_statistics["source_distribution"])
print("\\nBoolean feature distributions:")
for column, dist in boolean_distributions.items():
    print(f"  {column}: {dist}")
'''
    ),
    md(
        """## 7. Feature Separation

| Role | Columns | Usage |
|------|---------|-------|
| Metadata | `url`, `source` | Traceability, FastAPI/React demo — **never model inputs** |
| Target | `label` | Supervised learning target |
| Model features | 18 Approved engineered features | Predictive inputs for Notebook 06+ |

All columns remain in exported CSVs for auditability; modelling notebooks must drop metadata before fitting."""
    ),
    code(
        '''print("Metadata (not model inputs):", METADATA_COLUMNS)
print("Target:", TARGET_COLUMN)
print("Model features (n=%d):" % len(MODEL_FEATURE_COLUMNS))
for name in MODEL_FEATURE_COLUMNS:
    print(f"  - {name}")

assert set(METADATA_COLUMNS).isdisjoint(MODEL_FEATURE_COLUMNS)
assert TARGET_COLUMN not in MODEL_FEATURE_COLUMNS
assert TARGET_COLUMN not in METADATA_COLUMNS
assert len(MODEL_FEATURE_COLUMNS) == 18
logger.info("Feature role separation confirmed.")
'''
    ),
    md(
        """## 8. Demo Stream Generation

Create a stratified 1,000-row `demo_stream.csv` (`random_state=42`) for FastAPI/React demonstration only.

This hold-out is **removed** before train/validation/test splitting and is **not** used for training or drift simulation."""
    ),
    code(
        '''if len(features_df) <= DEMO_SIZE:
    raise ValueError(
        f"Dataset has {len(features_df)} rows; cannot hold out demo size {DEMO_SIZE}."
    )

demo_df, remaining_df = train_test_split(
    features_df,
    train_size=DEMO_SIZE,
    stratify=features_df[TARGET_COLUMN],
    random_state=RANDOM_STATE,
    shuffle=True,
)

demo_df = demo_df.reset_index(drop=True)
remaining_df = remaining_df.reset_index(drop=True)

demo_class_dist = class_distribution(demo_df)
remaining_class_dist = class_distribution(remaining_df)

print("Demo stream size:", len(demo_df))
print("Demo class distribution:", demo_class_dist)
print("Remaining size after demo hold-out:", len(remaining_df))
print("Remaining class distribution:", remaining_class_dist)

if demo_class_dist["n_legitimate"] == 0 or demo_class_dist["n_phishing"] == 0:
    raise ValueError("Demo stream must contain both legitimate and phishing URLs.")

logger.info("Demo stream created (n=%d) and removed from modelling pool.", len(demo_df))
'''
    ),
    md(
        """## 9. Train / Validation / Test Split

On the remaining rows after demo hold-out, perform stratified splits with `random_state=42`:

- Train **80%**
- Validation **10%**
- Test **10%**
"""
    ),
    code(
        '''# First split: 80% train / 20% temp (validation+test)
train_df, temp_df = train_test_split(
    remaining_df,
    train_size=TRAIN_RATIO,
    stratify=remaining_df[TARGET_COLUMN],
    random_state=RANDOM_STATE,
    shuffle=True,
)

# Second split: half of temp → validation (10%), half → test (10%)
validation_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    stratify=temp_df[TARGET_COLUMN],
    random_state=RANDOM_STATE,
    shuffle=True,
)

train_df = train_df.reset_index(drop=True)
validation_df = validation_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

train_dist = class_distribution(train_df)
validation_dist = class_distribution(validation_df)
test_dist = class_distribution(test_df)

print("Train size:", len(train_df), train_dist)
print("Validation size:", len(validation_df), validation_dist)
print("Test size:", len(test_df), test_dist)
print("Demo size:", len(demo_df), demo_class_dist)

approx_total = len(remaining_df)
print("\\nApproximate ratios vs remaining pool:")
print(f"  train: {len(train_df) / approx_total:.4f} (target {TRAIN_RATIO})")
print(f"  validation: {len(validation_df) / approx_total:.4f} (target {VALIDATION_RATIO})")
print(f"  test: {len(test_df) / approx_total:.4f} (target {TEST_RATIO})")

logger.info("Stratified train/validation/test splits complete.")
'''
    ),
    md(
        """## 10. Verify Splits

Confirm sizes, class distributions, and **mutual exclusivity** of URLs across train, validation, test, and demo."""
    ),
    code(
        '''named_splits = {
    "train": train_df,
    "validation": validation_df,
    "test": test_df,
    "demo_stream": demo_df,
}

url_counts = assert_mutually_exclusive_urls(named_splits)

union_n = sum(len(frame) for frame in named_splits.values())
if union_n != len(features_df):
    raise ValueError(
        f"Split row union ({union_n}) != original rows ({len(features_df)})."
    )

print("Split sizes:")
for name, frame in named_splits.items():
    dist = class_distribution(frame)
    print(
        f"  {name}: n={len(frame)}, "
        f"legitimate={dist['n_legitimate']}, phishing={dist['n_phishing']}, "
        f"pct={dist['percentages']}"
    )

print("Unique URL counts:", url_counts)
print("Row accounting OK: all splits are mutually exclusive and cover the full matrix.")
'''
    ),
    md(
        """## 11. Export Datasets

Write CSV artefacts under `datasets/ml/`."""
    ),
    code(
        '''def export_csv(frame: pd.DataFrame, path: Path) -> None:
    """Export a dataframe to CSV with overwrite warning."""
    if path.exists():
        logger.warning("Overwriting existing file: %s", path)
        print(f"WARNING: overwriting {path}")
    frame.to_csv(path, index=False)
    logger.info("Exported %s rows -> %s", len(frame), path)


export_csv(train_df, TRAIN_CSV_PATH)
export_csv(validation_df, VALIDATION_CSV_PATH)
export_csv(test_df, TEST_CSV_PATH)
export_csv(demo_df, DEMO_CSV_PATH)

print("\\nExports complete:")
print("  train:", TRAIN_CSV_PATH)
print("  validation:", VALIDATION_CSV_PATH)
print("  test:", TEST_CSV_PATH)
print("  demo_stream:", DEMO_CSV_PATH)
'''
    ),
    md(
        """## 12. Reports

Write `split_summary.json` and `dataset_statistics.json` under `reports/dataset/`."""
    ),
    code(
        '''created_at_utc = datetime.now(timezone.utc).isoformat()

split_summary: dict[str, Any] = {
    "created_at_utc": created_at_utc,
    "notebook": "05_dataset_preparation.ipynb",
    "notebook_version": "1.0.0",
    "input_path": str(FEATURES_CSV_PATH.relative_to(PROJECT_ROOT)),
    "random_state": RANDOM_STATE,
    "split_method": (
        "stratified_holdout_demo_then_train_test_split_"
        "80_10_10_on_remaining"
    ),
    "demo": {
        "size": DEMO_SIZE,
        "path": str(DEMO_CSV_PATH.relative_to(PROJECT_ROOT)),
        "class_distribution": demo_class_dist,
        "purpose": "FastAPI/React demonstration only (not used for training)",
    },
    "ratios": {
        "train": TRAIN_RATIO,
        "validation": VALIDATION_RATIO,
        "test": TEST_RATIO,
        "basis": "remaining rows after demo hold-out",
    },
    "dataset_sizes": {
        "original": int(len(features_df)),
        "demo_stream": int(len(demo_df)),
        "remaining_after_demo": int(len(remaining_df)),
        "train": int(len(train_df)),
        "validation": int(len(validation_df)),
        "test": int(len(test_df)),
    },
    "class_distributions": {
        "original": full_class_dist,
        "demo_stream": demo_class_dist,
        "train": train_dist,
        "validation": validation_dist,
        "test": test_dist,
    },
    "outputs": {
        "train": str(TRAIN_CSV_PATH.relative_to(PROJECT_ROOT)),
        "validation": str(VALIDATION_CSV_PATH.relative_to(PROJECT_ROOT)),
        "test": str(TEST_CSV_PATH.relative_to(PROJECT_ROOT)),
        "demo_stream": str(DEMO_CSV_PATH.relative_to(PROJECT_ROOT)),
    },
    "mutual_exclusivity_verified": True,
    "boolean_columns_converted_to_int": list(BOOLEAN_FEATURE_COLUMNS),
}

dataset_statistics["created_at_utc"] = created_at_utc
dataset_statistics["split_summary_path"] = str(
    SPLIT_SUMMARY_PATH.relative_to(PROJECT_ROOT)
)

SPLIT_SUMMARY_PATH.write_text(
    json.dumps(split_summary, indent=2, default=str),
    encoding="utf-8",
)
DATASET_STATS_PATH.write_text(
    json.dumps(dataset_statistics, indent=2, default=str),
    encoding="utf-8",
)

logger.info("Wrote %s", SPLIT_SUMMARY_PATH)
logger.info("Wrote %s", DATASET_STATS_PATH)
print("Reports written:")
print(" ", SPLIT_SUMMARY_PATH)
print(" ", DATASET_STATS_PATH)
'''
    ),
    md(
        """## 13. Notebook Summary"""
    ),
    code(
        '''elapsed = time.perf_counter() - t0
print("=" * 72)
print("NOTEBOOK 05 — DATASET PREPARATION & SPLITTING SUMMARY")
print("=" * 72)
print(f"Input                  : {FEATURES_CSV_PATH}")
print(f"Original rows          : {len(features_df)}")
print(f"Demo stream            : {len(demo_df)}")
print(f"Train                  : {len(train_df)}")
print(f"Validation             : {len(validation_df)}")
print(f"Test                   : {len(test_df)}")
print(f"Model features         : {len(MODEL_FEATURE_COLUMNS)}")
print(f"Random state           : {RANDOM_STATE}")
print(f"Mutual exclusivity     : VERIFIED")
print(f"Elapsed since load (s) : {elapsed:.3f}")
print(f"Train CSV              : {TRAIN_CSV_PATH}")
print(f"Validation CSV         : {VALIDATION_CSV_PATH}")
print(f"Test CSV               : {TEST_CSV_PATH}")
print(f"Demo CSV               : {DEMO_CSV_PATH}")
print(f"Split summary          : {SPLIT_SUMMARY_PATH}")
print(f"Dataset statistics     : {DATASET_STATS_PATH}")
print("=" * 72)
print("SUCCESS: Dataset preparation and splitting completed.")
print("Next: Notebook 06 — Baseline Model Comparison (no training in this notebook).")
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
