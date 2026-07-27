"""Build notebooks/emails/01_dataset_study.ipynb (email pipeline only).

Does not modify URL pipeline artefacts. Run:

    python scripts/build_email_notebook_01_dataset_study.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "emails" / "01_dataset_study.ipynb"


def md(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(source.strip("\n") + "\n")


def code(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(source.strip("\n") + "\n")


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "pygments_lexer": "ipython3"}

    cells: list[nbf.NotebookNode] = []

    cells.append(
        md(
            """
# Email Pipeline — Dataset Inventory & Source Study

This notebook is the **Dataset Study** phase for the **email modality** of the
*Adaptive Phishing Detection Framework*.

It inventories candidate email corpora, documents **source-native label semantics**,
and produces analytical metadata under `reports/email_dataset_study/`.

| In scope | Out of scope |
|----------|--------------|
| Read-only inventory of registered email assets | Corpus v1 construction |
| Schemas, row counts, raw labels, missingness | Relabelling / `binary_label` |
| Duplicate **indicators** (report only) | Deduplication / cleaning |
| Nazario ↔ PhishFuzzer overlap **measurement** | Train/validation/test splits |
| Email-specific report CSVs/JSON | Feature engineering / training |

**Parallel development:** the URL pipeline under `notebooks/urls/`, `src/feature_engineering/`,
`src/ml/`, URL datasets, models, and URL reports is **not modified** by this notebook.
"""
        )
    )

    cells.append(
        md(
            """
## 1. Research Metadata

| Field | Value |
|-------|-------|
| Project Title | Adaptive Phishing Detection Framework |
| Notebook | `notebooks/emails/01_dataset_study.ipynb` |
| Title | Email Pipeline — Dataset Inventory & Source Study |
| Version | `1.0.0` |
| Modality | Email |
| Phase | Dataset Study |
| Downstream (not executed here) | Email preprocessing / corpus construction |
"""
        )
    )

    cells.append(
        md(
            """
## 2. Methodological Rules (Hard Constraints)

1. **Raw immutability:** files under `datasets/raw/emails/` are opened read-only and never overwritten.
2. **Label safety:** a stored `label=1` does **not** universally mean phishing.
3. **No remapping:** this notebook does **not** create `binary_label` or map spam→phishing.
4. **No construction:** no balancing, sampling, splitting, merging, or record deletion.
5. **No modelling:** no feature engineering and no training.
6. **Provenance:** every finding is tied to `dataset_name` + relative path.
7. **Reports only:** writes are limited to analytical metadata under `reports/email_dataset_study/`.
8. **Duplicates:** measure and report only; do not remove.
9. **URL isolation:** do not read/write URL processed/ML datasets, URL models, or URL report trees for outputs.
"""
        )
    )

    cells.append(
        md(
            """
## 3. Operational Class Definitions (Context Only — Not Applied Here)

**PHISHING (future operational definition):** a deceptive email that impersonates or misrepresents a
trusted entity/person and attempts to induce an attacker-benefiting action (credentials, sensitive
data, deceptive links, malicious verification, malicious attachments, fraudulent transactions, etc.).

**NON-PHISHING (future)** includes legitimate mail and non-phishing spam (ads, bulk marketing, etc.).

> These definitions are **documentation only**. Notebook 01 does **not** assign phishing/non-phishing
> labels. Raw source fields (`label`, `Type`, `Email Type`) are preserved exactly.
"""
        )
    )

    cells.append(
        md(
            """
## 4. Label Concept Model (Future Layers)

| Concept | Role in project | Notebook 01 |
|---------|-----------------|-------------|
| `original_label` | Value as stored in the source file | **Reported** |
| `source_class` | Corpus-native meaning (phishing / spam / ham / Valid / …) | Described in prose only |
| `binary_label` | Eventual 1=phishing / 0=non-phishing | **Not created** |
"""
        )
    )

    cells.append(
        code(
            """
from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from IPython.display import display

# Large email bodies exceed the default CSV field size.
csv.field_size_limit(10**9)

pd.set_option("display.max_colwidth", 120)
pd.set_option("display.max_rows", 100)

print("python:", sys.version)
print("pandas:", pd.__version__)
print("numpy:", np.__version__)
"""
        )
    )

    cells.append(
        code(
            """
def find_project_root(start: Path | None = None) -> Path:
    # Walk parents until repository markers are found.
    here = (start or Path.cwd()).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "datasets").is_dir() and (candidate / "notebooks").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not resolve PROJECT_ROOT (expected datasets/ and notebooks/)."
    )


PROJECT_ROOT = find_project_root()
RAW_EMAILS_DIR = PROJECT_ROOT / "datasets" / "raw" / "emails"
REPORT_DIR = PROJECT_ROOT / "reports" / "email_dataset_study"
WRITE_REPORTS = True
NOTEBOOK_VERSION = "1.0.0"
SUBJECT_PREVIEW_CHARS = 120
BODY_PREVIEW_CHARS = 200

assert RAW_EMAILS_DIR.is_dir(), f"Missing raw email directory: {RAW_EMAILS_DIR}"

print("PROJECT_ROOT:", PROJECT_ROOT)
print("RAW_EMAILS_DIR:", RAW_EMAILS_DIR)
print("REPORT_DIR:", REPORT_DIR)
print("WRITE_REPORTS:", WRITE_REPORTS)
"""
        )
    )

    cells.append(
        md(
            """
## 5. Conservative Text Normalisation (Duplicate / Overlap Only)

Used **only** for duplicate keys and Nazario↔PhishFuzzer overlap measurement.

**Allowed steps (in order):**

1. Missing → empty string  
2. Unicode NFKC  
3. `casefold()`  
4. Normalise CR/LF → `\\n`  
5. Collapse repeated whitespace  
6. Strip leading/trailing whitespace  

**Not performed:** punctuation removal, URL stripping, stemming/lemmatisation, stopword removal,
HTML semantic stripping, name removal, or other aggressive NLP edits.
"""
        )
    )

    cells.append(
        code(
            """
def safe_text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if pd.isna(value):
        return ""
    return str(value)


def conservative_normalize(text: object) -> str:
    # Conservative normalisation for duplicate/overlap keys (not NLP preprocessing).
    s = safe_text(text)
    s = unicodedata.normalize("NFKC", s)
    s = s.casefold()
    s = s.replace("\\r\\n", "\\n").replace("\\r", "\\n")
    s = " ".join(s.split())
    return s.strip()


def preview_text(text: object, limit: int) -> str:
    s = safe_text(text).replace("\\n", " ")
    if len(s) <= limit:
        return s
    return s[: limit - 1] + "\u2026"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def text_length_stats(series: pd.Series) -> dict[str, float]:
    lengths = series.map(lambda x: len(safe_text(x)))
    if lengths.empty:
        return {
            "count": 0,
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "min": np.nan,
            "max": np.nan,
            "p25": np.nan,
            "p50": np.nan,
            "p75": np.nan,
            "p95": np.nan,
            "p99": np.nan,
        }
    arr = lengths.to_numpy(dtype=np.int64)
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=0)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p50": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
    }


def duplicate_report(keys: pd.Series) -> dict[str, int]:
    # Report duplicate indicators for a key series (no deletion).
    total = int(len(keys))
    vc = keys.value_counts(dropna=False)
    n_unique = int(vc.shape[0])
    dup_groups = vc[vc > 1]
    n_dup_groups = int(dup_groups.shape[0])
    n_dup_rows = int(dup_groups.sum() - n_dup_groups) if n_dup_groups else 0
    n_rows_in_dup_groups = int(dup_groups.sum()) if n_dup_groups else 0
    max_group = int(dup_groups.max()) if n_dup_groups else (1 if total else 0)
    return {
        "total_rows": total,
        "unique_keys": n_unique,
        "duplicate_rows_extra": n_dup_rows,
        "rows_in_duplicate_groups": n_rows_in_dup_groups,
        "duplicate_groups": n_dup_groups,
        "max_group_size": max_group,
    }


print("Helpers ready.")
"""
        )
    )

    cells.append(
        md(
            """
## 6. Dataset Registry

Status taxonomy:

| Status | Meaning |
|--------|---------|
| `PRIMARY_CANDIDATE` | Primary phishing-positive candidate |
| `PARTIAL_CANDIDATE` | Mixed source; later selective audit required |
| `PRIMARY_NEGATIVE_CANDIDATE` | Spam/ham-style source; **not** auto-phishing |
| `HOLDOUT` | Reserved for later OOD / auxiliary analysis |
| `AUXILIARY_ONLY` | Small validation-style source; not for training |
| `DERIVED_EXCLUDED` | Documented only; not used for Corpus v1 planning |

Canonical **full-analysis** paths are fixed. Missing files are reported; similar files are **not**
silently substituted.
"""
        )
    )

    cells.append(
        code(
            """
REGISTRY_ROWS: list[dict[str, str]] = [
    {
        "dataset_name": "nazario",
        "path": "datasets/raw/emails/Nazario.csv",
        "format": "csv",
        "status": "PRIMARY_CANDIDATE",
        "semantic_role": "Primary real phishing-positive source",
        "raw_label_semantics": "label=1 means phishing (phishing-only corpus in this file)",
        "analysis_depth": "full",
        "notes": "Canonical phishing-positive candidate for Corpus v1 planning",
    },
    {
        "dataset_name": "phishfuzzer_original_seed_v1",
        "path": "datasets/raw/emails/PhishFuzzer_emails_original_seed_v1.json",
        "format": "json",
        "status": "PARTIAL_CANDIDATE",
        "semantic_role": "Mixed Phishing / Spam / Valid; many phishing rows Nazario-related",
        "raw_label_semantics": "Type in {Phishing, Spam, Valid} preserved exactly",
        "analysis_depth": "full",
        "notes": "Do not extract final non-Nazario subset in Notebook 01",
    },
    {
        "dataset_name": "spamassassin",
        "path": "datasets/raw/emails/SpamAssasin.csv",
        "format": "csv",
        "status": "PRIMARY_NEGATIVE_CANDIDATE",
        "semantic_role": "Spam/ham-style negatives (unmapped); not auto-phishing",
        "raw_label_semantics": "Native spam/ham-style label field; label=1 is NOT phishing",
        "analysis_depth": "full",
        "notes": "Filename spelling SpamAssasin retained (raw immutable)",
    },
    {
        "dataset_name": "ceas_08",
        "path": "datasets/raw/emails/CEAS_08.csv",
        "format": "csv",
        "status": "PRIMARY_NEGATIVE_CANDIDATE",
        "semantic_role": "Spam/ham-style negatives (unmapped); not auto-phishing",
        "raw_label_semantics": "Native spam/ham-style label field; label=1 is NOT phishing",
        "analysis_depth": "full",
        "notes": "Canonical path CEAS_08.csv (underscore)",
    },
    {
        "dataset_name": "enron_csv",
        "path": "datasets/raw/emails/Enron.csv",
        "format": "csv",
        "status": "PRIMARY_NEGATIVE_CANDIDATE",
        "semantic_role": "Spam/ham-style negatives (unmapped); not auto-phishing",
        "raw_label_semantics": "Native label field on subject/body CSV; label=1 is NOT phishing",
        "analysis_depth": "full",
        "notes": "Tabular Enron dump; distinct from raw maildir",
    },
    {
        "dataset_name": "ling",
        "path": "datasets/raw/emails/Ling.csv",
        "format": "csv",
        "status": "PRIMARY_NEGATIVE_CANDIDATE",
        "semantic_role": "Spam/ham-style negatives (unmapped); not auto-phishing",
        "raw_label_semantics": "Native label field; label=1 is NOT phishing",
        "analysis_depth": "full",
        "notes": "Ling-Spam style corpus",
    },
    {
        "dataset_name": "nigerian_fraud",
        "path": "datasets/raw/emails/Nigerian_Fraud.csv",
        "format": "csv",
        "status": "HOLDOUT",
        "semantic_role": "Fraud/scam / social-engineering holdout; not auto-phishing",
        "raw_label_semantics": "Native label preserved; do not equate to phishing automatically",
        "analysis_depth": "full",
        "notes": "Planned future OOD / malicious-email analysis",
    },
    {
        "dataset_name": "phishing_validation_emails",
        "path": "datasets/raw/emails/Phishing_validation_emails.csv",
        "format": "csv",
        "status": "AUXILIARY_ONLY",
        "semantic_role": "Small auxiliary validation-style source; do not train on",
        "raw_label_semantics": "Email Type in {Safe Email, Phishing Email} preserved as strings",
        "analysis_depth": "full",
        "notes": "Neutral id phishing_validation_emails; not labelled Twente without provenance",
    },
    # Document-only / excluded
    {
        "dataset_name": "nazario_5",
        "path": "datasets/raw/emails/Nazario_5.csv",
        "format": "csv",
        "status": "DERIVED_EXCLUDED",
        "semantic_role": "Nazario variant with additional label=0 rows; excluded from Corpus v1 planning",
        "raw_label_semantics": "Not deeply analysed in Notebook 01",
        "analysis_depth": "document_only",
        "notes": "Derived/ambiguous construction relative to Nazario.csv",
    },
    {
        "dataset_name": "meajor_cleaned_preprocessed",
        "path": "datasets/raw/emails/meajor_cleaned_preprocessed.csv",
        "format": "csv",
        "status": "DERIVED_EXCLUDED",
        "semantic_role": "Already cleaned/preprocessed TREC-derived feature table",
        "raw_label_semantics": "Excluded; derived representation",
        "analysis_depth": "document_only",
        "notes": "Lives under raw/ but is not a raw corpus for Corpus v1",
    },
    {
        "dataset_name": "trec_05",
        "path": "datasets/raw/emails/New folder/TREC-05.csv",
        "format": "csv",
        "status": "DERIVED_EXCLUDED",
        "semantic_role": "TREC corpus dump",
        "raw_label_semantics": "Excluded from deep Notebook 01 analysis",
        "analysis_depth": "document_only",
        "notes": "TREC-derived; not used for Corpus v1 planning here",
    },
    {
        "dataset_name": "trec_06",
        "path": "datasets/raw/emails/New folder/TREC-06.csv",
        "format": "csv",
        "status": "DERIVED_EXCLUDED",
        "semantic_role": "TREC corpus dump",
        "raw_label_semantics": "Excluded from deep Notebook 01 analysis",
        "analysis_depth": "document_only",
        "notes": "TREC-derived",
    },
    {
        "dataset_name": "trec_07",
        "path": "datasets/raw/emails/New folder/TREC-07.csv",
        "format": "csv",
        "status": "DERIVED_EXCLUDED",
        "semantic_role": "TREC corpus dump",
        "raw_label_semantics": "Excluded from deep Notebook 01 analysis",
        "analysis_depth": "document_only",
        "notes": "TREC-derived",
    },
    {
        "dataset_name": "vectorized_assassin",
        "path": "datasets/raw/emails/New folder/Vectorized/Assassin_vectorized_data.csv",
        "format": "csv",
        "status": "DERIVED_EXCLUDED",
        "semantic_role": "Sparse vectorized representation",
        "raw_label_semantics": "Excluded",
        "analysis_depth": "document_only",
        "notes": "Derived features; not raw email text",
    },
    {
        "dataset_name": "vectorized_ceas_08",
        "path": "datasets/raw/emails/New folder/Vectorized/CEAS-08_vectorized_data.csv",
        "format": "csv",
        "status": "DERIVED_EXCLUDED",
        "semantic_role": "Sparse vectorized representation",
        "raw_label_semantics": "Excluded",
        "analysis_depth": "document_only",
        "notes": "Derived features",
    },
    {
        "dataset_name": "vectorized_enron",
        "path": "datasets/raw/emails/New folder/Vectorized/Enron_vectorized_data.csv",
        "format": "csv",
        "status": "DERIVED_EXCLUDED",
        "semantic_role": "Sparse vectorized representation",
        "raw_label_semantics": "Excluded",
        "analysis_depth": "document_only",
        "notes": "Derived features",
    },
    {
        "dataset_name": "vectorized_ling",
        "path": "datasets/raw/emails/New folder/Vectorized/Ling_vectorized_data.csv",
        "format": "csv",
        "status": "DERIVED_EXCLUDED",
        "semantic_role": "Sparse vectorized representation",
        "raw_label_semantics": "Excluded",
        "analysis_depth": "document_only",
        "notes": "Derived features",
    },
    {
        "dataset_name": "vectorized_trec_05",
        "path": "datasets/raw/emails/New folder/Vectorized/TREC-05_vectorized_data.csv",
        "format": "csv",
        "status": "DERIVED_EXCLUDED",
        "semantic_role": "Sparse vectorized representation",
        "raw_label_semantics": "Excluded",
        "analysis_depth": "document_only",
        "notes": "Derived features",
    },
    {
        "dataset_name": "vectorized_trec_06",
        "path": "datasets/raw/emails/New folder/Vectorized/TREC-06_vectorized_data.csv",
        "format": "csv",
        "status": "DERIVED_EXCLUDED",
        "semantic_role": "Sparse vectorized representation",
        "raw_label_semantics": "Excluded",
        "analysis_depth": "document_only",
        "notes": "Derived features",
    },
    {
        "dataset_name": "vectorized_trec_07",
        "path": "datasets/raw/emails/New folder/Vectorized/TREC-07_vectorized_data.csv",
        "format": "csv",
        "status": "DERIVED_EXCLUDED",
        "semantic_role": "Sparse vectorized representation",
        "raw_label_semantics": "Excluded",
        "analysis_depth": "document_only",
        "notes": "Derived features",
    },
    {
        "dataset_name": "assassin_duplicate_file",
        "path": "datasets/raw/emails/New folder/Assassin.csv",
        "format": "csv",
        "status": "DERIVED_EXCLUDED",
        "semantic_role": "Duplicate path of SpamAssasin.csv (byte-identical in prior audit)",
        "raw_label_semantics": "Not a second negative source",
        "analysis_depth": "document_only",
        "notes": "Do not silently substitute for missing SpamAssasin.csv",
    },
    {
        "dataset_name": "ceas_08_hyphen_duplicate_file",
        "path": "datasets/raw/emails/New folder/CEAS-08.csv",
        "format": "csv",
        "status": "DERIVED_EXCLUDED",
        "semantic_role": "Duplicate path of CEAS_08.csv (byte-identical in prior audit)",
        "raw_label_semantics": "Not a second negative source",
        "analysis_depth": "document_only",
        "notes": "Do not silently substitute for missing CEAS_08.csv",
    },
    {
        "dataset_name": "enron_maildir",
        "path": "datasets/raw/emails/maildir",
        "format": "maildir",
        "status": "DERIVED_EXCLUDED",
        "semantic_role": "Raw Enron maildir tree",
        "raw_label_semantics": "No tabular label field; excluded from deep analysis",
        "analysis_depth": "document_only",
        "notes": "Do not recursively hash; existence/size status only",
    },
    {
        "dataset_name": "enron_mail_archive",
        "path": "datasets/enron_mail_20150507.tar.gz",
        "format": "tar.gz",
        "status": "DERIVED_EXCLUDED",
        "semantic_role": "Enron mail archive",
        "raw_label_semantics": "Archive; excluded from deep analysis",
        "analysis_depth": "document_only",
        "notes": "Existence/size only; no recursive extraction",
    },
]

registry_df = pd.DataFrame(REGISTRY_ROWS)
display(registry_df)
"""
        )
    )

    cells.append(
        md(
            """
## 7. File Validation (Existence, Size, SHA-256)

SHA-256 is **required** for all `analysis_depth=full` source files (chunked reads).

For `maildir` / large archive: record existence and size; **do not** recursively hash maildir contents.
"""
        )
    )

    cells.append(
        code(
            """
inventory_rows: list[dict[str, Any]] = []
missing_full: list[str] = []

for row in REGISTRY_ROWS:
    rel = row["path"]
    path = PROJECT_ROOT / rel
    exists = path.exists()
    size_bytes: int | None = None
    sha = ""
    hash_status = "not_applicable"

    if exists:
        if path.is_file():
            size_bytes = int(path.stat().st_size)
            if row["analysis_depth"] == "full":
                sha = sha256_file(path)
                hash_status = "sha256_ok"
            elif row["format"] == "tar.gz":
                hash_status = "skipped_large_archive_no_hash"
            else:
                hash_status = "skipped_document_only"
        elif path.is_dir():
            # Practical status only: do not recursively hash or size-walk maildir.
            size_bytes = None
            hash_status = "skipped_maildir_no_recursive_hash_or_sizewalk"
    else:
        if row["analysis_depth"] == "full":
            missing_full.append(row["dataset_name"])
            hash_status = "missing_required"
        else:
            hash_status = "missing_optional_document_only"

    inventory_rows.append(
        {
            "dataset_name": row["dataset_name"],
            "path": rel,
            "exists": exists,
            "size_bytes": size_bytes,
            "size_mb": None if size_bytes is None else round(size_bytes / (1024 * 1024), 4),
            "sha256": sha,
            "hash_status": hash_status,
            "status": row["status"],
            "analysis_depth": row["analysis_depth"],
            "n_rows": None,
            "n_columns": None,
            "columns_json": "",
            "load_status": "pending" if row["analysis_depth"] == "full" else "skipped_document_only",
        }
    )

inventory_df = pd.DataFrame(inventory_rows)
display(inventory_df[["dataset_name", "exists", "size_mb", "hash_status", "sha256", "analysis_depth"]])

MISSING_FULL_ANALYSIS = list(missing_full)
if MISSING_FULL_ANALYSIS:
    print("=" * 80)
    print("ERROR: Canonical full-analysis source(s) MISSING.")
    print("No silent substitution of alternate files will be performed.")
    for name in MISSING_FULL_ANALYSIS:
        rel = registry_df.loc[registry_df["dataset_name"] == name, "path"].iloc[0]
        print(f"  - {name}: {rel}")
    print("Notebook will continue with available full-analysis sources only.")
    print("=" * 80)
else:
    print("All full-analysis sources present.")
"""
        )
    )

    cells.append(
        md(
            """
## 8. Load Full-Analysis Sources (Read-Only)

Only the eight canonical full-analysis files are loaded into DataFrames.
Excluded assets are **not** parsed for row counts.
"""
        )
    )

    cells.append(
        code(
            """
FULL_NAMES = [
    "nazario",
    "phishfuzzer_original_seed_v1",
    "spamassassin",
    "ceas_08",
    "enron_csv",
    "ling",
    "nigerian_fraud",
    "phishing_validation_emails",
]

frames: dict[str, pd.DataFrame] = {}
load_errors: dict[str, str] = {}

for row in REGISTRY_ROWS:
    name = row["dataset_name"]
    if name not in FULL_NAMES:
        continue
    path = PROJECT_ROOT / row["path"]
    idx = inventory_df.index[inventory_df["dataset_name"] == name][0]
    if not path.exists():
        inventory_df.at[idx, "load_status"] = "missing_file"
        print(f"SKIP (missing, no substitution): {name} -> {row['path']}")
        continue
    try:
        if row["format"] == "json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, list):
                raise TypeError(f"Expected JSON list, got {type(payload).__name__}")
            df = pd.DataFrame(payload)
        else:
            df = pd.read_csv(path, low_memory=False)
        frames[name] = df
        inventory_df.at[idx, "n_rows"] = int(len(df))
        inventory_df.at[idx, "n_columns"] = int(df.shape[1])
        inventory_df.at[idx, "columns_json"] = json.dumps(list(df.columns), ensure_ascii=True)
        inventory_df.at[idx, "load_status"] = "ok"
        print(f"LOADED {name}: shape={df.shape}")
    except Exception as exc:  # noqa: BLE001 - surface load failures clearly
        load_errors[name] = f"{type(exc).__name__}: {exc}"
        inventory_df.at[idx, "load_status"] = f"error:{type(exc).__name__}"
        print(f"ERROR loading {name}: {load_errors[name]}")

if load_errors:
    raise RuntimeError(f"Failed to load present canonical sources: {load_errors}")
if not frames:
    raise RuntimeError("No full-analysis sources could be loaded.")
print("Loaded frames:", sorted(frames.keys()))
"""
        )
    )

    cells.append(
        md(
            """
## 9. Schema Inspection

Previews truncate **display only** (subject ≈120 chars, body/text ≈200 chars).
Underlying frames are not truncated.
"""
        )
    )

    cells.append(
        code(
            """
schema_rows: list[dict[str, Any]] = []

for name, df in frames.items():
    schema_rows.append(
        {
            "dataset_name": name,
            "n_rows": len(df),
            "n_columns": df.shape[1],
            "columns": list(df.columns),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        }
    )
    print("=" * 80)
    print(name)
    print("columns:", list(df.columns))
    print("dtypes:")
    print(df.dtypes)
    preview = df.head(2).copy()
    for col in preview.columns:
        cl = str(col).lower()
        if cl == "subject":
            preview[col] = preview[col].map(lambda x: preview_text(x, SUBJECT_PREVIEW_CHARS))
        elif cl in {"body", "email text", "email_text"}:
            preview[col] = preview[col].map(lambda x: preview_text(x, BODY_PREVIEW_CHARS))
    display(preview)

schema_summary = pd.DataFrame(
    [
        {
            "dataset_name": r["dataset_name"],
            "n_rows": r["n_rows"],
            "n_columns": r["n_columns"],
            "columns": ", ".join(r["columns"]),
        }
        for r in schema_rows
    ]
)
display(schema_summary)
"""
        )
    )

    cells.append(
        md(
            """
## 10. Original Label / Type Distributions

Values are shown **exactly as stored**. No phishing/non-phishing normalisation.
"""
        )
    )

    cells.append(
        code(
            """
LABEL_FIELD_MAP = {
    "nazario": "label",
    "phishfuzzer_original_seed_v1": "Type",
    "spamassassin": "label",
    "ceas_08": "label",
    "enron_csv": "label",
    "ling": "label",
    "nigerian_fraud": "label",
    "phishing_validation_emails": "Email Type",
}

label_dist_rows: list[dict[str, Any]] = []
label_summaries: dict[str, dict[str, int]] = {}

for name, field in LABEL_FIELD_MAP.items():
    if name not in frames:
        print(f"SKIP label distribution (not loaded): {name}")
        continue
    df = frames[name]
    if field not in df.columns:
        raise KeyError(f"{name}: expected label field '{field}' not in columns {list(df.columns)}")
    counts = df[field].value_counts(dropna=False)
    label_summaries[name] = {str(k): int(v) for k, v in counts.items()}
    total = int(counts.sum())
    for value, count in counts.items():
        label_dist_rows.append(
            {
                "dataset_name": name,
                "label_field": field,
                "original_value": str(value),
                "count": int(count),
                "proportion": float(count) / total if total else 0.0,
            }
        )
    print(f"{name} [{field}]:", label_summaries[name])

label_distribution_df = pd.DataFrame(label_dist_rows)
display(label_distribution_df)
"""
        )
    )

    cells.append(
        md(
            """
### Label semantics commentary (not remapping)

| Dataset | How to read raw labels in Notebook 01 |
|---------|----------------------------------------|
| nazario | Phishing-positive corpus semantics (`label` as stored) |
| phishfuzzer | Preserve `Type` ∈ {Phishing, Spam, Valid} exactly |
| spamassassin / ceas_08 / enron_csv / ling | Spam/ham-style native labels — **not** phishing labels |
| nigerian_fraud | Fraud/scam holdout semantics — **not** auto-phishing |
| phishing_validation_emails | Preserve `Safe Email` / `Phishing Email` strings |
"""
        )
    )

    cells.append(
        md("## 11. Missing-Value Analysis")
    )

    cells.append(
        code(
            """
def missingness_for_frame(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = len(df)
    for col in df.columns:
        series = df[col]
        nulls = series.isna().sum()
        if series.dtype == object or pd.api.types.is_string_dtype(series):
            empties = series.map(lambda x: isinstance(x, str) and x.strip() == "").sum()
        else:
            empties = 0
        missing = int(nulls + empties)
        rows.append(
            {
                "column": col,
                "null_count": int(nulls),
                "empty_string_count": int(empties),
                "missing_total": missing,
                "missing_proportion": missing / n if n else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values("missing_total", ascending=False)


missingness_by_dataset: dict[str, pd.DataFrame] = {}
for name, df in frames.items():
    miss = missingness_for_frame(df)
    missingness_by_dataset[name] = miss
    print("=" * 80)
    print(name)
    display(miss)
"""
        )
    )

    cells.append(
        md(
            """
## 12. Field Availability Matrix

Canonical interests are mapped to source columns when present (including aliases such as
`Email Text` → body-like text).
"""
        )
    )

    cells.append(
        code(
            """
CANONICAL_FIELDS = [
    "sender",
    "receiver",
    "date",
    "subject",
    "body",
    "urls",
    "attachments_or_file",
    "language",
    "source",
    "year",
    "label_or_type",
]


def resolve_field(columns: list[str], canonical: str) -> str | None:
    lower_map = {c.lower(): c for c in columns}
    if canonical == "body":
        for key in ("body", "email text", "email_text"):
            if key in lower_map:
                return lower_map[key]
        return None
    if canonical == "attachments_or_file":
        for key in ("file", "attachments", "attachment", "attachment_types"):
            if key in lower_map:
                return lower_map[key]
        return None
    if canonical == "label_or_type":
        for key in ("label", "type", "email type"):
            if key in lower_map:
                return lower_map[key]
        return None
    return lower_map.get(canonical)


availability_rows: list[dict[str, Any]] = []
availability_matrix = []

for name, df in frames.items():
    cols = list(df.columns)
    row_bool = {"dataset_name": name}
    for canonical in CANONICAL_FIELDS:
        src = resolve_field(cols, canonical)
        present = src is not None
        row_bool[canonical] = present
        availability_rows.append(
            {
                "dataset_name": name,
                "canonical_field": canonical,
                "present": present,
                "source_column": src or "",
            }
        )
    availability_matrix.append(row_bool)

field_availability_df = pd.DataFrame(availability_rows)
availability_matrix_df = pd.DataFrame(availability_matrix).set_index("dataset_name")
display(availability_matrix_df)
display(field_availability_df)
"""
        )
    )

    cells.append(
        md("## 13. Text-Length Descriptive Statistics")
    )

    cells.append(
        code(
            """
text_stats_rows: list[dict[str, Any]] = []

for name, df in frames.items():
    cols = list(df.columns)
    subject_col = resolve_field(cols, "subject")
    body_col = resolve_field(cols, "body")
    for field_name, col in (("subject", subject_col), ("body_or_email_text", body_col)):
        if col is None:
            continue
        stats = text_length_stats(df[col])
        text_stats_rows.append({"dataset_name": name, "field": field_name, "source_column": col, **stats})

text_stats_df = pd.DataFrame(text_stats_rows)
display(text_stats_df)
"""
        )
    )

    cells.append(
        md(
            """
## 14. Within-Source Duplicate Indicators

Definitions (report only; **no deletion**):

- **A. raw body/text:** exact `safe_text(body)` equality  
- **B. raw subject+body:** exact `safe_text(subject) + "\\n" + safe_text(body)` when both exist; else N/A  
- **C. normalised subject+body:** `conservative_normalize(subject) + "\\n" + conservative_normalize(body)`  
  (body-only datasets use normalised body alone)
"""
        )
    )

    cells.append(
        code(
            """
dup_rows: list[dict[str, Any]] = []

for name, df in frames.items():
    cols = list(df.columns)
    subject_col = resolve_field(cols, "subject")
    body_col = resolve_field(cols, "body")
    if body_col is None:
        print(f"{name}: no body/text column; skipping duplicate indicators")
        continue

    body_keys = df[body_col].map(safe_text)
    rep_a = duplicate_report(body_keys)
    dup_rows.append({"dataset_name": name, "definition": "A_raw_body_text", **rep_a})

    if subject_col is not None:
        raw_sb = df[subject_col].map(safe_text) + "\\n" + df[body_col].map(safe_text)
        rep_b = duplicate_report(raw_sb)
        dup_rows.append({"dataset_name": name, "definition": "B_raw_subject_body", **rep_b})

        norm_sb = (
            df[subject_col].map(conservative_normalize)
            + "\\n"
            + df[body_col].map(conservative_normalize)
        )
        rep_c = duplicate_report(norm_sb)
        dup_rows.append({"dataset_name": name, "definition": "C_normalized_subject_body", **rep_c})
    else:
        dup_rows.append(
            {
                "dataset_name": name,
                "definition": "B_raw_subject_body",
                "total_rows": len(df),
                "unique_keys": None,
                "duplicate_rows_extra": None,
                "rows_in_duplicate_groups": None,
                "duplicate_groups": None,
                "max_group_size": None,
            }
        )
        norm_body = df[body_col].map(conservative_normalize)
        rep_c = duplicate_report(norm_body)
        dup_rows.append({"dataset_name": name, "definition": "C_normalized_body_only", **rep_c})

duplicate_indicators_df = pd.DataFrame(dup_rows)
display(duplicate_indicators_df)
"""
        )
    )

    cells.append(
        md(
            """
## 15. PhishFuzzer-Specific Analysis

**Nazario attribution rule (explicit):** after inspecting distinct `Source` values, a phishing record
is attributed to Nazario iff:

```text
conservative_normalize(Source).startswith("nazario")
```

This matches Source strings such as `"Nazario Line ..."`. Broader substring heuristics are not used.
No training subset is extracted here.
"""
        )
    )

    cells.append(
        code(
            """
if "phishfuzzer_original_seed_v1" not in frames:
    raise RuntimeError("PhishFuzzer full-analysis source is required but was not loaded.")
pf = frames["phishfuzzer_original_seed_v1"].copy()
required_pf = {"Type", "Source"}
missing_pf = required_pf - set(pf.columns)
if missing_pf:
    raise KeyError(f"PhishFuzzer missing columns: {missing_pf}")

type_counts = pf["Type"].value_counts(dropna=False)
source_counts = pf["Source"].value_counts(dropna=False)
print("Type counts:")
display(type_counts.to_frame("count"))
print("Distinct Source values:", int(pf["Source"].nunique(dropna=False)))
print("Source frequency:")
display(source_counts.to_frame("count"))

type_source = (
    pf.groupby(["Type", "Source"], dropna=False).size().reset_index(name="count").sort_values("count", ascending=False)
)
print("Type × Source:")
display(type_source)

if "Year" in pf.columns:
    year_counts = pf["Year"].value_counts(dropna=False).sort_index()
    print("Year distribution:")
    display(year_counts.to_frame("count"))
else:
    year_counts = pd.Series(dtype=int)
    print("Year column not available.")

if "Language" in pf.columns:
    language_counts = pf["Language"].value_counts(dropna=False)
    print("Language distribution:")
    display(language_counts.to_frame("count"))
else:
    language_counts = pd.Series(dtype=int)
    print("Language column not available.")

phishing_mask = pf["Type"].astype(str) == "Phishing"
phishing_df = pf.loc[phishing_mask].copy()
phishing_count = int(len(phishing_df))

source_norm = phishing_df["Source"].map(conservative_normalize)
nazario_attr_mask = source_norm.str.startswith("nazario")
phishing_nazario_attributed = int(nazario_attr_mask.sum())
phishing_non_nazario = int((~nazario_attr_mask).sum())

print("Phishing count:", phishing_count)
print("Phishing attributed to Nazario (Source startswith 'nazario'):", phishing_nazario_attributed)
print("Phishing NOT attributed to Nazario:", phishing_non_nazario)
print("Distinct Source values among Nazario-attributed phishing:")
display(phishing_df.loc[nazario_attr_mask, "Source"].value_counts(dropna=False).to_frame("count"))
print("Distinct Source values among non-Nazario phishing:")
display(phishing_df.loc[~nazario_attr_mask, "Source"].value_counts(dropna=False).to_frame("count"))

phishfuzzer_findings = {
    "type_counts": {str(k): int(v) for k, v in type_counts.items()},
    "phishing_count": phishing_count,
    "distinct_source_values": int(pf["Source"].nunique(dropna=False)),
    "source_frequency": {str(k): int(v) for k, v in source_counts.items()},
    "phishing_nazario_attributed": phishing_nazario_attributed,
    "phishing_non_nazario": phishing_non_nazario,
    "attribution_rule": "conservative_normalize(Source).startswith('nazario')",
    "year_counts": {str(k): int(v) for k, v in year_counts.items()},
    "language_counts": {str(k): int(v) for k, v in language_counts.items()},
}
"""
        )
    )

    cells.append(
        md(
            """
## 16. Nazario ↔ PhishFuzzer Overlap (Required Measurement)

Overlap key: **conservatively normalised body text**
(`Body` in PhishFuzzer, `body` in Nazario).

This cell **measures** overlap only; overlapping records are **not** removed.
"""
        )
    )

    cells.append(
        code(
            """
if "nazario" not in frames:
    raise RuntimeError("Nazario full-analysis source is required but was not loaded.")
nazario_df = frames["nazario"]
if "body" not in nazario_df.columns:
    raise KeyError("Nazario missing 'body' column")
if "Body" not in pf.columns:
    raise KeyError("PhishFuzzer missing 'Body' column")

nazario_norm = set(nazario_df["body"].map(conservative_normalize))
nazario_norm.discard("")  # empty texts excluded from overlap keys
pf_phish_norm_series = phishing_df["Body"].map(conservative_normalize)
pf_phish_norm_set = set(pf_phish_norm_series)
pf_phish_norm_set.discard("")

overlap_texts = nazario_norm & pf_phish_norm_set
n_nazario = int(len(nazario_df))
n_pf_phishing = int(len(phishing_df))
n_overlap_unique = int(len(overlap_texts))

# Proportion of PhishFuzzer phishing records whose normalised body is in Nazario set
pf_phish_overlap_rows = int(pf_phish_norm_series.isin(overlap_texts).sum())
prop_pf_phishing_overlapping = (
    float(pf_phish_overlap_rows) / n_pf_phishing if n_pf_phishing else 0.0
)

overlap_result = {
    "n_nazario_records": n_nazario,
    "n_phishfuzzer_phishing_records": n_pf_phishing,
    "normalized_exact_text_intersection_unique": n_overlap_unique,
    "phishfuzzer_phishing_rows_overlapping_nazario": pf_phish_overlap_rows,
    "proportion_phishfuzzer_phishing_rows_overlapping_nazario": prop_pf_phishing_overlapping,
    "normalization": "NFKC + casefold + newline norm + whitespace collapse + strip",
    "key_fields": {"nazario": "body", "phishfuzzer": "Body"},
}

print(json.dumps(overlap_result, indent=2))
"""
        )
    )

    cells.append(
        md(
            """
## 17. Auxiliary Validation Dataset (`phishing_validation_emails`)

Neutral identifier: **`phishing_validation_emails`** (filename preserved).
Status remains `AUXILIARY_ONLY` due to severe duplication/repetition risk.
Do **not** assume Twente provenance in metadata.
"""
        )
    )

    cells.append(
        code(
            """
if "phishing_validation_emails" not in frames:
    raise RuntimeError("phishing_validation_emails is required but was not loaded.")
val = frames["phishing_validation_emails"]
if "Email Text" not in val.columns or "Email Type" not in val.columns:
    raise KeyError("phishing_validation_emails missing Email Text / Email Type")

val_class_counts = val["Email Type"].value_counts(dropna=False)
val_n_rows = int(len(val))
val_n_unique_text = int(val["Email Text"].map(safe_text).nunique(dropna=False))
val_raw_dup = duplicate_report(val["Email Text"].map(safe_text))
val_norm_dup = duplicate_report(val["Email Text"].map(conservative_normalize))

val_dup_by_class_rows = []
for cls, group in val.groupby("Email Type", dropna=False):
    raw = duplicate_report(group["Email Text"].map(safe_text))
    norm = duplicate_report(group["Email Text"].map(conservative_normalize))
    val_dup_by_class_rows.append(
        {
            "Email Type": str(cls),
            "n_rows": int(len(group)),
            "unique_raw_text": raw["unique_keys"],
            "raw_duplicate_groups": raw["duplicate_groups"],
            "raw_max_group_size": raw["max_group_size"],
            "unique_normalized_text": norm["unique_keys"],
            "normalized_duplicate_groups": norm["duplicate_groups"],
            "normalized_max_group_size": norm["max_group_size"],
        }
    )

val_dup_by_class_df = pd.DataFrame(val_dup_by_class_rows)
validation_findings = {
    "dataset_name": "phishing_validation_emails",
    "n_rows": val_n_rows,
    "class_counts": {str(k): int(v) for k, v in val_class_counts.items()},
    "n_unique_raw_email_text": val_n_unique_text,
    "raw_duplicate_report": val_raw_dup,
    "normalized_duplicate_report": val_norm_dup,
}

print("Class distribution:")
display(val_class_counts.to_frame("count"))
print("Overall unique Email Text:", val_n_unique_text, "/", val_n_rows)
print("Overall raw duplicate report:", val_raw_dup)
print("Overall normalized duplicate report:", val_norm_dup)
display(val_dup_by_class_df)
"""
        )
    )

    cells.append(
        md(
            """
## 18. Holdout Snapshot — Nigerian Fraud

Holdout semantics: fraud/scam / social-engineering corpus. **Not** automatically phishing.
Not promoted into Corpus v1 by this notebook.
"""
        )
    )

    cells.append(
        code(
            """
if "nigerian_fraud" not in frames:
    print("Nigerian Fraud source missing; holdout snapshot skipped.")
else:
    nf = frames["nigerian_fraud"]
    print("shape:", nf.shape)
    print("columns:", list(nf.columns))
    print("raw label distribution:", label_summaries.get("nigerian_fraud"))
    display(missingness_by_dataset["nigerian_fraud"].head(10))
    nf_text_stats = text_stats_df[text_stats_df["dataset_name"] == "nigerian_fraud"]
    display(nf_text_stats)
    display(duplicate_indicators_df[duplicate_indicators_df["dataset_name"] == "nigerian_fraud"])
"""
        )
    )

    cells.append(
        md(
            """
## 19. Document-Only / Excluded Assets

Filesystem metadata only (path, existence, size, status, reason). Not loaded into DataFrames.
"""
        )
    )

    cells.append(
        code(
            """
excluded_df = inventory_df[inventory_df["analysis_depth"] == "document_only"][
    ["dataset_name", "path", "exists", "size_mb", "hash_status", "status"]
].merge(
    registry_df[["dataset_name", "notes", "semantic_role"]],
    on="dataset_name",
    how="left",
)
display(excluded_df)
"""
        )
    )

    cells.append(
        md("## 20. Dataset-Role Summary (Authoritative)")
    )

    cells.append(
        code(
            """
role_rows: list[dict[str, Any]] = []
for row in REGISTRY_ROWS:
    name = row["dataset_name"]
    inv = inventory_df.loc[inventory_df["dataset_name"] == name].iloc[0]
    if name in label_summaries:
        labels_str = "; ".join(f"{k}:{v}" for k, v in label_summaries[name].items())
        raw_rows = int(inv["n_rows"]) if pd.notna(inv["n_rows"]) else None
    else:
        labels_str = "not_analysed_document_only"
        raw_rows = None
    role_rows.append(
        {
            "Source": name,
            "Path": row["path"],
            "Raw Rows": raw_rows,
            "Original Labels": labels_str,
            "Semantic Meaning": row["raw_label_semantics"],
            "Candidate Role": row["semantic_role"],
            "Status": row["status"],
            "Reason": row["notes"],
            "Exists": bool(inv["exists"]),
            "Size MB": inv["size_mb"],
        }
    )

role_summary_df = pd.DataFrame(role_rows)
display(role_summary_df)
"""
        )
    )

    cells.append(
        md(
            """
## 21. Methodological Risks / Warnings

1. **Source–label shortcut learning** if models learn corpus identity instead of phishing cues.  
2. **Spam ≠ phishing** — Assassin/CEAS/Enron/Ling `label=1` must not be treated as phishing.  
3. **Within-source duplicates** can inflate prevalence and leak across future splits.  
4. **Cross-source overlap** (Nazario ↔ PhishFuzzer phishing) can double-count phishing evidence.  
5. **Template/campaign leakage** from near-duplicates (deferred; not clustered here).  
6. **Derived contamination** if MeAJOR/TREC/vectorized assets enter training silently.  
7. **Random split before deduplication** creates train/test leakage.  
8. **Synthetic/real mixing** in PhishFuzzer without careful provenance controls.  
9. **Provenance loss** if status/paths are dropped in later merges.  
10. **Holdout misuse** (Nigerian Fraud / validation set in training).  
11. **Enron representation mismatch** (CSV spam/ham vs raw maildir).  
12. **Filename/folder hygiene** (`SpamAssasin`, `New folder`) must not be “fixed” by mutating raw files.
"""
        )
    )

    cells.append(
        md(
            """
## 22. Write Analytical Reports

`WRITE_REPORTS = True` writes **only** metadata under `reports/email_dataset_study/`:

- `dataset_registry.csv`
- `dataset_inventory.csv`
- `label_distribution.csv`
- `field_availability.csv`
- `dataset_study_summary.json`

No cleaned/merged/relabelled/sampled/split datasets or models are written.
"""
        )
    )

    cells.append(
        code(
            """
summary = {
    "notebook": "notebooks/emails/01_dataset_study.ipynb",
    "title": "Email Pipeline — Dataset Inventory & Source Study",
    "version": NOTEBOOK_VERSION,
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "project_root": str(PROJECT_ROOT),
    "python_version": sys.version,
    "platform": platform.platform(),
    "pandas_version": pd.__version__,
    "numpy_version": np.__version__,
    "write_reports": WRITE_REPORTS,
    "rules": [
        "raw_immutable",
        "label_1_not_universally_phishing",
        "no_binary_label",
        "no_spam_to_phishing_mapping",
        "no_deduplication_deletion",
        "reports_metadata_only",
        "url_pipeline_isolated",
    ],
    "counts": {
        "registry_assets": int(len(registry_df)),
        "full_analysis_loaded": int(len(frames)),
        "document_only": int((registry_df["analysis_depth"] == "document_only").sum()),
        "missing_full_analysis": MISSING_FULL_ANALYSIS,
    },
    "missing_full_analysis_paths": {
        name: registry_df.loc[registry_df["dataset_name"] == name, "path"].iloc[0]
        for name in MISSING_FULL_ANALYSIS
    },
    "row_counts": {
        name: int(len(df)) for name, df in frames.items()
    },
    "label_distributions": label_summaries,
    "phishfuzzer": phishfuzzer_findings,
    "nazario_phishfuzzer_overlap": overlap_result,
    "phishing_validation_emails": validation_findings,
    "duplicate_indicators": duplicate_indicators_df.to_dict(orient="records"),
    "text_length_stats": text_stats_df.to_dict(orient="records"),
    "risks": [
        "source_label_shortcut_learning",
        "spam_treated_as_phishing",
        "within_source_duplicates",
        "cross_source_overlap",
        "template_campaign_leakage",
        "derived_dataset_contamination",
        "split_before_dedup",
        "synthetic_real_mixing",
        "provenance_loss",
        "holdout_misuse",
        "enron_representation_mismatch",
    ],
    "unresolved": [
        "binary_label_mapping_policy",
        "non_nazario_phishfuzzer_phishing_audit",
        "negative_source_selection_for_corpus_v1",
        "deduplication_policy",
        "corpus_v1_construction",
    ],
}

if WRITE_REPORTS:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    registry_df.to_csv(REPORT_DIR / "dataset_registry.csv", index=False)
    inventory_df.to_csv(REPORT_DIR / "dataset_inventory.csv", index=False)
    label_distribution_df.to_csv(REPORT_DIR / "label_distribution.csv", index=False)
    field_availability_df.to_csv(REPORT_DIR / "field_availability.csv", index=False)
    (REPORT_DIR / "dataset_study_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    print("Wrote reports to", REPORT_DIR)
    for p in sorted(REPORT_DIR.iterdir()):
        print(" -", p.name, f"({p.stat().st_size} bytes)")
else:
    print("WRITE_REPORTS is False; skipped disk writes.")
"""
        )
    )

    cells.append(
        md(
            """
## 23. Conclusion

### Established by Notebook 01

- Registered email assets with status / semantic role / raw-label semantics  
- File validation (existence, size, SHA-256 for full-analysis sources)  
- Schemas, row counts, **raw** label/type distributions  
- Missingness and field-availability matrix  
- Descriptive text-length statistics  
- Within-source duplicate **indicators** (raw and conservatively normalised)  
- PhishFuzzer Type/Source/Year/Language profiles and Nazario Source attribution counts  
- Nazario ↔ PhishFuzzer normalised-text overlap measurement  
- Evidence that `phishing_validation_emails` is highly repetitive → `AUXILIARY_ONLY`  
- Analytical reports under `reports/email_dataset_study/`  

### Explicitly unresolved (later notebooks)

- `binary_label` / operational phishing mapping  
- Deduplication and near-duplicate/campaign handling  
- Non-Nazario PhishFuzzer phishing audit for inclusion decisions  
- Negative-source selection and Corpus v1 construction  
- Train/validation/test splitting  

**Stop here.** Do not proceed to email preprocessing or modelling in this notebook.
"""
        )
    )

    cells.append(
        code(
            """
print("Notebook 01 complete.")
print("Version:", NOTEBOOK_VERSION)
print("Full-analysis row counts:")
for name, df in frames.items():
    print(f"  {name}: {len(df)}")
print(
    "Overlap unique normalised texts:",
    overlap_result["normalized_exact_text_intersection_unique"],
)
print(
    "Validation unique raw texts:",
    validation_findings["n_unique_raw_email_text"],
    "/",
    validation_findings["n_rows"],
)
"""
        )
    )

    nb["cells"] = cells
    return nb


def main() -> None:
    nb = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        nbformat = nbf
        nbformat.write(nb, handle)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
