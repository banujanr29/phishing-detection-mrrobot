"""Build notebooks/emails/02_preprocessing.ipynb (email pipeline only)."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "emails" / "02_preprocessing.ipynb"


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
# Email Pipeline — Corpus Construction & Leakage-Safe Preprocessing

This notebook implements **controlled preprocessing** for the email modality.

| In scope | Out of scope |
|----------|--------------|
| Raw source verification | Final Corpus Candidate v1 freeze |
| Canonical record construction | Train/validation/test splits |
| PhishFuzzer audit manifest validation | Class balancing / SMOTE |
| Quality flags & language evidence | Feature engineering |
| Exact/normalized duplicate analysis | Model training |
| Near-duplicate **candidate** generation | Campaign threshold selection |
| Human-review evidence artifacts | Auto-filling human labels |

**Hard stop:** near-duplicate threshold and campaign grouping require human review.

**Parallel development:** URL pipeline assets are not modified by this notebook.
"""
        )
    )

    cells.append(
        code(
            """
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

NOTEBOOK_DIR = Path.cwd()
PROJECT_ROOT = NOTEBOOK_DIR
for candidate in [NOTEBOOK_DIR, *NOTEBOOK_DIR.parents]:
    if (candidate / "datasets" / "raw" / "emails").exists() and (candidate / "src").exists():
        PROJECT_ROOT = candidate
        break

if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from email_pipeline.preprocessing import (  # noqa: E402
    EMAIL_DUP_NORM_VERSION,
    NEAR_DUP_CANDIDATE_VERSION,
    RANDOM_SEED,
    PreprocessingStop,
    run_preprocessing_pipeline,
)

WRITE_OUTPUTS = True
print("PROJECT_ROOT:", PROJECT_ROOT)
print("WRITE_OUTPUTS:", WRITE_OUTPUTS)
"""
        )
    )

    cells.append(
        md(
            """
## Pipeline Order

1. Raw source verification
2. PhishFuzzer audit manifest validation
3. Canonical record representation
4. Semantic / pool assignment
5. Quality flags
6. Approved language evidence integration (EXP01 Nazario manifest + source-level policies)
7. Exact / normalized duplicate analysis
8. Cross-source semantic conflict quarantine
9. Safe duplicate canonicalization
10. Near-duplicate candidate generation (within + cross source)
11. Source-shortcut diagnostics
12. Balance diagnostics
13. Human-review sample generation
14. **STOP** before threshold-dependent grouping
"""
        )
    )

    cells.append(
        code(
            """
try:
    outputs = run_preprocessing_pipeline(PROJECT_ROOT, write_outputs=WRITE_OUTPUTS)
except PreprocessingStop as exc:
    print("=" * 80)
    print("NOTEBOOK STOP: deterministic validation failed")
    print(exc)
    print("=" * 80)
    raise

records = outputs.records
duplicate_groups = outputs.duplicate_groups
cross_source_review = outputs.cross_source_review
near_duplicate_review_sample = outputs.near_duplicate_review_sample
within_near_pairs = outputs.within_near_pairs
cross_near_pairs = outputs.cross_near_pairs
summary = outputs.summary

print("Records:", records.shape)
print("Duplicate groups:", duplicate_groups.shape)
print("Cross-source review rows:", cross_source_review.shape)
print("Near-duplicate review sample:", near_duplicate_review_sample.shape)
"""
        )
    )

    cells.append(
        md(
            """
## Validation Summaries
"""
        )
    )

    cells.append(
        code(
            """
print("Raw source validation:")
display(pd.DataFrame(summary["source_validation"]["sources"]).T)

print("\\nPhishFuzzer audit manifest validation:")
audit_cols = [
    "file_sha256",
    "file_sha256_match",
    "n_rows",
    "n_unique_source_record_id",
    "n_unique_source_original_index",
    "category_counts",
    "content_hash_matches",
    "content_hash_total",
]
for col in audit_cols:
    print(f"  {col}: {summary['audit_validation'].get(col)}")

print("\\nCanonical record counts by source:")
display(records.groupby("source_dataset").size().rename("count").reset_index())

print("\\nSemantic counts by source:")
display(records.groupby(["source_dataset", "semantic_class"]).size().rename("count").reset_index())
"""
        )
    )

    cells.append(
        md(
            """
## Duplicate & Near-Duplicate Diagnostics
"""
        )
    )

    cells.append(
        code(
            """
print("Within-source near-duplicate candidate distribution:")
print(json.dumps(summary["within_near_duplicate_distribution"], indent=2))
print("\\nCross-source near-duplicate candidate distribution:")
print(json.dumps(summary["cross_near_duplicate_distribution"], indent=2))

print("\\nCross-source conflict counts:")
print(json.dumps(summary["cross_source_conflict_counts"], indent=2))

print("\\nProvisional pool counts:")
display(pd.read_csv(PROJECT_ROOT / "reports/email_preprocessing/pool_composition_working.csv"))
"""
        )
    )

    cells.append(
        md(
            """
## Human-Review Stop Gate
"""
        )
    )

    cells.append(
        code(
            """
print("=" * 80)
print("DETERMINISTIC PREPROCESSING STAGES: COMPLETE")
print("NEAR-DUPLICATE CANDIDATES: GENERATED")
print("HUMAN REVIEW SAMPLE: GENERATED")
print("FINAL CAMPAIGN THRESHOLD: NOT SELECTED")
print("FINAL CAMPAIGN GROUPING: NOT FROZEN")
print("EMAIL CORPUS CANDIDATE V1: NOT FROZEN")
print("WAITING FOR HUMAN REVIEW")
print("=" * 80)
print("Versions:")
print("  duplicate_normalization:", EMAIL_DUP_NORM_VERSION)
print("  near_duplicate_candidates:", NEAR_DUP_CANDIDATE_VERSION)
print("  random_seed:", RANDOM_SEED)
"""
        )
    )

    nb.cells = cells
    return nb


def main() -> None:
    nb = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
