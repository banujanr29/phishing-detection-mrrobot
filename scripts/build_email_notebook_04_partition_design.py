"""Build notebooks/emails/04_partition_design.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "emails" / "04_partition_design.ipynb"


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
# Email Pipeline — Corpus v1 Leakage-Safe Partition Design

**Scope:** design and validate a train/validation/test partition strategy for frozen Email Corpus v1.

| In scope | Out of scope |
|----------|--------------|
| Leakage-group atomic assignment | Frozen split CSVs |
| Candidate proportion evaluation | Class balancing / SMOTE |
| Seed stability analysis | Feature engineering |
| Source-shortcut documentation | Model training |

**Atomic unit:** `leakage_group_id` — all group members must remain in one partition.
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

from email_pipeline.partition_design import (  # noqa: E402
    PartitionDesignError,
    run_partition_design,
)

WRITE_OUTPUTS = True
print("PROJECT_ROOT:", PROJECT_ROOT)
"""
        )
    )

    cells.append(
        code(
            """
try:
    summary = run_partition_design(PROJECT_ROOT, write_outputs=WRITE_OUTPUTS)
except PartitionDesignError as exc:
    print("PARTITION DESIGN BLOCKED:", exc)
    raise

print("Final status:", summary["final_status"])
print("Corpus unchanged:", summary["corpus_unchanged"])
"""
        )
    )

    sections = [
        ("## Corpus verification", "summary['corpus_verification_before']"),
        ("## Recommendation", "summary['recommendation']"),
        ("## Seed 42 metrics by strategy", "summary['seed42_metrics_by_strategy']"),
        ("## Test-set governance", "summary['test_set_governance']"),
    ]
    for title, expr in sections:
        cells.append(md(title))
        cells.append(code(f"print(json.dumps({expr}, indent=2, default=str))"))

    cells.append(md("## Candidate evaluation tables"))
    cells.append(
        code(
            """
report_dir = PROJECT_ROOT / "reports/email_partition_design"
for name in [
    "candidate_partition_evaluation.csv",
    "seed_stability_analysis.csv",
    "partition_source_composition.csv",
    "partition_positive_pool_composition.csv",
    "large_group_partition_diagnostics.csv",
    "proposed_partition_assignment.csv",
]:
    path = report_dir / name
    print("\\n", name)
    display(pd.read_csv(path).head(12))
"""
        )
    )

    cells.append(
        code(
            """
print("=" * 80)
print("FINAL STATUS:", summary["final_status"])
print("RECOMMENDED:", summary["recommendation"]["recommended_strategy"],
      "seed", summary["recommendation"]["recommended_seed"])
print("CORPUS SHA AFTER:", summary["corpus_verification_after"]["sha256"])
print("=" * 80)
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
