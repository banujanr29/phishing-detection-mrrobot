"""Build notebooks/emails/03_corpus_v1_design.ipynb (read-only Corpus v1 design audit)."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "emails" / "03_corpus_v1_design.ipynb"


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
# Email Pipeline — Corpus v1 Design & Composition Audit

**Scope:** read-only design study on top of Notebook 02 production preprocessing.

| In scope | Out of scope |
|----------|--------------|
| Corpus v1 membership definition | Corpus v1 freeze |
| Candidate composition audit | Train / validation / test splits |
| Leakage-group preservation design | Undersampling / oversampling / SMOTE |
| Source-shortcut risk documentation | Feature engineering |
| Proposed schema & freeze policy | Model training |
| Future split requirements (design only) | Positive sufficiency / class-ratio experiments |

**Critical distinction:** Corpus v1 membership defines the defensible eligible research universe.
Training-subset composition and class-ratio policy are separate later experimental decisions.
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

from email_pipeline.corpus_design import (  # noqa: E402
    CORPUS_V1_DEFINITION,
    CorpusDesignError,
    run_corpus_v1_design,
)

WRITE_OUTPUTS = True
print("PROJECT_ROOT:", PROJECT_ROOT)
"""
        )
    )

    sections = [
        ("## 1. Input artifact verification", "summary['input_verification']"),
        ("## 2. Corpus v1 definition", "summary['corpus_v1_definition']"),
        ("## 3. Positive candidate audit", "summary['positive_audit']"),
        ("## 4. Negative candidate audit", "summary['negative_audit']"),
        ("## 5. HAM/SPAM semantic-conflict audit", "summary['ham_spam_conflict_audit']"),
        ("## 6. Natural class distribution", "summary['corpus_accounting']"),
        ("## 7. Text quality audit", "summary['text_quality_audit']"),
        ("## 8. Duplicate / canonical reconciliation", "summary['duplicate_reconciliation']"),
        ("## 9. Holdout / auxiliary separation", "summary['holdout_auxiliary_audit']"),
        ("## 10. Proposed Corpus v1 schema", "summary['proposed_schema']"),
        ("## 11. Corpus versioning / freeze policy", "summary['corpus_versioning_freeze_policy']"),
        ("## 12. Future split requirements (Notebook 04)", "summary['future_split_requirements']"),
        ("## 13. Corpus accounting", "summary['corpus_accounting']"),
    ]

    cells.append(
        code(
            """
try:
    summary = run_corpus_v1_design(PROJECT_ROOT, write_outputs=WRITE_OUTPUTS)
except CorpusDesignError as exc:
    print("CORPUS DESIGN BLOCKED:", exc)
    raise

print("Readiness:", summary["readiness_status"])
print("Blockers:", summary.get("readiness_blockers"))
"""
        )
    )

    for title, expr in sections:
        cells.append(md(title))
        cells.append(
            code(
                f"""
print({expr})
"""
            )
        )

    cells.append(md("## 14. Composition tables"))
    cells.append(
        code(
            """
report_dir = PROJECT_ROOT / "reports/email_corpus_design"
for name in [
    "corpus_v1_candidate_composition.csv",
    "corpus_v1_source_composition.csv",
    "corpus_v1_leakage_group_composition.csv",
    "corpus_v1_component_decisions.csv",
    "corpus_v1_exclusion_audit.csv",
]:
    path = report_dir / name
    print("\\n", name)
    display(pd.read_csv(path).head(15))

preview = pd.read_csv(report_dir / "email_corpus_v1_candidate_preview.csv")
print("\\nCandidate preview rows:", len(preview))
print("Preview marker:", preview["corpus_candidate_status"].iloc[0])
"""
        )
    )

    cells.append(md("## 15. Readiness gate"))
    cells.append(
        code(
            """
print("=" * 80)
print("CORPUS V1 FROZEN:", summary["corpus_v1_frozen"])
print("READINESS:", summary["readiness_status"])
if summary.get("readiness_blockers"):
    for b in summary["readiness_blockers"]:
        print(" -", b)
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
