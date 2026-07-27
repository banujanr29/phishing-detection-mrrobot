#!/usr/bin/env python3
"""Build notebooks/emails/05_exploratory_data_analysis.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "emails" / "05_exploratory_data_analysis.ipynb"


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
# Notebook 05 — Email Corpus v1 Exploratory Data Analysis

**Scope:** read-only descriptive analysis of frozen TRAIN and VALIDATION partitions.

| In scope | Out of scope |
|----------|--------------|
| Class/source/text/HTML/URL diagnostics | TEST content inspection |
| Leakage-group descriptive statistics | Feature selection / model training |
| EXP04 contextual interpretation | Training-ratio selection |
| Quality/artifact diagnostics | Modifying frozen artifacts |

**Primary population:** TRAIN (45,214 records). VALIDATION used only for descriptive comparison.
"""
        )
    )

    cells.append(md("## 1. Environment and paths"))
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
    if (candidate / "datasets" / "processed" / "emails").exists() and (candidate / "src").exists():
        PROJECT_ROOT = candidate
        break

if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

REPORT_DIR = PROJECT_ROOT / "reports/email_eda"
FIGURES_DIR = REPORT_DIR / "figures"
print("PROJECT_ROOT:", PROJECT_ROOT)
print("REPORT_DIR:", REPORT_DIR)
"""
        )
    )

    cells.append(md("## 2. Run EDA pipeline"))
    cells.append(
        code(
            """
from email_pipeline.eda import EdaError, run_email_eda

try:
    summary = run_email_eda(PROJECT_ROOT, write_outputs=True)
except EdaError as exc:
    print("EDA BLOCKED:", exc)
    raise

print("Status:", summary["status"])
print(json.dumps(summary["key_findings"], indent=2, default=str))
"""
        )
    )

    cells.append(md("## 3. Frozen-input verification"))
    cells.append(
        code(
            """
print(json.dumps(summary["frozen_input_verification"], indent=2))
print("TEST metadata only:", json.dumps(summary["test_metadata_only"], indent=2))
"""
        )
    )

    cells.append(md("## 4. Class and source composition"))
    cells.append(
        code(
            """
class_df = pd.read_csv(REPORT_DIR / "class_composition.csv")
source_df = pd.read_csv(REPORT_DIR / "source_composition.csv")
display(class_df.pivot_table(index=["partition", "category"], columns="metric", values="count", aggfunc="first"))
display(source_df[source_df["partition"] == "TRAIN"])
"""
        )
    )

    cells.append(md("## 5. Text-length and missing-text diagnostics"))
    cells.append(
        code(
            """
length_df = pd.read_csv(REPORT_DIR / "text_length_statistics.csv")
missing_df = pd.read_csv(REPORT_DIR / "missing_text_diagnostics.csv")
display(length_df[length_df["partition"] == "TRAIN"].head(12))
display(missing_df[(missing_df["partition"] == "TRAIN") & (missing_df["diagnostic"].str.contains("missing|short"))])
"""
        )
    )

    cells.append(md("## 6. HTML, URL, and quality diagnostics"))
    cells.append(
        code(
            """
html_df = pd.read_csv(REPORT_DIR / "html_structure_diagnostics.csv")
url_df = pd.read_csv(REPORT_DIR / "url_presence_diagnostics.csv")
quality_df = pd.read_csv(REPORT_DIR / "quality_diagnostics.csv")
display(html_df[html_df["partition"] == "TRAIN"].pivot(index="analysis_class", columns="html_indicator", values="prevalence"))
display(url_df[(url_df["partition"] == "TRAIN") & (url_df["analysis_class"].isin(["PHISHING", "HAM", "SPAM"]))])
display(quality_df[quality_df["partition"] == "TRAIN"])
"""
        )
    )

    cells.append(md("## 7. Leakage-group and lexical summaries"))
    cells.append(
        code(
            """
leakage_df = pd.read_csv(REPORT_DIR / "leakage_group_eda.csv")
token_df = pd.read_csv(REPORT_DIR / "token_frequency_summary.csv")
display(leakage_df.head(15))
display(token_df[token_df["analysis_class"] == "PHISHING"].head(10))
"""
        )
    )

    cells.append(md("## 8. EXP04 implications and recommendations"))
    cells.append(
        code(
            """
print("EXP04 context:")
print(json.dumps(summary["key_findings"]["exp04_context"], indent=2, default=str))
print("\\nRecommendations:")
for item in summary["recommendations"]:
    print("-", item)
print("\\nFrozen artifacts unchanged:", summary["post_experiment_invariants"]["unchanged"])
"""
        )
    )

    cells.append(md("## 9. Key figures"))
    cells.append(
        code(
            """
from IPython.display import Image, display

for name in [
    "train_class_distribution.png",
    "train_source_composition.png",
    "train_text_length_boxplots.png",
    "train_html_prevalence.png",
    "train_url_prevalence.png",
    "train_leakage_group_sizes.png",
    "train_tfidf_svd_exploratory.png",
]:
    path = FIGURES_DIR / name
    if path.exists():
        display(Image(filename=str(path)))
"""
        )
    )

    nb.cells = cells
    return nb


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(build(), OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
