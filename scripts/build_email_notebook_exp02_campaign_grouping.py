"""Build notebooks/emails/experiments/exp02_campaign_grouping_validation.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "emails" / "experiments" / "exp02_campaign_grouping_validation.ipynb"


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
# EXP_EMAIL_02 — Campaign Grouping Validation

**Experiment type:** Methodological / research (not main pipeline)

| Field | Value |
|-------|-------|
| Experiment ID | `EXP_EMAIL_02` |
| Name | `CAMPAIGN_GROUPING_VALIDATION` |

## Research question

What similarity rule provides a defensible grouping of related phishing emails into
template/leakage groups without incorrectly merging independent campaigns?

This experiment produces **evidence only**. It does **not**:

- modify Notebook 02 or production manifests
- freeze Corpus v1
- create train/validation/test splits
- train phishing models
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

NOTEBOOK_DIR = Path.cwd()
PROJECT_ROOT = NOTEBOOK_DIR
for candidate in [NOTEBOOK_DIR, *NOTEBOOK_DIR.parents]:
    if (candidate / "datasets" / "raw" / "emails").exists() and (candidate / "src").exists():
        PROJECT_ROOT = candidate
        break

if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

REPORT_DIR = PROJECT_ROOT / "reports/email_preprocessing/experiments/exp02_campaign_grouping"
print("PROJECT_ROOT:", PROJECT_ROOT)
print("REPORT_DIR:", REPORT_DIR)
"""
        )
    )

    cells.append(
        md(
            """
## 1. Candidate generation and frozen pair sample

If the frozen stratified pair-review sample already exists, load persisted EXP02
outputs instead of regenerating candidates or resampling pairs.
"""
        )
    )

    cells.append(
        code(
            """
from email_pipeline.experiments.exp02_campaign_grouping import run_experiment

FROZEN_PAIR_SAMPLE = REPORT_DIR / "pair_review_sample.csv"
EXPERIMENT_SUMMARY_PATH = REPORT_DIR / "experiment_summary.json"

if FROZEN_PAIR_SAMPLE.exists() and EXPERIMENT_SUMMARY_PATH.exists():
    with open(EXPERIMENT_SUMMARY_PATH, encoding="utf-8") as handle:
        summary = json.load(handle)
    print("Loaded persisted EXP02 summary (frozen pair sample preserved).")
else:
    summary = run_experiment(PROJECT_ROOT)
    print("Generated EXP02 candidate outputs and stratified pair-review sample.")

print(json.dumps(summary, indent=2))
print("\\nEXP02 status:", summary["exp02_status"])
"""
        )
    )

    cells.append(
        md(
            """
## 2. Pair-review annotation stage (frozen reference)

Load the frozen annotated reference set. Do not regenerate labels if the annotated
artifact already exists.
"""
        )
    )

    cells.append(
        code(
            """
import pandas as pd
from email_pipeline.experiments.exp02_pair_annotation import ANNOTATED_REL, verify_frozen_pair_sample
from email_pipeline.experiments.exp02_campaign_grouping import sha256_file

ANNOTATED_PATH = PROJECT_ROOT / ANNOTATED_REL
verify_frozen_pair_sample(PROJECT_ROOT)
annotated = pd.read_csv(ANNOTATED_PATH)
print("Annotated rows:", len(annotated))
print("Annotated SHA-256:", sha256_file(ANNOTATED_PATH))
print(annotated["review_label"].value_counts().to_string())
"""
        )
    )

    cells.append(
        md(
            """
## 3. Threshold validation / adequacy assessment

Load persisted threshold-analysis outputs when available. Do not regenerate the frozen
negative-control sample.
"""
        )
    )

    cells.append(
        code(
            """
THRESHOLD_SUMMARY_PATH = REPORT_DIR / "threshold_analysis_summary.json"

if THRESHOLD_SUMMARY_PATH.exists():
    with open(THRESHOLD_SUMMARY_PATH, encoding="utf-8") as handle:
        threshold_summary = json.load(handle)
    print("Loaded persisted threshold analysis summary.")
else:
    from email_pipeline.experiments.exp02_threshold_analysis import run_threshold_analysis_stage
    threshold_summary = run_threshold_analysis_stage(PROJECT_ROOT)

print(json.dumps(threshold_summary, indent=2))
print("\\nEXP02 status:", threshold_summary["exp02_status"])
print("Final threshold selected:", threshold_summary["final_threshold_selected"])
"""
        )
    )

    cells.append(
        md(
            """
## 4. Negative-control probe annotation

Annotate the frozen 102-pair false-merge probe sample using full email content.
Labels are content-based; sampling stratum is diagnostic only.
"""
        )
    )

    cells.append(
        code(
            """
NEG_ANNOTATED_PATH = REPORT_DIR / "negative_control_pair_annotated_v1.csv"
NEG_REVIEW_SUMMARY_PATH = REPORT_DIR / "negative_control_review_summary.json"

if NEG_ANNOTATED_PATH.exists() and NEG_REVIEW_SUMMARY_PATH.exists():
    with open(NEG_REVIEW_SUMMARY_PATH, encoding="utf-8") as handle:
        neg_annotation_summary = json.load(handle)
    print("Loaded persisted negative-control annotation summary.")
else:
    from email_pipeline.experiments.exp02_negative_control_annotation import (
        run_negative_control_annotation_stage,
        verify_frozen_negative_control_sample,
    )

    verify_frozen_negative_control_sample(PROJECT_ROOT)
    neg_annotation_summary = run_negative_control_annotation_stage(PROJECT_ROOT)

print(json.dumps(neg_annotation_summary, indent=2))
print("\\nEXP02 status:", neg_annotation_summary["exp02_status"])
print("Negative reference:", neg_annotation_summary["negative_reference_evidence"]["status"])
"""
        )
    )

    cells.append(
        md(
            """
## 5. Combined threshold validation

Evaluate candidate Jaccard thresholds against the combined 244-pair frozen
reference annotations (142 primary + 102 negative-control).
"""
        )
    )

    cells.append(
        code(
            """
FINAL_ASSESSMENT_PATH = REPORT_DIR / "final_threshold_assessment.json"

if FINAL_ASSESSMENT_PATH.exists():
    with open(FINAL_ASSESSMENT_PATH, encoding="utf-8") as handle:
        final_assessment = json.load(handle)
    print("Loaded persisted combined threshold validation assessment.")
else:
    from email_pipeline.experiments.exp02_combined_threshold_validation import (
        run_combined_threshold_validation,
    )
    final_assessment = run_combined_threshold_validation(PROJECT_ROOT)

print(json.dumps(final_assessment["threshold_decision"], indent=2))
print("\\nEXP02 status:", final_assessment["exp02_status"])
print("Final threshold:", final_assessment["threshold_decision"]["final_threshold"])
"""
        )
    )

    cells.append(
        md(
            """
## 6. Candidate-generation recall audit

Evaluate whether rare-shingle blocking provides sufficient coverage for
production leakage grouping at the frozen threshold 0.30.
"""
        )
    )

    cells.append(
        code(
            """
RECALL_SUMMARY_PATH = REPORT_DIR / "candidate_generation_recall_summary.json"

if RECALL_SUMMARY_PATH.exists():
    with open(RECALL_SUMMARY_PATH, encoding="utf-8") as handle:
        recall_summary = json.load(handle)
    print("Loaded persisted candidate-generation recall audit.")
else:
    from email_pipeline.experiments.exp02_candidate_generation_recall_audit import (
        run_candidate_generation_recall_audit,
    )
    recall_summary = run_candidate_generation_recall_audit(PROJECT_ROOT)

print(json.dumps(recall_summary["decision"], indent=2))
print("\\nEXP02 status:", recall_summary["exp02_status"])
"""
        )
    )

    cells.append(
        md(
            """
## 7. Outputs

Primary reference:
- `pair_review_annotated_v1.csv`

Negative-control reference:
- `negative_control_pair_sample.csv` (frozen, unchanged)
- `negative_control_pair_annotated_v1.csv`

Combined threshold validation:
- `combined_threshold_validation.csv`
- `final_threshold_assessment.json`

Candidate-generation recall audit:
- `candidate_generation_failure_analysis.csv`
- `candidate_generation_variant_evaluation.csv`
- `candidate_generation_exact_recall_audit.csv`
- `candidate_generation_recall_summary.json`

Frozen relationship threshold: **0.30** (unchanged).
"""
        )
    )

    cells.append(
        code(
            """
import pandas as pd

variants = pd.read_csv(REPORT_DIR / "candidate_generation_variant_evaluation.csv")
print(variants[["variant_name", "candidate_pair_count", "reviewed_combined_recovered", "reviewed_not_related_introduced"]].to_string(index=False))
"""
        )
    )

    nb["cells"] = cells
    return nb


def execute_notebook(path: Path) -> None:
    from nbclient import NotebookClient

    nb = nbf.read(path, as_version=4)
    client = NotebookClient(nb, timeout=600, kernel_name="python3")
    client.execute()
    nbf.write(nb, path)


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nb = build()
    nbf.write(nb, OUT)
    print(f"Wrote {OUT}")
    execute_notebook(OUT)
    print(f"Executed {OUT}")


if __name__ == "__main__":
    main()
