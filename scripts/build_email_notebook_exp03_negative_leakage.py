"""Build notebooks/emails/experiments/exp03_negative_leakage_audit.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "emails" / "experiments" / "exp03_negative_leakage_audit.ipynb"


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
# EXP_EMAIL_03 — Negative-Class Leakage and Redundancy Audit

**Experiment type:** Methodological / research (not main pipeline)

| Field | Value |
|-------|-------|
| Experiment ID | `EXP_EMAIL_03` |
| Name | `NEGATIVE_CLASS_LEAKAGE_AND_REDUNDANCY_AUDIT` |

## Research question

Do eligible negative emails contain within-source or cross-source near-duplicate or
template families large enough to create meaningful train/validation/test leakage if
records are partitioned independently?

This experiment is about **data integrity and partition leakage**.

It is **not** class balancing, negative undersampling, or the later class-ratio study.

EXP02 positive threshold (0.30) is reference evidence only — not automatically applied here.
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

REPORT_DIR = PROJECT_ROOT / "reports/email_preprocessing/experiments/exp03_negative_leakage"
print("PROJECT_ROOT:", PROJECT_ROOT)
print("REPORT_DIR:", REPORT_DIR)
"""
        )
    )

    cells.append(
        md(
            """
## 1. Run audit (or load persisted outputs)
"""
        )
    )

    cells.append(
        code(
            """
SUMMARY_PATH = REPORT_DIR / "experiment_summary.json"

if SUMMARY_PATH.exists():
    with open(SUMMARY_PATH, encoding="utf-8") as handle:
        summary = json.load(handle)
    print("Loaded persisted EXP03 summary.")
else:
    from email_pipeline.experiments.exp03_negative_leakage import run_experiment
    summary = run_experiment(PROJECT_ROOT)

print(json.dumps(summary["verification"], indent=2))
print("\\nEXP03 status:", summary["exp03_status"])
"""
        )
    )

    cells.append(
        md(
            """
## 2. Major results
"""
        )
    )

    cells.append(
        code(
            """
import pandas as pd

print("Candidate generation:")
print(json.dumps(summary["candidate_generation"], indent=2))

composition = pd.read_csv(REPORT_DIR / "negative_source_composition.csv")
print("\\nNegative composition:")
print(composition.to_string(index=False))

graph = pd.read_csv(REPORT_DIR / "negative_graph_diagnostics.csv")
print("\\nGraph diagnostics:")
print(graph.to_string(index=False))

print("\\nReview sample:")
print(json.dumps(summary["review_sample"], indent=2))
"""
        )
    )

    cells.append(
        md(
            """
## 3. Reference annotation (load frozen sample; do not regenerate)
"""
        )
    )

    cells.append(
        code(
            """
ANNOTATED_PATH = REPORT_DIR / "negative_pair_review_annotated_v1.csv"
ANNOTATION_SUMMARY_PATH = REPORT_DIR / "negative_pair_review_summary.json"

if ANNOTATION_SUMMARY_PATH.exists():
    with open(ANNOTATION_SUMMARY_PATH, encoding="utf-8") as handle:
        annotation_summary = json.load(handle)
    print("Loaded persisted annotation summary.")
else:
    from email_pipeline.experiments.exp03_negative_pair_annotation import (
        run_negative_pair_annotation_stage,
    )
    annotation_summary = run_negative_pair_annotation_stage(PROJECT_ROOT)

print("EXP03 status:", annotation_summary["exp03_status"])
print("Label counts:", annotation_summary["label_counts"])
print("Frozen sample SHA:", annotation_summary["frozen_review_sample"]["sha256"])
print("Annotated artifact SHA:", annotation_summary["annotated_artifact"]["sha256"])
"""
        )
    )

    cells.append(
        md(
            """
## 4. Annotation breakdown
"""
        )
    )

    cells.append(
        code(
            """
annotated = pd.read_csv(ANNOTATED_PATH)
print("Annotated rows:", len(annotated))
print("\\nBy subtype pair:")
print(annotated.groupby(["subtype_pair", "review_label"]).size().unstack(fill_value=0))
print("\\nBy source scope:")
print(annotated.groupby(["source_scope", "review_label"]).size().unstack(fill_value=0))
print("\\nBy similarity band:")
print(annotated.groupby(["similarity_band", "review_label"]).size().unstack(fill_value=0))

conflicts = annotated[annotated["negative_label_semantic_conflict"] == True]  # noqa: E712
print("\\nHAM/SPAM semantic conflict flags:", len(conflicts))
if len(conflicts):
    print(conflicts[["pair_id", "jaccard_similarity", "review_label", "review_basis"]].to_string(index=False))

cross = annotated[annotated["source_scope"] == "cross_source"]
print("\\nCross-source pairs in sample:", len(cross))
if len(cross):
    print(cross[["pair_id", "source_pair", "review_label", "review_basis"]].to_string(index=False))
"""
        )
    )

    cells.append(
        md(
            """
## 5. Negative-control reference design (load frozen sample; do not regenerate)
"""
        )
    )

    cells.append(
        code(
            """
CONTROL_SAMPLE_PATH = REPORT_DIR / "negative_control_pair_sample.csv"
CONTROL_ANNOTATED_PATH = REPORT_DIR / "negative_control_pair_annotated_v1.csv"
CONTROL_SUMMARY_PATH = REPORT_DIR / "negative_control_review_summary.json"

if CONTROL_SUMMARY_PATH.exists():
    with open(CONTROL_SUMMARY_PATH, encoding="utf-8") as handle:
        control_summary = json.load(handle)
    print("Loaded persisted negative-control summary.")
else:
    from email_pipeline.experiments.exp03_negative_control_annotation import (
        run_negative_control_review_stage,
    )
    control_summary = run_negative_control_review_stage(PROJECT_ROOT)

print("EXP03 status:", control_summary["exp03_status"])
print("Negative reference evidence:", control_summary["negative_reference_evidence"]["status"])
print("Control label counts:", control_summary["label_counts"])
print("Frozen control sample SHA:", control_summary["control_sample"]["sha256"])
print("Annotated control SHA:", control_summary["annotated_control_artifact"]["sha256"])
"""
        )
    )

    cells.append(
        md(
            """
## 6. Combined reference evidence
"""
        )
    )

    cells.append(
        code(
            """
control_annotated = pd.read_csv(CONTROL_ANNOTATED_PATH)
print("Control annotated rows:", len(control_annotated))
print("\\nControl by sampling stratum:")
print(control_annotated.groupby(["sampling_stratum", "review_label"]).size().unstack(fill_value=0))
print("\\nCombined reference counts:")
print(json.dumps(control_summary["combined_reference_evidence"], indent=2))
print("\\nAdequacy assessment:")
print(json.dumps(control_summary["negative_reference_evidence"], indent=2))
"""
        )
    )

    cells.append(
        md(
            """
## 7. Combined negative threshold validation (load persisted assessment; do not regenerate frozen references)
"""
        )
    )

    cells.append(
        code(
            """
THRESHOLD_ASSESSMENT_PATH = REPORT_DIR / "final_negative_threshold_assessment.json"
COMBINED_VALIDATION_PATH = REPORT_DIR / "combined_negative_threshold_validation.csv"

if THRESHOLD_ASSESSMENT_PATH.exists():
    with open(THRESHOLD_ASSESSMENT_PATH, encoding="utf-8") as handle:
        threshold_assessment = json.load(handle)
    print("Loaded persisted combined threshold assessment.")
else:
    from email_pipeline.experiments.exp03_combined_negative_threshold_validation import (
        run_combined_negative_threshold_validation,
    )
    threshold_assessment = run_combined_negative_threshold_validation(PROJECT_ROOT)

print("EXP03 status:", threshold_assessment["exp03_status"])
print("Negative threshold status:", threshold_assessment["negative_threshold_status"])
print("Frozen primary SHA:", threshold_assessment["frozen_inputs"]["primary_reference"]["sha256"])
print(
    "Frozen control sample SHA:",
    threshold_assessment["frozen_inputs"]["negative_control_sample_provenance"]["sha256"],
)
print("Combined label counts:", threshold_assessment["combined_label_counts"])
print("Scorable counts:", threshold_assessment["scorable_pair_counts"])
print(
    "Selected threshold:",
    threshold_assessment["threshold_decision"]["negative_leakage_threshold_selected"],
)
"""
        )
    )

    cells.append(
        md(
            """
## 8. Threshold diagnostics summary
"""
        )
    )

    cells.append(
        code(
            """
validation = pd.read_csv(COMBINED_VALIDATION_PATH)
key_thresholds = [0.275, 0.3, 0.325, 0.35, 0.375, 0.4, 0.403439, 0.45, 0.5]
key_rows = validation[validation["threshold"].isin(key_thresholds)].copy()
print("Strict / broad metrics at key thresholds:")
cols = [
    "threshold",
    "strict_tp",
    "strict_fp",
    "strict_tn",
    "strict_fn",
    "strict_recall",
    "strict_false_merge_rate_fpr",
    "strict_false_split_rate_fnr",
    "broad_recall",
    "broad_false_merge_rate_fpr",
    "related_retention",
]
print(key_rows[cols].to_string(index=False))

graph = pd.read_csv(REPORT_DIR / "negative_threshold_graph_diagnostics.csv")
graph_key = graph[graph["threshold"].isin(key_thresholds)][
    [
        "threshold",
        "edge_count",
        "connected_component_count",
        "largest_component_size",
        "median_component_size",
        "components_gt_10",
        "components_gt_50",
        "components_gt_100",
    ]
]
print("\\nGraph diagnostics at key thresholds:")
print(graph_key.to_string(index=False))

print("\\nThreshold decision rationale:")
print(threshold_assessment["threshold_decision"]["decision_rationale"])
print("\\nRemaining limitations:")
for item in threshold_assessment.get("remaining_limitations", []):
    print("-", item)
"""
        )
    )

    cells.append(
        md(
            """
## 9. Negative candidate-generation recall audit (load persisted summary)
"""
        )
    )

    cells.append(
        code(
            """
RECALL_SUMMARY_PATH = REPORT_DIR / "negative_candidate_recall_summary.json"

if RECALL_SUMMARY_PATH.exists():
    with open(RECALL_SUMMARY_PATH, encoding="utf-8") as handle:
        recall_summary = json.load(handle)
    print("Loaded persisted candidate recall audit.")
else:
    from email_pipeline.experiments.exp03_negative_candidate_generation_recall_audit import (
        run_negative_candidate_generation_recall_audit,
    )
    recall_summary = run_negative_candidate_generation_recall_audit(PROJECT_ROOT)

print("EXP03 status:", recall_summary["exp03_status"])
print("Candidate generation status:", recall_summary["negative_candidate_generation_status"])
print("Current mechanism:", recall_summary["current_mechanism"]["name"])
print("Candidate count:", recall_summary["current_mechanism"]["candidate_pair_count"])
print(
    "Threshold-eligible combined recall:",
    recall_summary["threshold_eligible_reference_recall"]["combined_leakage_relevant"],
)
print("Reviewed combined recall:", recall_summary["reviewed_reference_candidate_recall"]["combined_leakage_relevant"])
print("Decision:", recall_summary["decision"]["decision_rationale"])

failure = pd.read_csv(REPORT_DIR / "negative_candidate_recall_failure_analysis.csv")
misses = failure[failure["failure_type"] != "RECOVERED"]
print("\\nMissed leakage-relevant pairs:", len(misses))
if len(misses):
    print(misses[["pair_id", "review_label", "jaccard_similarity", "failure_type"]].to_string(index=False))

variants = pd.read_csv(REPORT_DIR / "negative_candidate_variant_evaluation.csv")
print("\\nVariant evaluation (threshold-eligible combined recall):")
print(
    variants[
        [
            "variant_name",
            "candidate_pair_count",
            "runtime_seconds",
            "threshold_eligible_combined_recovered",
            "threshold_eligible_combined_total",
        ]
    ].to_string(index=False)
)
"""
        )
    )

    nb["cells"] = cells
    return nb


def execute_notebook(path: Path) -> None:
    from nbclient import NotebookClient

    nb = nbf.read(path, as_version=4)
    client = NotebookClient(nb, timeout=1800, kernel_name="python3")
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
