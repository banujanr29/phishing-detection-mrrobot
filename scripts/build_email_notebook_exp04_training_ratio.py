#!/usr/bin/env python3
"""Build notebooks/emails/experiments/exp04_training_class_ratio.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "emails" / "experiments" / "exp04_training_class_ratio.ipynb"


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
# EXP_EMAIL_04 — Training Class-Ratio / Negative-Sampling Experiment

**Experiment type:** Controlled training-data experiment (not production baseline freeze)

| Field | Value |
|-------|-------|
| Experiment ID | `EXP_EMAIL_04` |
| Name | `TRAINING_CLASS_RATIO_NEGATIVE_SAMPLING` |
| Location | `notebooks/emails/experiments/` |

## Research question

How does the amount of non-phishing training data affect phishing-detection performance when
the phishing training population is held constant and evaluation uses the unchanged natural
validation partition?

## Boundaries

This experiment:

- subsamples **TRAIN negatives only** (frozen TRAIN partition remains the source population)
- evaluates on **VALIDATION only**
- does **not** load or evaluate **TEST**
- does **not** freeze a production training subset
- does **not** perform adaptive-learning experiments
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

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "src" / "email_pipeline").exists():
    for parent in Path.cwd().resolve().parents:
        if (parent / "src" / "email_pipeline").exists():
            PROJECT_ROOT = parent
            break

SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

REPORT_DIR = PROJECT_ROOT / "reports/email_training/experiments/exp04_training_ratio"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("PROJECT_ROOT:", PROJECT_ROOT)
print("REPORT_DIR:", REPORT_DIR)
"""
        )
    )

    cells.append(md("## 2. Frozen-input verification (Phase 1)"))
    cells.append(
        code(
            """
from email_pipeline.experiments.exp04_training_ratio import verify_frozen_inputs

verification = verify_frozen_inputs(PROJECT_ROOT)
print(json.dumps(verification, indent=2))
assert verification["verification_status"] == "PASS"
"""
        )
    )

    cells.append(md("## 3. TRAIN and VALIDATION composition"))
    cells.append(
        code(
            """
train = pd.read_csv(PROJECT_ROOT / "datasets/processed/emails/splits/email_corpus_v1_train.csv")
validation = pd.read_csv(PROJECT_ROOT / "datasets/processed/emails/splits/email_corpus_v1_validation.csv")

print("TRAIN:", train["binary_label"].value_counts().to_dict())
print("VALIDATION:", validation["binary_label"].value_counts().to_dict())
print("TRAIN negative sources:")
print(train[train["binary_label"] == "NON_PHISHING"]["source_dataset"].value_counts())
"""
        )
    )

    cells.append(
        md(
            """
## 4. TEST isolation statement

The frozen TEST partition is **not loaded** for model fitting, selection, threshold tuning,
feature selection, or exploratory error analysis. Only partition-manifest hash verification
is performed during frozen-input checks.
"""
        )
    )

    cells.append(md("## 5. Run EXP04 experiment pipeline"))
    cells.append(
        code(
            """
from email_pipeline.experiments.exp04_training_ratio import run_exp04_training_ratio

summary = run_exp04_training_ratio(PROJECT_ROOT, write_outputs=True)
print("Status:", summary["recommendation"]["status"])
print("Candidate:", summary["recommendation"].get("candidate_ratio_or_region"))
print(json.dumps(summary["recommendation"], indent=2, default=str))
"""
        )
    )

    cells.append(md("## 6. Sampling composition"))
    cells.append(
        code(
            """
composition = pd.read_csv(REPORT_DIR / "ratio_sampling_composition.csv")
composition[composition["seed"] == 42][[
    "ratio_name", "target_ratio_label", "requested_negatives", "actual_negatives",
    "actual_ratio_neg_to_pos", "negative_leakage_groups"
]]
"""
        )
    )

    cells.append(md("## 7. Validation metrics by ratio (seed 42)"))
    cells.append(
        code(
            """
results = pd.read_csv(REPORT_DIR / "ratio_seed_results.csv")
cols = [
    "ratio_name", "seed", "phishing_precision", "phishing_recall", "phishing_f1",
    "pr_auc", "false_positives", "false_negatives", "fp_per_1000_legitimate"
]
results[results["seed"] == 42][cols]
"""
        )
    )

    cells.append(md("## 8. Multi-seed aggregate metrics"))
    cells.append(
        code(
            """
aggregate = pd.read_csv(REPORT_DIR / "ratio_aggregate_metrics.csv")
aggregate[[
    "ratio_name", "phishing_recall_mean", "phishing_recall_std",
    "phishing_f1_mean", "pr_auc_mean", "false_positives_mean"
]]
"""
        )
    )

    cells.append(md("## 9. Diminishing-return analysis"))
    cells.append(
        code(
            """
diminishing = pd.read_csv(REPORT_DIR / "diminishing_returns_analysis.csv")
diminishing
"""
        )
    )

    cells.append(md("## 10. Source / subtype diagnostics"))
    cells.append(
        code(
            """
source_diag = pd.read_csv(REPORT_DIR / "ratio_source_diagnostics.csv")
subtype_diag = pd.read_csv(REPORT_DIR / "ratio_subtype_diagnostics.csv")
display(source_diag.head(12))
display(subtype_diag.head(12))
"""
        )
    )

    cells.append(md("## 11. Computational cost"))
    cells.append(
        code(
            """
cost = pd.read_csv(REPORT_DIR / "computational_cost.csv")
cost.groupby("ratio_name")[
    ["training_rows", "tfidf_vocabulary_size", "vectorize_time_sec", "train_time_sec"]
].mean().round(3)
"""
        )
    )

    cells.append(md("## 12. Final assessment and limitations"))
    cells.append(
        code(
            """
with open(REPORT_DIR / "experiment_summary.json", encoding="utf-8") as f:
    final_summary = json.load(f)

print("EXP04 status:", final_summary["recommendation"]["status"])
print("Rationale:", final_summary["recommendation"]["rationale"])
print("Next step:", final_summary["recommendation"]["next_step"])
print("Post-experiment invariants unchanged:", final_summary["post_experiment_invariants"]["unchanged"])
"""
        )
    )

    nb.cells = cells
    return nb


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nb = build()
    nbf.write(nb, OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
