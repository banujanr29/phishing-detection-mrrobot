#!/usr/bin/env python3
"""Build notebooks/emails/experiments/exp05_training_ratio_confirmation.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "emails" / "experiments" / "exp05_training_ratio_confirmation.ipynb"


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
# EXP_EMAIL_05 — Training-Ratio Confirmation and Training-Subset Policy Selection

**Experiment type:** Controlled policy-selection experiment (not production baseline freeze)

| Field | Value |
|-------|-------|
| Experiment ID | `EXP_EMAIL_05` |
| Name | `TRAINING_RATIO_CONFIRMATION` |
| Location | `notebooks/emails/experiments/` |

## Research question

What TRAIN negative-to-positive ratio provides the best defensible trade-off between phishing
detection, false-positive burden, negative-data diversity, computational cost, and future
adaptive-learning practicality?

## Boundaries

This experiment:

- subsamples **TRAIN negatives only** using nested leakage-group sampling
- evaluates on **VALIDATION only** (threshold 0.5 primary; sensitivity grid diagnostic)
- does **not** load or evaluate **TEST**
- does **not** freeze a production training subset
- does **not** train a production phishing model
"""
        )
    )

    cells.append(md("## 1. Experiment objective"))
    cells.append(
        md(
            """
EXP05 refines the EXP04 candidate region (1:5–1:10) with finer ratios and applies a
**pre-registered selection policy** to produce `TRAINING_RATIO_POLICY_EVIDENCE` for subsequent
baseline/NLP modelling.
"""
        )
    )

    cells.append(md("## 2. Prior evidence — EXP04 + Notebook 05"))
    cells.append(
        md(
            """
EXP04 established a candidate region of **1:5–1:10** (`TRAINING_RATIO_INCONCLUSIVE`).
Notebook 05 EDA confirmed source-shortcut risk, HAM/SPAM composition, and no EDA blockers.
Prior aggregate metrics are loaded after the experiment pipeline runs below.
"""
        )
    )

    cells.append(md("## 3. Environment and paths"))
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

REPORT_DIR = PROJECT_ROOT / "reports/email_training/experiments/exp05_training_ratio_confirmation"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("PROJECT_ROOT:", PROJECT_ROOT)
print("REPORT_DIR:", REPORT_DIR)

exp04_summary = json.loads(
    (PROJECT_ROOT / "reports/email_training/experiments/exp04_training_ratio/experiment_summary.json").read_text(
        encoding="utf-8"
    )
)
print("EXP04 status:", exp04_summary["recommendation"]["status"])
print("Candidate region:", exp04_summary["recommendation"].get("candidate_ratio_or_region"))
"""
        )
    )

    cells.append(md("## 4. Frozen-input verification"))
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

    cells.append(md("## 5. Pre-registered selection criteria"))
    cells.append(
        code(
            """
from email_pipeline.experiments.exp05_training_ratio_confirmation import preregistered_selection_policy

policy = preregistered_selection_policy()
print(json.dumps(policy, indent=2))
"""
        )
    )

    cells.append(md("## 6. Experimental design"))
    cells.append(
        md(
            """
- Ratios: 1:4, 1:5, 1:6, 1:7, 1:8, 1:9, 1:10, 1:12, NATURAL (reference)
- Seeds: 42–46
- Nested negative subsets per seed
- Fixed TF-IDF + Logistic Regression probe (same as EXP04)
- PRIMARY: threshold 0.5 | SENSITIVITY: grid 0.30–0.70 (seed 42 only)
"""
        )
    )

    cells.append(md("## 7. Run EXP05 experiment pipeline"))
    cells.append(
        code(
            """
from email_pipeline.experiments.exp05_training_ratio_confirmation import run_exp05_training_ratio_confirmation

_summary_path = REPORT_DIR / "experiment_summary.json"
if _summary_path.exists():
    with open(_summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    print("Loaded persisted EXP05 outputs from", _summary_path)
else:
    summary = run_exp05_training_ratio_confirmation(PROJECT_ROOT, write_outputs=True)
print("Status:", summary["status"])
print(json.dumps(summary["final_ratio_assessment"], indent=2, default=str))
"""
        )
    )

    cells.append(md("## 8. Ratio / subset construction"))
    cells.append(
        code(
            """
composition = pd.read_csv(REPORT_DIR / "ratio_sampling_composition.csv")
composition[composition["seed"] == 42][[
    "ratio_name", "target_ratio_label", "requested_negatives", "actual_negatives",
    "actual_ratio_neg_to_pos", "negative_leakage_groups", "actual_total_rows"
]]
"""
        )
    )

    cells.append(md("## 9. Composition preservation (source / subtype)"))
    cells.append(
        code(
            """
source_comp = pd.read_csv(REPORT_DIR / "ratio_source_composition.csv")
subtype_comp = pd.read_csv(REPORT_DIR / "ratio_subtype_composition.csv")
display(source_comp.pivot(index="ratio_name", columns="source_dataset", values="delta_pp"))
display(subtype_comp.pivot(index="ratio_name", columns="negative_subtype", values="delta_pp"))
"""
        )
    )

    cells.append(md("## 10. Fixed analysis model"))
    cells.append(
        code(
            """
from email_pipeline.experiments.exp04_training_ratio import LOGISTIC_REGRESSION_CONFIG, TFIDF_CONFIG

print("TF-IDF:", TFIDF_CONFIG)
print("Logistic Regression:", LOGISTIC_REGRESSION_CONFIG)
"""
        )
    )

    cells.append(md("## 11. Validation results (seed 42, threshold 0.5)"))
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

    cells.append(md("## 12. Multi-seed stability"))
    cells.append(
        code(
            """
aggregate = pd.read_csv(REPORT_DIR / "ratio_aggregate_metrics.csv")
aggregate[[
    "ratio_name", "phishing_recall_mean", "phishing_recall_std",
    "phishing_f1_mean", "phishing_f1_std", "pr_auc_mean",
    "false_positives_mean", "fp_per_1000_legitimate_mean"
]]
"""
        )
    )

    cells.append(md("## 13. FP / FN trade-off"))
    cells.append(
        code(
            """
from IPython.display import Image, display

display(aggregate[["ratio_name", "phishing_recall_mean", "false_positives_mean", "false_negatives_mean"]])
display(Image(filename=str(REPORT_DIR / "figures/exp05_recall_fp_tradeoff.png")))
"""
        )
    )

    cells.append(md("## 14. Source-level diagnostics"))
    cells.append(
        code(
            """
source_err = pd.read_csv(REPORT_DIR / "ratio_source_error_analysis.csv")
source_err[(source_err["seed"] == 42) & (source_err["decision_threshold"] == 0.5)]
"""
        )
    )

    cells.append(md("## 15. Negative-diversity diagnostics"))
    cells.append(
        code(
            """
diversity = pd.read_csv(REPORT_DIR / "ratio_diversity_diagnostics.csv")
diversity.groupby("ratio_name").agg({
    "max_source_proportion_deviation_pp": "max",
    "max_subtype_proportion_deviation_pp": "max",
    "all_sources_present": "all",
    "ham_present": "all",
    "spam_present": "all",
}).round(4)
"""
        )
    )

    cells.append(md("## 16. Threshold sensitivity (diagnostic only)"))
    cells.append(
        code(
            """
threshold = pd.read_csv(REPORT_DIR / "threshold_sensitivity.csv")
threshold.pivot_table(
    index="ratio_name", columns="decision_threshold", values="phishing_f1"
).round(4)
"""
        )
    )

    cells.append(md("## 17. Diminishing returns"))
    cells.append(
        code(
            """
diminishing = pd.read_csv(REPORT_DIR / "diminishing_returns_analysis.csv")
diminishing[[
    "ratio_name", "actual_negatives", "delta_negatives", "delta_f1", "delta_recall",
    "delta_fp", "delta_fn", "delta_training_rows"
]]
"""
        )
    )

    cells.append(md("## 18. Computational cost"))
    cells.append(
        code(
            """
cost = pd.read_csv(REPORT_DIR / "computational_cost.csv")
cost.groupby("ratio_name")[
    ["training_rows", "baseline_reduction_pct_vs_natural", "vectorize_time_sec", "train_time_sec"]
].mean().round(3)
"""
        )
    )

    cells.append(md("## 19. Source-shortcut limitation"))
    cells.append(
        code(
            """
print(summary["source_shortcut_note"])
"""
        )
    )

    cells.append(md("## 20. Final ratio-policy assessment"))
    cells.append(
        code(
            """
with open(REPORT_DIR / "final_ratio_assessment.json", encoding="utf-8") as f:
    assessment = json.load(f)

print("EXP05 status:", assessment["status"])
print("Selected ratio:", assessment.get("selected_ratio"))
print("Passing ratios:", assessment.get("passing_ratios"))
print("Rationale:", assessment.get("rationale"))
"""
        )
    )

    cells.append(md("## 21. Limitations"))
    cells.append(
        md(
            """
- TF-IDF + Logistic Regression is an experimental probe, not the production model.
- Perfect source/class separation means validation performance does not prove semantic generalisation.
- Five sampling seeds provide stability diagnostics but not strong statistical certainty.
- Threshold sensitivity is diagnostic; production threshold is not frozen here.
"""
        )
    )

    cells.append(md("## 22. Safety / invariant confirmation"))
    cells.append(
        code(
            """
print("TEST content loaded:", summary["test_isolation"]["test_content_loaded"])
print("TEST evaluated:", summary["test_isolation"]["test_evaluation_performed"])
print("Post-experiment hashes unchanged:", summary["post_experiment_invariants"]["unchanged"])
print("Recommended next step:", summary["recommended_next_step"])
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
