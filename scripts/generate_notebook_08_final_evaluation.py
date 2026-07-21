"""Generate notebooks/urls/08_final_evaluation_explainability.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "urls" / "08_final_evaluation_explainability.ipynb"


def md(text: str):
    return new_markdown_cell(text)


def code(text: str):
    return new_code_cell(text)


cells = [
    md(
        """# Final Evaluation and Explainability (URL Modality)

This notebook constitutes **Notebook 08 – Final Evaluation & Explainability** for the *Adaptive Phishing Detection Framework*.

It is the **scientific closure of the static ML pipeline** before adaptive learning (Notebook 09). The frozen LightGBM champion from Notebook 07 is evaluated **once** on the held-out test set and explained with SHAP. No retraining, tuning, or model selection occurs here.

## Pipeline position

| Stage | Notebook | Status |
|-------|----------|--------|
| Hyperparameter Tuning | `07_hyperparameter_tuning.ipynb` | Frozen |
| **Final Evaluation & Explainability** | **`08_final_evaluation_explainability.ipynb`** | **Current** |
| Adaptive Learning | `09` | Pending |

## Objectives

1. Load and validate `models/tuned/LightGBM/model_bundle.joblib`.
2. Evaluate the champion **once** on frozen `datasets/ml/test.csv`.
3. Report Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC + curves/CM.
4. Perform concise FP/FN error analysis with URLs.
5. Generate SHAP summary, bar, waterfall, and dependence plots.
6. Validate bundle reload inference parity (deployment readiness).
7. Document limitations (ceiling + source–label coupling) and the transition to adaptive learning.

## Explicitly out of scope

- Retraining / hyperparameter tuning / model selection
- Adaptive learning, drift detection, online updates (Notebook 09)
- Feature engineering, SMOTE, split changes
"""
    ),
    md(
        """## Research Metadata

| Field | Value |
|-------|-------|
| Project | Adaptive Phishing Detection Framework |
| Notebook | `08_final_evaluation_explainability.ipynb` |
| Version | `1.0.0` |
| Champion | LightGBM (`models/tuned/LightGBM/model_bundle.joblib`) |
| Evaluation split | **test only** (single pass) |
| Train / Validation | Not re-evaluated for selection |
| Random state | `42` |
| Upstream | Notebook 07 |
| Downstream | Notebook 09 Adaptive Learning |

**Standing limitation:** source–label coupling (Tranco↔legitimate, PhishTank↔phishing) remains an external-validity threat even after strong test metrics.
"""
    ),
    md("## 1. Introduction"),
    md(
        """Notebooks 06–07 established a validation-first ranking and a reproducible tuning protocol under near-ceiling lexical separability. Notebook 08 locks the static baseline by scoring the champion on the **reserved test set once**, explaining predictions with SHAP, and stating limitations that motivate adaptive learning."""
    ),
    md("## 2. Load Test Dataset"),
    code(
        """from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
from IPython.display import Markdown, display

cwd = Path.cwd().resolve()
PROJECT_ROOT = None
for candidate in (cwd, *cwd.parents):
    if (candidate / "src" / "ml").is_dir() and (candidate / "datasets" / "ml").is_dir():
        PROJECT_ROOT = candidate
        break
if PROJECT_ROOT is None:
    raise RuntimeError(f"Could not locate repository root. cwd={cwd}")

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.constants import (
    EVALUATION_REPORT_DIR,
    MODEL_FEATURE_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    TUNED_MODEL_DIR,
)
from src.ml.data import load_ml_datasets
from src.ml.evaluation import (
    build_error_analysis,
    build_prediction_table,
    evaluate_bundle,
    load_and_validate_champion,
    validate_bundle_reload_parity,
)
from src.ml.explainability import build_shap_artefacts, sample_frame_for_shap
from src.ml.io import save_evaluation_experiment, slugify_model_name
from src.ml.visualization import (
    plot_confusion_matrix,
    plot_precision_recall_curve,
    plot_roc_curve,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("notebook08")

NOTEBOOK_NAME = "08_final_evaluation_explainability.ipynb"
NOTEBOOK_VERSION = "1.0.0"
CHAMPION_PATH = TUNED_MODEL_DIR / "LightGBM" / "model_bundle.joblib"
REPORT_ROOT = EVALUATION_REPORT_DIR
DECISION_THRESHOLD = 0.5
SHAP_SAMPLE_SIZE = 1500

print(f"PROJECT_ROOT = {PROJECT_ROOT}")
print(f"CHAMPION_PATH = {CHAMPION_PATH}")
print("Test set will be evaluated exactly once. No retraining.")
"""
    ),
    code(
        """dataset = load_ml_datasets(development_mode=False, random_state=RANDOM_STATE)

assert list(dataset.feature_columns) == list(MODEL_FEATURE_COLUMNS)
assert "url" not in dataset.X_test.columns
assert "source" not in dataset.X_test.columns
assert TARGET_COLUMN not in dataset.X_test.columns

# Reset indices so prediction arrays align with metadata / SHAP sampling.
X_test = dataset.X_test.reset_index(drop=True)
y_test = dataset.y_test.reset_index(drop=True)
identity_test = dataset.test.metadata.reset_index(drop=True)

summary = pd.DataFrame(
    [
        {
            "split": "test (evaluated once in NB08)",
            "n_rows": len(y_test),
            "n_legitimate": int((y_test == 0).sum()),
            "n_phishing": int((y_test == 1).sum()),
            "phishing_rate_%": round(float(y_test.mean() * 100), 3),
        }
    ]
)
display(summary)
logger.info("Loaded frozen test split | n=%d | features=%d", len(y_test), X_test.shape[1])
"""
    ),
    md("## 3. Load Champion Model"),
    code(
        """bundle, bundle_summary = load_and_validate_champion(
    CHAMPION_PATH,
    expected_features=MODEL_FEATURE_COLUMNS,
    expected_model_name="LightGBM",
)

display(pd.DataFrame([bundle_summary]))
print("Bundle metadata (selected keys):")
for key in [
    "notebook",
    "role",
    "best_cv_f1",
    "training_sample_size",
    "test_used",
    "best_params",
]:
    if key in bundle.metadata:
        print(f"  - {key}: {bundle.metadata[key]}")
"""
    ),
    md("## 4. Validate Model Bundle"),
    md(
        """Bundle validation confirms Catalog v2 feature order, LightGBM identity, and `predict` / `predict_proba` availability. Scaling is expected to be **False** for this champion."""
    ),
    code(
        """assert bundle_summary["ok"] is True
assert bundle.uses_scaling is False
assert list(bundle.feature_columns) == list(MODEL_FEATURE_COLUMNS)
logger.info("Champion bundle validation passed.")
"""
    ),
    md("## 5. Final Test Evaluation"),
    code(
        """test_result = evaluate_bundle(
    bundle,
    X_test,
    y_test,
    split_name="test",
    threshold=DECISION_THRESHOLD,
    identity=identity_test,
)

metrics_row = test_result.to_metrics_row()
metrics_df = pd.DataFrame([metrics_row])[
    [
        "model",
        "split",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
    ]
]
display(
    metrics_df.style.format(
        {
            "accuracy": "{:.6f}",
            "precision": "{:.6f}",
            "recall": "{:.6f}",
            "f1": "{:.6f}",
            "roc_auc": "{:.6f}",
            "pr_auc": "{:.6f}",
        }
    )
)

m = test_result.metrics
print(
    f"TEST once | F1={m.f1:.6f} | PR-AUC={m.pr_auc:.6f} | "
    f"FP={m.false_positive} | FN={m.false_negative}"
)
"""
    ),
    md("## 6. Confusion Matrix"),
    code(
        """fig_cm = plot_confusion_matrix(
    test_result.y_true,
    test_result.y_pred,
    model_name="LightGBM (test)",
)
display(fig_cm)
"""
    ),
    md("## 7. ROC Curve"),
    code(
        """fig_roc = plot_roc_curve(
    test_result.y_true,
    test_result.y_prob,
    model_name="LightGBM (test)",
)
display(fig_roc)
"""
    ),
    md("## 8. Precision-Recall Curve"),
    code(
        """fig_pr = plot_precision_recall_curve(
    test_result.y_true,
    test_result.y_prob,
    model_name="LightGBM (test)",
)
display(fig_pr)
"""
    ),
    md("## 9. Error Analysis"),
    code(
        """prediction_table = build_prediction_table(test_result)
error_table = build_error_analysis(test_result, max_examples_per_class=10)

fp_n = int((prediction_table["error_type"] == "false_positive").sum())
fn_n = int((prediction_table["error_type"] == "false_negative").sum())
print(f"False positives: {fp_n}")
print(f"False negatives: {fn_n}")

display(error_table.head(20))

if fp_n == 0 and fn_n == 0:
    display(
        Markdown(
            "No false positives or false negatives on the frozen test set. "
            "Error analysis therefore has no misclassified URLs to inspect; "
            "this is consistent with near-ceiling lexical separability under "
            "the constructed corpus, and must still be interpreted with "
            "source–label coupling caution."
        )
    )
else:
    display(
        Markdown(
            "Representative mistakes are ordered by confidence. High-probability "
            "false positives and low-probability false negatives are most informative "
            "for discussing lexical heuristics versus corpus-style artefacts."
        )
    )
"""
    ),
    md("## 10. SHAP Explainability"),
    md(
        """SHAP is computed on a stratified **sample** of the test set (default 1,500 rows) for tractability. Waterfalls use high-confidence correct phishing/legitimate examples from that sample."""
    ),
    code(
        """X_shap, shap_rows = sample_frame_for_shap(
    X_test,
    y_test,
    n_samples=SHAP_SAMPLE_SIZE,
    random_state=RANDOM_STATE,
)
y_true_shap = test_result.y_true[shap_rows]
y_pred_shap = test_result.y_pred[shap_rows]
y_prob_shap = test_result.y_prob[shap_rows]

shap_artefacts = build_shap_artefacts(
    bundle,
    X_shap,
    y_true=y_true_shap,
    y_pred=y_pred_shap,
    y_prob=y_prob_shap,
    top_dependence_features=2,
)

print("Top SHAP features by mean |impact|:")
display(shap_artefacts.mean_abs_importance.head(10))

for key in [
    "shap_summary",
    "shap_bar",
    "shap_waterfall_phishing",
    "shap_waterfall_legitimate",
]:
    print(f"=== {key} ===")
    display(shap_artefacts.figures[key])

for key, fig in shap_artefacts.figures.items():
    if key.startswith("shap_dependence_"):
        print(f"=== {key} ===")
        display(fig)

top_feats = shap_artefacts.mean_abs_importance["feature"].head(5).tolist()
display(
    Markdown(
        "### SHAP interpretation notes\\n\\n"
        f"Most influential features in this sample: **{', '.join(top_feats)}**.\\n\\n"
        "These signals align with established phishing URL heuristics "
        "(lexical length/structure, suspicious tokens, digit density). "
        "Explainability increases deployment trust by showing that the champion "
        "relies on human-interpretable Catalog v2 features rather than opaque identity leakage "
        "(`url`/`source` are excluded from `X`). "
        "However, SHAP does **not** remove source–label coupling: corpus-style "
        "separability can still dominate."
    )
)
"""
    ),
    md("## 11. Model Persistence Validation"),
    code(
        """parity = validate_bundle_reload_parity(
    CHAMPION_PATH,
    X_test.head(25),
)
display(pd.DataFrame([parity]))
assert parity["ok"] is True
logger.info("Deployment bundle reload parity confirmed.")
"""
    ),
    md("## 12. Limitations"),
    code(
        """limitations_md = f'''
### Dedicated limitations (static pipeline closure)

**1. Near-ceiling performance**  
Notebook 06 defaults already reached F1 ≈ 0.999+ on validation. Notebook 07 tuning therefore produced only **marginal** gains. Test metrics of F1={m.f1:.6f} continue that ceiling pattern. Large accuracy jumps should not be expected from further static hyperparameter search on this feature set.

**2. Source–label coupling**  
Phishing URLs originate primarily from **PhishTank**; legitimate URLs originate primarily from **Tranco**. Although models never receive `source` as an input, lexical/domain/keyword features can separate corpus styles that co-occur with label.  
Therefore: excellent held-out test performance demonstrates strong separability **within this constructed dataset**, and must **not** be interpreted as proof of complete robustness to unseen phishing campaigns or future attack strategies.

**3. Motivation for adaptive learning**  
A static supervised model fitted once on the initial distribution cannot, by itself, track evolving phishing tactics. Notebook 09 introduces an adaptive learning framework that continuously incorporates newly verified phishing and legitimate URLs, monitors distribution changes, and updates the deployed model when appropriate—addressing the limits of static learning.
'''
display(Markdown(limitations_md))
"""
    ),
    md("## 13. Transition to Adaptive Learning"),
    md(
        """Notebook 08 freezes a fully evaluated, explainable, deployment-ready **static baseline** (LightGBM ModelBundle + test metrics + SHAP).  

**Notebook 09** will compare adaptive updating strategies against this frozen baseline. This notebook deliberately excludes drift detection, online learning, retraining loops, and feedback ingestion."""
    ),
    md("## 14. Summary"),
    code(
        """figures = {
    "confusion_matrix": fig_cm,
    "roc_curve": fig_roc,
    "pr_curve": fig_pr,
    **shap_artefacts.figures,
}

metrics_payload = {
    "experiment": {
        "notebook": NOTEBOOK_NAME,
        "notebook_version": NOTEBOOK_VERSION,
        "champion_path": str(CHAMPION_PATH),
        "model_name": bundle.model_name,
        "split": "test",
        "n_test": int(len(y_test)),
        "threshold": DECISION_THRESHOLD,
        "random_state": RANDOM_STATE,
        "shap_sample_size": SHAP_SAMPLE_SIZE,
        "retraining": False,
        "tuning": False,
        "test_passes": 1,
    },
    "bundle_validation": bundle_summary,
    "reload_parity": parity,
    "metrics": test_result.metrics.to_dict(),
    "shap_top_features": shap_artefacts.mean_abs_importance.head(10).to_dict(
        orient="records"
    ),
}

evaluation_report_md = f'''# Notebook 08 Evaluation Report

## Final test results (LightGBM champion)

| Metric | Value |
|--------|------:|
| Accuracy | {m.accuracy:.6f} |
| Precision | {m.precision:.6f} |
| Recall | {m.recall:.6f} |
| F1 | {m.f1:.6f} |
| ROC-AUC | {m.roc_auc:.6f} |
| PR-AUC | {m.pr_auc:.6f} |
| FP | {m.false_positive} |
| FN | {m.false_negative} |

## Explainability

Top SHAP features: {", ".join(top_feats)}

## Error analysis

False positives: {fp_n}  
False negatives: {fn_n}

## Limitations

Near-ceiling lexical performance; source–label coupling; static learning cannot track campaign drift.

## Transition

Static baseline is frozen for Notebook 09 adaptive learning comparisons.
'''

manifest = save_evaluation_experiment(
    metrics_row=metrics_row,
    metrics_payload=metrics_payload,
    prediction_table=prediction_table,
    error_table=error_table,
    figures=figures,
    shap_importance=shap_artefacts.mean_abs_importance,
    evaluation_report_md=evaluation_report_md,
    root=REPORT_ROOT,
)

print("Saved evaluation artefacts:")
for key, value in manifest.items():
    print(f"  - {key}: {value}")

display(
    Markdown(
        "### Completion checklist\\n\\n"
        "- [x] Champion loaded via ModelBundle (no retrain)\\n"
        "- [x] Test evaluated once\\n"
        "- [x] Metrics + ROC/PR/CM saved under `reports/evaluation/`\\n"
        "- [x] Error analysis exported\\n"
        "- [x] SHAP figures exported\\n"
        "- [x] Bundle reload parity validated\\n"
        "- [x] Limitations + adaptive-learning transition documented\\n\\n"
        f"**Champion test F1 = {m.f1:.6f}** | **PR-AUC = {m.pr_auc:.6f}**"
    )
)
logger.info("Notebook 08 complete.")
"""
    ),
]


def main() -> None:
    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "pygments_lexer": "ipython3",
            },
        },
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, OUT)
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
