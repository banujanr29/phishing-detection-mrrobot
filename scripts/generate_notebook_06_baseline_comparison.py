"""Generate notebooks/urls/06_baseline_model_comparison.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "urls" / "06_baseline_model_comparison.ipynb"


def md(text: str):
    return new_markdown_cell(text)


def code(text: str):
    return new_code_cell(text)


cells = [
    md(
        """# Baseline Model Comparison (URL Modality)

This notebook constitutes **Notebook 06 – Baseline Model Comparison** for the *Adaptive Phishing Detection Framework*.

It compares six frozen-feature baselines on the **validation** split only. All training, metrics, plotting, and persistence logic lives in `src/ml`. This notebook **orchestrates** those modules and does not re-implement them.

## Pipeline position

| Stage | Notebook | Status |
|-------|----------|--------|
| Dataset Preparation & Splitting | `05_dataset_preparation.ipynb` | Frozen |
| **Baseline Model Comparison** | **`06_baseline_model_comparison.ipynb`** | **Current** |
| Hyperparameter Tuning | `07` (next) | Pending |
| Final Evaluation & Explainability | `08` | Pending |

## Objectives

1. Load frozen ML splits via `src.ml.data`.
2. Instantiate the six baseline estimators via `src.ml.baselines`.
3. Train and evaluate on **validation only** via `src.ml.train_eval`.
4. Compare Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, and timings.
5. Visualise ROC, Precision–Recall, and confusion matrices via `src.ml.visualization`.
6. Persist artefacts under `reports/baselines/` via `src.ml.io`.

## Explicitly out of scope

- Hyperparameter tuning (Notebook 07)
- Test-set evaluation or model selection (Notebook 08)
- SHAP / explainability (Notebook 08)
- Adaptive learning (Notebook 09)
- Feature engineering, preprocessing, SMOTE, cross-validation
"""
    ),
    md(
        """## Research Metadata

| Field | Value |
|-------|-------|
| Project | Adaptive Phishing Detection Framework |
| Notebook | `06_baseline_model_comparison.ipynb` |
| Version | `1.0.0` |
| Train / Validation | `datasets/ml/train.csv`, `validation.csv` |
| Test | **Not used** (reserved for Notebook 08) |
| Random state | `42` |
| Development mode | `False` (full training set) |
| Evaluation split | `validation` only |
| Upstream | `05_dataset_preparation.ipynb` |
| Downstream | Notebook 07 hyperparameter tuning |
"""
    ),
    md("## 1. Title & Scope"),
    md(
        """This section confirms the research contract for Notebook 06:

- Compare **default** baselines fairly under identical data and metrics.
- Rank models on **validation** F1 (and companion metrics).
- Do **not** touch the test set.
- Keep all reusable logic inside `src/ml`."""
    ),
    md("## 2. Objectives"),
    md(
        """1. Establish a reproducible baseline ranking for Catalog v2 URL features.
2. Identify the strongest and weakest default algorithms before tuning.
3. Document precision/recall trade-offs for dissertation reporting.
4. Export machine-readable evidence under `reports/baselines/`."""
    ),
    md("## 3. Imports"),
    code(
        """from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
from IPython.display import display

# Resolve repository root by locating src/ml
cwd = Path.cwd().resolve()
PROJECT_ROOT = None
for candidate in (cwd, *cwd.parents):
    if (candidate / "src" / "ml").is_dir() and (candidate / "datasets" / "ml").is_dir():
        PROJECT_ROOT = candidate
        break
if PROJECT_ROOT is None:
    raise RuntimeError(
        "Could not locate repository root containing src/ml and datasets/ml. "
        f"cwd={cwd}"
    )

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.baselines import get_baseline_models, list_baseline_display_names
from src.ml.constants import (
    BASELINES_REPORT_DIR,
    DEVELOPMENT_MODE,
    MODEL_FEATURE_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
)
from src.ml.data import load_ml_datasets
from src.ml.io import save_baseline_experiment
from src.ml.train_eval import results_to_metrics_frame, run_baselines
from src.ml.visualization import (
    plot_confusion_matrix,
    plot_pr_curves_comparison,
    plot_precision_recall_curve,
    plot_roc_curve,
    plot_roc_curves_comparison,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("notebook06")

print(f"PROJECT_ROOT = {PROJECT_ROOT}")
print(f"RANDOM_STATE = {RANDOM_STATE}")
print(f"Default DEVELOPMENT_MODE constant = {DEVELOPMENT_MODE}")
"""
    ),
    md("## 4. Configuration"),
    code(
        """# ---------------------------------------------------------------------------
# Notebook 06 configuration (explicit, reproducible)
# ---------------------------------------------------------------------------

NOTEBOOK_NAME = "06_baseline_model_comparison.ipynb"
NOTEBOOK_VERSION = "1.0.0"

# Production baseline comparison uses the FULL training set.
# Set True only for rapid local debugging (must be recorded in reports).
USE_DEVELOPMENT_MODE = False
DEVELOPMENT_SAMPLE_SIZE = 100_000  # used only if USE_DEVELOPMENT_MODE is True

# Validation-only evaluation (test reserved for Notebook 08)
EVALUATE_SPLITS: tuple[str, ...] = ("validation",)

# Decision threshold for positive (phishing) class
DECISION_THRESHOLD = 0.5

# Report root for this experiment
REPORT_ROOT = BASELINES_REPORT_DIR

if USE_DEVELOPMENT_MODE:
    logger.warning(
        "USE_DEVELOPMENT_MODE=True: training on a subsample. "
        "Do not treat rankings as final production baselines."
    )
else:
    logger.info("USE_DEVELOPMENT_MODE=False: full training set will be used.")

logger.info("EVALUATE_SPLITS=%s (test excluded by design)", EVALUATE_SPLITS)
logger.info("REPORT_ROOT=%s", REPORT_ROOT)
"""
    ),
    md("## 5. Load Dataset"),
    code(
        """dataset = load_ml_datasets(
    development_mode=USE_DEVELOPMENT_MODE,
    development_sample_size=DEVELOPMENT_SAMPLE_SIZE,
    random_state=RANDOM_STATE,
)

assert "url" not in dataset.X_train.columns
assert "source" not in dataset.X_train.columns
assert TARGET_COLUMN not in dataset.X_train.columns
assert list(dataset.feature_columns) == list(MODEL_FEATURE_COLUMNS)

logger.info(
    "Loaded ML bundle | train=%d | validation=%d | test=%d | features=%d | dev=%s",
    len(dataset.y_train),
    len(dataset.y_validation),
    len(dataset.y_test),
    dataset.n_features,
    dataset.development_mode,
)
"""
    ),
    md("## 6. Dataset Summary"),
    code(
        """summary_rows = [
    {
        "split": "train",
        "n_rows": len(dataset.y_train),
        "n_legitimate": int((dataset.y_train == 0).sum()),
        "n_phishing": int((dataset.y_train == 1).sum()),
        "phishing_rate_%": round(float(dataset.y_train.mean() * 100), 3),
    },
    {
        "split": "validation",
        "n_rows": len(dataset.y_validation),
        "n_legitimate": int((dataset.y_validation == 0).sum()),
        "n_phishing": int((dataset.y_validation == 1).sum()),
        "phishing_rate_%": round(float(dataset.y_validation.mean() * 100), 3),
    },
    {
        "split": "test (not used in NB06)",
        "n_rows": len(dataset.y_test),
        "n_legitimate": int((dataset.y_test == 0).sum()),
        "n_phishing": int((dataset.y_test == 1).sum()),
        "phishing_rate_%": round(float(dataset.y_test.mean() * 100), 3),
    },
]

summary_df = pd.DataFrame(summary_rows)
display(summary_df)

print("Model feature columns (n=%d):" % dataset.n_features)
for name in dataset.feature_columns:
    print(f"  - {name}")
print("Identity excluded from X: url, source")
print("Target column: label")
"""
    ),
    md("## 7. Load Baseline Models"),
    code(
        """models = get_baseline_models(random_state=RANDOM_STATE)
expected = list_baseline_display_names(random_state=RANDOM_STATE)

assert list(models.keys()) == expected
assert len(models) == 6

print("Baseline registry:")
for name, estimator in models.items():
    print(f"  - {name}: {type(estimator).__name__}")
"""
    ),
    md(
        """## 8. Train & Evaluate Models

Training uses `run_baselines` from `src.ml.train_eval`.

- Scaling (Logistic Regression / MLP) is applied **inside** `train_eval` (fit on train only).
- Evaluation is restricted to **`validation`**.
- The test split is loaded for integrity but **not scored**."""
    ),
    code(
        """results = run_baselines(
    models,
    dataset,
    threshold=DECISION_THRESHOLD,
    evaluate_splits=EVALUATE_SPLITS,
)

assert len(results) == len(models)
for result in results:
    assert list(result.metrics.keys()) == ["validation"], result.model_name
    assert "test" not in result.metrics
    assert result.n_train_samples == len(dataset.y_train)
    assert result.development_mode == dataset.development_mode

logger.info("Completed %d baseline runs (validation only).", len(results))
"""
    ),
    md(
        """## 9. Results Table

Metrics are flattened via `results_to_metrics_frame` and filtered to the validation split.
The table is sorted by **F1-score (descending)**, with PR-AUC then training time as
deterministic tie-breakers."""
    ),
    code(
        """metrics_frame = results_to_metrics_frame(results)
validation_frame = metrics_frame.loc[
    metrics_frame["split"] == "validation"
].copy()

comparison_columns = [
    "model",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "training_time",
    "prediction_time",
]

comparison_table = (
    validation_frame.loc[:, comparison_columns]
    .sort_values(
        ["f1", "pr_auc", "training_time"],
        ascending=[False, False, True],
        kind="mergesort",
    )
    .reset_index(drop=True)
)
comparison_table.index = comparison_table.index + 1
comparison_table.index.name = "rank"

display(
    comparison_table.style.format(
        {
            "accuracy": "{:.4f}",
            "precision": "{:.4f}",
            "recall": "{:.4f}",
            "f1": "{:.4f}",
            "roc_auc": "{:.4f}",
            "pr_auc": "{:.4f}",
            "training_time": "{:.3f}",
            "prediction_time": "{:.3f}",
        }
    )
)

best_row = comparison_table.iloc[0]
worst_row = comparison_table.iloc[-1]
print(
    f"Strongest baseline by validation F1: {best_row['model']} "
    f"(F1={best_row['f1']:.4f})"
)
print(
    f"Weakest baseline by validation F1: {worst_row['model']} "
    f"(F1={worst_row['f1']:.4f})"
)
"""
    ),
    md(
        """## 10. Visualisations

Figures are produced exclusively by `src.ml.visualization` and displayed inline.
Per-model ROC, Precision–Recall, and confusion matrices are generated, plus overlay comparisons."""
    ),
    code(
        """y_true_val = dataset.y_validation

roc_figures: dict[str, object] = {}
pr_figures: dict[str, object] = {}
cm_figures: dict[str, object] = {}
roc_curves = []
pr_curves = []

for result in results:
    name = result.model_name
    y_pred = result.predictions["validation"]
    y_prob = result.probabilities["validation"]
    if y_prob is None:
        raise RuntimeError(f"Missing validation probabilities for '{name}'.")

    roc_figures[name] = plot_roc_curve(y_true_val, y_prob, name)
    pr_figures[name] = plot_precision_recall_curve(y_true_val, y_prob, name)
    cm_figures[name] = plot_confusion_matrix(y_true_val, y_pred, name)
    roc_curves.append((name, y_true_val, y_prob))
    pr_curves.append((name, y_true_val, y_prob))

roc_figures["comparison"] = plot_roc_curves_comparison(
    roc_curves, title="Baseline ROC Comparison (Validation)"
)
pr_figures["comparison"] = plot_pr_curves_comparison(
    pr_curves, title="Baseline Precision–Recall Comparison (Validation)"
)

for name in [r.model_name for r in results]:
    print(f"=== {name} ===")
    display(roc_figures[name])
    display(pr_figures[name])
    display(cm_figures[name])

print("=== Comparison overlays ===")
display(roc_figures["comparison"])
display(pr_figures["comparison"])
"""
    ),
    md(
        """## 11. Save Experiment

Artefacts are written by `save_baseline_experiment` under `reports/baselines/`:

- `metrics.csv` / `metrics.json` (includes experiment provenance)
- classification reports
- ROC / PR / confusion-matrix figures

Model bundles are **not** saved in Notebook 06 (deferred until a champion is selected)."""
    ),
    code(
        """manifest = save_baseline_experiment(
    results,
    root=REPORT_ROOT,
    split_name="validation",
    roc_figures=roc_figures,
    pr_figures=pr_figures,
    confusion_figures=cm_figures,
)

print("Saved baseline experiment artefacts:")
for key, value in manifest.items():
    print(f"  - {key}: {value}")

logger.info("Notebook 06 artefact export complete.")
"""
    ),
    md("## 12. Discussion"),
    code(
        """# Build discussion points from the validation comparison table only.
ranked = comparison_table.reset_index(drop=True)
strongest = ranked.iloc[0]
weakest = ranked.iloc[-1]

# Simple precision/recall trade-off highlights
tradeoff = ranked.loc[:, ["model", "precision", "recall", "f1"]].copy()
tradeoff["precision_minus_recall"] = tradeoff["precision"] - tradeoff["recall"]
high_precision = tradeoff.sort_values("precision", ascending=False).iloc[0]
high_recall = tradeoff.sort_values("recall", ascending=False).iloc[0]

from IPython.display import Markdown

discussion = f'''
### Validation-only baseline discussion

**Strongest baseline (validation F1):** {strongest["model"]}  
- F1 = {strongest["f1"]:.4f}
- Precision = {strongest["precision"]:.4f}
- Recall = {strongest["recall"]:.4f}
- ROC-AUC = {strongest["roc_auc"]:.4f}
- PR-AUC = {strongest["pr_auc"]:.4f}
- Training time = {strongest["training_time"]:.3f}s

**Weakest baseline (validation F1):** {weakest["model"]}  
- F1 = {weakest["f1"]:.4f}
- Precision = {weakest["precision"]:.4f}
- Recall = {weakest["recall"]:.4f}

**Precision / recall trade-offs**
- Highest validation precision: {high_precision["model"]} ({high_precision["precision"]:.4f})
- Highest validation recall: {high_recall["model"]} ({high_recall["recall"]:.4f})
- These trade-offs matter for phishing detection: high recall reduces missed attacks,
  while high precision reduces false alarms on legitimate traffic.

**Why validation metrics are used here**
- Notebook 06 ranks default algorithms for later tuning.
- Using the test set for selection would leak held-out information into model choice.
- The frozen test split remains untouched for Notebook 08 final evaluation.

**Why hyperparameter tuning is deferred to Notebook 07**
- This notebook establishes a fair *default-hyperparameter* comparison.
- Tuning now would confound algorithm choice with search effort.
- Notebook 07 will tune the most promising family/families under a controlled protocol.

**Data / research caveats (for dissertation honesty)**
- Features are Catalog v2 lexical/domain/keyword/statistical signals only.
- Class imbalance (~6% phishing) makes PR-AUC and F1 more informative than accuracy.
- Source-label coupling in the master construction can inflate lexical separability;
  strong scores should be interpreted with that limitation in mind.
'''

display(Markdown(discussion))
print("Full validation ranking:")
display(ranked.loc[:, ["model", "f1", "precision", "recall", "pr_auc"]])
"""
    ),
    md(
        """## Completion Checklist

- [x] Orchestration only (logic in `src/ml`)
- [x] `development_mode` controlled explicitly in configuration
- [x] Validation-only evaluation (test unused)
- [x] Six baselines trained and compared
- [x] Metrics table sorted by F1
- [x] ROC / PR / confusion figures via `src.ml.visualization`
- [x] Artefacts saved under `reports/baselines/`
- [x] Discussion based on validation metrics only

**Next:** Notebook 07 – Hyperparameter Tuning on the selected baseline family.
"""
    ),
]


def main() -> None:
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "pygments_lexer": "ipython3"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        nbformat.write(nb, handle)
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
