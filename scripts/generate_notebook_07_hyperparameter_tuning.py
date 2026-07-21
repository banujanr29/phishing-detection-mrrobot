"""Generate notebooks/urls/07_hyperparameter_tuning.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "urls" / "07_hyperparameter_tuning.ipynb"


def md(text: str):
    return new_markdown_cell(text)


def code(text: str):
    return new_code_cell(text)


cells = [
    md(
        """# Hyperparameter Tuning and Model Selection (URL Modality)

This notebook constitutes **Notebook 07 – Hyperparameter Tuning** for the *Adaptive Phishing Detection Framework*.

It establishes a **reproducible RandomizedSearchCV protocol** for the strongest Notebook 06 candidates and selects a deployment champion on **validation only**. All search, comparison, and persistence logic lives in `src/ml`. This notebook **orchestrates** those modules.

## Pipeline position

| Stage | Notebook | Status |
|-------|----------|--------|
| Baseline Model Comparison | `06_baseline_model_comparison.ipynb` | Frozen |
| **Hyperparameter Tuning** | **`07_hyperparameter_tuning.ipynb`** | **Current** |
| Final Evaluation & Explainability | `08` | Pending |

## Objectives

1. Tune **XGBoost** (primary), **LightGBM** (alternate), and **Logistic Regression** (interpretable reference).
2. Search on the **training** set with stratified 3-fold RandomizedSearchCV (`scoring=f1`).
3. Evaluate each tuned model **once** on validation (never on test).
4. Compare against frozen Notebook 06 baselines (`reports/baselines/metrics.csv`).
5. Select a champion via F1 → PR-AUC → efficiency → deployment preference.
6. Persist the champion with `save_model_bundle`.

## Explicitly out of scope

- Decision Tree / MLP / Random Forest tuning
- SMOTE / resampling / class weighting as a mainline fix
- Test-set evaluation or selection (Notebook 08)
- SHAP / explainability (Notebook 08)
- Adaptive learning (Notebook 09)
- Feature engineering or split regeneration
"""
    ),
    md(
        """## Research Metadata

| Field | Value |
|-------|-------|
| Project | Adaptive Phishing Detection Framework |
| Notebook | `07_hyperparameter_tuning.ipynb` |
| Version | `1.0.0` |
| Train / Validation | `datasets/ml/train.csv`, `validation.csv` |
| Test | **Not used** (reserved for Notebook 08) |
| Random state | `42` |
| Development mode | `False` (full training set) |
| Search | RandomizedSearchCV, `cv=3`, `n_iter=25`, `scoring=f1` |
| Upstream | `06_baseline_model_comparison.ipynb` |
| Downstream | Notebook 08 final evaluation |

**Standing limitation:** source–label coupling (Tranco↔legitimate, PhishTank↔phishing) can inflate lexical separability. Near-ceiling metrics must not be oversold as open-web phishing robustness.
"""
    ),
    md("## 1. Introduction"),
    md(
        """Notebook 06 showed that default XGBoost, LightGBM, and Random Forest already reach near-ceiling validation F1 (≈ 0.9999). Therefore Notebook 07 does **not** chase vanity metric inflation.

The scientific goal is a **robust, reproducible selection protocol**: modest RandomizedSearchCV on train, one validation score per candidate, frozen baseline comparison, and a deployable `ModelBundle`.

Adaptive learning (later notebooks) addresses distribution shift by incorporating verified samples over time rather than assuming the initial training distribution is complete."""
    ),
    md("## 2. Load Prepared Datasets"),
    code(
        """from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
from IPython.display import Markdown, display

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

from src.ml.constants import (
    BASELINES_REPORT_DIR,
    DEVELOPMENT_MODE,
    MODEL_FEATURE_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    TUNED_MODEL_DIR,
    TUNING_CV_FOLDS,
    TUNING_N_ITER,
    TUNING_N_JOBS,
    TUNING_REPORT_DIR,
    TUNING_SCORING,
)
from src.ml.data import load_ml_datasets
from src.ml.io import save_model_bundle, save_tuning_experiment, slugify_model_name
from src.ml.tuning import (
    TUNING_MODEL_ORDER,
    build_baseline_vs_tuned_table,
    get_tuning_search_spaces,
    justify_champion_selection,
    run_tuning_suite,
    select_champion,
    tuning_results_to_frame,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("notebook07")

print(f"PROJECT_ROOT = {PROJECT_ROOT}")
print(f"RANDOM_STATE = {RANDOM_STATE}")
print(f"Default DEVELOPMENT_MODE constant = {DEVELOPMENT_MODE}")
"""
    ),
    code(
        """# ---------------------------------------------------------------------------
# Notebook 07 configuration (explicit, reproducible)
# ---------------------------------------------------------------------------

NOTEBOOK_NAME = "07_hyperparameter_tuning.ipynb"
NOTEBOOK_VERSION = "1.0.0"

# Production tuning uses the FULL training set.
USE_DEVELOPMENT_MODE = False
DEVELOPMENT_SAMPLE_SIZE = 100_000  # used only if USE_DEVELOPMENT_MODE is True

# RandomizedSearchCV protocol
N_ITER = TUNING_N_ITER          # 25
CV_FOLDS = TUNING_CV_FOLDS      # 3
SCORING = TUNING_SCORING        # f1
N_JOBS = TUNING_N_JOBS          # -1
DECISION_THRESHOLD = 0.5

MODELS_TO_TUNE = list(TUNING_MODEL_ORDER)  # XGBoost, LightGBM, Logistic Regression
BASELINE_METRICS_PATH = BASELINES_REPORT_DIR / "metrics.csv"
REPORT_ROOT = TUNING_REPORT_DIR

if USE_DEVELOPMENT_MODE:
    logger.warning(
        "USE_DEVELOPMENT_MODE=True: tuning on a train subsample. "
        "Do not treat champion selection as final production evidence."
    )
else:
    logger.info("USE_DEVELOPMENT_MODE=False: full training set will be used.")

logger.info(
    "Search protocol | models=%s | n_iter=%d | cv=%d | scoring=%s | n_jobs=%s",
    MODELS_TO_TUNE,
    N_ITER,
    CV_FOLDS,
    SCORING,
    N_JOBS,
)
logger.info("Test set is intentionally unused in Notebook 07.")
"""
    ),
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

summary = pd.DataFrame(
    [
        {
            "split": "train (used for search)",
            "n_rows": len(dataset.y_train),
            "phishing_rate_%": round(float(dataset.y_train.mean() * 100), 3),
        },
        {
            "split": "validation (used once after tuning)",
            "n_rows": len(dataset.y_validation),
            "phishing_rate_%": round(float(dataset.y_validation.mean() * 100), 3),
        },
        {
            "split": "test (not used in NB07)",
            "n_rows": len(dataset.y_test),
            "phishing_rate_%": round(float(dataset.y_test.mean() * 100), 3),
        },
    ]
)
display(summary)

logger.info(
    "Loaded ML bundle | train=%d | validation=%d | features=%d | dev=%s",
    len(dataset.y_train),
    len(dataset.y_validation),
    dataset.n_features,
    dataset.development_mode,
)
"""
    ),
    md("## 3. Import Models and Utilities"),
    md(
        """Reusable APIs are imported from `src.ml` in the configuration cell:

- `run_tuning_suite` / `select_champion` / comparison helpers → `src.ml.tuning`
- `save_tuning_experiment` / `save_model_bundle` → `src.ml.io`
- `load_ml_datasets` → `src.ml.data`

No estimator construction or search loops are implemented in this notebook."""
    ),
    md("## 4. Define Hyperparameter Search Spaces"),
    code(
        """search_spaces = get_tuning_search_spaces()

print("Notebook 07 tuning candidates and search spaces:")
for name in MODELS_TO_TUNE:
    print(f"\\n=== {name} ===")
    for param, values in search_spaces[name].items():
        print(f"  - {param}: {list(values)}")
"""
    ),
    md(
        """## 5. Hyperparameter Optimization

`run_tuning_suite` runs RandomizedSearchCV on **train only** (`cv=3`, `scoring=f1`, `n_iter=25`).

- Logistic Regression uses a `StandardScaler` + classifier `Pipeline` inside CV (no fold leakage).
- XGBoost / LightGBM search on raw Catalog v2 features.
- After search, each model is refit and scored **once** on validation via `run_model`."""
    ),
    code(
        """tuning_results = run_tuning_suite(
    dataset,
    model_names=MODELS_TO_TUNE,
    n_iter=N_ITER,
    cv=CV_FOLDS,
    scoring=SCORING,
    random_state=RANDOM_STATE,
    n_jobs=N_JOBS,
    threshold=DECISION_THRESHOLD,
)

assert len(tuning_results) == len(MODELS_TO_TUNE)
for result in tuning_results:
    assert list(result.run_result.metrics.keys()) == ["validation"], result.model_name
    assert "test" not in result.run_result.metrics
    assert result.run_result.development_mode == dataset.development_mode

logger.info("Completed tuning suite for %d models (validation only).", len(tuning_results))
"""
    ),
    md("## 6. Best Hyperparameters"),
    code(
        """for result in tuning_results:
    print(f"=== {result.model_name} ===")
    print(f"Best CV F1 ({SCORING}, {CV_FOLDS}-fold): {result.best_cv_f1:.6f}")
    print(f"Search runtime: {result.search_time_seconds:.2f}s")
    print(f"Best hyperparameters:")
    for key, value in sorted(result.best_params.items()):
        print(f"  - {key}: {value}")
    print()
"""
    ),
    md("## 7. Validation Performance"),
    code(
        """tuned_frame = tuning_results_to_frame(tuning_results)
validation_view = (
    tuned_frame.loc[
        :,
        [
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
            "best_cv_f1",
            "search_time",
            "training_time",
        ],
    ]
    .sort_values(
        ["f1", "pr_auc", "training_time"],
        ascending=[False, False, True],
        kind="mergesort",
    )
    .reset_index(drop=True)
)
validation_view.index = validation_view.index + 1
validation_view.index.name = "rank"

display(
    validation_view.style.format(
        {
            "accuracy": "{:.6f}",
            "precision": "{:.6f}",
            "recall": "{:.6f}",
            "f1": "{:.6f}",
            "roc_auc": "{:.6f}",
            "pr_auc": "{:.6f}",
            "best_cv_f1": "{:.6f}",
            "search_time": "{:.2f}",
            "training_time": "{:.3f}",
        }
    )
)
"""
    ),
    md(
        """## 8. Baseline vs Tuned Comparison

Frozen Notebook 06 metrics are loaded from `reports/baselines/metrics.csv`. Baselines are **not** retrained."""
    ),
    code(
        """comparison = build_baseline_vs_tuned_table(
    tuning_results,
    baseline_metrics_path=BASELINE_METRICS_PATH,
)

display(
    comparison.style.format(
        {
            "baseline_f1": "{:.6f}",
            "tuned_f1": "{:.6f}",
            "f1_improvement": "{:+.6f}",
            "baseline_pr_auc": "{:.6f}",
            "tuned_pr_auc": "{:.6f}",
            "pr_auc_improvement": "{:+.6f}",
            "baseline_training_time": "{:.3f}",
            "tuned_training_time": "{:.3f}",
            "search_time": "{:.2f}",
            "best_cv_f1": "{:.6f}",
        }
    )
)

print(
    "Note: tiny or zero improvements are expected under near-ceiling Notebook 06 baselines."
)
"""
    ),
    md("## 9. Final Model Selection"),
    code(
        """champion = select_champion(tuning_results)
justification = justify_champion_selection(champion, tuning_results)

display(Markdown(justification))

print("Champion best hyperparameters:")
for key, value in sorted(champion.best_params.items()):
    print(f"  - {key}: {value}")
"""
    ),
    md("## 10. Save Model Bundle"),
    code(
        """manifest = save_tuning_experiment(
    tuning_results,
    comparison_table=comparison,
    champion_name=champion.model_name,
    root=REPORT_ROOT,
)

bundle_dir = TUNED_MODEL_DIR / slugify_model_name(champion.model_name)
bundle_path = bundle_dir / "model_bundle.joblib"

saved_bundle = save_model_bundle(
    champion.run_result,
    path=bundle_path,
    extra_metadata={
        "notebook": NOTEBOOK_NAME,
        "notebook_version": NOTEBOOK_VERSION,
        "role": "notebook07_champion",
        "best_params": champion.best_params,
        "best_cv_f1": champion.best_cv_f1,
        "search_time_seconds": champion.search_time_seconds,
        "selection_protocol": ["validation_f1", "validation_pr_auc", "training_time", "deployment_preference"],
        "test_used": False,
    },
)

print("Saved tuning artefacts:")
for key, value in manifest.items():
    print(f"  - {key}: {value}")
print(f"Saved champion bundle: {saved_bundle}")
logger.info("Notebook 07 artefact export complete.")
"""
    ),
    md("## 11. Discussion"),
    code(
        """val = champion.run_result.metrics["validation"]
discussion = f'''
### Notebook 07 research discussion

**Champion:** {champion.model_name}  
- Validation F1 = {val.f1:.6f}
- Validation PR-AUC = {val.pr_auc:.6f}
- Validation ROC-AUC = {val.roc_auc:.6f}
- Best CV F1 = {champion.best_cv_f1:.6f}
- Search time = {champion.search_time_seconds:.2f}s
- Refit training time = {champion.run_result.training_time:.3f}s

**Limited improvement expectation**  
Notebook 06 defaults already reached near-ceiling validation performance. Hyperparameter tuning is therefore expected to produce **limited** F1 / PR-AUC gains. Small deltas should be interpreted as protocol confirmation, not state-of-the-art breakthroughs.

**Purpose of this notebook**  
The goal is a robust and reproducible model-selection process under frozen Catalog v2 features: documented search spaces, stratified CV on train, one validation score per candidate, and a persistable deployment bundle.

**Source–label coupling**  
Results must be interpreted with the known construction bias: Tranco↔legitimate and PhishTank↔phishing. Models never receive `source` as an input, but lexical/domain/keyword features can still separate corpus styles that co-occur with label. Near-perfect tuned scores do **not** by themselves prove open-web phishing robustness.

**Adaptive learning forward path**  
Later notebooks address this limitation through continuous incorporation of verified samples rather than relying solely on the initial training distribution. Notebook 08 remains the only place for frozen test evaluation and explainability.
'''
display(Markdown(discussion))
"""
    ),
    md(
        """## 12. Summary

| Item | Outcome |
|------|---------|
| Models tuned | XGBoost, LightGBM, Logistic Regression |
| Search | RandomizedSearchCV (`cv=3`, `n_iter=25`, `scoring=f1`) |
| Hold-out for selection | Validation only |
| Test set | Unused |
| Baseline comparison | Frozen `reports/baselines/metrics.csv` |
| Champion bundle | `models/tuned/<Model>/model_bundle.joblib` |
| Tuning reports | `reports/tuning/` |

### Completion checklist

- [x] Orchestration only (logic in `src/ml`)
- [x] No FE / SMOTE / split changes
- [x] Test unused
- [x] PR-AUC reported
- [x] Frozen baseline comparison
- [x] ModelBundle persisted
- [x] Source–label coupling discussed

**Next:** Notebook 08 – Final Evaluation & Explainability on the frozen test set.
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
