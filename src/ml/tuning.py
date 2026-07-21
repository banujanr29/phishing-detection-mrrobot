"""Hyperparameter tuning utilities for Notebook 07.

Purpose
    Provide a reproducible RandomizedSearchCV protocol for the selected
    model families after Notebook 06 baselines. This module owns search
    spaces, search execution, baseline-vs-tuned comparison, and champion
    selection. It does **not** touch the test set.

Research contract
    * Tune XGBoost (primary), LightGBM (alternate), Logistic Regression
      (interpretable linear reference).
    * Do **not** tune Decision Tree, MLP, or Random Forest.
    * Optimise CV F1 on the **training** split only.
    * Score each tuned candidate **once** on validation.
    * Expect limited metric gains under near-ceiling baseline performance.
    * Interpret results with source–label coupling in mind.

Scaling policy
    Logistic Regression search uses a ``StandardScaler`` + classifier
    ``Pipeline`` inside CV to avoid fold leakage. Final validation
    evaluation still goes through ``train_eval.run_model`` so the package
    scaling contract remains consistent for FastAPI bundles.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.ml.baselines import (
    create_lightgbm,
    create_logistic_regression,
    create_xgboost,
    requires_scaling,
)
from src.ml.constants import (
    BASELINES_REPORT_DIR,
    RANDOM_STATE,
    TUNING_CV_FOLDS,
    TUNING_N_ITER,
    TUNING_N_JOBS,
    TUNING_SCORING,
)
from src.ml.data import MlDatasetBundle
from src.ml.train_eval import ModelRunResult, run_model

logger = logging.getLogger(__name__)

TUNING_MODEL_ORDER: tuple[str, ...] = (
    "XGBoost",
    "LightGBM",
    "Logistic Regression",
)


class TuningError(RuntimeError):
    """Raised when hyperparameter search or selection fails."""


@dataclass
class TuningResult:
    """Artefact from one model's RandomizedSearchCV + validation refit.

    Attributes:
        model_name: Display name matching the baseline registry.
        best_params: Hyperparameters without pipeline prefixes.
        best_cv_f1: Best mean CV F1 from the search.
        search_time_seconds: Wall-clock RandomizedSearchCV duration.
        n_iter: Number of sampled parameter settings.
        cv_folds: Number of stratified CV folds.
        scoring: Sklearn scoring name used during search.
        run_result: ``ModelRunResult`` from validation-only ``run_model``.
        param_distributions: Search space used (for provenance).
    """

    model_name: str
    best_params: dict[str, Any]
    best_cv_f1: float
    search_time_seconds: float
    n_iter: int
    cv_folds: int
    scoring: str
    run_result: ModelRunResult
    param_distributions: dict[str, Any] = field(default_factory=dict)

    @property
    def validation_metrics(self) -> dict[str, Any]:
        """Return the validation ``EvaluationResult`` as a flat dict."""
        metrics = self.run_result.metrics.get("validation")
        if metrics is None:
            raise TuningError(
                f"TuningResult for '{self.model_name}' has no validation metrics."
            )
        return metrics.to_flat_dict(
            model_name=self.model_name,
            split_name="validation",
        )

    def to_summary_dict(self) -> dict[str, Any]:
        """JSON-serialisable summary (excludes large prediction arrays)."""
        val = self.run_result.metrics["validation"]
        return {
            "model_name": self.model_name,
            "best_params": dict(self.best_params),
            "best_cv_f1": float(self.best_cv_f1),
            "search_time_seconds": float(self.search_time_seconds),
            "n_iter": int(self.n_iter),
            "cv_folds": int(self.cv_folds),
            "scoring": self.scoring,
            "param_distributions": _json_safe_distributions(self.param_distributions),
            "validation": {
                "accuracy": float(val.accuracy),
                "precision": float(val.precision),
                "recall": float(val.recall),
                "f1": float(val.f1),
                "roc_auc": None if val.roc_auc is None else float(val.roc_auc),
                "pr_auc": None if val.pr_auc is None else float(val.pr_auc),
            },
            "training_time": float(self.run_result.training_time),
            "uses_scaling": self.run_result.uses_scaling,
            "n_train_samples": int(self.run_result.n_train_samples),
            "development_mode": self.run_result.development_mode,
            "random_state": self.run_result.random_state,
        }


def get_tuning_search_spaces() -> dict[str, dict[str, Sequence[Any]]]:
    """Return modest, dissertation-friendly search spaces.

    Spaces are intentionally compact: Notebook 07 establishes a reproducible
    protocol under near-ceiling baselines, not an exhaustive grid sweep.
    """
    return {
        "XGBoost": {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 4, 5, 6, 8],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
            "min_child_weight": [1, 3, 5],
            "reg_lambda": [0.5, 1.0, 1.5],
        },
        "LightGBM": {
            "n_estimators": [100, 200, 300],
            "num_leaves": [15, 31, 63],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
            "min_child_samples": [10, 20, 50],
            "reg_lambda": [0.0, 0.5, 1.0],
            "subsample_freq": [1],
        },
        "Logistic Regression": {
            "C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "solver": ["lbfgs"],
            "max_iter": [1000, 2000],
        },
    }


def get_tuning_base_estimators(
    *,
    random_state: int = RANDOM_STATE,
) -> dict[str, BaseEstimator]:
    """Instantiate unfitted estimators for the Notebook 07 tuning set."""
    models = {
        "XGBoost": create_xgboost(random_state=random_state),
        "LightGBM": create_lightgbm(random_state=random_state),
        "Logistic Regression": create_logistic_regression(random_state=random_state),
    }
    for name in TUNING_MODEL_ORDER:
        if name not in models:
            raise TuningError(f"Missing tuning estimator for '{name}'.")
    return {name: models[name] for name in TUNING_MODEL_ORDER}


def _prefix_params(distributions: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    return {f"{prefix}{key}": value for key, value in distributions.items()}


def _strip_param_prefix(
    params: Mapping[str, Any],
    prefix: str = "clf__",
) -> dict[str, Any]:
    stripped: dict[str, Any] = {}
    for key, value in params.items():
        if key.startswith(prefix):
            stripped[key[len(prefix) :]] = value
        else:
            stripped[key] = value
    return stripped


def _json_safe_distributions(distributions: Mapping[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in distributions.items():
        if isinstance(value, (list, tuple)):
            safe[key] = list(value)
        else:
            safe[key] = str(value)
    return safe


def _build_estimator_from_params(
    model_name: str,
    params: Mapping[str, Any],
    *,
    random_state: int = RANDOM_STATE,
) -> BaseEstimator:
    clean = dict(params)
    if model_name == "XGBoost":
        return create_xgboost(random_state=random_state, **clean)
    if model_name == "LightGBM":
        return create_lightgbm(random_state=random_state, **clean)
    if model_name == "Logistic Regression":
        return create_logistic_regression(random_state=random_state, **clean)
    raise TuningError(f"Unsupported tuning model '{model_name}'.")


def tune_model(
    model_name: str,
    dataset: MlDatasetBundle,
    *,
    param_distributions: Mapping[str, Sequence[Any]] | None = None,
    n_iter: int = TUNING_N_ITER,
    cv: int = TUNING_CV_FOLDS,
    scoring: str = TUNING_SCORING,
    random_state: int = RANDOM_STATE,
    n_jobs: int = TUNING_N_JOBS,
    threshold: float = 0.5,
) -> TuningResult:
    """Run RandomizedSearchCV on train, then validate once via ``run_model``.

    Args:
        model_name: One of ``TUNING_MODEL_ORDER``.
        dataset: Frozen ML bundle (test must remain unused).
        param_distributions: Optional override search space.
        n_iter: RandomizedSearchCV iterations.
        cv: Stratified CV folds on the training set.
        scoring: Sklearn scoring string (default ``f1``).
        random_state: Seed for CV splitter and search sampler.
        n_jobs: Parallel jobs for the search.
        threshold: Decision threshold for validation scoring.

    Returns:
        ``TuningResult`` with CV summary and validation ``ModelRunResult``.
    """
    if model_name not in TUNING_MODEL_ORDER:
        raise TuningError(
            f"Model '{model_name}' is not in the Notebook 07 tuning set "
            f"{list(TUNING_MODEL_ORDER)}."
        )

    spaces = get_tuning_search_spaces()
    distributions = dict(param_distributions or spaces[model_name])
    base = get_tuning_base_estimators(random_state=random_state)[model_name]
    X_train = dataset.X_train
    y_train = dataset.y_train

    cv_splitter = StratifiedKFold(
        n_splits=cv,
        shuffle=True,
        random_state=random_state,
    )

    use_scaling = requires_scaling(model_name)
    if use_scaling:
        estimator: BaseEstimator = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", clone(base)),
            ]
        )
        search_distributions = _prefix_params(distributions, "clf__")
    else:
        estimator = clone(base)
        search_distributions = distributions

    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=search_distributions,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv_splitter,
        random_state=random_state,
        n_jobs=n_jobs,
        refit=True,
        verbose=0,
    )

    logger.info(
        "Starting RandomizedSearchCV | model=%s | n_iter=%d | cv=%d | scoring=%s | "
        "train=%d | scaling_pipeline=%s",
        model_name,
        n_iter,
        cv,
        scoring,
        len(y_train),
        use_scaling,
    )
    start = time.perf_counter()
    search.fit(X_train, y_train)
    search_time = time.perf_counter() - start

    best_params = _strip_param_prefix(dict(search.best_params_))
    best_cv_f1 = float(search.best_score_)
    logger.info(
        "Search complete | model=%s | best_cv_f1=%.6f | search_time=%.2fs | params=%s",
        model_name,
        best_cv_f1,
        search_time,
        best_params,
    )

    # Final package-consistent refit + validation-only evaluation.
    tuned_estimator = _build_estimator_from_params(
        model_name,
        best_params,
        random_state=random_state,
    )
    run_result = run_model(
        model_name,
        tuned_estimator,
        dataset,
        threshold=threshold,
        evaluate_splits=("validation",),
    )

    return TuningResult(
        model_name=model_name,
        best_params=best_params,
        best_cv_f1=best_cv_f1,
        search_time_seconds=search_time,
        n_iter=n_iter,
        cv_folds=cv,
        scoring=scoring,
        run_result=run_result,
        param_distributions=distributions,
    )


def run_tuning_suite(
    dataset: MlDatasetBundle,
    *,
    model_names: Sequence[str] = TUNING_MODEL_ORDER,
    n_iter: int = TUNING_N_ITER,
    cv: int = TUNING_CV_FOLDS,
    scoring: str = TUNING_SCORING,
    random_state: int = RANDOM_STATE,
    n_jobs: int = TUNING_N_JOBS,
    threshold: float = 0.5,
) -> list[TuningResult]:
    """Tune each requested model and return results in registry order."""
    results: list[TuningResult] = []
    for name in model_names:
        results.append(
            tune_model(
                name,
                dataset,
                n_iter=n_iter,
                cv=cv,
                scoring=scoring,
                random_state=random_state,
                n_jobs=n_jobs,
                threshold=threshold,
            )
        )
    return results


def tuning_results_to_frame(results: Sequence[TuningResult]) -> pd.DataFrame:
    """Flatten tuning + validation metrics into a comparison-friendly table."""
    rows: list[dict[str, Any]] = []
    for result in results:
        val = result.run_result.metrics["validation"]
        rows.append(
            {
                "model": result.model_name,
                "best_cv_f1": result.best_cv_f1,
                "search_time": result.search_time_seconds,
                "n_iter": result.n_iter,
                "cv_folds": result.cv_folds,
                "accuracy": val.accuracy,
                "precision": val.precision,
                "recall": val.recall,
                "f1": val.f1,
                "roc_auc": val.roc_auc,
                "pr_auc": val.pr_auc,
                "training_time": result.run_result.training_time,
                "prediction_time": result.run_result.prediction_time.get("validation"),
                "uses_scaling": result.run_result.uses_scaling,
                "best_params": result.best_params,
            }
        )
    return pd.DataFrame(rows)


def load_baseline_validation_metrics(
    path: Path | None = None,
) -> pd.DataFrame:
    """Load frozen Notebook 06 validation metrics (do not retrain baselines)."""
    metrics_path = Path(path) if path is not None else BASELINES_REPORT_DIR / "metrics.csv"
    if not metrics_path.exists():
        raise TuningError(
            f"Frozen baseline metrics not found: {metrics_path}. "
            "Run Notebook 06 before Notebook 07."
        )
    frame = pd.read_csv(metrics_path)
    validation = frame.loc[frame["split"] == "validation"].copy()
    if validation.empty:
        raise TuningError(f"No validation rows in baseline metrics: {metrics_path}")
    return validation.reset_index(drop=True)


def build_baseline_vs_tuned_table(
    tuning_results: Sequence[TuningResult],
    *,
    baseline_metrics_path: Path | None = None,
) -> pd.DataFrame:
    """Compare tuned validation metrics against frozen NB06 baselines."""
    baseline = load_baseline_validation_metrics(baseline_metrics_path)
    baseline_indexed = baseline.set_index("model")

    rows: list[dict[str, Any]] = []
    for result in tuning_results:
        name = result.model_name
        if name not in baseline_indexed.index:
            raise TuningError(
                f"Baseline metrics missing model '{name}'. "
                "Cannot build baseline-vs-tuned comparison."
            )
        base_row = baseline_indexed.loc[name]
        val = result.run_result.metrics["validation"]
        base_f1 = float(base_row["f1"])
        base_pr = float(base_row["pr_auc"])
        tuned_f1 = float(val.f1)
        tuned_pr = float(val.pr_auc) if val.pr_auc is not None else float("nan")
        rows.append(
            {
                "model": name,
                "baseline_f1": base_f1,
                "tuned_f1": tuned_f1,
                "f1_improvement": tuned_f1 - base_f1,
                "baseline_pr_auc": base_pr,
                "tuned_pr_auc": tuned_pr,
                "pr_auc_improvement": tuned_pr - base_pr,
                "baseline_training_time": float(base_row["training_time"]),
                "tuned_training_time": float(result.run_result.training_time),
                "search_time": float(result.search_time_seconds),
                "best_cv_f1": float(result.best_cv_f1),
            }
        )
    return pd.DataFrame(rows)


def select_champion(
    results: Sequence[TuningResult],
) -> TuningResult:
    """Select deployment champion by F1 → PR-AUC → efficiency → simplicity.

    Priority:
        1. Validation F1 (descending)
        2. Validation PR-AUC (descending)
        3. Final training time (ascending)
        4. Model simplicity rank (Logistic Regression < LightGBM < XGBoost)
           used only as a final tie-breaker so linear models win exact ties.
    """
    if not results:
        raise TuningError("Cannot select a champion from an empty tuning result list.")

    simplicity_rank = {
        "XGBoost": 0,  # primary deployment candidate on exact ties
        "LightGBM": 1,
        "Logistic Regression": 2,
    }

    def sort_key(result: TuningResult) -> tuple[float, float, float, int]:
        val = result.run_result.metrics["validation"]
        f1 = float(val.f1)
        pr = float(val.pr_auc) if val.pr_auc is not None else float("-inf")
        train_time = float(result.run_result.training_time)
        deployment_pref = simplicity_rank.get(result.model_name, 99)
        # Negate f1/pr for descending via ascending tuple sort.
        return (-f1, -pr, train_time, deployment_pref)

    ranked = sorted(results, key=sort_key)
    champion = ranked[0]
    logger.info(
        "Selected champion '%s' | val_f1=%.6f | val_pr_auc=%s | train_time=%.3fs",
        champion.model_name,
        champion.run_result.metrics["validation"].f1,
        champion.run_result.metrics["validation"].pr_auc,
        champion.run_result.training_time,
    )
    return champion


def justify_champion_selection(
    champion: TuningResult,
    results: Sequence[TuningResult],
) -> str:
    """Return a short research-facing justification paragraph."""
    comparison = []
    for result in results:
        val = result.run_result.metrics["validation"]
        comparison.append(
            f"{result.model_name} (F1={val.f1:.6f}, PR-AUC="
            f"{val.pr_auc if val.pr_auc is not None else float('nan'):.6f}, "
            f"train={result.run_result.training_time:.2f}s)"
        )
    val = champion.run_result.metrics["validation"]
    return (
        f"Selected **{champion.model_name}** as the Notebook 07 deployment champion "
        f"using validation F1 → PR-AUC → training-time → deployment preference. "
        f"Champion validation F1={val.f1:.6f}, PR-AUC="
        f"{val.pr_auc if val.pr_auc is not None else float('nan'):.6f}, "
        f"refit training time={champion.run_result.training_time:.2f}s, "
        f"search time={champion.search_time_seconds:.2f}s. "
        f"Candidates considered: {'; '.join(comparison)}. "
        "Because Notebook 06 baselines already sat near ceiling, selection emphasises "
        "a reproducible protocol and deployment suitability rather than large metric gains."
    )


__all__ = [
    "TUNING_MODEL_ORDER",
    "TuningError",
    "TuningResult",
    "build_baseline_vs_tuned_table",
    "get_tuning_base_estimators",
    "get_tuning_search_spaces",
    "justify_champion_selection",
    "load_baseline_validation_metrics",
    "run_tuning_suite",
    "select_champion",
    "tune_model",
    "tuning_results_to_frame",
]
