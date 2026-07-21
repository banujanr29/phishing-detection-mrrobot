"""Baseline model factories for Notebook 06 comparative experiments.

Purpose
    Construct **unfitted** sklearn-compatible classifiers used as fair
    baselines before hyperparameter tuning (Notebook 07). This module
    never fits models, never evaluates them, and never scales features.

Supported models
    1. Logistic Regression — linear probabilistic baseline
    2. Decision Tree — non-linear, interpretable axis-aligned splits
    3. Random Forest — bagged trees; strong tabular default
    4. XGBoost — gradient-boosted trees (high capacity)
    5. LightGBM — histogram gradient boosting (fast, scalable)
    6. Multi-layer Perceptron (MLP) — non-linear neural baseline

Why these six algorithms were selected
    They span the main inductive biases relevant to URL lexical features:
    linear models, single trees, bagging, boosting, and a shallow neural
    net. Comparing them under identical data and metrics supports an
    evidence-based model family choice for later tuning and deployment.

Why scaling is handled outside this module
    Only Logistic Regression and MLP are scale-sensitive. Scaling must be
    fit on training data alone inside ``train_eval`` (via a fitted
    ``StandardScaler`` stored on ``ModelRunResult.scaler``, not inside this
    module) to avoid leakage. Keeping constructors free of scalers
    preserves a single responsibility: return plain model instances that
    Notebook 07 can also re-parameterise during search.

Notebook 07 compatibility
    Factory functions accept explicit keyword overrides so tuning code can
    call the same constructors with searched hyperparameters without
    duplicating class wiring.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from src.ml.constants import RANDOM_STATE

logger = logging.getLogger(__name__)

EstimatorFactory = Callable[..., BaseEstimator]


class BaselineDependencyError(ImportError):
    """Raised when an optional baseline dependency is unavailable."""


@dataclass(frozen=True)
class BaselineSpec:
    """Registry entry describing how to construct a baseline model.

    Attributes:
        name: Stable machine-readable key (filenames, JSON).
        display_name: Human-readable registry / plot label.
        factory: Callable that returns a fresh unfitted estimator.
        requires_scaling: Hint for training pipelines (not applied here).
        family: Coarse algorithm family for documentation and grouping.
    """

    name: str
    display_name: str
    factory: EstimatorFactory
    requires_scaling: bool
    family: str

    def create(self, **overrides: Any) -> BaseEstimator:
        """Instantiate a fresh unfitted estimator.

        Args:
            **overrides: Optional hyperparameter overrides for Notebook 07.

        Returns:
            Unfitted estimator instance.
        """
        estimator = self.factory(**overrides) if overrides else self.factory()
        logger.debug(
            "Created baseline '%s' (%s)",
            self.display_name,
            type(estimator).__name__,
        )
        return estimator


def create_logistic_regression(
    *,
    random_state: int = RANDOM_STATE,
    solver: str = "lbfgs",
    max_iter: int = 1000,
    **kwargs: Any,
) -> LogisticRegression:
    """Return an unfitted Logistic Regression classifier.

    Args:
        random_state: Reproducibility seed.
        solver: Optimisation algorithm.
        max_iter: Maximum solver iterations.
        **kwargs: Additional ``LogisticRegression`` parameters (tuning).

    Returns:
        Unfitted ``LogisticRegression`` instance.
    """
    return LogisticRegression(
        solver=solver,
        max_iter=max_iter,
        random_state=random_state,
        **kwargs,
    )


def create_decision_tree(
    *,
    random_state: int = RANDOM_STATE,
    **kwargs: Any,
) -> DecisionTreeClassifier:
    """Return an unfitted Decision Tree classifier.

    Args:
        random_state: Reproducibility seed.
        **kwargs: Additional ``DecisionTreeClassifier`` parameters (tuning).

    Returns:
        Unfitted ``DecisionTreeClassifier`` instance.
    """
    return DecisionTreeClassifier(random_state=random_state, **kwargs)


def create_random_forest(
    *,
    random_state: int = RANDOM_STATE,
    n_estimators: int = 100,
    n_jobs: int = -1,
    **kwargs: Any,
) -> RandomForestClassifier:
    """Return an unfitted Random Forest classifier.

    Args:
        random_state: Reproducibility seed.
        n_estimators: Number of trees.
        n_jobs: Parallel jobs (``-1`` uses all processors).
        **kwargs: Additional ``RandomForestClassifier`` parameters (tuning).

    Returns:
        Unfitted ``RandomForestClassifier`` instance.
    """
    return RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs,
        **kwargs,
    )


def create_xgboost(
    *,
    random_state: int = RANDOM_STATE,
    eval_metric: str = "logloss",
    n_estimators: int = 100,
    verbosity: int = 0,
    **kwargs: Any,
) -> BaseEstimator:
    """Return an unfitted XGBoost classifier.

    Args:
        random_state: Reproducibility seed.
        eval_metric: Training evaluation metric.
        n_estimators: Number of boosting rounds.
        verbosity: XGBoost log level (``0`` = silent).
        **kwargs: Additional ``XGBClassifier`` parameters (tuning).

    Returns:
        Unfitted ``XGBClassifier`` instance.

    Raises:
        BaselineDependencyError: If the ``xgboost`` package is not installed.
    """
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise BaselineDependencyError(
            "Missing dependency for the XGBoost baseline: package 'xgboost' "
            "is not installed. Install it with: pip install xgboost"
        ) from exc

    params: dict[str, Any] = {
        "random_state": random_state,
        "eval_metric": eval_metric,
        "n_estimators": n_estimators,
        "verbosity": verbosity,
    }
    # Older XGBoost versions required this flag; omit when unsupported.
    if "use_label_encoder" in inspect.signature(XGBClassifier.__init__).parameters:
        params["use_label_encoder"] = False

    params.update(kwargs)
    return XGBClassifier(**params)


def create_lightgbm(
    *,
    random_state: int = RANDOM_STATE,
    verbosity: int = -1,
    n_estimators: int = 100,
    **kwargs: Any,
) -> BaseEstimator:
    """Return an unfitted LightGBM classifier.

    Args:
        random_state: Reproducibility seed.
        verbosity: LightGBM log level (``-1`` = silent).
        n_estimators: Number of boosting rounds.
        **kwargs: Additional ``LGBMClassifier`` parameters (tuning).

    Returns:
        Unfitted ``LGBMClassifier`` instance.

    Raises:
        BaselineDependencyError: If the ``lightgbm`` package is not installed.
    """
    try:
        from lightgbm import LGBMClassifier
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise BaselineDependencyError(
            "Missing dependency for the LightGBM baseline: package 'lightgbm' "
            "is not installed. Install it with: pip install lightgbm"
        ) from exc

    return LGBMClassifier(
        random_state=random_state,
        verbosity=verbosity,
        n_estimators=n_estimators,
        **kwargs,
    )


def create_mlp(
    *,
    random_state: int = RANDOM_STATE,
    hidden_layer_sizes: tuple[int, ...] = (100,),
    max_iter: int = 300,
    **kwargs: Any,
) -> MLPClassifier:
    """Return an unfitted Multi-layer Perceptron classifier.

    Args:
        random_state: Reproducibility seed.
        hidden_layer_sizes: Hidden layer architecture.
        max_iter: Maximum training iterations.
        **kwargs: Additional ``MLPClassifier`` parameters (tuning).

    Returns:
        Unfitted ``MLPClassifier`` instance.
    """
    return MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        max_iter=max_iter,
        random_state=random_state,
        **kwargs,
    )


def get_baseline_specs(*, random_state: int = RANDOM_STATE) -> tuple[BaselineSpec, ...]:
    """Return the ordered baseline specification registry.

    Each spec holds a factory (not a fitted model). Use
    ``get_baseline_models`` when concrete instances are required.

    Args:
        random_state: Seed forwarded to every factory default.

    Returns:
        Immutable sequence of ``BaselineSpec`` entries.
    """

    def _bind(factory: EstimatorFactory) -> EstimatorFactory:
        def _factory(**overrides: Any) -> BaseEstimator:
            if "random_state" not in overrides:
                overrides = {**overrides, "random_state": random_state}
            return factory(**overrides)

        return _factory

    specs = (
        BaselineSpec(
            name="logistic_regression",
            display_name="Logistic Regression",
            factory=_bind(create_logistic_regression),
            requires_scaling=True,
            family="linear",
        ),
        BaselineSpec(
            name="decision_tree",
            display_name="Decision Tree",
            factory=_bind(create_decision_tree),
            requires_scaling=False,
            family="tree",
        ),
        BaselineSpec(
            name="random_forest",
            display_name="Random Forest",
            factory=_bind(create_random_forest),
            requires_scaling=False,
            family="ensemble",
        ),
        BaselineSpec(
            name="xgboost",
            display_name="XGBoost",
            factory=_bind(create_xgboost),
            requires_scaling=False,
            family="boosting",
        ),
        BaselineSpec(
            name="lightgbm",
            display_name="LightGBM",
            factory=_bind(create_lightgbm),
            requires_scaling=False,
            family="boosting",
        ),
        BaselineSpec(
            name="mlp",
            display_name="MLP",
            factory=_bind(create_mlp),
            requires_scaling=True,
            family="neural",
        ),
    )
    logger.debug("Baseline spec registry ready (%d models).", len(specs))
    return specs


def get_baseline_models(*, random_state: int = RANDOM_STATE) -> dict[str, BaseEstimator]:
    """Create a fresh registry of unfitted baseline model instances.

    Example::

        models = get_baseline_models()
        lr = models["Logistic Regression"]

    Args:
        random_state: Seed applied to every model constructor.

    Returns:
        Mapping of display name → unfitted estimator.

    Raises:
        BaselineDependencyError: If XGBoost or LightGBM cannot be imported.
    """
    models = {
        spec.display_name: spec.create()
        for spec in get_baseline_specs(random_state=random_state)
    }
    logger.info(
        "Created %d unfitted baseline models: %s",
        len(models),
        list(models.keys()),
    )
    return models


def get_baseline_spec_map(
    *,
    random_state: int = RANDOM_STATE,
) -> dict[str, BaselineSpec]:
    """Return baseline specs keyed by machine-readable ``name``."""
    return {spec.name: spec for spec in get_baseline_specs(random_state=random_state)}


def get_models_requiring_scaling(
    *,
    random_state: int = RANDOM_STATE,
) -> frozenset[str]:
    """Return display names of baselines that need feature scaling at train time."""
    return frozenset(
        spec.display_name
        for spec in get_baseline_specs(random_state=random_state)
        if spec.requires_scaling
    )


def list_baseline_names(*, random_state: int = RANDOM_STATE) -> list[str]:
    """Return ordered machine-readable baseline names."""
    return [spec.name for spec in get_baseline_specs(random_state=random_state)]


def list_baseline_display_names(*, random_state: int = RANDOM_STATE) -> list[str]:
    """Return ordered human-readable baseline display names."""
    return [spec.display_name for spec in get_baseline_specs(random_state=random_state)]


def requires_scaling(model_name: str, *, random_state: int = RANDOM_STATE) -> bool:
    """Return whether a baseline (by display or machine name) needs scaling.

    Args:
        model_name: Display name (e.g. ``\"Logistic Regression\"``) or
            machine name (e.g. ``\"logistic_regression\"``).
        random_state: Seed used only to build the registry lookup.

    Returns:
        ``True`` if training should wrap the model with a scaler.

    Raises:
        KeyError: If ``model_name`` is not in the registry.
    """
    for spec in get_baseline_specs(random_state=random_state):
        if model_name in {spec.name, spec.display_name}:
            return spec.requires_scaling
    known = [
        f"{spec.display_name} ({spec.name})"
        for spec in get_baseline_specs(random_state=random_state)
    ]
    raise KeyError(f"Unknown baseline '{model_name}'. Known: {known}")


def describe_baseline_registry(
    *,
    random_state: int = RANDOM_STATE,
) -> list[Mapping[str, Any]]:
    """Return a JSON-serialisable description of the baseline registry."""
    return [
        {
            "name": spec.name,
            "display_name": spec.display_name,
            "requires_scaling": spec.requires_scaling,
            "family": spec.family,
        }
        for spec in get_baseline_specs(random_state=random_state)
    ]
