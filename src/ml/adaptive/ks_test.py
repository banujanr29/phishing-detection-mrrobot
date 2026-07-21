"""Kolmogorov–Smirnov two-sample tests for numeric tabular data.

This module is intentionally domain-agnostic. It compares reference and
current numeric distributions and does not depend on phishing-specific
schemas, adaptive pipeline state, or model artefacts.
"""

from __future__ import annotations

from typing import Sequence, TypedDict

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.ml.adaptive.config import KS_ALPHA


class FeatureKSResult(TypedDict):
    """KS test outcome for a single numeric feature."""

    ks_statistic: float
    p_value: float
    significant: bool


class DatasetKSSummary(TypedDict):
    """Aggregate KS results across one or more numeric features."""

    feature_results: dict[str, FeatureKSResult]
    significant_features: list[str]
    average_ks: float
    max_ks: float


class KSTestCalculator:
    """Compute two-sample Kolmogorov–Smirnov tests for numeric features.

    Significance is declared when ``p_value < alpha``, using the configured
    research alpha (default ``KS_ALPHA = 0.05``).
    """

    def __init__(self, *, alpha: float = KS_ALPHA) -> None:
        """Initialise KS testing parameters.

        Args:
            alpha: Significance level used to flag distributional change.
        """
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1); received {alpha}.")
        self.alpha = float(alpha)

    def calculate_feature_ks(
        self,
        reference: np.ndarray | Sequence[float],
        current: np.ndarray | Sequence[float],
    ) -> FeatureKSResult:
        """Run a two-sample KS test for one numeric feature.

        Args:
            reference: Reference (baseline) distribution samples.
            current: Current distribution samples.

        Returns:
            Mapping with ``ks_statistic``, ``p_value``, and ``significant``.

        Raises:
            ValueError: If either array has fewer than two finite values after
                NaN / non-finite removal.
        """
        ref = self._to_finite_1d(reference, name="reference")
        cur = self._to_finite_1d(current, name="current")
        if ref.size < 2 or cur.size < 2:
            raise ValueError(
                "KS test requires at least two finite values in both "
                f"reference (n={ref.size}) and current (n={cur.size})."
            )

        result = ks_2samp(ref, cur, alternative="two-sided", method="auto")
        statistic = float(result.statistic)
        p_value = float(result.pvalue)
        return {
            "ks_statistic": statistic,
            "p_value": p_value,
            "significant": bool(p_value < self.alpha),
        }

    def calculate_dataset_ks(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        feature_names: Sequence[str],
    ) -> DatasetKSSummary:
        """Run KS tests for each requested feature and aggregate results.

        Args:
            reference_df: Reference frame containing the requested features.
            current_df: Current frame containing the requested features.
            feature_names: Feature columns to score.

        Returns:
            Summary with per-feature results, significant feature names,
            mean KS statistic, and maximum KS statistic.

        Raises:
            KeyError: If a requested feature is missing from either frame.
            ValueError: If ``feature_names`` is empty.
        """
        names = list(feature_names)
        if not names:
            raise ValueError("feature_names must contain at least one feature.")

        missing_ref = [name for name in names if name not in reference_df.columns]
        missing_cur = [name for name in names if name not in current_df.columns]
        if missing_ref or missing_cur:
            raise KeyError(
                "Missing feature columns | "
                f"reference={missing_ref} | current={missing_cur}"
            )

        feature_results: dict[str, FeatureKSResult] = {}
        for name in names:
            feature_results[name] = self.calculate_feature_ks(
                reference=reference_df[name].to_numpy(dtype=float),
                current=current_df[name].to_numpy(dtype=float),
            )

        statistics = np.asarray(
            [result["ks_statistic"] for result in feature_results.values()],
            dtype=float,
        )
        significant_features = [
            name
            for name, result in feature_results.items()
            if result["significant"]
        ]
        return {
            "feature_results": feature_results,
            "significant_features": significant_features,
            "average_ks": float(np.mean(statistics)),
            "max_ks": float(np.max(statistics)),
        }

    @staticmethod
    def _to_finite_1d(
        values: np.ndarray | Sequence[float],
        *,
        name: str,
    ) -> np.ndarray:
        """Convert input to a 1-D float array and drop non-finite values."""
        arr = np.asarray(values, dtype=float).reshape(-1)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            raise ValueError(
                f"{name} must contain at least one finite numeric value."
            )
        return finite


__all__ = [
    "DatasetKSSummary",
    "FeatureKSResult",
    "KSTestCalculator",
]
