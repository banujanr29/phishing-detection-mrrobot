"""Population Stability Index (PSI) utilities for numeric tabular data.

This module is intentionally domain-agnostic. It compares reference and
current numeric distributions and does not depend on phishing-specific
schemas, adaptive pipeline state, or model artefacts.
"""

from __future__ import annotations

from typing import Literal, Sequence, TypedDict

import numpy as np
import pandas as pd

from src.ml.adaptive.config import PSI_MODERATE_THRESHOLD, PSI_THRESHOLD

PSILevel = Literal["NO_DRIFT", "MODERATE", "SIGNIFICANT"]

_EPS: float = 1e-10


class DatasetPSISummary(TypedDict):
    """Aggregate PSI results across one or more numeric features."""

    feature_scores: dict[str, float]
    average_psi: float
    max_psi: float
    drifted_features: list[str]


class PSICalculator:
    """Compute Population Stability Index for numeric features and datasets.

    Bin edges are derived from the reference distribution using equal-width
    bins and reused for the current distribution so that the comparison is
    stable and reproducible.
    """

    def __init__(
        self,
        *,
        bins: int = 10,
        epsilon: float = _EPS,
        moderate_threshold: float = PSI_MODERATE_THRESHOLD,
        significant_threshold: float = PSI_THRESHOLD,
    ) -> None:
        """Initialise PSI calculation parameters.

        Args:
            bins: Default number of equal-width bins for feature PSI.
            epsilon: Small positive constant added to percentages to avoid
                divide-by-zero and ``log(0)``.
            moderate_threshold: Lower bound for ``MODERATE`` classification.
            significant_threshold: Lower bound for ``SIGNIFICANT`` /
                drifted-feature classification.
        """
        if bins < 1:
            raise ValueError(f"bins must be >= 1; received {bins}.")
        if epsilon <= 0.0:
            raise ValueError(f"epsilon must be positive; received {epsilon}.")
        if not 0.0 <= moderate_threshold <= significant_threshold:
            raise ValueError(
                "Expected 0 <= moderate_threshold <= significant_threshold; "
                f"received moderate={moderate_threshold}, "
                f"significant={significant_threshold}."
            )

        self.bins = int(bins)
        self.epsilon = float(epsilon)
        self.moderate_threshold = float(moderate_threshold)
        self.significant_threshold = float(significant_threshold)

    def classify_psi(self, score: float) -> PSILevel:
        """Map a PSI score onto a qualitative drift level.

        Args:
            score: Non-negative PSI value.

        Returns:
            ``NO_DRIFT`` when ``score < 0.10``, ``MODERATE`` when
            ``0.10 <= score < 0.25``, and ``SIGNIFICANT`` otherwise.
            Thresholds follow the configured moderate/significant cut-offs.
        """
        value = float(score)
        if value < self.moderate_threshold:
            return "NO_DRIFT"
        if value < self.significant_threshold:
            return "MODERATE"
        return "SIGNIFICANT"

    def calculate_feature_psi(
        self,
        reference: np.ndarray | Sequence[float],
        current: np.ndarray | Sequence[float],
        bins: int | None = None,
    ) -> float:
        """Compute PSI for a single numeric feature.

        Args:
            reference: Reference (expected) distribution samples.
            current: Current (actual) distribution samples.
            bins: Optional override for the number of equal-width bins.
                Defaults to the calculator ``bins`` setting.

        Returns:
            PSI score as a float.

        Raises:
            ValueError: If either array has no finite values after NaN removal,
                or if ``bins`` is invalid.
        """
        n_bins = self.bins if bins is None else int(bins)
        if n_bins < 1:
            raise ValueError(f"bins must be >= 1; received {n_bins}.")

        ref = self._to_finite_1d(reference, name="reference")
        cur = self._to_finite_1d(current, name="current")
        edges = self._equal_width_edges(ref, n_bins=n_bins)

        expected_pct = self._bin_percentages(ref, edges)
        actual_pct = self._bin_percentages(cur, edges)

        expected_pct = expected_pct + self.epsilon
        actual_pct = actual_pct + self.epsilon

        psi = np.sum((expected_pct - actual_pct) * np.log(expected_pct / actual_pct))
        return float(psi)

    def calculate_dataset_psi(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        feature_names: Sequence[str],
        bins: int | None = None,
    ) -> DatasetPSISummary:
        """Compute per-feature and aggregate PSI for a tabular dataset.

        Args:
            reference_df: Reference frame containing the requested features.
            current_df: Current frame containing the requested features.
            feature_names: Feature columns to score.
            bins: Optional override for equal-width bin count.

        Returns:
            Summary mapping with ``feature_scores``, ``average_psi``,
            ``max_psi``, and ``drifted_features`` (PSI >= significant
            threshold).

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

        feature_scores: dict[str, float] = {}
        for name in names:
            feature_scores[name] = self.calculate_feature_psi(
                reference=reference_df[name].to_numpy(dtype=float),
                current=current_df[name].to_numpy(dtype=float),
                bins=bins,
            )

        scores = np.asarray(list(feature_scores.values()), dtype=float)
        drifted_features = [
            name
            for name, score in feature_scores.items()
            if score >= self.significant_threshold
        ]
        return {
            "feature_scores": feature_scores,
            "average_psi": float(np.mean(scores)),
            "max_psi": float(np.max(scores)),
            "drifted_features": drifted_features,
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

    @staticmethod
    def _equal_width_edges(reference: np.ndarray, *, n_bins: int) -> np.ndarray:
        """Build equal-width bin edges from the reference distribution."""
        ref_min = float(np.min(reference))
        ref_max = float(np.max(reference))
        if ref_min == ref_max:
            # Degenerate constant feature: expand slightly so histograms work.
            span = max(abs(ref_min), 1.0) * 1e-6
            ref_min -= span
            ref_max += span
        return np.linspace(ref_min, ref_max, n_bins + 1)

    @staticmethod
    def _bin_percentages(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
        """Return relative frequencies for ``values`` over fixed ``edges``.

        Values outside the reference range are clipped onto the outermost
        edges so extreme shifts contribute mass to the end bins rather than
        disappearing from the histogram.
        """
        clipped = np.clip(values, edges[0], edges[-1])
        counts, _ = np.histogram(clipped, bins=edges)
        total = float(counts.sum())
        if total <= 0.0:
            raise ValueError("Unable to compute bin percentages for empty counts.")
        return counts.astype(float) / total


__all__ = [
    "DatasetPSISummary",
    "PSICalculator",
    "PSILevel",
]
