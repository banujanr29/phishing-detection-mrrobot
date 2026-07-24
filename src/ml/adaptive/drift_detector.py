"""Adaptive drift decision orchestration.

``DriftDetector`` does not implement PSI, KS, or performance statistics. It
consumes ``PSICalculator``, ``KSTestCalculator``, and ``PerformanceMonitor``
and applies the research decision rule for whether adaptive retraining should
be recommended.

Frozen decision rule (Notebook 09)
----------------------------------
Adaptive retraining is recommended only when PSI drift, KS significance, and
performance degradation are all observed together (conjunctive AND).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence, TypedDict

import pandas as pd

from src.ml.adaptive.ks_test import DatasetKSSummary, KSTestCalculator
from src.ml.adaptive.performance_monitor import (
    PerformanceMetrics,
    PerformanceMonitor,
)
from src.ml.adaptive.psi import DatasetPSISummary, PSICalculator


class DriftDecision(TypedDict):
    """Structured drift / adaptation decision payload."""

    drift_detected: bool
    psi: DatasetPSISummary
    ks: DatasetKSSummary
    performance: PerformanceMetrics
    psi_trigger: bool
    ks_trigger: bool
    performance_trigger: bool
    reason: str


class DriftDetector:
    """Decide whether adaptive retraining is warranted.

    Adaptive learning is recommended only when PSI drift, KS significance,
    and performance degradation are all observed together.
    """

    def __init__(
        self,
        psi_calculator: PSICalculator | None = None,
        ks_calculator: KSTestCalculator | None = None,
        performance_monitor: PerformanceMonitor | None = None,
    ) -> None:
        """Wire statistical helpers used by the drift decision rule.

        Args:
            psi_calculator: PSI summary calculator. Defaults to a new
                ``PSICalculator``.
            ks_calculator: KS summary calculator. Defaults to a new
                ``KSTestCalculator``.
            performance_monitor: Performance metric helper. Defaults to a new
                ``PerformanceMonitor``.
        """
        self.psi_calculator = psi_calculator or PSICalculator()
        self.ks_calculator = ks_calculator or KSTestCalculator()
        self.performance_monitor = performance_monitor or PerformanceMonitor()

    def detect_drift(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        feature_names: Sequence[str],
        baseline_metrics: Mapping[str, float | int],
        verified_samples: Sequence[Mapping[str, Any]],
    ) -> DriftDecision:
        """Evaluate PSI, KS, and performance evidence for adaptation.

        Args:
            reference_df: Baseline feature distribution.
            current_df: Recent / sliding-window feature distribution.
            feature_names: Feature columns shared by both frames.
            baseline_metrics: Reference performance metrics containing
                ``f1_score``.
            verified_samples: Recent verified samples used for current
                performance metrics (must include ``prediction`` and
                ``verified_label``).

        Returns:
            Decision payload including component summaries, trigger flags,
            ``drift_detected``, and a human-readable ``reason``.
        """
        psi_summary = self.psi_calculator.calculate_dataset_psi(
            reference_df=reference_df,
            current_df=current_df,
            feature_names=feature_names,
        )
        ks_summary = self.ks_calculator.calculate_dataset_ks(
            reference_df=reference_df,
            current_df=current_df,
            feature_names=feature_names,
        )
        performance = self.performance_monitor.calculate_metrics(verified_samples)

        psi_trigger = len(psi_summary["drifted_features"]) > 0
        ks_trigger = len(ks_summary["significant_features"]) > 0
        performance_trigger = self.performance_monitor.has_performance_degraded(
            baseline_metrics=baseline_metrics,
            current_metrics=performance,
        )

        drift_detected = psi_trigger and ks_trigger and performance_trigger
        reason = self._build_reason(
            drift_detected=drift_detected,
            psi_trigger=psi_trigger,
            ks_trigger=ks_trigger,
            performance_trigger=performance_trigger,
        )

        return {
            "drift_detected": drift_detected,
            "psi": psi_summary,
            "ks": ks_summary,
            "performance": performance,
            "psi_trigger": psi_trigger,
            "ks_trigger": ks_trigger,
            "performance_trigger": performance_trigger,
            "reason": reason,
        }

    @staticmethod
    def _build_reason(
        *,
        drift_detected: bool,
        psi_trigger: bool,
        ks_trigger: bool,
        performance_trigger: bool,
    ) -> str:
        """Map trigger combinations onto a concise decision reason."""
        if drift_detected:
            return "Adaptive retraining recommended"
        if performance_trigger:
            return "Performance degraded"
        if psi_trigger or ks_trigger:
            return "Distribution shifted"
        return "No drift"


__all__ = ["DriftDecision", "DriftDetector"]
