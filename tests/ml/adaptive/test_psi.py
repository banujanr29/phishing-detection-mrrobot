"""Unit tests for Population Stability Index calculation."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.ml.adaptive.config import PSI_MODERATE_THRESHOLD, PSI_THRESHOLD
from src.ml.adaptive.psi import PSICalculator


class FeaturePSITests(unittest.TestCase):
    """Tests for ``PSICalculator.calculate_feature_psi``."""

    def setUp(self) -> None:
        self.psi = PSICalculator(bins=10)
        self.rng = np.random.default_rng(42)

    def test_identical_distributions_near_zero(self) -> None:
        reference = self.rng.normal(loc=0.0, scale=1.0, size=5_000)
        score = self.psi.calculate_feature_psi(reference, reference.copy())
        self.assertLess(score, 1e-6)
        self.assertGreaterEqual(score, 0.0)

    def test_shifted_distribution_increases_psi(self) -> None:
        reference = self.rng.normal(loc=0.0, scale=1.0, size=5_000)
        mild_shift = reference + 0.5
        large_shift = reference + 2.0

        mild = self.psi.calculate_feature_psi(reference, mild_shift)
        large = self.psi.calculate_feature_psi(reference, large_shift)

        self.assertGreater(mild, 0.0)
        self.assertGreater(large, mild)

    def test_extreme_distribution_shift(self) -> None:
        reference = self.rng.uniform(0.0, 1.0, size=3_000)
        current = self.rng.uniform(10.0, 11.0, size=3_000)
        score = self.psi.calculate_feature_psi(reference, current)
        self.assertGreaterEqual(score, PSI_THRESHOLD)
        self.assertEqual(self.psi.classify_psi(score), "SIGNIFICANT")

    def test_nan_handling(self) -> None:
        reference = np.array([1.0, 2.0, 3.0, 4.0, 5.0, np.nan, np.inf])
        current = np.array([1.1, 2.1, 3.1, 4.1, 5.1, np.nan, -np.inf])
        score = self.psi.calculate_feature_psi(reference, current)
        self.assertTrue(np.isfinite(score))
        self.assertGreaterEqual(score, 0.0)

    def test_all_nan_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.psi.calculate_feature_psi(
                np.array([np.nan, np.nan]),
                np.array([1.0, 2.0]),
            )

    def test_zero_count_bins_remain_finite(self) -> None:
        reference = np.linspace(0.0, 10.0, 1_000)
        # Current mass lies only in the lower half of the reference range,
        # leaving upper bins empty before epsilon smoothing.
        current = np.linspace(0.0, 2.0, 1_000)
        score = self.psi.calculate_feature_psi(reference, current, bins=10)
        self.assertTrue(np.isfinite(score))
        self.assertGreater(score, 0.0)

    def test_constant_reference_supported(self) -> None:
        reference = np.full(200, 3.0)
        current = np.full(200, 3.0)
        score = self.psi.calculate_feature_psi(reference, current, bins=5)
        self.assertTrue(np.isfinite(score))
        self.assertLess(score, 1e-6)


class ClassifyPSITests(unittest.TestCase):
    """Tests for ``PSICalculator.classify_psi``."""

    def setUp(self) -> None:
        self.psi = PSICalculator()

    def test_classification_helper(self) -> None:
        self.assertEqual(self.psi.classify_psi(0.0), "NO_DRIFT")
        self.assertEqual(self.psi.classify_psi(PSI_MODERATE_THRESHOLD - 1e-9), "NO_DRIFT")
        self.assertEqual(self.psi.classify_psi(PSI_MODERATE_THRESHOLD), "MODERATE")
        self.assertEqual(self.psi.classify_psi(0.20), "MODERATE")
        self.assertEqual(self.psi.classify_psi(PSI_THRESHOLD - 1e-9), "MODERATE")
        self.assertEqual(self.psi.classify_psi(PSI_THRESHOLD), "SIGNIFICANT")
        self.assertEqual(self.psi.classify_psi(1.0), "SIGNIFICANT")


class DatasetPSITests(unittest.TestCase):
    """Tests for ``PSICalculator.calculate_dataset_psi``."""

    def setUp(self) -> None:
        self.psi = PSICalculator(bins=10)
        self.rng = np.random.default_rng(7)

    def test_multiple_feature_summary(self) -> None:
        n = 2_000
        reference_df = pd.DataFrame(
            {
                "url_length": self.rng.normal(40.0, 5.0, size=n),
                "digit_ratio": self.rng.uniform(0.0, 0.4, size=n),
                "stable_feature": self.rng.normal(0.0, 1.0, size=n),
            }
        )
        current_df = pd.DataFrame(
            {
                "url_length": self.rng.normal(40.0, 5.0, size=n),
                "digit_ratio": self.rng.uniform(0.6, 1.0, size=n),
                "stable_feature": reference_df["stable_feature"].to_numpy(),
            }
        )

        summary = self.psi.calculate_dataset_psi(
            reference_df,
            current_df,
            feature_names=["url_length", "digit_ratio", "stable_feature"],
        )

        self.assertEqual(
            set(summary["feature_scores"]),
            {"url_length", "digit_ratio", "stable_feature"},
        )
        self.assertAlmostEqual(
            summary["average_psi"],
            float(np.mean(list(summary["feature_scores"].values()))),
        )
        self.assertAlmostEqual(
            summary["max_psi"],
            float(np.max(list(summary["feature_scores"].values()))),
        )
        self.assertLess(summary["feature_scores"]["stable_feature"], 1e-6)
        self.assertGreater(
            summary["feature_scores"]["digit_ratio"],
            summary["feature_scores"]["url_length"],
        )
        self.assertIn("digit_ratio", summary["drifted_features"])
        self.assertNotIn("stable_feature", summary["drifted_features"])
        for name in summary["drifted_features"]:
            self.assertGreaterEqual(
                summary["feature_scores"][name],
                PSI_THRESHOLD,
            )

    def test_missing_feature_raises(self) -> None:
        reference_df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        current_df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        with self.assertRaises(KeyError):
            self.psi.calculate_dataset_psi(
                reference_df,
                current_df,
                feature_names=["a", "missing"],
            )


if __name__ == "__main__":
    unittest.main()
