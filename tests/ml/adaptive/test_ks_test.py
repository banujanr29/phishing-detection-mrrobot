"""Unit tests for Kolmogorov–Smirnov two-sample testing."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.ml.adaptive.config import KS_ALPHA
from src.ml.adaptive.ks_test import KSTestCalculator


class FeatureKSTests(unittest.TestCase):
    """Tests for ``KSTestCalculator.calculate_feature_ks``."""

    def setUp(self) -> None:
        self.ks = KSTestCalculator(alpha=KS_ALPHA)
        self.rng = np.random.default_rng(42)

    def test_identical_distributions(self) -> None:
        reference = self.rng.normal(loc=0.0, scale=1.0, size=2_000)
        result = self.ks.calculate_feature_ks(reference, reference.copy())
        self.assertLess(result["ks_statistic"], 0.05)
        self.assertGreater(result["p_value"], KS_ALPHA)
        self.assertFalse(result["significant"])

    def test_shifted_distributions(self) -> None:
        reference = self.rng.normal(loc=0.0, scale=1.0, size=2_000)
        mild = self.ks.calculate_feature_ks(reference, reference + 0.3)
        large = self.ks.calculate_feature_ks(reference, reference + 2.0)
        self.assertGreater(mild["ks_statistic"], 0.0)
        self.assertGreater(large["ks_statistic"], mild["ks_statistic"])
        self.assertLess(large["p_value"], mild["p_value"])

    def test_significant_p_values(self) -> None:
        reference = self.rng.normal(loc=0.0, scale=1.0, size=2_000)
        current = self.rng.normal(loc=3.0, scale=1.0, size=2_000)
        result = self.ks.calculate_feature_ks(reference, current)
        self.assertLess(result["p_value"], KS_ALPHA)
        self.assertTrue(result["significant"])
        self.assertGreater(result["ks_statistic"], 0.2)

    def test_non_significant_p_values(self) -> None:
        reference = self.rng.normal(loc=0.0, scale=1.0, size=3_000)
        current = self.rng.normal(loc=0.0, scale=1.0, size=3_000)
        result = self.ks.calculate_feature_ks(reference, current)
        self.assertGreaterEqual(result["p_value"], KS_ALPHA)
        self.assertFalse(result["significant"])

    def test_nan_handling(self) -> None:
        reference = np.array([1.0, 2.0, 3.0, 4.0, 5.0, np.nan, np.inf])
        current = np.array([1.1, 2.2, 3.1, 4.0, 4.8, np.nan, -np.inf])
        result = self.ks.calculate_feature_ks(reference, current)
        self.assertTrue(np.isfinite(result["ks_statistic"]))
        self.assertTrue(np.isfinite(result["p_value"]))
        self.assertIn(result["significant"], (True, False))

    def test_all_nan_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.ks.calculate_feature_ks(
                np.array([np.nan, np.nan]),
                np.array([1.0, 2.0, 3.0]),
            )


class DatasetKSTests(unittest.TestCase):
    """Tests for ``KSTestCalculator.calculate_dataset_ks``."""

    def setUp(self) -> None:
        self.ks = KSTestCalculator(alpha=KS_ALPHA)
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

        summary = self.ks.calculate_dataset_ks(
            reference_df,
            current_df,
            feature_names=["url_length", "digit_ratio", "stable_feature"],
        )

        self.assertEqual(
            set(summary["feature_results"]),
            {"url_length", "digit_ratio", "stable_feature"},
        )
        stats = [
            summary["feature_results"][name]["ks_statistic"]
            for name in summary["feature_results"]
        ]
        self.assertAlmostEqual(summary["average_ks"], float(np.mean(stats)))
        self.assertAlmostEqual(summary["max_ks"], float(np.max(stats)))

        self.assertFalse(summary["feature_results"]["stable_feature"]["significant"])
        self.assertTrue(summary["feature_results"]["digit_ratio"]["significant"])
        self.assertIn("digit_ratio", summary["significant_features"])
        self.assertNotIn("stable_feature", summary["significant_features"])

    def test_classification_of_significant_features(self) -> None:
        n = 1_500
        stable = self.rng.normal(0.0, 1.0, size=n)
        reference_df = pd.DataFrame(
            {
                "same": stable,
                "shifted": self.rng.normal(0.0, 1.0, size=n),
            }
        )
        current_df = pd.DataFrame(
            {
                "same": stable.copy(),
                "shifted": self.rng.normal(2.5, 1.0, size=n),
            }
        )
        summary = self.ks.calculate_dataset_ks(
            reference_df,
            current_df,
            feature_names=["same", "shifted"],
        )
        self.assertEqual(summary["significant_features"], ["shifted"])
        self.assertTrue(summary["feature_results"]["shifted"]["significant"])
        self.assertFalse(summary["feature_results"]["same"]["significant"])

    def test_missing_feature_raises(self) -> None:
        reference_df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        current_df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        with self.assertRaises(KeyError):
            self.ks.calculate_dataset_ks(
                reference_df,
                current_df,
                feature_names=["a", "missing"],
            )


if __name__ == "__main__":
    unittest.main()
