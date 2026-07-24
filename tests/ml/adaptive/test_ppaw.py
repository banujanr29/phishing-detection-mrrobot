"""Unit tests for PPAW-Exact (Experiment C).

Authority: docs/Experiment_C_PPAW_Mathematical_Design.md

Verifies:
* Exact dual-moment identities (π*, ρ*) after normalization
* Normalization preserves both moments
* All Section 6 safeguards and Section 6.2 fallbacks
* Membership length equals original + adaptive (no row drops)
"""

from __future__ import annotations

import unittest

import numpy as np

from src.ml.adaptive.config import (
    PPAW_TARGET_ADAPTIVE_SHARE,
    PPAW_TARGET_PRIOR,
)
from src.ml.adaptive.ppaw import compute_ppaw_sample_weights


def _labels(n_pos: int, n_neg: int) -> np.ndarray:
    return np.asarray([1] * n_pos + [0] * n_neg, dtype=int)


class PPAWExactTests(unittest.TestCase):
    """Mathematical identities for the exact Group × Class solve."""

    def test_exact_hits_pi_and_rho(self) -> None:
        # Regime similar to Experiment A mid-stream: large original, smaller adaptive.
        y_o = _labels(n_pos=5_000, n_neg=75_000)
        y_a = _labels(n_pos=3_000, n_neg=2_000)  # 5000 adaptive, phishing-heavy
        w, diag = compute_ppaw_sample_weights(
            y_o,
            y_a,
            pi_star=PPAW_TARGET_PRIOR,
            rho_star=PPAW_TARGET_ADAPTIVE_SHARE,
            min_adaptive_rows=500,
            weight_dynamism_cap=10_000.0,
        )
        self.assertEqual(diag["branch"], "ppaw_exact")
        self.assertEqual(len(w), len(y_o) + len(y_a))
        self.assertAlmostEqual(float(np.mean(w)), 1.0, places=12)
        self.assertAlmostEqual(
            diag["weighted_phishing_prior"],
            PPAW_TARGET_PRIOR,
            places=6,
        )
        self.assertAlmostEqual(
            diag["adaptive_weight_share"],
            PPAW_TARGET_ADAPTIVE_SHARE,
            places=6,
        )
        self.assertTrue(diag["target_prior_match"])
        self.assertTrue(diag["target_adaptive_share_match"])
        self.assertIsNotNone(diag["lambda_star"])
        self.assertIsNotNone(diag["mu_star"])
        self.assertGreater(diag["lambda_star"], 0.0)
        self.assertGreater(diag["mu_star"], 0.0)

    def test_normalization_preserves_moments(self) -> None:
        y_o = _labels(8_000, 92_000)
        y_a = _labels(4_000, 1_000)
        w, diag = compute_ppaw_sample_weights(
            y_o,
            y_a,
            pi_star=0.06125480683346026,
            rho_star=0.15,
            min_adaptive_rows=500,
        )
        self.assertEqual(diag["branch"], "ppaw_exact")
        # Reconstruct pre-normalization scale: moments must match after E4.
        total = float(np.sum(w))
        pi_hat = float(np.sum(w * np.concatenate([y_o, y_a])) / total)
        rho_hat = float(np.sum(w[len(y_o) :]) / total)
        self.assertAlmostEqual(pi_hat, 0.06125480683346026, places=6)
        self.assertAlmostEqual(rho_hat, 0.15, places=6)
        self.assertAlmostEqual(float(np.mean(w)), 1.0, places=12)

    def test_gauge_assignment_e3(self) -> None:
        y_o = _labels(1000, 9000)
        y_a = _labels(400, 600)
        w, diag = compute_ppaw_sample_weights(
            y_o,
            y_a,
            pi_star=0.1,
            rho_star=0.2,
            min_adaptive_rows=100,
        )
        self.assertEqual(diag["branch"], "ppaw_exact")
        lam = diag["lambda_star"]
        mu = diag["mu_star"]
        assert lam is not None and mu is not None
        # Raw ratios (before global scale) must match E3 factorisation.
        # After mean-1 normalization, ratios between cells are preserved.
        w_o_pos = w[: len(y_o)][y_o == 1]
        w_o_neg = w[: len(y_o)][y_o == 0]
        w_a_pos = w[len(y_o) :][y_a == 1]
        w_a_neg = w[len(y_o) :][y_a == 0]
        self.assertTrue(np.allclose(w_o_pos / w_o_neg.mean(), mu / 1.0))
        self.assertTrue(np.allclose(w_a_neg / w_o_neg.mean(), lam / 1.0))
        self.assertTrue(np.allclose(w_a_pos / w_o_neg.mean(), (lam * mu) / 1.0))


class PPAWSafeguardTests(unittest.TestCase):
    """Section 6 safeguards and 6.2 fallback hierarchy."""

    def test_min_adaptive_rows_triggers_class_only(self) -> None:
        y_o = _labels(500, 4500)
        y_a = _labels(50, 50)  # 100 < 500
        w, diag = compute_ppaw_sample_weights(
            y_o,
            y_a,
            pi_star=0.1,
            rho_star=0.15,
            min_adaptive_rows=500,
        )
        self.assertEqual(diag["branch"], "ppaw_class_only")
        self.assertEqual(diag["lambda_star"], 1.0)
        self.assertAlmostEqual(diag["weighted_phishing_prior"], 0.1, places=6)
        self.assertAlmostEqual(float(np.mean(w)), 1.0, places=12)
        # Class-only does not enforce ρ*.
        self.assertNotAlmostEqual(diag["adaptive_weight_share"], 0.15, places=2)

    def test_empty_adaptive_cell_triggers_fallback(self) -> None:
        y_o = _labels(500, 4500)
        y_a = _labels(0, 600)  # n_A+ = 0, n_A = 600 >= 500
        w, diag = compute_ppaw_sample_weights(
            y_o,
            y_a,
            pi_star=0.1,
            rho_star=0.15,
            min_adaptive_rows=500,
        )
        self.assertIn(diag["branch"], ("ppaw_class_only", "uniform"))
        self.assertEqual(len(w), len(y_o) + len(y_a))
        if diag["branch"] == "ppaw_class_only":
            self.assertAlmostEqual(diag["weighted_phishing_prior"], 0.1, places=6)

    def test_empty_adaptive_set_class_only_or_uniform(self) -> None:
        y_o = _labels(600, 9400)
        y_a = np.asarray([], dtype=int)
        w, diag = compute_ppaw_sample_weights(
            y_o,
            y_a,
            pi_star=0.06125480683346026,
            rho_star=0.15,
            min_adaptive_rows=500,
        )
        self.assertEqual(diag["branch"], "ppaw_class_only")
        self.assertEqual(len(w), len(y_o))
        self.assertAlmostEqual(
            diag["weighted_phishing_prior"],
            0.06125480683346026,
            places=6,
        )
        self.assertAlmostEqual(diag["adaptive_weight_share"], 0.0, places=12)

    def test_no_positive_labels_uniform_fallback(self) -> None:
        y_o = _labels(0, 1000)
        y_a = _labels(0, 600)
        w, diag = compute_ppaw_sample_weights(
            y_o,
            y_a,
            pi_star=0.1,
            rho_star=0.15,
            min_adaptive_rows=500,
        )
        self.assertEqual(diag["branch"], "uniform")
        self.assertTrue(np.allclose(w, 1.0))

    def test_dynamism_cap_triggers_fallback(self) -> None:
        # Extreme ρ* relative to tiny adaptive mass forces huge λ*.
        y_o = _labels(5_000, 95_000)
        y_a = _labels(400, 100)  # 500 adaptive
        w, diag = compute_ppaw_sample_weights(
            y_o,
            y_a,
            pi_star=0.05,
            rho_star=0.9,  # aggressive share → large λ
            min_adaptive_rows=500,
            weight_dynamism_cap=10.0,  # tight cap forces fallback
        )
        self.assertIn(diag["branch"], ("ppaw_class_only", "uniform"))
        self.assertEqual(len(w), len(y_o) + len(y_a))

    def test_disabled_ppaw_returns_uniform(self) -> None:
        y_o = _labels(100, 900)
        y_a = _labels(200, 300)
        w, diag = compute_ppaw_sample_weights(
            y_o,
            y_a,
            pi_star=0.1,
            rho_star=0.15,
            enable_ppaw=False,
        )
        self.assertEqual(diag["branch"], "uniform")
        self.assertFalse(diag["enable_ppaw"])
        self.assertTrue(np.allclose(w, 1.0))


class PPAWLoggingFieldsTests(unittest.TestCase):
    """Section 10 required logging fields."""

    def test_diagnostics_contain_required_fields(self) -> None:
        y_o = _labels(2000, 18000)
        y_a = _labels(800, 700)
        _, diag = compute_ppaw_sample_weights(
            y_o,
            y_a,
            pi_star=PPAW_TARGET_PRIOR,
            rho_star=PPAW_TARGET_ADAPTIVE_SHARE,
            min_adaptive_rows=500,
        )
        required = {
            "n_original_pos",
            "n_original_neg",
            "n_adaptive_pos",
            "n_adaptive_neg",
            "pi_star",
            "rho_star",
            "lambda_star",
            "mu_star",
            "weighted_phishing_prior",
            "adaptive_weight_share",
            "weight_mean",
            "weight_min",
            "weight_max",
            "weight_dynamism",
            "branch",
        }
        self.assertTrue(required.issubset(diag.keys()))
        self.assertEqual(diag["n_original_pos"], 2000)
        self.assertEqual(diag["n_adaptive_neg"], 700)


if __name__ == "__main__":
    unittest.main()
