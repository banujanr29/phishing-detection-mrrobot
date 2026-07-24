"""Unit tests for adaptive candidate retraining."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.tree import DecisionTreeClassifier

from src.ml.adaptive.retraining_engine import RetrainingEngine


def _make_binary_frame(
    n: int,
    *,
    seed: int,
    label_shift: float = 0.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0.0 + label_shift, 1.0, size=n)
    x1 = rng.normal(1.0 + label_shift, 1.0, size=n)
    logits = 0.8 * x0 + 0.6 * x1
    labels = (logits > np.median(logits)).astype(int)
    return pd.DataFrame(
        {
            "feat_a": x0,
            "feat_b": x1,
            "label": labels,
        }
    )


def _fast_trainer(
    X: pd.DataFrame,
    y: pd.Series,
    sample_weight: np.ndarray | None = None,
) -> BaseEstimator:
    model = DecisionTreeClassifier(max_depth=3, random_state=0)
    if sample_weight is None:
        model.fit(X, y)
    else:
        model.fit(X, y, sample_weight=sample_weight)
    return model


class RetrainingEngineTests(unittest.TestCase):
    """Tests for ``RetrainingEngine.train_candidate_model``."""

    def setUp(self) -> None:
        self.feature_columns = ["feat_a", "feat_b"]
        self.target_column = "label"
        self.original = _make_binary_frame(80, seed=1)
        self.adaptive = _make_binary_frame(20, seed=2, label_shift=0.2)
        self.validation = _make_binary_frame(40, seed=3)
        # Keep Experiment A/B unweighted behaviour for legacy engine tests.
        self.engine = RetrainingEngine(
            base_model_trainer=_fast_trainer,
            enable_ppaw=False,
        )

    def test_combined_dataset_size(self) -> None:
        result = self.engine.train_candidate_model(
            original_training_df=self.original,
            adaptive_dataset_df=self.adaptive,
            validation_df=self.validation,
            feature_columns=self.feature_columns,
            target_column=self.target_column,
        )
        self.assertEqual(result["training_size"], len(self.original) + len(self.adaptive))
        self.assertEqual(result["adaptive_sample_count"], len(self.adaptive))

    def test_adaptive_samples_included(self) -> None:
        captured: dict[str, int] = {}

        def capturing_trainer(
            X: pd.DataFrame,
            y: pd.Series,
            sample_weight: np.ndarray | None = None,
        ) -> BaseEstimator:
            captured["n"] = len(X)
            captured["n_pos"] = int((y == 1).sum())
            captured["has_weights"] = sample_weight is not None
            return _fast_trainer(X, y, sample_weight=sample_weight)

        engine = RetrainingEngine(
            base_model_trainer=capturing_trainer,
            enable_ppaw=False,
        )
        engine.train_candidate_model(
            original_training_df=self.original,
            adaptive_dataset_df=self.adaptive,
            validation_df=self.validation,
            feature_columns=self.feature_columns,
            target_column=self.target_column,
        )
        self.assertEqual(captured["n"], len(self.original) + len(self.adaptive))

    def test_candidate_model_returned(self) -> None:
        result = self.engine.train_candidate_model(
            original_training_df=self.original,
            adaptive_dataset_df=self.adaptive,
            validation_df=self.validation,
            feature_columns=self.feature_columns,
            target_column=self.target_column,
        )
        self.assertIsInstance(result["candidate_model"], BaseEstimator)
        self.assertTrue(hasattr(result["candidate_model"], "predict"))

    def test_metrics_returned(self) -> None:
        result = self.engine.train_candidate_model(
            original_training_df=self.original,
            adaptive_dataset_df=self.adaptive,
            validation_df=self.validation,
            feature_columns=self.feature_columns,
            target_column=self.target_column,
        )
        metrics = result["metrics"]
        for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
            self.assertIn(key, metrics)
        self.assertGreaterEqual(metrics["accuracy"], 0.0)
        self.assertLessEqual(metrics["accuracy"], 1.0)
        self.assertIsNotNone(metrics["roc_auc"])

    def test_empty_adaptive_dataset(self) -> None:
        empty_adaptive = pd.DataFrame(columns=[*self.feature_columns, self.target_column])
        result = self.engine.train_candidate_model(
            original_training_df=self.original,
            adaptive_dataset_df=empty_adaptive,
            validation_df=self.validation,
            feature_columns=self.feature_columns,
            target_column=self.target_column,
        )
        self.assertEqual(result["adaptive_sample_count"], 0)
        self.assertEqual(result["training_size"], len(self.original))
        self.assertIsInstance(result["candidate_model"], BaseEstimator)

    def test_nested_adaptive_features_supported(self) -> None:
        nested = pd.DataFrame(
            [
                {
                    "features": {"feat_a": float(row.feat_a), "feat_b": float(row.feat_b)},
                    "verified_label": int(row.label),
                }
                for row in self.adaptive.itertuples(index=False)
            ]
        )
        result = self.engine.train_candidate_model(
            original_training_df=self.original,
            adaptive_dataset_df=nested,
            validation_df=self.validation,
            feature_columns=self.feature_columns,
            target_column=self.target_column,
        )
        self.assertEqual(result["adaptive_sample_count"], len(self.adaptive))
        self.assertEqual(
            result["training_size"],
            len(self.original) + len(self.adaptive),
        )

    def test_default_xgboost_trainer_smoke(self) -> None:
        engine = RetrainingEngine(
            xgboost_params={
                "n_estimators": 20,
                "max_depth": 3,
                "learning_rate": 0.2,
                "min_child_weight": 1,
                "subsample": 1.0,
                "colsample_bytree": 1.0,
                "reg_lambda": 1.0,
            },
            enable_ppaw=False,
        )
        result = engine.train_candidate_model(
            original_training_df=self.original,
            adaptive_dataset_df=self.adaptive,
            validation_df=self.validation,
            feature_columns=self.feature_columns,
            target_column=self.target_column,
        )
        self.assertEqual(result["training_size"], 100)
        self.assertEqual(result["model_family"], "XGBoost")
        self.assertIn("f1_score", result["metrics"])
        self.assertTrue(type(result["candidate_model"]).__name__.lower().startswith("xgb"))
        self.assertIsNone(result["ppaw"])

    def test_ppaw_exact_passes_weights_and_preserves_membership(self) -> None:
        captured: dict[str, object] = {}

        def capturing_trainer(
            X: pd.DataFrame,
            y: pd.Series,
            sample_weight: np.ndarray | None = None,
        ) -> BaseEstimator:
            captured["n"] = len(X)
            captured["weight_sum"] = (
                None if sample_weight is None else float(np.sum(sample_weight))
            )
            captured["weight_mean"] = (
                None if sample_weight is None else float(np.mean(sample_weight))
            )
            return _fast_trainer(X, y, sample_weight=sample_weight)

        # Build cells with all four counts non-empty and n_A >= 500.
        rng = np.random.default_rng(0)
        n_o, n_a = 2000, 800
        original = pd.DataFrame(
            {
                "feat_a": rng.normal(size=n_o),
                "feat_b": rng.normal(size=n_o),
                "label": np.asarray([1] * 200 + [0] * 1800),
            }
        )
        adaptive = pd.DataFrame(
            {
                "feat_a": rng.normal(size=n_a),
                "feat_b": rng.normal(size=n_a),
                "label": np.asarray([1] * 500 + [0] * 300),
            }
        )
        validation = _make_binary_frame(200, seed=9)
        engine = RetrainingEngine(
            base_model_trainer=capturing_trainer,
            enable_ppaw=True,
            ppaw_target_prior=0.1,
            ppaw_target_adaptive_share=0.2,
            ppaw_min_adaptive_rows=500,
        )
        result = engine.train_candidate_model(
            original_training_df=original,
            adaptive_dataset_df=adaptive,
            validation_df=validation,
            feature_columns=self.feature_columns,
            target_column=self.target_column,
        )
        self.assertEqual(captured["n"], n_o + n_a)
        self.assertEqual(result["training_size"], n_o + n_a)
        self.assertIsNotNone(result["ppaw"])
        self.assertEqual(result["ppaw"]["branch"], "ppaw_exact")
        self.assertAlmostEqual(result["ppaw"]["weighted_phishing_prior"], 0.1, places=6)
        self.assertAlmostEqual(result["ppaw"]["adaptive_weight_share"], 0.2, places=6)
        self.assertAlmostEqual(float(captured["weight_mean"]), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
