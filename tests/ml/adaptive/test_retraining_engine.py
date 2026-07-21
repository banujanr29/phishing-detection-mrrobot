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


def _fast_trainer(X: pd.DataFrame, y: pd.Series) -> BaseEstimator:
    model = DecisionTreeClassifier(max_depth=3, random_state=0)
    model.fit(X, y)
    return model


class RetrainingEngineTests(unittest.TestCase):
    """Tests for ``RetrainingEngine.train_candidate_model``."""

    def setUp(self) -> None:
        self.feature_columns = ["feat_a", "feat_b"]
        self.target_column = "label"
        self.original = _make_binary_frame(80, seed=1)
        self.adaptive = _make_binary_frame(20, seed=2, label_shift=0.2)
        self.validation = _make_binary_frame(40, seed=3)
        self.engine = RetrainingEngine(base_model_trainer=_fast_trainer)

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

        def capturing_trainer(X: pd.DataFrame, y: pd.Series) -> BaseEstimator:
            captured["n"] = len(X)
            captured["n_pos"] = int((y == 1).sum())
            return _fast_trainer(X, y)

        engine = RetrainingEngine(base_model_trainer=capturing_trainer)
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

    def test_default_lightgbm_trainer_smoke(self) -> None:
        engine = RetrainingEngine(
            lightgbm_params={
                "n_estimators": 20,
                "num_leaves": 7,
                "min_child_samples": 5,
                "learning_rate": 0.2,
            }
        )
        result = engine.train_candidate_model(
            original_training_df=self.original,
            adaptive_dataset_df=self.adaptive,
            validation_df=self.validation,
            feature_columns=self.feature_columns,
            target_column=self.target_column,
        )
        self.assertEqual(result["training_size"], 100)
        self.assertIn("f1_score", result["metrics"])


if __name__ == "__main__":
    unittest.main()
