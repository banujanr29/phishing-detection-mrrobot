"""Unit tests for adaptive VersionManager promotion and archival."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.ml.adaptive.config import (
    KS_ALPHA,
    PERFORMANCE_DROP_THRESHOLD,
    PSI_THRESHOLD,
    WINDOW_SIZE,
)
from src.ml.adaptive.version_manager import VersionManager


def _fit_toy_model(frame: pd.DataFrame) -> DecisionTreeClassifier:
    model = DecisionTreeClassifier(max_depth=2, random_state=0)
    model.fit(frame[["feat_a", "feat_b"]], frame["label"])
    return model


class VersionManagerTests(unittest.TestCase):
    """Tests for ``VersionManager.promote_candidate`` and helpers."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        root = Path(self._tmpdir.name)
        self.deployed_dir = root / "deployed"
        self.archive_dir = root / "archive"
        self.manager = VersionManager(
            deployed_dir=self.deployed_dir,
            archive_dir=self.archive_dir,
        )
        self.features = ["feat_a", "feat_b"]
        self.train_v1 = pd.DataFrame(
            {
                "feat_a": [0.0, 1.0, 0.5, 1.5],
                "feat_b": [1.0, 0.0, 0.5, 1.2],
                "label": [0, 1, 0, 1],
            }
        )
        self.train_v2 = pd.DataFrame(
            {
                "feat_a": [0.2, 1.1, 0.7, 1.8, 0.3],
                "feat_b": [0.9, 0.1, 0.4, 1.0, 0.8],
                "label": [0, 1, 0, 1, 0],
            }
        )

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_first_deployment(self) -> None:
        model = _fit_toy_model(self.train_v1)
        metrics = {"f1_score": 0.90, "accuracy": 0.91}
        metadata = self.manager.promote_candidate(
            candidate_model=model,
            candidate_metrics=metrics,
            training_df=self.train_v1,
            feature_columns=self.features,
        )

        self.assertEqual(metadata["version"], "v1.0")
        self.assertIsNone(metadata["previous_version"])
        self.assertEqual(metadata["training_size"], len(self.train_v1))
        self.assertTrue(self.manager.current_model_path.exists())
        self.assertTrue(self.manager.champion_mirror_path.exists())
        self.assertEqual(
            self.manager.current_model_path.stat().st_size,
            self.manager.champion_mirror_path.stat().st_size,
        )
        self.assertTrue(self.manager.current_metadata_path.exists())
        self.assertTrue(self.manager.current_baseline_path.exists())
        self.assertTrue(self.manager.versioned_baseline_path("v1.0").exists())
        self.assertEqual(list(self.archive_dir.iterdir()), [])
        self.assertEqual(metadata["model_family"], "XGBoost")
        self.assertEqual(metadata["authoritative_model_artefact"], "current_model.joblib")

        loaded = self.manager.get_current_model()
        self.assertTrue(hasattr(loaded, "predict"))
        self.assertEqual(self.manager.get_current_metadata()["version"], "v1.0")

    def test_version_increment(self) -> None:
        self.manager.promote_candidate(
            candidate_model=_fit_toy_model(self.train_v1),
            candidate_metrics={"f1_score": 0.90},
            training_df=self.train_v1,
            feature_columns=self.features,
        )
        second = self.manager.promote_candidate(
            candidate_model=_fit_toy_model(self.train_v2),
            candidate_metrics={"f1_score": 0.93},
            training_df=self.train_v2,
            feature_columns=self.features,
        )
        self.assertEqual(second["version"], "v1.1")
        self.assertEqual(second["previous_version"], "v1.0")
        self.assertEqual(self.manager.get_current_metadata()["version"], "v1.1")

    def test_archive_previous_model(self) -> None:
        self.manager.promote_candidate(
            candidate_model=_fit_toy_model(self.train_v1),
            candidate_metrics={"f1_score": 0.90},
            training_df=self.train_v1,
            feature_columns=self.features,
        )
        self.manager.promote_candidate(
            candidate_model=_fit_toy_model(self.train_v2),
            candidate_metrics={"f1_score": 0.93},
            training_df=self.train_v2,
            feature_columns=self.features,
        )

        self.assertTrue((self.archive_dir / "model_v1.0.joblib").exists())
        self.assertTrue((self.archive_dir / "metadata_v1.0.json").exists())
        self.assertTrue((self.archive_dir / "baseline_v1.0.csv").exists())
        with (self.archive_dir / "metadata_v1.0.json").open(encoding="utf-8") as handle:
            archived = json.load(handle)
        self.assertEqual(archived["version"], "v1.0")

    def test_metadata_saved(self) -> None:
        metrics = {
            "f1_score": 0.92,
            "precision": 0.91,
            "recall": 0.93,
            "roc_auc": 0.96,
        }
        metadata = self.manager.promote_candidate(
            candidate_model=_fit_toy_model(self.train_v1),
            candidate_metrics=metrics,
            training_df=self.train_v1,
            feature_columns=self.features,
            adaptive_sample_count=1,
            base_training_sample_count=3,
        )
        loaded = self.manager.get_current_metadata()
        self.assertEqual(loaded["version"], metadata["version"])
        self.assertEqual(loaded["metrics"]["f1_score"], 0.92)
        self.assertEqual(loaded["feature_columns"], self.features)
        self.assertEqual(loaded["training_size"], 4)
        self.assertEqual(loaded["adaptive_sample_count"], 1)
        self.assertEqual(loaded["base_training_sample_count"], 3)
        self.assertEqual(loaded["window_size"], WINDOW_SIZE)
        self.assertEqual(loaded["psi_threshold"], PSI_THRESHOLD)
        self.assertEqual(loaded["ks_alpha"], KS_ALPHA)
        self.assertEqual(
            loaded["performance_drop_threshold"],
            PERFORMANCE_DROP_THRESHOLD,
        )
        self.assertIn("deployment_time", loaded)
        self.assertTrue(Path(loaded["model_path"]).exists())
        self.assertTrue(Path(loaded["baseline_distribution_path"]).exists())

    def test_baseline_saved(self) -> None:
        self.manager.promote_candidate(
            candidate_model=_fit_toy_model(self.train_v1),
            candidate_metrics={"f1_score": 0.90},
            training_df=self.train_v1,
            feature_columns=self.features,
        )
        baseline = self.manager.get_current_baseline()
        self.assertEqual(list(baseline.columns), self.features)
        self.assertEqual(len(baseline), len(self.train_v1))
        pd.testing.assert_frame_equal(
            baseline.reset_index(drop=True),
            self.train_v1[self.features].reset_index(drop=True),
        )

    def test_previous_version(self) -> None:
        first = self.manager.promote_candidate(
            candidate_model=_fit_toy_model(self.train_v1),
            candidate_metrics={"f1_score": 0.90},
            training_df=self.train_v1,
            feature_columns=self.features,
        )
        second = self.manager.promote_candidate(
            candidate_model=_fit_toy_model(self.train_v2),
            candidate_metrics={"f1_score": 0.93},
            training_df=self.train_v2,
            feature_columns=self.features,
        )
        self.assertIsNone(first["previous_version"])
        self.assertEqual(second["previous_version"], "v1.0")
        self.assertEqual(
            self.manager.get_current_metadata()["previous_version"],
            "v1.0",
        )

    def test_promotion_reason(self) -> None:
        reason = {
            "psi_trigger": True,
            "ks_trigger": True,
            "performance_trigger": True,
            "average_psi": 0.31,
            "max_psi": 0.47,
            "current_f1": 0.91,
            "candidate_f1": 0.95,
        }
        metadata = self.manager.promote_candidate(
            candidate_model=_fit_toy_model(self.train_v1),
            candidate_metrics={"f1_score": 0.95},
            training_df=self.train_v1,
            feature_columns=self.features,
            promotion_reason=reason,
        )
        self.assertEqual(metadata["promotion_reason"], reason)
        self.assertEqual(
            self.manager.get_current_metadata()["promotion_reason"],
            reason,
        )

    def test_versioned_baseline_files(self) -> None:
        self.manager.promote_candidate(
            candidate_model=_fit_toy_model(self.train_v1),
            candidate_metrics={"f1_score": 0.90},
            training_df=self.train_v1,
            feature_columns=self.features,
        )
        self.manager.promote_candidate(
            candidate_model=_fit_toy_model(self.train_v2),
            candidate_metrics={"f1_score": 0.93},
            training_df=self.train_v2,
            feature_columns=self.features,
        )

        self.assertTrue(self.manager.versioned_baseline_path("v1.0").exists())
        self.assertTrue(self.manager.versioned_baseline_path("v1.1").exists())
        self.assertTrue((self.archive_dir / "baseline_v1.0.csv").exists())

        current = self.manager.get_current_baseline()
        versioned = pd.read_csv(self.manager.versioned_baseline_path("v1.1"))
        pd.testing.assert_frame_equal(current, versioned)

    def test_atomic_deployment(self) -> None:
        self.manager.promote_candidate(
            candidate_model=_fit_toy_model(self.train_v1),
            candidate_metrics={"f1_score": 0.90},
            training_df=self.train_v1,
            feature_columns=self.features,
        )
        before = self.manager.get_current_metadata()

        with patch.object(
            VersionManager,
            "_write_metadata",
            side_effect=OSError("simulated staging failure"),
        ):
            with self.assertRaises(OSError):
                self.manager.promote_candidate(
                    candidate_model=_fit_toy_model(self.train_v2),
                    candidate_metrics={"f1_score": 0.93},
                    training_df=self.train_v2,
                    feature_columns=self.features,
                )

        after = self.manager.get_current_metadata()
        self.assertEqual(after["version"], "v1.0")
        self.assertEqual(after["version"], before["version"])
        self.assertEqual(list(self.archive_dir.iterdir()), [])
        self.assertFalse((self.deployed_dir / ".staging").exists())


if __name__ == "__main__":
    unittest.main()
