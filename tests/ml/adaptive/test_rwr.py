"""Unit tests for Recent-Window Retraining (Experiment D)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.ml.adaptive import AdaptiveLearningPipeline, ModelComparator
from src.ml.adaptive.retraining_engine import RetrainingEngine
from src.ml.adaptive.rwr import select_recent_adaptive_window, tier_counts_in_index_range
from src.ml.adaptive.sliding_window import SlidingWindowManager
from src.ml.adaptive.version_manager import VersionManager


def _adaptive_frame(n: int, *, start_index: int = 0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "url": [f"https://example.test/{start_index + i}" for i in range(n)],
            "verified_label": [i % 2 for i in range(n)],
            "feat_a": np.arange(start_index, start_index + n, dtype=float),
            "feat_b": np.ones(n),
        }
    )


def _drift_decision(*, detected: bool) -> dict[str, Any]:
    return {
        "drift_detected": detected,
        "psi": {"average_psi": 0.3 if detected else 0.01},
        "ks": {"average_ks": 0.4 if detected else 0.05},
        "performance": {"f1_score": 0.8},
        "psi_trigger": detected,
        "ks_trigger": detected,
        "performance_trigger": detected,
        "reason": "Adaptive retraining recommended" if detected else "No drift",
    }


class _StubDrift:
    def __init__(self, decision: dict[str, Any]) -> None:
        self.decision = decision

    def detect_drift(self, **_: Any) -> dict[str, Any]:
        return self.decision


class _CapturingRetrain:
    """Records adaptive rows passed to candidate training."""

    def __init__(self, *, f1: float = 0.80) -> None:
        self.f1 = f1
        self.adaptive_frames: list[pd.DataFrame] = []

    def train_candidate_model(self, **kwargs: Any) -> dict[str, Any]:
        adaptive = kwargs.get("adaptive_dataset_df")
        if isinstance(adaptive, pd.DataFrame):
            self.adaptive_frames.append(adaptive.copy())
        model = DecisionTreeClassifier(max_depth=1, random_state=0)
        model.fit([[0.0], [1.0]], [0, 1])
        return {
            "candidate_model": model,
            "metrics": {
                "accuracy": self.f1,
                "precision": self.f1,
                "recall": self.f1,
                "f1_score": self.f1,
                "roc_auc": self.f1,
            },
            "training_size": len(kwargs.get("original_training_df", []))
            + len(adaptive if isinstance(adaptive, pd.DataFrame) else []),
            "adaptive_sample_count": len(adaptive) if isinstance(adaptive, pd.DataFrame) else 0,
            "model_family": "XGBoost",
        }


class RWRWindowSelectionTests(unittest.TestCase):
    """Tests for ``select_recent_adaptive_window``."""

    WINDOW = 10_000

    def test_adaptive_size_less_than_window(self) -> None:
        frame = _adaptive_frame(500)
        windowed, audit = select_recent_adaptive_window(frame, self.WINDOW)
        self.assertEqual(len(windowed), 500)
        self.assertEqual(audit["rwr_used_count"], 500)
        self.assertEqual(audit["adaptive_total_count"], 500)
        self.assertEqual(audit["window_start_index"], 0)
        self.assertEqual(audit["window_end_index"], 499)

    def test_adaptive_size_equals_window(self) -> None:
        frame = _adaptive_frame(self.WINDOW)
        windowed, audit = select_recent_adaptive_window(frame, self.WINDOW)
        self.assertEqual(len(windowed), self.WINDOW)
        self.assertEqual(audit["rwr_used_count"], self.WINDOW)
        self.assertEqual(audit["window_start_index"], 0)
        self.assertEqual(audit["newest_sample_index"], self.WINDOW - 1)

    def test_adaptive_size_greater_than_window(self) -> None:
        total = self.WINDOW + 2_500
        frame = _adaptive_frame(total)
        windowed, audit = select_recent_adaptive_window(frame, self.WINDOW)
        self.assertEqual(len(windowed), self.WINDOW)
        self.assertEqual(audit["rwr_used_count"], self.WINDOW)
        self.assertEqual(audit["window_start_index"], 2_500)
        self.assertEqual(audit["window_end_index"], total - 1)

    def test_oldest_observations_leave_window(self) -> None:
        total = 15_000
        frame = _adaptive_frame(total)
        windowed, audit = select_recent_adaptive_window(frame, self.WINDOW)
        self.assertNotIn("https://example.test/0", windowed["url"].tolist())
        self.assertNotIn("https://example.test/4999", windowed["url"].tolist())
        self.assertEqual(audit["oldest_sample_index"], 5_000)

    def test_newest_observations_remain(self) -> None:
        total = 15_000
        frame = _adaptive_frame(total)
        windowed, _ = select_recent_adaptive_window(frame, self.WINDOW)
        self.assertEqual(windowed.iloc[-1]["url"], "https://example.test/14999")
        self.assertEqual(windowed.iloc[0]["url"], "https://example.test/5000")

    def test_tier_transitions_in_index_range(self) -> None:
        boundaries = [
            ("easy", 0, 10_000),
            ("medium", 10_000, 20_000),
            ("hard", 20_000, 30_000),
        ]
        # Window spans Easy tail + Medium head
        counts = tier_counts_in_index_range(9_500, 10_499, boundaries)
        self.assertEqual(counts["easy"], 500)
        self.assertEqual(counts["medium"], 500)
        self.assertEqual(counts["hard"], 0)
        # Hard-only window
        hard_only = tier_counts_in_index_range(25_000, 29_999, boundaries)
        self.assertEqual(hard_only["hard"], 5_000)
        self.assertEqual(hard_only["easy"], 0)


class RWRProtocolTests(unittest.TestCase):
    """Pipeline-level RWR protocol checks."""

    def test_original_training_rows_unchanged(self) -> None:
        original = _adaptive_frame(20)
        original = original.rename(columns={"verified_label": "label"})
        adaptive = _adaptive_frame(30, start_index=100)
        engine = RetrainingEngine(enable_ppaw=False)
        before = original.copy(deep=True)
        engine.train_candidate_model(
            original_training_df=original,
            adaptive_dataset_df=adaptive,
            validation_df=original.head(5),
            feature_columns=["feat_a", "feat_b"],
            target_column="label",
        )
        pd.testing.assert_frame_equal(original, before)

    def test_ppaw_disabled_for_experiment_d(self) -> None:
        engine = RetrainingEngine(enable_ppaw=False)
        self.assertFalse(engine.enable_ppaw)
        result = engine.train_candidate_model(
            original_training_df=_adaptive_frame(10).rename(columns={"verified_label": "label"}),
            adaptive_dataset_df=_adaptive_frame(5),
            validation_df=_adaptive_frame(4).rename(columns={"verified_label": "label"}),
            feature_columns=["feat_a", "feat_b"],
            target_column="label",
        )
        self.assertIsNone(result.get("ppaw"))

    def test_promotion_rule_unchanged(self) -> None:
        comparator = ModelComparator()
        current = {"f1_score": 0.90}
        better = {"f1_score": 0.91}
        worse = {"f1_score": 0.89, "accuracy": 0.99}
        self.assertTrue(comparator.compare_models(current, better)["candidate_is_better"])
        self.assertFalse(comparator.compare_models(current, worse)["candidate_is_better"])
        self.assertAlmostEqual(
            comparator.compare_models(current, worse)["improvement"],
            -0.01,
        )

    def test_adaptive_history_remains_complete_under_rwr(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        features = ["feat_a", "feat_b"]
        original = pd.DataFrame(
            {
                "feat_a": [1.0, 2.0],
                "feat_b": [0.0, 1.0],
                "label": [0, 1],
            }
        )
        validation = original.copy()
        vm = VersionManager(deployed_dir=root / "deployed", archive_dir=root / "archive")
        capture = _CapturingRetrain(f1=0.75)
        pipeline = AdaptiveLearningPipeline(
            version_manager=vm,
            drift_detector=_StubDrift(_drift_decision(detected=True)),  # type: ignore[arg-type]
            retraining_engine=capture,  # type: ignore[arg-type]
            model_comparator=ModelComparator(),
            sliding_window=SlidingWindowManager(window_size=3),
            persist_experiment_artefacts=False,
            feature_columns=features,
            target_column="label",
            enable_rwr=True,
            rwr_window_size=3,
            enable_magg=False,
        )
        for i in range(8):
            rec = pipeline.process_prediction(
                url=f"https://rwr.test/{i}",
                features={"feat_a": float(i), "feat_b": 0.0},
                prediction=i % 2,
                probability=0.7,
                model_version="v0",
            )
            pipeline.verify_prediction(rec, true_label=i % 2)

        status = pipeline.evaluate_adaptive_cycle(
            original,
            validation,
            baseline_metrics={"f1_score": 0.95},
        )
        self.assertTrue(status["retraining_triggered"])
        self.assertEqual(pipeline.adaptive_dataset.size(), 8)
        self.assertEqual(status["adaptive_dataset_size"], 8)
        rwr = status["rwr"]
        self.assertEqual(rwr["adaptive_total_count"], 8)
        self.assertEqual(rwr["rwr_used_count"], 3)
        self.assertEqual(len(capture.adaptive_frames[-1]), 3)
        full = pipeline._adaptive_dataset_frame()
        self.assertEqual(len(full), 8)


class RWRSmokeTest(unittest.TestCase):
    """Minimal end-to-end RWR smoke (stub retrain, no full D-dev)."""

    def test_rwr_smoke_pipeline_cycle(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        vm = VersionManager(deployed_dir=root / "deployed", archive_dir=root / "archive")
        capture = _CapturingRetrain(f1=0.70)
        pipeline = AdaptiveLearningPipeline(
            version_manager=vm,
            drift_detector=_StubDrift(_drift_decision(detected=True)),  # type: ignore[arg-type]
            retraining_engine=capture,  # type: ignore[arg-type]
            model_comparator=ModelComparator(),
            sliding_window=SlidingWindowManager(window_size=3),
            persist_experiment_artefacts=False,
            feature_columns=["feat_a", "feat_b"],
            target_column="label",
            enable_rwr=True,
            rwr_window_size=2,
            enable_magg=False,
        )
        original = pd.DataFrame({"feat_a": [1.0], "feat_b": [0.0], "label": [0]})
        validation = original.copy()
        for i in range(5):
            rec = pipeline.process_prediction(
                url=f"https://smoke/{i}",
                features={"feat_a": float(i), "feat_b": 0.0},
                prediction=0,
                probability=0.5,
                model_version="v0",
            )
            pipeline.verify_prediction(rec, true_label=0)
        status = pipeline.evaluate_adaptive_cycle(
            original,
            validation,
            baseline_metrics={"f1_score": 0.99},
        )
        self.assertIn("rwr", status)
        self.assertTrue(status["enable_rwr"])
        self.assertEqual(status["rwr"]["rwr_used_count"], 2)
        self.assertEqual(pipeline.adaptive_dataset.size(), 5)


if __name__ == "__main__":
    unittest.main()
