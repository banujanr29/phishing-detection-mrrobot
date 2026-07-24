"""Unit tests for Dual-Distribution Adaptive Promotion (Experiment E)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.ml.adaptive.ddap import (
    DDAPConfig,
    DDAPRegistry,
    VerifiedStreamSample,
    audit_leakage,
    ddap_promotion_decision,
)
from src.ml.adaptive.model_comparator import ModelComparator
from src.ml.adaptive.retraining_engine import RetrainingEngine
from src.ml.constants import MODEL_FEATURE_COLUMNS, TARGET_COLUMN
from src.ml.experiment_e import DEFAULT_E_PROTOCOL, _NeverPromoteComparator


def _sample(
    *,
    pid: str,
    g: int,
    label: int = 0,
) -> VerifiedStreamSample:
    feats = {name: float(g % 3) for name in MODEL_FEATURE_COLUMNS}
    return VerifiedStreamSample(
        prediction_id=pid,
        global_stream_index=g,
        tier="easy",
        row_in_tier=g,
        url=f"https://example.test/{g}",
        features=feats,
        verified_label=label,
        prediction=label,
        probability=0.6,
        model_version="v1.0",
    )


def _val_frame(n: int = 20) -> pd.DataFrame:
    rows = []
    for i in range(n):
        row = {name: float(i % 2) for name in MODEL_FEATURE_COLUMNS}
        row[TARGET_COLUMN] = i % 2
        rows.append(row)
    return pd.DataFrame(rows)


class DDAPRegistryTests(unittest.TestCase):
    def test_holdout_never_in_training_window(self) -> None:
        reg = DDAPRegistry()
        for g in range(10):
            reg.append_verified_sample(_sample(pid=f"p{g}", g=g))
        pending = reg.register_pending_evaluation(
            tier="easy",
            cycle_index=1,
            train_end_global_index=4,
            holdout_size=3,
            training_prediction_ids=frozenset(f"p{i}" for i in range(5)),
            candidate_model=DecisionTreeClassifier(max_depth=1),
            deployed_model_version="v1.0",
        )
        for g in range(5, 8):
            reg.append_verified_sample(_sample(pid=f"p{g}", g=g))
        train_ids = set(reg.build_rwr_training_frame(4, 100)[0]["prediction_id"])
        holdout_ids = pending.holdout_prediction_ids
        self.assertEqual(train_ids & holdout_ids, set())

    def test_overlap_count_zero(self) -> None:
        reg = DDAPRegistry()
        for g in range(8):
            reg.append_verified_sample(_sample(pid=f"x{g}", g=g))
        pending = reg.register_pending_evaluation(
            tier="easy",
            cycle_index=1,
            train_end_global_index=3,
            holdout_size=3,
            training_prediction_ids=frozenset(f"x{i}" for i in range(4)),
            candidate_model=DecisionTreeClassifier(max_depth=1),
            deployed_model_version="v1.0",
        )
        for g in range(4, 7):
            reg.append_verified_sample(_sample(pid=f"x{g}", g=g))
        audit = audit_leakage(pending)
        self.assertEqual(audit.overlap_count, 0)
        self.assertTrue(audit.valid)

    def test_future_labels_not_in_training(self) -> None:
        reg = DDAPRegistry()
        for g in range(6):
            reg.append_verified_sample(_sample(pid=f"f{g}", g=g))
        reg.register_pending_evaluation(
            tier="easy",
            cycle_index=1,
            train_end_global_index=2,
            holdout_size=2,
            training_prediction_ids=frozenset("f0 f1 f2".split()),
            candidate_model=DecisionTreeClassifier(max_depth=1),
            deployed_model_version="v1.0",
        )
        eligible = reg.training_eligible_samples(2)
        self.assertTrue(all(s.global_stream_index <= 2 for s in eligible))
        self.assertFalse(any(s.prediction_id in {"f3", "f4"} for s in eligible))

    def test_holdout_becomes_eligible_after_evaluation(self) -> None:
        reg = DDAPRegistry()
        for g in range(7):
            reg.append_verified_sample(_sample(pid=f"h{g}", g=g))
        pending = reg.register_pending_evaluation(
            tier="easy",
            cycle_index=1,
            train_end_global_index=2,
            holdout_size=3,
            training_prediction_ids=frozenset("h0 h1 h2".split()),
            candidate_model=DecisionTreeClassifier(max_depth=1),
            deployed_model_version="v1.0",
        )
        for g in range(3, 6):
            reg.append_verified_sample(_sample(pid=f"h{g}", g=g))
        pending.status = "evaluated"
        eligible = reg.training_eligible_samples(6)
        ids = {s.prediction_id for s in eligible}
        self.assertIn("h5", ids)

    def test_historical_validation_unchanged_protocol(self) -> None:
        self.assertIn("delta", DEFAULT_E_PROTOCOL.promotion_rule)
        self.assertEqual(DEFAULT_E_PROTOCOL.decision_threshold, 0.5)


class DDAPPromotionRuleTests(unittest.TestCase):
    def _metrics(self, f1: float) -> dict[str, Any]:
        return {
            "f1": f1,
            "accuracy": f1,
            "precision": f1,
            "recall": f1,
            "true_negative": 10,
            "false_positive": 1,
            "false_negative": 1,
            "true_positive": 5,
        }

    def _audit(self) -> Any:
        from src.ml.adaptive.ddap import LeakageAuditResult

        return LeakageAuditResult(
            eval_id="e1",
            overlap_count=0,
            overlapping_prediction_ids=(),
            training_row_count=5,
            holdout_row_count=3,
            training_start_index=0,
            training_end_index=4,
            holdout_start_index=5,
            holdout_end_index=7,
            valid=True,
        )

    def test_recent_failure_blocks_promotion(self) -> None:
        cfg = DDAPConfig(stability_f1_tolerance=0.01)
        decision = ddap_promotion_decision(
            audit=self._audit(),
            dep_hist=self._metrics(0.9),
            cand_hist=self._metrics(0.895),
            dep_recent=self._metrics(0.8),
            cand_recent=self._metrics(0.75),
            config=cfg,
        )
        self.assertFalse(decision.recent_pass)
        self.assertFalse(decision.promoted)

    def test_stability_failure_blocks_promotion(self) -> None:
        cfg = DDAPConfig(stability_f1_tolerance=0.001)
        decision = ddap_promotion_decision(
            audit=self._audit(),
            dep_hist=self._metrics(0.9),
            cand_hist=self._metrics(0.88),
            dep_recent=self._metrics(0.7),
            cand_recent=self._metrics(0.85),
            config=cfg,
        )
        self.assertTrue(decision.recent_pass)
        self.assertFalse(decision.stability_pass)
        self.assertFalse(decision.promoted)

    def test_both_pass_permits_promotion(self) -> None:
        cfg = DDAPConfig(stability_f1_tolerance=0.05)
        decision = ddap_promotion_decision(
            audit=self._audit(),
            dep_hist=self._metrics(0.9),
            cand_hist=self._metrics(0.895),
            dep_recent=self._metrics(0.7),
            cand_recent=self._metrics(0.75),
            config=cfg,
        )
        self.assertTrue(decision.promoted)

    def test_leakage_invalidates_evaluation(self) -> None:
        from src.ml.adaptive.ddap import LeakageAuditResult

        bad = LeakageAuditResult(
            eval_id="bad",
            overlap_count=2,
            overlapping_prediction_ids=("a", "b"),
            training_row_count=5,
            holdout_row_count=3,
            training_start_index=0,
            training_end_index=4,
            holdout_start_index=5,
            holdout_end_index=7,
            valid=False,
        )
        decision = ddap_promotion_decision(
            audit=bad,
            dep_hist=self._metrics(0.9),
            cand_hist=self._metrics(0.95),
            dep_recent=self._metrics(0.7),
            cand_recent=self._metrics(0.95),
            config=DDAPConfig(),
        )
        self.assertFalse(decision.valid)
        self.assertFalse(decision.promoted)


class DDAPFrozenProtocolTests(unittest.TestCase):
    def test_ppaw_disabled(self) -> None:
        engine = RetrainingEngine(enable_ppaw=False)
        self.assertFalse(engine.enable_ppaw)

    def test_decision_threshold_unchanged(self) -> None:
        self.assertEqual(DEFAULT_E_PROTOCOL.decision_threshold, 0.5)

    def test_fe_v2_contract_unchanged(self) -> None:
        self.assertEqual(DEFAULT_E_PROTOCOL.feature_engineering_contract, "fe_v2_canonical")
        self.assertEqual(len(MODEL_FEATURE_COLUMNS), 18)

    def test_xgboost_model_family(self) -> None:
        self.assertEqual(DEFAULT_E_PROTOCOL.model_family, "XGBoost")

    def test_rwr_window_default(self) -> None:
        self.assertEqual(DEFAULT_E_PROTOCOL.rwr_window_size, 10_000)

    def test_pipeline_promotion_disabled(self) -> None:
        comp = _NeverPromoteComparator()
        result = comp.compare_models({"f1_score": 0.5}, {"f1_score": 0.99})
        self.assertFalse(result["candidate_is_better"])

    def test_identical_recent_evaluation_rows(self) -> None:
        from src.ml.adaptive.ddap import evaluate_dual_distribution

        def _fit_model() -> DecisionTreeClassifier:
            df = _val_frame(12)
            x = df[list(MODEL_FEATURE_COLUMNS)]
            y = df[TARGET_COLUMN]
            m = DecisionTreeClassifier(max_depth=2, random_state=0)
            m.fit(x, y)
            return m

        holdout = _val_frame(8)
        cfg = DDAPConfig()
        _, _, dep_r, cand_r = evaluate_dual_distribution(
            deployed_model=_fit_model(),
            candidate_model=_fit_model(),
            historical_validation_df=_val_frame(10),
            holdout_frame=holdout,
            config=cfg,
        )
        self.assertEqual(dep_r["n_samples"], cand_r["n_samples"])
        self.assertEqual(dep_r["n_samples"], len(holdout))


if __name__ == "__main__":
    unittest.main()
