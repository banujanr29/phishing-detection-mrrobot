"""Dual-Distribution Adaptive Promotion (DDAP) — Experiment E core logic.

Separates candidate training (past eligible adaptive samples) from recent
holdout evaluation (future unseen block). Promotion requires plasticity on
recent holdout AND historical stability within a pre-registered tolerance.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.ml.adaptive.rwr import select_recent_adaptive_window
from src.ml.constants import MODEL_FEATURE_COLUMNS, TARGET_COLUMN
from src.ml.nb09_experiment import metrics_from_arrays

@dataclass(frozen=True)
class DDAPConfig:
    """Frozen Experiment E-dev protocol parameters (pre-registered)."""

    rwr_window_size: int = 10_000
    recent_holdout_size: int = 500
    stability_f1_tolerance: float = 0.004945
    decision_threshold: float = 0.5
    enable_fpr_guard: bool = False
    stability_fpr_tolerance: float | None = None


@dataclass
class VerifiedStreamSample:
    """One verified stream observation with DDAP bookkeeping."""

    prediction_id: str
    global_stream_index: int
    tier: str
    row_in_tier: int
    url: str
    features: dict[str, float]
    verified_label: int
    prediction: int
    probability: float
    model_version: str


@dataclass
class PendingDDAPEvaluation:
    """Candidate awaiting recent holdout completion."""

    eval_id: str
    tier: str
    cycle_index: int
    train_end_global_index: int
    holdout_start_global_index: int
    holdout_end_global_index: int
    training_prediction_ids: frozenset[str]
    holdout_prediction_ids: set[str] = field(default_factory=set)
    candidate_model: Any | None = None
    deployed_model_version: str = ""
    status: str = "pending"  # pending | evaluated | invalid


@dataclass(frozen=True)
class LeakageAuditResult:
    """Train/holdout separation audit."""

    eval_id: str
    overlap_count: int
    overlapping_prediction_ids: tuple[str, ...]
    training_row_count: int
    holdout_row_count: int
    training_start_index: int
    training_end_index: int
    holdout_start_index: int
    holdout_end_index: int
    valid: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "eval_id": self.eval_id,
            "overlap_count": self.overlap_count,
            "overlapping_prediction_ids": list(self.overlapping_prediction_ids),
            "training_row_count": self.training_row_count,
            "holdout_row_count": self.holdout_row_count,
            "training_start_index": self.training_start_index,
            "training_end_index": self.training_end_index,
            "holdout_start_index": self.holdout_start_index,
            "holdout_end_index": self.holdout_end_index,
            "valid": self.valid,
        }


@dataclass(frozen=True)
class DDAPPromotionDecision:
    """Outcome of dual-distribution promotion evaluation."""

    eval_id: str
    valid: bool
    recent_pass: bool
    stability_pass: bool
    promoted: bool
    deployed_historical_f1: float
    candidate_historical_f1: float
    deployed_recent_f1: float
    candidate_recent_f1: float
    delta_historical_f1: float
    delta_recent_f1: float
    rejection_reason: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "eval_id": self.eval_id,
            "valid": self.valid,
            "recent_pass": self.recent_pass,
            "stability_pass": self.stability_pass,
            "promoted": self.promoted,
            "deployed_historical_f1": self.deployed_historical_f1,
            "candidate_historical_f1": self.candidate_historical_f1,
            "deployed_recent_f1": self.deployed_recent_f1,
            "candidate_recent_f1": self.candidate_recent_f1,
            "delta_historical_f1": self.delta_historical_f1,
            "delta_recent_f1": self.delta_recent_f1,
            "rejection_reason": self.rejection_reason,
        }


class DDAPRegistry:
    """Tracks verified stream samples, holdout reservations, and pending evals."""

    def __init__(self) -> None:
        self.samples: list[VerifiedStreamSample] = []
        self.pending_evaluations: list[PendingDDAPEvaluation] = []
        self._prediction_ids: set[str] = set()

    def append_verified_sample(self, sample: VerifiedStreamSample) -> bool:
        if sample.prediction_id in self._prediction_ids:
            return False
        self.samples.append(sample)
        self._prediction_ids.add(sample.prediction_id)
        for pending in self.pending_evaluations:
            if pending.status != "pending":
                continue
            if (
                pending.holdout_start_global_index
                <= sample.global_stream_index
                <= pending.holdout_end_global_index
            ):
                pending.holdout_prediction_ids.add(sample.prediction_id)
        return True

    def is_in_active_holdout(self, global_stream_index: int) -> bool:
        for pending in self.pending_evaluations:
            if pending.status != "pending":
                continue
            if (
                pending.holdout_start_global_index
                <= global_stream_index
                <= pending.holdout_end_global_index
            ):
                return True
        return False

    def training_eligible_samples(self, train_end_global_index: int) -> list[VerifiedStreamSample]:
        """Return adaptive samples eligible for candidate training at ``train_end``."""
        eligible: list[VerifiedStreamSample] = []
        for sample in self.samples:
            if sample.global_stream_index > train_end_global_index:
                continue
            if self._is_holdout_for_unevaluated_pending(sample.global_stream_index):
                continue
            eligible.append(sample)
        return eligible

    def _is_holdout_for_unevaluated_pending(self, global_stream_index: int) -> bool:
        for pending in self.pending_evaluations:
            if pending.status != "pending":
                continue
            if (
                pending.holdout_start_global_index
                <= global_stream_index
                <= pending.holdout_end_global_index
            ):
                return True
        return False

    def register_pending_evaluation(
        self,
        *,
        tier: str,
        cycle_index: int,
        train_end_global_index: int,
        holdout_size: int,
        training_prediction_ids: Sequence[str],
        candidate_model: Any,
        deployed_model_version: str,
    ) -> PendingDDAPEvaluation:
        holdout_start = int(train_end_global_index) + 1
        holdout_end = int(train_end_global_index) + int(holdout_size)
        pending = PendingDDAPEvaluation(
            eval_id=str(uuid.uuid4()),
            tier=tier,
            cycle_index=cycle_index,
            train_end_global_index=int(train_end_global_index),
            holdout_start_global_index=holdout_start,
            holdout_end_global_index=holdout_end,
            training_prediction_ids=frozenset(training_prediction_ids),
            candidate_model=candidate_model,
            deployed_model_version=deployed_model_version,
            status="pending",
        )
        self.pending_evaluations.append(pending)
        return pending

    def ready_evaluations(self, global_stream_index: int) -> list[PendingDDAPEvaluation]:
        ready: list[PendingDDAPEvaluation] = []
        for pending in self.pending_evaluations:
            if pending.status != "pending":
                continue
            if global_stream_index >= pending.holdout_end_global_index:
                if len(pending.holdout_prediction_ids) != (
                    pending.holdout_end_global_index
                    - pending.holdout_start_global_index
                    + 1
                ):
                    pending.status = "invalid"
                    continue
                ready.append(pending)
        return ready

    def holdout_samples(self, pending: PendingDDAPEvaluation) -> list[VerifiedStreamSample]:
        ids = pending.holdout_prediction_ids
        rows = [s for s in self.samples if s.prediction_id in ids]
        rows.sort(key=lambda s: s.global_stream_index)
        return rows

    def samples_to_frame(self, samples: Sequence[VerifiedStreamSample]) -> pd.DataFrame:
        if not samples:
            return pd.DataFrame(
                columns=[*MODEL_FEATURE_COLUMNS, TARGET_COLUMN, "url", "prediction_id"]
            )
        rows: list[dict[str, Any]] = []
        for sample in samples:
            row = {name: float(sample.features[name]) for name in MODEL_FEATURE_COLUMNS}
            row[TARGET_COLUMN] = int(sample.verified_label)
            row["url"] = sample.url
            row["prediction_id"] = sample.prediction_id
            rows.append(row)
        return pd.DataFrame(rows)

    def build_rwr_training_frame(
        self,
        train_end_global_index: int,
        rwr_window_size: int,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        eligible = self.training_eligible_samples(train_end_global_index)
        frame = self.samples_to_frame(eligible)
        windowed, audit = select_recent_adaptive_window(frame, rwr_window_size)
        audit = dict(audit)
        audit["eligible_adaptive_count"] = len(eligible)
        audit["train_end_global_index"] = int(train_end_global_index)
        return windowed, audit


def audit_leakage(pending: PendingDDAPEvaluation) -> LeakageAuditResult:
    """Assert train/holdout separation by ``prediction_id``."""
    overlap = set(pending.training_prediction_ids) & set(pending.holdout_prediction_ids)
    return LeakageAuditResult(
        eval_id=pending.eval_id,
        overlap_count=len(overlap),
        overlapping_prediction_ids=tuple(sorted(overlap)),
        training_row_count=len(pending.training_prediction_ids),
        holdout_row_count=len(pending.holdout_prediction_ids),
        training_start_index=0,
        training_end_index=pending.train_end_global_index,
        holdout_start_index=pending.holdout_start_global_index,
        holdout_end_index=pending.holdout_end_global_index,
        valid=len(overlap) == 0,
    )


def evaluate_model_on_frame(
    model: Any,
    frame: pd.DataFrame,
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Score a feature frame and return the standard metric bundle."""
    if frame.empty:
        return metrics_from_arrays(
            np.asarray([], dtype=int),
            np.asarray([], dtype=int),
            np.asarray([], dtype=float),
        )
    x = frame.loc[:, list(MODEL_FEATURE_COLUMNS)]
    y = frame[TARGET_COLUMN].astype(int).to_numpy()
    proba = np.asarray(model.predict_proba(x)[:, 1], dtype=float)
    pred = (proba >= threshold).astype(int)
    return metrics_from_arrays(y, pred, proba)


def evaluate_dual_distribution(
    *,
    deployed_model: Any,
    candidate_model: Any,
    historical_validation_df: pd.DataFrame,
    holdout_frame: pd.DataFrame,
    config: DDAPConfig,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Evaluate deployed and candidate in both worlds."""
    dep_hist = evaluate_model_on_frame(
        deployed_model, historical_validation_df, threshold=config.decision_threshold
    )
    cand_hist = evaluate_model_on_frame(
        candidate_model, historical_validation_df, threshold=config.decision_threshold
    )
    dep_recent = evaluate_model_on_frame(
        deployed_model, holdout_frame, threshold=config.decision_threshold
    )
    cand_recent = evaluate_model_on_frame(
        candidate_model, holdout_frame, threshold=config.decision_threshold
    )
    return dep_hist, cand_hist, dep_recent, cand_recent


def ddap_promotion_decision(
    *,
    audit: LeakageAuditResult,
    dep_hist: Mapping[str, Any],
    cand_hist: Mapping[str, Any],
    dep_recent: Mapping[str, Any],
    cand_recent: Mapping[str, Any],
    config: DDAPConfig,
) -> DDAPPromotionDecision:
    """Apply pre-registered dual-distribution promotion rule."""
    if not audit.valid:
        return DDAPPromotionDecision(
            eval_id=audit.eval_id,
            valid=False,
            recent_pass=False,
            stability_pass=False,
            promoted=False,
            deployed_historical_f1=float(dep_hist.get("f1", 0.0)),
            candidate_historical_f1=float(cand_hist.get("f1", 0.0)),
            deployed_recent_f1=float(dep_recent.get("f1", 0.0)),
            candidate_recent_f1=float(cand_recent.get("f1", 0.0)),
            delta_historical_f1=float(cand_hist.get("f1", 0.0) - dep_hist.get("f1", 0.0)),
            delta_recent_f1=float(cand_recent.get("f1", 0.0) - dep_recent.get("f1", 0.0)),
            rejection_reason="leakage_audit_failed",
        )

    dep_hf1 = float(dep_hist["f1"])
    cand_hf1 = float(cand_hist["f1"])
    dep_rf1 = float(dep_recent["f1"])
    cand_rf1 = float(cand_recent["f1"])
    delta_h = cand_hf1 - dep_hf1
    delta_r = cand_rf1 - dep_rf1

    recent_pass = cand_rf1 > dep_rf1
    stability_pass = cand_hf1 >= (dep_hf1 - config.stability_f1_tolerance)

    if config.enable_fpr_guard and config.stability_fpr_tolerance is not None:
        dep_tn = float(dep_hist["true_negative"])
        dep_fp = float(dep_hist["false_positive"])
        cand_fp = float(cand_hist["false_positive"])
        cand_tn = float(cand_hist["true_negative"])
        dep_fpr = dep_fp / (dep_fp + dep_tn) if (dep_fp + dep_tn) else 0.0
        cand_fpr = cand_fp / (cand_fp + cand_tn) if (cand_fp + cand_tn) else 0.0
        if cand_fpr > dep_fpr + float(config.stability_fpr_tolerance):
            stability_pass = False

    promoted = bool(recent_pass and stability_pass)
    reason: str | None = None
    if not recent_pass and not stability_pass:
        reason = "recent_and_stability_failed"
    elif not recent_pass:
        reason = "recent_failed"
    elif not stability_pass:
        reason = "stability_failed"

    return DDAPPromotionDecision(
        eval_id=audit.eval_id,
        valid=True,
        recent_pass=recent_pass,
        stability_pass=stability_pass,
        promoted=promoted,
        deployed_historical_f1=dep_hf1,
        candidate_historical_f1=cand_hf1,
        deployed_recent_f1=dep_rf1,
        candidate_recent_f1=cand_rf1,
        delta_historical_f1=delta_h,
        delta_recent_f1=delta_r,
        rejection_reason=reason,
    )


def metrics_to_row(prefix: str, metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten metrics dict with a prefix."""
    return {
        f"{prefix}_accuracy": metrics.get("accuracy"),
        f"{prefix}_precision": metrics.get("precision"),
        f"{prefix}_recall": metrics.get("recall"),
        f"{prefix}_f1": metrics.get("f1"),
        f"{prefix}_roc_auc": metrics.get("roc_auc"),
        f"{prefix}_pr_auc": metrics.get("pr_auc"),
        f"{prefix}_tp": metrics.get("true_positive"),
        f"{prefix}_tn": metrics.get("true_negative"),
        f"{prefix}_fp": metrics.get("false_positive"),
        f"{prefix}_fn": metrics.get("false_negative"),
    }


__all__ = [
    "DDAPConfig",
    "DDAPPromotionDecision",
    "DDAPRegistry",
    "LeakageAuditResult",
    "PendingDDAPEvaluation",
    "VerifiedStreamSample",
    "audit_leakage",
    "ddap_promotion_decision",
    "evaluate_dual_distribution",
    "evaluate_model_on_frame",
    "metrics_to_row",
]
