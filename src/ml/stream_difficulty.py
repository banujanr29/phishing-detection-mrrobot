"""Objective difficulty scoring for external URL samples (pre–Notebook 09).

This module does **not** construct Easy/Medium/Hard streams and does **not**
modify the adaptive learning protocol. It only quantifies how difficult each
external sample is relative to the FE v2 training support and the deployed
XGBoost champion, so Notebook 09 can later build progressive batches.

Recommended methodology (frozen for this artefact)
---------------------------------------------------
FE v2 Catalog features are mixed-type (binary keyword flags, skewed counts,
bounded ratios) and non-Gaussian. A single geometric distance in raw feature
space is therefore a weak scientific choice.

Difficulty is therefore defined as an equal-weight combination of:

1. **Distributional novelty** — Isolation Forest anomaly score fitted on the
   FE v2 training feature matrix (after standardisation). Higher = farther
   from the training support.
2. **Model uncertainty** — ``1 - confidence`` from the deployed XGBoost
   champion, where ``confidence = max(p, 1-p)``.

Composite::

    difficulty_score = 0.5 * novelty_percentile_vs_train + 0.5 * uncertainty

Both components and the composite are persisted so NB09 can ablate weights
without re-scoring.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.ml.constants import (
    FEATURE_ENGINEERING_CONTRACT,
    FEATURE_MATRIX_VERSION,
    MODEL_FEATURE_COLUMNS,
    PROJECT_ROOT,
    RANDOM_STATE,
    REPORTS_DIR,
    TRAIN_CSV_PATH,
)

logger = logging.getLogger(__name__)

STREAM_DIFFICULTY_REPORT_DIR: Path = REPORTS_DIR / "stream_difficulty"
DEFAULT_IF_N_ESTIMATORS: int = 200
DEFAULT_TRAIN_FIT_SAMPLE_SIZE: int = 100_000
NOVELTY_WEIGHT: float = 0.5
UNCERTAINTY_WEIGHT: float = 0.5


@dataclass(frozen=True)
class DifficultyMethodSpec:
    """Documented difficulty-scoring protocol for reproducibility."""

    method_id: str
    feature_engineering_contract: str
    feature_matrix_version: str
    feature_columns: tuple[str, ...]
    novelty_method: str
    uncertainty_method: str
    composite_formula: str
    novelty_weight: float
    uncertainty_weight: float
    isolation_forest_n_estimators: int
    train_fit_sample_size: int | None
    random_state: int
    scaler: str


DEFAULT_METHOD_SPEC = DifficultyMethodSpec(
    method_id="if_novelty_plus_xgb_uncertainty_v1",
    feature_engineering_contract=FEATURE_ENGINEERING_CONTRACT,
    feature_matrix_version=FEATURE_MATRIX_VERSION,
    feature_columns=tuple(MODEL_FEATURE_COLUMNS),
    novelty_method=(
        "IsolationForest on StandardScaler(FE v2 train features); "
        "novelty = -score_samples; novelty_percentile_vs_train = ECDF on train"
    ),
    uncertainty_method=(
        "Deployed XGBoost: confidence=max(p,1-p); uncertainty=1-confidence"
    ),
    composite_formula=(
        "difficulty_score = novelty_weight * novelty_percentile_vs_train "
        "+ uncertainty_weight * uncertainty"
    ),
    novelty_weight=NOVELTY_WEIGHT,
    uncertainty_weight=UNCERTAINTY_WEIGHT,
    isolation_forest_n_estimators=DEFAULT_IF_N_ESTIMATORS,
    train_fit_sample_size=DEFAULT_TRAIN_FIT_SAMPLE_SIZE,
    random_state=RANDOM_STATE,
    scaler="StandardScaler",
)


class StreamDifficultyScorer:
    """Fit reference novelty on training features and score external samples."""

    def __init__(
        self,
        *,
        feature_columns: Sequence[str] = MODEL_FEATURE_COLUMNS,
        n_estimators: int = DEFAULT_IF_N_ESTIMATORS,
        train_fit_sample_size: int | None = DEFAULT_TRAIN_FIT_SAMPLE_SIZE,
        novelty_weight: float = NOVELTY_WEIGHT,
        uncertainty_weight: float = UNCERTAINTY_WEIGHT,
        random_state: int = RANDOM_STATE,
    ) -> None:
        if abs(novelty_weight + uncertainty_weight - 1.0) > 1e-9:
            raise ValueError("novelty_weight + uncertainty_weight must equal 1.0.")
        self.feature_columns = tuple(feature_columns)
        self.n_estimators = int(n_estimators)
        self.train_fit_sample_size = train_fit_sample_size
        self.novelty_weight = float(novelty_weight)
        self.uncertainty_weight = float(uncertainty_weight)
        self.random_state = int(random_state)
        self.scaler = StandardScaler()
        self.isolation_forest = IsolationForest(
            n_estimators=self.n_estimators,
            contamination="auto",
            random_state=self.random_state,
            n_jobs=-1,
        )
        self._train_novelty_scores: np.ndarray | None = None
        self._fitted = False

    def fit_reference(
        self,
        train_features: pd.DataFrame,
        *,
        train_labels: pd.Series | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Fit scaler + Isolation Forest on FE v2 training features.

        Args:
            train_features: Training feature frame containing ``feature_columns``.
            train_labels: Optional labels for stratified subsample. When omitted,
                a simple random subsample is used.

        Returns:
            Fit summary (sizes, subsample policy).
        """
        frame = train_features.loc[:, list(self.feature_columns)].astype(float)
        n_full = len(frame)
        sample_size = self.train_fit_sample_size
        if sample_size is None or sample_size >= n_full:
            fit_frame = frame
            policy = "full_train"
        else:
            rng = np.random.default_rng(self.random_state)
            if train_labels is None:
                idx = rng.choice(n_full, size=int(sample_size), replace=False)
                policy = "random_subsample"
            else:
                labels = np.asarray(train_labels).ravel()
                if len(labels) != n_full:
                    raise ValueError("train_labels length must match train_features.")
                pos = np.flatnonzero(labels == 1)
                neg = np.flatnonzero(labels == 0)
                n_pos = int(round(sample_size * (len(pos) / n_full)))
                n_pos = min(max(n_pos, 1), len(pos))
                n_neg = min(max(sample_size - n_pos, 1), len(neg))
                chosen = np.concatenate(
                    [
                        rng.choice(pos, size=n_pos, replace=False),
                        rng.choice(neg, size=n_neg, replace=False),
                    ]
                )
                idx = rng.permutation(chosen)
                policy = "stratified_subsample"
            fit_frame = frame.iloc[idx].reset_index(drop=True)

        scaled = self.scaler.fit_transform(fit_frame.to_numpy(dtype=float))
        self.isolation_forest.fit(scaled)
        self._train_novelty_scores = -self.isolation_forest.score_samples(scaled)
        self._fitted = True
        summary = {
            "n_train_full": int(n_full),
            "n_train_fit": int(len(fit_frame)),
            "subsample_policy": policy,
            "n_estimators": self.n_estimators,
            "random_state": self.random_state,
        }
        logger.info("Fitted IsolationForest reference | %s", summary)
        return summary

    def score_features(
        self,
        features: pd.DataFrame,
        *,
        probabilities: np.ndarray,
        predictions: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Score external rows given FE v2 features and champion probabilities.

        Args:
            features: External feature frame with ``feature_columns``.
            probabilities: Positive-class probabilities aligned to ``features``.
            predictions: Optional hard labels; defaults to ``(p >= 0.5)``.

        Returns:
            Per-row difficulty metrics.
        """
        if not self._fitted or self._train_novelty_scores is None:
            raise RuntimeError("Call fit_reference() before score_features().")

        frame = features.loc[:, list(self.feature_columns)].astype(float)
        probs = np.asarray(probabilities, dtype=float).ravel()
        if len(frame) != len(probs):
            raise ValueError("features and probabilities length mismatch.")
        if predictions is None:
            preds = (probs >= 0.5).astype(int)
        else:
            preds = np.asarray(predictions, dtype=int).ravel()
            if len(preds) != len(frame):
                raise ValueError("predictions length mismatch.")

        scaled = self.scaler.transform(frame.to_numpy(dtype=float))
        novelty = -self.isolation_forest.score_samples(scaled)
        novelty_pct = _ecdf_percentiles(novelty, self._train_novelty_scores)
        confidence = np.maximum(probs, 1.0 - probs)
        uncertainty = 1.0 - confidence
        difficulty = (
            self.novelty_weight * novelty_pct + self.uncertainty_weight * uncertainty
        )

        return pd.DataFrame(
            {
                "predicted_label": preds,
                "prediction_probability": probs,
                "prediction_confidence": confidence,
                "uncertainty": uncertainty,
                "isolation_forest_novelty": novelty,
                "novelty_percentile_vs_train": novelty_pct,
                "difficulty_score": difficulty,
            }
        )

    def method_spec(self) -> DifficultyMethodSpec:
        """Return the method specification used by this scorer instance."""
        return DifficultyMethodSpec(
            method_id=DEFAULT_METHOD_SPEC.method_id,
            feature_engineering_contract=FEATURE_ENGINEERING_CONTRACT,
            feature_matrix_version=FEATURE_MATRIX_VERSION,
            feature_columns=self.feature_columns,
            novelty_method=DEFAULT_METHOD_SPEC.novelty_method,
            uncertainty_method=DEFAULT_METHOD_SPEC.uncertainty_method,
            composite_formula=DEFAULT_METHOD_SPEC.composite_formula,
            novelty_weight=self.novelty_weight,
            uncertainty_weight=self.uncertainty_weight,
            isolation_forest_n_estimators=self.n_estimators,
            train_fit_sample_size=self.train_fit_sample_size,
            random_state=self.random_state,
            scaler=DEFAULT_METHOD_SPEC.scaler,
        )

    def save(self, path: Path) -> None:
        """Persist fitted scaler / Isolation Forest / train novelty scores."""
        if not self._fitted:
            raise RuntimeError("Cannot save an unfitted scorer.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "scaler": self.scaler,
                "isolation_forest": self.isolation_forest,
                "train_novelty_scores": self._train_novelty_scores,
                "feature_columns": self.feature_columns,
                "novelty_weight": self.novelty_weight,
                "uncertainty_weight": self.uncertainty_weight,
                "method_spec": asdict(self.method_spec()),
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> StreamDifficultyScorer:
        """Load a previously fitted scorer."""
        payload = joblib.load(Path(path))
        spec = payload.get("method_spec", {})
        scorer = cls(
            feature_columns=payload["feature_columns"],
            n_estimators=int(
                spec.get(
                    "isolation_forest_n_estimators",
                    DEFAULT_IF_N_ESTIMATORS,
                )
            ),
            train_fit_sample_size=spec.get("train_fit_sample_size"),
            novelty_weight=float(payload["novelty_weight"]),
            uncertainty_weight=float(payload["uncertainty_weight"]),
            random_state=int(spec.get("random_state", RANDOM_STATE)),
        )
        scorer.scaler = payload["scaler"]
        scorer.isolation_forest = payload["isolation_forest"]
        scorer._train_novelty_scores = np.asarray(
            payload["train_novelty_scores"], dtype=float
        )
        scorer._fitted = True
        return scorer


def _ecdf_percentiles(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Empirical percentile of each value within a reference distribution."""
    ref = np.sort(np.asarray(reference, dtype=float))
    vals = np.asarray(values, dtype=float)
    # Fraction of reference scores <= value (higher novelty → higher percentile).
    ranks = np.searchsorted(ref, vals, side="right")
    return ranks.astype(float) / float(len(ref))


def load_training_feature_frame(
    train_csv: Path = TRAIN_CSV_PATH,
    *,
    feature_columns: Sequence[str] = MODEL_FEATURE_COLUMNS,
    target_column: str = "label",
) -> tuple[pd.DataFrame, pd.Series]:
    """Load FE v2 training features and labels for reference fitting."""
    usecols = [*feature_columns, target_column]
    frame = pd.read_csv(train_csv, usecols=usecols, low_memory=False)
    features = frame.loc[:, list(feature_columns)].astype(float)
    labels = frame[target_column].astype(int)
    return features, labels


def write_methodology_markdown(path: Path, *, spec: DifficultyMethodSpec) -> None:
    """Write a short methodology note for dissertation inclusion."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = f"""# Stream Difficulty Scoring Methodology

**Method ID:** `{spec.method_id}`  
**FE contract:** `{spec.feature_engineering_contract}` / matrix `{spec.feature_matrix_version}`  
**Generated (UTC):** {datetime.now(timezone.utc).isoformat()}

## Feature-space characteristics (FE v2)

Catalog v2 Approved features ({len(spec.feature_columns)}) mix:

- skewed count / length variables (`url_length`, `num_digits`, …)
- sparse binary keyword flags (`kw_*`)
- a collinear aggregate (`keyword_hit_count`)
- bounded ratios (`digit_ratio`, `alpha_ratio`)

The space is therefore **non-Gaussian**, **heterogeneous**, and **partially discrete**.

## Selected approach

Equal-weight combination of:

1. **Isolation Forest novelty** on standardised FE v2 training features  
   (`novelty_percentile_vs_train` via train ECDF)
2. **XGBoost uncertainty** (`1 - max(p, 1-p)`) from the deployed champion

Composite:

`{spec.composite_formula}`

## Why not alternatives (summary)

| Approach | Limitation for this project |
|----------|-----------------------------|
| Mahalanobis | Ill-conditioned with binaries/collinearity; Gaussian assumption violated |
| Scaled Euclidean | Ignores correlation; discrete flags distort geometry |
| LOF | Poor scalability on ~850k train; unstable with mixed types |
| Confidence alone | High-confidence errors look “easy”; ignores distributional shift |
| IF alone | Misses model-centric uncertainty on in-support but ambiguous URLs |

## Scope

Scores only. Does **not** assign Easy/Medium/Hard tiers and does **not** alter adaptive learning.
"""
    path.write_text(text, encoding="utf-8")


def summarise_difficulty_frame(frame: pd.DataFrame) -> dict[str, Any]:
    """Compute summary statistics for a scored difficulty table."""
    cols = [
        "difficulty_score",
        "novelty_percentile_vs_train",
        "uncertainty",
        "prediction_confidence",
        "isolation_forest_novelty",
    ]
    summary: dict[str, Any] = {"n_samples": int(len(frame))}
    for col in cols:
        if col not in frame.columns:
            continue
        series = frame[col].astype(float)
        summary[col] = {
            "mean": float(series.mean()),
            "std": float(series.std(ddof=0)),
            "min": float(series.min()),
            "p25": float(series.quantile(0.25)),
            "p50": float(series.quantile(0.50)),
            "p75": float(series.quantile(0.75)),
            "max": float(series.max()),
        }
    if "true_label" in frame.columns and "predicted_label" in frame.columns:
        summary["error_rate"] = float(
            (frame["true_label"].astype(int) != frame["predicted_label"].astype(int)).mean()
        )
    return summary


def dump_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write UTF-8 JSON with stable formatting."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)


__all__ = [
    "DEFAULT_METHOD_SPEC",
    "DifficultyMethodSpec",
    "STREAM_DIFFICULTY_REPORT_DIR",
    "StreamDifficultyScorer",
    "dump_json",
    "load_training_feature_frame",
    "summarise_difficulty_frame",
    "write_methodology_markdown",
]
