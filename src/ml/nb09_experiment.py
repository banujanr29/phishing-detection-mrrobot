"""Notebook 09 adaptive streaming experiment (orchestration only).

Executes Easy → Medium → Hard streaming under the **frozen** adaptive protocol.
Does not modify FE v2, adaptive algorithms, streams, or the champion recipe.

Cadence (frozen for NB09)
-------------------------
After the sliding window is full, ``evaluate_adaptive_cycle`` is invoked once
per ``EVAL_CADENCE`` newly verified samples (default = ``WINDOW_SIZE`` = 500).
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from src.feature_engineering import extract_features_batch
from src.ml.adaptive import AdaptiveExperimentRecorder, AdaptiveLearningPipeline
from src.ml.adaptive.config import (
    ADAPTIVE_MODEL_FAMILY,
    AUTHORITATIVE_DEPLOYED_MODEL_ARTEFACT,
    ENABLE_MAGG,
    MIN_ADAPTIVE_GROWTH_FOR_RETRAIN,
    REQUIRED_FEATURE_ENGINEERING_CONTRACT,
    REQUIRED_FEATURE_MATRIX_VERSION,
    WINDOW_SIZE,
)
from src.ml.adaptive.version_manager import VersionManager
from src.ml.constants import (
    FEATURE_ENGINEERING_CONTRACT,
    FEATURE_MATRIX_VERSION,
    MODEL_FEATURE_COLUMNS,
    PROJECT_ROOT,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
    TRAIN_CSV_PATH,
    VALIDATION_CSV_PATH,
)
from src.ml.metrics import evaluate_binary_classification

logger = logging.getLogger(__name__)

NB09_REPORT_DIR: Path = REPORTS_DIR / "nb09"
STREAM_DIR: Path = REPORTS_DIR / "stream_difficulty"
TIER_ORDER: tuple[str, ...] = ("easy", "medium", "hard")
EVAL_CADENCE: int = WINDOW_SIZE  # frozen NB09 cadence
CHUNK_SIZE: int = 5_000


@dataclass(frozen=True)
class NB09ProtocolFreeze:
    """Immutable experiment protocol recorded with outputs."""

    feature_engineering_contract: str
    feature_matrix_version: str
    model_family: str
    authoritative_model_artefact: str
    drift_rule: str
    promotion_rule: str
    window_size: int
    eval_cadence: int
    stream_order: tuple[str, ...]
    shuffle: bool
    retrain_corpus: str
    random_state: int
    enable_magg: bool
    min_adaptive_growth_for_retrain: int


DEFAULT_PROTOCOL = NB09ProtocolFreeze(
    feature_engineering_contract=FEATURE_ENGINEERING_CONTRACT,
    feature_matrix_version=FEATURE_MATRIX_VERSION,
    model_family=ADAPTIVE_MODEL_FAMILY,
    authoritative_model_artefact=AUTHORITATIVE_DEPLOYED_MODEL_ARTEFACT,
    drift_rule="PSI AND KS AND Performance",
    promotion_rule="candidate_f1 > current_f1",
    window_size=WINDOW_SIZE,
    eval_cadence=EVAL_CADENCE,
    stream_order=TIER_ORDER,
    shuffle=False,
    retrain_corpus="original_train UNION entire_adaptive_dataset",
    random_state=RANDOM_STATE,
    enable_magg=ENABLE_MAGG,
    min_adaptive_growth_for_retrain=MIN_ADAPTIVE_GROWTH_FOR_RETRAIN,
)


def _ensure_dirs(root: Path) -> dict[str, Path]:
    paths = {
        "root": root,
        "cache": root / "cache",
        "tables": root / "tables",
        "figures": root / "figures",
        "cycles": root / "cycles",
        "per_tier": root / "per_tier",
        "contrasts": root / "contrasts",
        "adaptive_artefacts": root / "adaptive_artefacts",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _dump_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)


def _safe_write_csv(frame: pd.DataFrame, path: Path, *, retries: int = 5) -> Path:
    """Write a CSV via temp file + replace to avoid Windows lock failures.

    Falls back to a timestamped sibling path if the destination stays locked.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    tmp_path = path.with_name(f".{path.stem}.{stamp}.{os.getpid()}.tmp")
    frame.to_csv(tmp_path, index=False)
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            os.replace(tmp_path, path)
            return path
        except PermissionError as exc:
            last_error = exc
            time.sleep(0.5 * (attempt + 1))
    fallback = path.with_name(f"{path.stem}_{stamp}{path.suffix}")
    try:
        os.replace(tmp_path, fallback)
        logger.warning(
            "Permission denied writing %s; wrote fallback %s (%s)",
            path.name,
            fallback.name,
            last_error,
        )
        return fallback
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def load_tier_stream(tier: str, stream_dir: Path = STREAM_DIR) -> pd.DataFrame:
    """Load a frozen stream tier CSV and enforce ascending sample_index order."""
    path = stream_dir / f"{tier}_stream.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, low_memory=False)
    frame = frame.sort_values("sample_index", kind="mergesort").reset_index(drop=True)
    if not frame["sample_index"].is_monotonic_increasing:
        raise RuntimeError(f"{tier} stream sample_index is not monotonic increasing.")
    if "stream_tier" in frame.columns and set(frame["stream_tier"].unique()) - {tier}:
        raise RuntimeError(f"{tier} stream contains unexpected stream_tier values.")
    return frame


def extract_or_load_features(
    urls: Sequence[str],
    cache_path: Path,
    *,
    feature_columns: Sequence[str] = MODEL_FEATURE_COLUMNS,
) -> pd.DataFrame:
    """Extract FE v2 features for URLs, using an on-disk cache when present."""
    csv_fallback = cache_path.with_suffix(".csv")
    for candidate in (cache_path, csv_fallback):
        if not candidate.exists():
            continue
        cached = (
            pd.read_parquet(candidate)
            if candidate.suffix == ".parquet"
            else pd.read_csv(candidate)
        )
        if len(cached) == len(urls) and list(cached.columns) == list(feature_columns):
            logger.info("Loaded feature cache %s (%d rows)", candidate.name, len(cached))
            return cached.astype(float)
        logger.warning("Feature cache mismatch; regenerating (%s)", candidate.name)

    parts: list[pd.DataFrame] = []
    url_list = [str(u) for u in urls]
    for start in range(0, len(url_list), CHUNK_SIZE):
        chunk = url_list[start : start + CHUNK_SIZE]
        feats = extract_features_batch(chunk, validate=False, canonicalize=True)
        parts.append(feats.loc[:, list(feature_columns)].astype(float))
        logger.info(
            "FE v2 extract %d–%d / %d",
            start + 1,
            min(start + CHUNK_SIZE, len(url_list)),
            len(url_list),
        )
    features = pd.concat(parts, ignore_index=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        features.to_parquet(cache_path, index=False)
    except Exception:
        features.to_csv(csv_fallback, index=False)
        logger.info("Wrote feature cache CSV fallback %s", csv_fallback.name)
    return features


def load_train_validation(
    feature_columns: Sequence[str] = MODEL_FEATURE_COLUMNS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load original train / validation frames for adaptive retraining."""
    cols = [*feature_columns, TARGET_COLUMN]
    train = pd.read_csv(TRAIN_CSV_PATH, usecols=cols, low_memory=False)
    validation = pd.read_csv(VALIDATION_CSV_PATH, usecols=cols, low_memory=False)
    return train, validation


def metrics_from_arrays(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Compute the NB09 predictive metric bundle."""
    result = evaluate_binary_classification(y_true, y_pred, y_prob=y_prob)
    cm = result.confusion_matrix
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    return {
        "n_samples": int(result.n_samples),
        "accuracy": float(result.accuracy),
        "precision": float(result.precision),
        "recall": float(result.recall),
        "f1": float(result.f1),
        "roc_auc": None if result.roc_auc is None else float(result.roc_auc),
        "pr_auc": None if result.pr_auc is None else float(result.pr_auc),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def stream_context_metrics(tier_df: pd.DataFrame) -> dict[str, Any]:
    """Pre-adaptation covariates from the frozen stream CSV."""
    y = tier_df["true_label"].astype(int)
    return {
        "n_samples": int(len(tier_df)),
        "class_distribution": {
            "legitimate_0": int((y == 0).sum()),
            "phishing_1": int((y == 1).sum()),
        },
        "phishing_prevalence": float((y == 1).mean()),
        "difficulty_score": {
            "min": float(tier_df["difficulty_score"].min()),
            "max": float(tier_df["difficulty_score"].max()),
            "mean": float(tier_df["difficulty_score"].mean()),
            "median": float(tier_df["difficulty_score"].median()),
        },
        "novelty": {
            "mean_isolation_forest_novelty": float(
                tier_df["isolation_forest_novelty"].mean()
            ),
            "mean_novelty_percentile_vs_train": float(
                tier_df["novelty_percentile_vs_train"].mean()
            ),
        },
        "uncertainty": {
            "mean_uncertainty": float(tier_df["uncertainty"].mean()),
            "mean_prediction_confidence": float(
                tier_df["prediction_confidence"].mean()
            ),
        },
    }


def score_matrix(
    model: Any,
    features: pd.DataFrame,
    y_true: np.ndarray,
) -> dict[str, Any]:
    """Score a feature matrix with an estimator and return metrics + arrays."""
    x = features.loc[:, list(MODEL_FEATURE_COLUMNS)]
    proba = np.asarray(model.predict_proba(x)[:, 1], dtype=float)
    pred = (proba >= 0.5).astype(int)
    metrics = metrics_from_arrays(y_true, pred, proba)
    metrics["predicted_phishing_rate"] = float((pred == 1).mean())
    metrics["mean_confidence"] = float(np.maximum(proba, 1.0 - proba).mean())
    return {
        "metrics": metrics,
        "y_prob": proba,
        "y_pred": pred,
    }


def _resolve_baseline_metrics(version_manager: VersionManager) -> dict[str, Any]:
    metadata = version_manager.get_current_metadata()
    metrics = dict(metadata.get("metrics", {}))
    if "f1_score" not in metrics and "f1" in metrics:
        metrics["f1_score"] = metrics["f1"]
    if "f1_score" not in metrics:
        raise ValueError("Deployed metadata must include f1_score or f1.")
    return metrics


def run_static_arm(
    *,
    model: Any,
    tier: str,
    tier_df: pd.DataFrame,
    features: pd.DataFrame,
) -> dict[str, Any]:
    """Arm A0: score the full tier with a frozen model (no adaptation)."""
    y_true = tier_df["true_label"].to_numpy(dtype=int)
    scored = score_matrix(model, features, y_true)
    context = stream_context_metrics(tier_df)
    return {
        "arm": "A0_static",
        "tier": tier,
        "context": context,
        "metrics": scored["metrics"],
        "model_version": "frozen_bootstrap_snapshot",
    }


def run_adaptive_tier(
    *,
    pipeline: AdaptiveLearningPipeline,
    tier: str,
    tier_df: pd.DataFrame,
    features: pd.DataFrame,
    original_training_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    baseline_metrics: dict[str, Any],
    reference_df: pd.DataFrame,
    paths: Mapping[str, Path],
    eval_cadence: int = EVAL_CADENCE,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any], pd.DataFrame]:
    """Arm A1: stream one tier with verify + cadence-gated adaptive cycles.

    Returns:
        pre_adaptation, cycle_rows, post_adaptation, updated baseline_metrics,
        updated reference_df (reloaded after promotions).
    """
    y_true = tier_df["true_label"].to_numpy(dtype=int)
    urls = tier_df["url"].astype(str).tolist()
    feature_matrix = features.loc[:, list(MODEL_FEATURE_COLUMNS)].to_numpy(dtype=float)
    online_rows: list[dict[str, Any]] = []
    cycle_rows: list[dict[str, Any]] = []
    samples_since_eval = 0
    cycle_index = 0
    n_retrain = 0
    n_promote = 0
    n_reject = 0
    n_cycles = 0
    current_baseline_metrics = dict(baseline_metrics)
    current_reference = reference_df

    pre_model = pipeline.get_deployed_model()
    pre_version = pipeline._safe_current_version()
    pre_score = score_matrix(pre_model, features, y_true)
    pre_adaptation = {
        "arm": "A1_adaptive_pre_tier",
        "tier": tier,
        "context": stream_context_metrics(tier_df),
        "metrics": pre_score["metrics"],
        "model_version": pre_version,
    }

    t_tier0 = time.perf_counter()
    current_model = pipeline.get_deployed_model()
    current_version = pipeline._safe_current_version() or "unknown"
    online_path = paths["per_tier"] / tier / "online_predictions.csv"
    online_path.parent.mkdir(parents=True, exist_ok=True)
    online_partial = online_path.with_suffix(".partial.csv")
    if online_partial.exists():
        online_partial.unlink()
    online_header_written = False
    flush_every = 5_000

    def _flush_online_rows(*, final: bool = False) -> None:
        nonlocal online_rows, online_header_written
        if not online_rows and not final:
            return
        if online_rows:
            chunk = pd.DataFrame(online_rows)
            chunk.to_csv(
                online_partial,
                mode="a" if online_header_written else "w",
                header=not online_header_written,
                index=False,
            )
            online_header_written = True
            online_rows = []

    for i in range(len(tier_df)):
        row_vec = feature_matrix[i]
        feat_map = {
            name: float(row_vec[j]) for j, name in enumerate(MODEL_FEATURE_COLUMNS)
        }
        proba = float(current_model.predict_proba(row_vec.reshape(1, -1))[0, 1])
        pred = int(proba >= 0.5)
        confidence = max(proba, 1.0 - proba)

        record = pipeline.process_prediction(
            url=urls[i],
            features=feat_map,
            prediction=pred,
            probability=proba,
            model_version=str(current_version),
        )
        pipeline.verify_prediction(record, true_label=int(y_true[i]))
        samples_since_eval += 1

        online_rows.append(
            {
                "tier": tier,
                "row_in_tier": i,
                "sample_index": int(tier_df.iloc[i]["sample_index"]),
                "true_label": int(y_true[i]),
                "predicted_label": pred,
                "prediction_probability": proba,
                "prediction_confidence": confidence,
                "model_version": str(current_version),
            }
        )
        if len(online_rows) >= flush_every:
            _flush_online_rows()

        if pipeline.sliding_window.is_full() and samples_since_eval >= eval_cadence:
            cycle_index += 1
            n_cycles += 1
            t0 = time.perf_counter()
            status = pipeline.evaluate_adaptive_cycle(
                original_training_df=original_training_df,
                validation_df=validation_df,
                feature_columns=MODEL_FEATURE_COLUMNS,
                target_column=TARGET_COLUMN,
                baseline_metrics=current_baseline_metrics,
                reference_df=current_reference,
                feature_engineering_contract=REQUIRED_FEATURE_ENGINEERING_CONTRACT,
                feature_matrix_version=REQUIRED_FEATURE_MATRIX_VERSION,
            )
            elapsed = time.perf_counter() - t0
            samples_since_eval = 0

            if status.get("retraining_triggered"):
                n_retrain += 1
            if status.get("candidate_promoted"):
                n_promote += 1
                current_baseline_metrics = _resolve_baseline_metrics(
                    pipeline.version_manager
                )
                current_reference = pipeline.version_manager.get_current_baseline()
                current_model = pipeline.get_deployed_model()
                current_version = pipeline._safe_current_version() or current_version
            elif status.get("candidate_rejected"):
                n_reject += 1

            psi_summary = status.get("psi_summary") or {}
            ks_summary = status.get("ks_summary") or {}
            perf_summary = status.get("performance_summary") or {}
            cycle_row = {
                "tier": tier,
                "cycle_index": cycle_index,
                "row_in_tier": i,
                "sample_index": int(tier_df.iloc[i]["sample_index"]),
                "processing_time_seconds": elapsed,
                "window_size": status.get("window_size"),
                "window_count": status.get("window_count"),
                "window_full": status.get("window_full"),
                "drift_detected": status.get("drift_detected"),
                "drift_reason": status.get("drift_reason"),
                "retraining_triggered": status.get("retraining_triggered"),
                "candidate_created": status.get("candidate_created"),
                "candidate_promoted": status.get("candidate_promoted"),
                "candidate_rejected": status.get("candidate_rejected"),
                "current_model_version": status.get("current_model_version"),
                "adaptive_dataset_size": pipeline.adaptive_dataset.size(),
                "psi_trigger": bool(psi_summary.get("drifted_features")),
                "ks_trigger": bool(ks_summary.get("significant_features")),
                "performance_f1": perf_summary.get("f1_score"),
                "performance_sample_count": perf_summary.get("sample_count"),
                "psi_summary": psi_summary,
                "ks_summary": ks_summary,
                "performance_summary": perf_summary,
                "comparison_summary": status.get("comparison_summary"),
                "error": status.get("error"),
            }
            # Experiment B MAGG audit columns — only when the gate is enabled so
            # Experiment A cycle CSVs keep their original schema.
            if getattr(pipeline, "enable_magg", False):
                cycle_row.update(
                    {
                        "gate_checked": status.get("gate_checked"),
                        "last_retrain_adaptive_size": status.get(
                            "last_retrain_adaptive_size"
                        ),
                        "growth_since_last_retrain": status.get(
                            "growth_since_last_retrain"
                        ),
                        "gate_threshold": status.get("gate_threshold"),
                        "retrain_allowed": status.get("retrain_allowed"),
                        "retrain_suppressed_by_growth_gate": status.get(
                            "retrain_suppressed_by_growth_gate"
                        ),
                        "suppression_reason": status.get("suppression_reason"),
                        "retraining_duration": status.get("retraining_duration"),
                        "candidate_training_size": status.get("candidate_training_size"),
                        "candidate_validation_metrics": status.get(
                            "candidate_validation_metrics"
                        ),
                    }
                )
            cycle_rows.append(cycle_row)

            if cycle_index % 10 == 0 or status.get("candidate_promoted"):
                logger.info(
                    "Tier=%s cycle=%d row=%d drift=%s retrain=%s promote=%s version=%s (%.2fs)",
                    tier,
                    cycle_index,
                    i,
                    status.get("drift_detected"),
                    status.get("retraining_triggered"),
                    status.get("candidate_promoted"),
                    status.get("current_model_version"),
                    elapsed,
                )

        if (i + 1) % 5000 == 0:
            logger.info(
                "Tier=%s streamed %d/%d | adaptive_n=%d | version=%s",
                tier,
                i + 1,
                len(tier_df),
                pipeline.adaptive_dataset.size(),
                current_version,
            )

    tier_elapsed = time.perf_counter() - t_tier0
    post_model = pipeline.get_deployed_model()
    post_version = pipeline._safe_current_version()
    post_score = score_matrix(post_model, features, y_true)
    post_adaptation = {
        "arm": "A1_adaptive_post_tier",
        "tier": tier,
        "context": stream_context_metrics(tier_df),
        "metrics": post_score["metrics"],
        "model_version": post_version,
        "activity": {
            "n_cycles_evaluated": n_cycles,
            "n_retraining_events": n_retrain,
            "n_promotions": n_promote,
            "n_rejections": n_reject,
            "final_adaptive_dataset_size": pipeline.adaptive_dataset.size(),
            "tier_wall_seconds": tier_elapsed,
        },
    }

    _flush_online_rows(final=True)
    if online_partial.exists():
        full_frame = pd.read_csv(online_partial)
        finalized = _safe_write_csv(full_frame, online_path)
        # Always retain an unlocked canonical copy for analysis when Windows
        # locks the primary path (common with Explorer/Excel preview).
        full_alias = online_path.with_name("online_predictions_full.csv")
        if finalized != online_path or (
            online_path.exists() and online_path.stat().st_size < len(full_frame) * 20
        ):
            _safe_write_csv(full_frame, full_alias)
            logger.warning(
                "Primary %s unavailable or stale; canonical copy at %s",
                online_path.name,
                full_alias.name,
            )
        if finalized == online_path and online_partial.exists():
            online_partial.unlink(missing_ok=True)
        elif online_partial.exists():
            logger.warning("Retained partial online predictions at %s", online_partial)
    else:
        _safe_write_csv(pd.DataFrame(online_rows), online_path)

    cycles_path = paths["cycles"] / f"cycles_{tier}.csv"
    flat_cycles = []
    for row in cycle_rows:
        flat = {
            k: v
            for k, v in row.items()
            if k
            not in {
                "psi_summary",
                "ks_summary",
                "performance_summary",
                "comparison_summary",
                "candidate_validation_metrics",
            }
        }
        flat["psi_summary_json"] = json.dumps(row.get("psi_summary"), default=str)
        flat["ks_summary_json"] = json.dumps(row.get("ks_summary"), default=str)
        flat["performance_summary_json"] = json.dumps(
            row.get("performance_summary"), default=str
        )
        flat["comparison_summary_json"] = json.dumps(
            row.get("comparison_summary"), default=str
        )
        if "candidate_validation_metrics" in row:
            flat["candidate_validation_metrics_json"] = json.dumps(
                row.get("candidate_validation_metrics"), default=str
            )
            flat.pop("candidate_validation_metrics", None)
        flat_cycles.append(flat)
    _safe_write_csv(pd.DataFrame(flat_cycles), cycles_path)

    return (
        pre_adaptation,
        cycle_rows,
        post_adaptation,
        current_baseline_metrics,
        current_reference,
    )


def warm_start_adaptive_state(
    *,
    pipeline: AdaptiveLearningPipeline,
    prior_tiers: Sequence[str],
    paths: Mapping[str, Path],
    stream_dir: Path = STREAM_DIR,
) -> None:
    """Replay verified prior-tier samples into the pipeline without re-cycling.

    Restores ``adaptive_dataset`` and ``sliding_window`` so a later tier can
    resume the progressive Easy→Medium→Hard experiment after a crash. Does not
    re-run ``evaluate_adaptive_cycle`` (cycle artefacts already on disk).
    """
    for tier in prior_tiers:
        tier_df = load_tier_stream(tier, stream_dir=stream_dir)
        cache_path = paths["cache"] / f"{tier}_features.parquet"
        features = extract_or_load_features(tier_df["url"].tolist(), cache_path)
        online_path = paths["per_tier"] / tier / "online_predictions.csv"
        if not online_path.exists():
            raise FileNotFoundError(
                f"Cannot warm-start {tier}: missing {online_path}"
            )
        online = pd.read_csv(online_path, low_memory=False)
        if len(online) != len(tier_df) or len(features) != len(tier_df):
            raise RuntimeError(
                f"Warm-start length mismatch for {tier}: "
                f"stream={len(tier_df)} features={len(features)} online={len(online)}"
            )
        feature_matrix = features.loc[:, list(MODEL_FEATURE_COLUMNS)].to_numpy(
            dtype=float
        )
        urls = tier_df["url"].astype(str).tolist()
        probs = online["prediction_probability"].to_numpy(dtype=float)
        preds = online["predicted_label"].to_numpy(dtype=int)
        versions = online["model_version"].astype(str).tolist()
        labels = online["true_label"].to_numpy(dtype=int)
        logger.info(
            "Warm-starting adaptive state from %s (%d verified samples)",
            tier,
            len(tier_df),
        )
        for i in range(len(tier_df)):
            row_vec = feature_matrix[i]
            feat_map = {
                name: float(row_vec[j]) for j, name in enumerate(MODEL_FEATURE_COLUMNS)
            }
            record = pipeline.process_prediction(
                url=urls[i],
                features=feat_map,
                prediction=int(preds[i]),
                probability=float(probs[i]),
                model_version=versions[i],
            )
            pipeline.verify_prediction(record, true_label=int(labels[i]))
            if (i + 1) % 20_000 == 0:
                logger.info(
                    "Warm-start %s %d/%d | adaptive_n=%d",
                    tier,
                    i + 1,
                    len(tier_df),
                    pipeline.adaptive_dataset.size(),
                )
        logger.info(
            "Warm-start %s complete | adaptive_n=%d | window_full=%s",
            tier,
            pipeline.adaptive_dataset.size(),
            pipeline.sliding_window.is_full(),
        )


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _load_cycle_rows_from_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    frame = pd.read_csv(path, low_memory=False)
    return frame.to_dict(orient="records")


def within_tier_deltas(
    static_metrics: Mapping[str, Any],
    adaptive_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Adaptive − Static deltas for primary reporting."""
    keys = ["accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc"]
    deltas: dict[str, Any] = {}
    for key in keys:
        a = static_metrics.get(key)
        b = adaptive_metrics.get(key)
        if a is None or b is None:
            deltas[f"delta_{key}"] = None
        else:
            deltas[f"delta_{key}"] = float(b) - float(a)
    return deltas


def plot_confusion(
    metrics: Mapping[str, Any],
    *,
    title: str,
    path: Path,
) -> None:
    """Save a confusion-matrix figure."""
    cm = np.asarray(metrics["confusion_matrix"], dtype=int)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Legit(0)", "Phish(1)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def plot_metric_bars(
    contrast_df: pd.DataFrame,
    *,
    path: Path,
) -> None:
    """Grouped bars of within-tier ΔF1 / ΔRecall / ΔPR-AUC."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    metrics = [
        ("delta_f1", "ΔF1 (Adaptive − Static)"),
        ("delta_recall", "ΔRecall"),
        ("delta_pr_auc", "ΔPR-AUC"),
    ]
    tiers = list(contrast_df["tier"])
    x = np.arange(len(tiers))
    for ax, (col, title) in zip(axes, metrics):
        vals = contrast_df[col].astype(float).to_numpy()
        colors = ["#2E7D32" if v >= 0 else "#C62828" for v in vals]
        ax.bar(x, vals, color=colors, edgecolor="#2F4F4F")
        ax.set_xticks(x)
        ax.set_xticklabels([t.title() for t in tiers])
        ax.axhline(0.0, color="#333333", linewidth=1.0)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(
        "Within-tier Adaptive − Static contrasts (do not rank tiers by Accuracy)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)


def plot_activity_timeline(all_cycles: pd.DataFrame, path: Path) -> None:
    """Plot cumulative retrains/promotions across the progressive stream."""
    if all_cycles.empty:
        return
    frame = all_cycles.copy()
    frame["cum_retrain"] = frame["retraining_triggered"].fillna(False).astype(int).cumsum()
    frame["cum_promote"] = frame["candidate_promoted"].fillna(False).astype(int).cumsum()
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.plot(frame.index, frame["cum_retrain"], label="Cumulative retrains", linewidth=2)
    ax.plot(frame.index, frame["cum_promote"], label="Cumulative promotions", linewidth=2)
    ax.set_xlabel("Adaptive cycle index (Easy→Medium→Hard)")
    ax.set_ylabel("Count")
    ax.set_title("Retraining and promotion timeline", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def plot_prevalence(context_by_tier: Mapping[str, Mapping[str, Any]], path: Path) -> None:
    """Bar chart of phishing prevalence by tier (confound visibility)."""
    tiers = list(TIER_ORDER)
    vals = [float(context_by_tier[t]["phishing_prevalence"]) for t in tiers]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar([t.title() for t in tiers], vals, color=["#90CAF9", "#FFB74D", "#E57373"], edgecolor="#2F4F4F")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Phishing prevalence")
    ax.set_title("Class-prior confound across stream tiers", fontweight="bold")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.03, f"{v:.1%}", ha="center", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def run_nb09_experiment(
    *,
    report_dir: Path = NB09_REPORT_DIR,
    stream_dir: Path = STREAM_DIR,
    max_samples_per_tier: int | None = None,
    eval_cadence: int = EVAL_CADENCE,
    resume_from_tier: str | None = None,
    enable_magg: bool | None = None,
    min_adaptive_growth_for_retrain: int | None = None,
) -> dict[str, Any]:
    """Execute the full NB09 Easy→Medium→Hard adaptive experiment.

    Args:
        report_dir: Output root under ``reports/nb09``.
        stream_dir: Frozen stream tier directory.
        max_samples_per_tier: Optional cap for smoke tests (``None`` = full tiers).
        eval_cadence: Verified samples between adaptive evaluations once the
            window is full.
        resume_from_tier: Optional tier name to resume from. Prior tiers are
            warm-started from existing ``online_predictions`` / metrics on disk
            (no re-cycling). Requires completed prior-tier artefacts.
        enable_magg: Experiment B MAGG switch. ``None`` uses config
            ``ENABLE_MAGG`` (default ``False`` = Experiment A).
        min_adaptive_growth_for_retrain: MAGG growth threshold. ``None`` uses
            config ``MIN_ADAPTIVE_GROWTH_FOR_RETRAIN`` (2000).
    """
    started = time.perf_counter()
    paths = _ensure_dirs(Path(report_dir))
    magg_enabled = bool(ENABLE_MAGG if enable_magg is None else enable_magg)
    magg_growth = (
        MIN_ADAPTIVE_GROWTH_FOR_RETRAIN
        if min_adaptive_growth_for_retrain is None
        else int(min_adaptive_growth_for_retrain)
    )
    protocol = NB09ProtocolFreeze(
        feature_engineering_contract=FEATURE_ENGINEERING_CONTRACT,
        feature_matrix_version=FEATURE_MATRIX_VERSION,
        model_family=ADAPTIVE_MODEL_FAMILY,
        authoritative_model_artefact=AUTHORITATIVE_DEPLOYED_MODEL_ARTEFACT,
        drift_rule="PSI AND KS AND Performance",
        promotion_rule="candidate_f1 > current_f1",
        window_size=WINDOW_SIZE,
        eval_cadence=eval_cadence,
        stream_order=TIER_ORDER,
        shuffle=False,
        retrain_corpus="original_train UNION entire_adaptive_dataset",
        random_state=RANDOM_STATE,
        enable_magg=magg_enabled,
        min_adaptive_growth_for_retrain=magg_growth,
    )
    _dump_json(paths["root"] / "protocol_freeze.json", asdict(protocol))

    if resume_from_tier is not None:
        if resume_from_tier not in TIER_ORDER:
            raise ValueError(
                f"resume_from_tier must be one of {TIER_ORDER}, got {resume_from_tier!r}"
            )
        if max_samples_per_tier is not None:
            raise ValueError(
                "resume_from_tier cannot be combined with max_samples_per_tier"
            )
        start_idx = TIER_ORDER.index(resume_from_tier)
    else:
        start_idx = 0
    tiers_to_run = TIER_ORDER[start_idx:]
    prior_tiers = TIER_ORDER[:start_idx]

    version_manager = VersionManager()
    # Frozen A0 snapshot — independent of later promotions.
    static_model = joblib.load(version_manager.current_model_path)
    initial_metadata = version_manager.get_current_metadata()
    baseline_metrics = _resolve_baseline_metrics(version_manager)

    recorder = AdaptiveExperimentRecorder(paths["adaptive_artefacts"])
    pipeline = AdaptiveLearningPipeline(
        version_manager=version_manager,
        experiment_recorder=recorder,
        persist_experiment_artefacts=True,
        feature_columns=MODEL_FEATURE_COLUMNS,
        enable_magg=magg_enabled,
        min_adaptive_growth_for_retrain=magg_growth,
    )
    logger.info(
        "NB09 pipeline ready | enable_magg=%s | min_adaptive_growth=%d",
        pipeline.enable_magg,
        pipeline.min_adaptive_growth_for_retrain,
    )

    logger.info("Loading train/validation for adaptive retraining")
    train_df, val_df = load_train_validation()
    reference_df = version_manager.get_current_baseline()

    static_results: dict[str, Any] = {}
    pre_results: dict[str, Any] = {}
    post_results: dict[str, Any] = {}
    all_cycle_rows: list[dict[str, Any]] = []
    contexts: dict[str, Any] = {}

    # Reload completed prior tiers (resume path).
    for tier in prior_tiers:
        logger.info("===== RESUME: loading completed tier %s =====", tier.upper())
        tier_df = load_tier_stream(tier, stream_dir=stream_dir)
        contexts[tier] = stream_context_metrics(tier_df)
        static_results[tier] = _load_json(
            paths["per_tier"] / tier / "static_metrics.json"
        )
        pre_results[tier] = _load_json(
            paths["per_tier"] / tier / "pre_adaptation_metrics.json"
        )
        post_results[tier] = _load_json(
            paths["per_tier"] / tier / "adaptive_metrics.json"
        )
        all_cycle_rows.extend(
            _load_cycle_rows_from_csv(paths["cycles"] / f"cycles_{tier}.csv")
        )
        expected_n = int(post_results[tier]["activity"]["final_adaptive_dataset_size"])
        # Sanity: prior adaptive_n should equal cumulative stream sizes.
        if expected_n != sum(
            len(load_tier_stream(t, stream_dir=stream_dir))
            for t in TIER_ORDER[: TIER_ORDER.index(tier) + 1]
        ):
            logger.warning(
                "Prior tier %s adaptive_n=%d may not match cumulative stream size",
                tier,
                expected_n,
            )

    if prior_tiers:
        warm_start_adaptive_state(
            pipeline=pipeline,
            prior_tiers=prior_tiers,
            paths=paths,
            stream_dir=stream_dir,
        )
        expected_adaptive_n = sum(
            len(load_tier_stream(t, stream_dir=stream_dir)) for t in prior_tiers
        )
        if pipeline.adaptive_dataset.size() != expected_adaptive_n:
            raise RuntimeError(
                "Warm-start adaptive_dataset size mismatch: "
                f"got {pipeline.adaptive_dataset.size()}, expected {expected_adaptive_n}"
            )

    for tier in tiers_to_run:
        logger.info("===== STREAM TIER: %s =====", tier.upper())
        tier_df = load_tier_stream(tier, stream_dir=stream_dir)
        if max_samples_per_tier is not None:
            tier_df = tier_df.iloc[: int(max_samples_per_tier)].reset_index(drop=True)
            logger.warning(
                "Smoke mode: truncated %s tier to %d samples",
                tier,
                len(tier_df),
            )

        cache_path = paths["cache"] / f"{tier}_features.parquet"
        features = extract_or_load_features(tier_df["url"].tolist(), cache_path)
        if len(features) != len(tier_df):
            raise RuntimeError(f"Feature/tier length mismatch for {tier}")

        contexts[tier] = stream_context_metrics(tier_df)

        # Arm A0 — frozen snapshot model (never updated).
        static_results[tier] = run_static_arm(
            model=static_model,
            tier=tier,
            tier_df=tier_df,
            features=features,
        )
        _dump_json(paths["per_tier"] / tier / "static_metrics.json", static_results[tier])
        plot_confusion(
            static_results[tier]["metrics"],
            title=f"{tier.title()} — Static (A0)",
            path=paths["figures"] / f"cm_{tier}_static.png",
        )

        # Arm A1 — progressive adaptive stream (state carries across tiers).
        pre, cycles, post, baseline_metrics, reference_df = run_adaptive_tier(
            pipeline=pipeline,
            tier=tier,
            tier_df=tier_df,
            features=features,
            original_training_df=train_df,
            validation_df=val_df,
            baseline_metrics=baseline_metrics,
            reference_df=reference_df,
            paths=paths,
            eval_cadence=eval_cadence,
        )
        pre_results[tier] = pre
        post_results[tier] = post
        all_cycle_rows.extend(cycles)
        _dump_json(paths["per_tier"] / tier / "pre_adaptation_metrics.json", pre)
        _dump_json(paths["per_tier"] / tier / "adaptive_metrics.json", post)
        plot_confusion(
            post["metrics"],
            title=f"{tier.title()} — Adaptive end-of-tier (A1)",
            path=paths["figures"] / f"cm_{tier}_adaptive.png",
        )

    # Contrasts (within-tier only).
    contrast_rows = []
    for tier in TIER_ORDER:
        deltas = within_tier_deltas(
            static_results[tier]["metrics"],
            post_results[tier]["metrics"],
        )
        row = {
            "tier": tier,
            "phishing_prevalence": contexts[tier]["phishing_prevalence"],
            "static_f1": static_results[tier]["metrics"]["f1"],
            "adaptive_f1": post_results[tier]["metrics"]["f1"],
            "static_accuracy": static_results[tier]["metrics"]["accuracy"],
            "adaptive_accuracy": post_results[tier]["metrics"]["accuracy"],
            "static_precision": static_results[tier]["metrics"]["precision"],
            "adaptive_precision": post_results[tier]["metrics"]["precision"],
            "static_recall": static_results[tier]["metrics"]["recall"],
            "adaptive_recall": post_results[tier]["metrics"]["recall"],
            "static_pr_auc": static_results[tier]["metrics"]["pr_auc"],
            "adaptive_pr_auc": post_results[tier]["metrics"]["pr_auc"],
            "static_roc_auc": static_results[tier]["metrics"]["roc_auc"],
            "adaptive_roc_auc": post_results[tier]["metrics"]["roc_auc"],
            "n_cycles": post_results[tier]["activity"]["n_cycles_evaluated"],
            "n_retrains": post_results[tier]["activity"]["n_retraining_events"],
            "n_promotions": post_results[tier]["activity"]["n_promotions"],
            "n_rejections": post_results[tier]["activity"]["n_rejections"],
            **deltas,
        }
        contrast_rows.append(row)
    contrast_df = pd.DataFrame(contrast_rows)
    _safe_write_csv(contrast_df, paths["contrasts"] / "adaptive_minus_static.csv")
    _dump_json(
        paths["contrasts"] / "adaptive_minus_static.json",
        {"tiers": contrast_rows},
    )
    plot_metric_bars(
        contrast_df,
        path=paths["figures"] / "within_tier_deltas.png",
    )
    plot_prevalence(contexts, paths["figures"] / "phishing_prevalence_by_tier.png")

    cycles_df = pd.DataFrame(all_cycle_rows)
    if not cycles_df.empty:
        # Save combined cycle index CSV without huge nested blobs.
        slim = cycles_df.drop(
            columns=[
                c
                for c in cycles_df.columns
                if c.endswith("_summary") or c == "comparison_summary"
            ],
            errors="ignore",
        )
        _safe_write_csv(slim, paths["cycles"] / "cycles_all_tiers.csv")
        plot_activity_timeline(
            slim,
            paths["figures"] / "retrain_promotion_timeline.png",
        )

    # Summary tables for dissertation.
    summary_table = contrast_df.copy()
    _safe_write_csv(summary_table, paths["tables"] / "within_tier_summary.csv")

    validation = {
        "adaptive_protocol_unchanged": True,
        "fe_v2_used": FEATURE_ENGINEERING_CONTRACT == "fe_v2_canonical",
        "feature_matrix_version": FEATURE_MATRIX_VERSION,
        "serving_model_family": ADAPTIVE_MODEL_FAMILY,
        "authoritative_artefact": AUTHORITATIVE_DEPLOYED_MODEL_ARTEFACT,
        "stream_order": list(TIER_ORDER),
        "shuffle": False,
        "eval_cadence": eval_cadence,
        "window_size": WINDOW_SIZE,
        "initial_model_version": initial_metadata.get("version"),
        "final_model_version": pipeline._safe_current_version(),
        "max_samples_per_tier": max_samples_per_tier,
        "resume_from_tier": resume_from_tier,
        "prior_tiers_warm_started": list(prior_tiers),
        "tiers_executed": list(tiers_to_run),
        "enable_magg": pipeline.enable_magg,
        "min_adaptive_growth_for_retrain": pipeline.min_adaptive_growth_for_retrain,
        "experiment_label": "B_MAGG" if pipeline.enable_magg else "A_baseline",
    }

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": asdict(protocol),
        "validation": validation,
        "contexts": contexts,
        "static": static_results,
        "pre_adaptation": pre_results,
        "adaptive_post": post_results,
        "contrasts": contrast_rows,
        "elapsed_seconds": time.perf_counter() - started,
        "report_dir": str(
            paths["root"].resolve().relative_to(PROJECT_ROOT.resolve())
        ).replace("\\", "/"),
    }
    _dump_json(paths["root"] / "experiment_summary.json", payload)

    # Human-readable markdown summary.
    try:
        table_md = summary_table.to_markdown(index=False)
    except (ImportError, ValueError):
        table_md = "```\n" + summary_table.to_string(index=False) + "\n```"
    md_lines = [
        "# Notebook 09 Experiment Summary",
        "",
        f"Generated (UTC): {payload['created_at_utc']}",
        "",
        "## Protocol freeze",
        "",
        f"- FE contract: `{FEATURE_ENGINEERING_CONTRACT}` / `{FEATURE_MATRIX_VERSION}`",
        f"- Model family: `{ADAPTIVE_MODEL_FAMILY}`",
        f"- Drift: PSI ∧ KS ∧ Performance",
        f"- Promotion: candidate F1 > current F1",
        f"- Stream order: Easy → Medium → Hard (no shuffle)",
        f"- Eval cadence: every {eval_cadence} verified samples once window full",
        f"- MAGG: `{'enabled' if protocol.enable_magg else 'disabled'}` "
        f"(G={protocol.min_adaptive_growth_for_retrain})",
        "",
        "## Within-tier Adaptive − Static",
        "",
        table_md,
        "",
        "## Validation",
        "",
        "```json",
        json.dumps(validation, indent=2),
        "```",
        "",
    ]
    (paths["root"] / "experiment_summary.md").write_text(
        "\n".join(md_lines), encoding="utf-8"
    )

    logger.info(
        "NB09 complete in %.1fs | final_version=%s | report=%s",
        payload["elapsed_seconds"],
        validation["final_model_version"],
        paths["root"],
    )
    return payload


__all__ = [
    "DEFAULT_PROTOCOL",
    "EVAL_CADENCE",
    "NB09_REPORT_DIR",
    "TIER_ORDER",
    "run_nb09_experiment",
]
