"""Experiment H — Reduced baseline adaptation (coupled H-Baseline vs H-Adaptive)."""

from __future__ import annotations

import gc
import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.ml.adaptive.ddap import (
    DDAPConfig,
    DDAPRegistry,
    VerifiedStreamSample,
    audit_leakage,
    evaluate_model_on_frame,
    metrics_to_row,
)
from src.ml.adaptive.config import (
    ADAPTIVE_MODEL_FAMILY,
    DDAP_RECENT_HOLDOUT_SIZE,
    DDAP_RWR_WINDOW_SIZE,
    WINDOW_SIZE,
)
from src.ml.adaptive.replay_memory import build_rwr_and_replay_frames
from src.ml.adaptive.retraining_engine import RetrainingEngine
from src.ml.constants import (
    FEATURE_ENGINEERING_CONTRACT,
    FEATURE_MATRIX_VERSION,
    MODEL_FEATURE_COLUMNS,
    PROJECT_ROOT,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
    TRAIN_CSV_PATH,
)
from src.ml.experiment_f_freeze import FROZEN_METADATA, FROZEN_PARQUET
from src.ml.experiment_h_analysis import STABILITY_GUARD, run_experiment_h_analysis
from src.ml.experiment_h_baseline import (
    ReducedBaselineSpec,
    audit_corpus,
    build_reduced_baseline,
    load_reduced_baseline,
)
from src.ml.baselines import create_xgboost
from src.ml.train_eval import evaluate_split, train_model
from src.ml.nb09_experiment import EVAL_CADENCE, _dump_json, _ensure_dirs, _safe_write_csv, extract_or_load_features, load_train_validation

logger = logging.getLogger(__name__)

EXPERIMENT_H_DIR = REPORTS_DIR / "experiment_h"
DATA_H_DIR = PROJECT_ROOT / "data" / "experiment_h"
EXTERNAL_STREAM_TIER = "external"
REPLAY_MEMORY_SIZE = 5_000
REPLAY_SEED = 42
FROZEN_STREAM_SHA256 = "496adde22e57a4f7e5f0e90d5f534f2de4d47b6b701775b5fd6b80fe257e8640"
V1_MODEL_PATH = PROJECT_ROOT / "models" / "archive" / "model_v1.0.joblib"
F_MODEL_PATH = PROJECT_ROOT / "reports" / "experiment_f" / "adaptive_models" / "deployed" / "current_model.joblib"
G_RECOVERED_PATH = PROJECT_ROOT / "reports" / "final_model_evaluation" / "models" / "recovered_final_g_candidate.joblib"
FINAL_EVAL_DIR = PROJECT_ROOT / "data" / "final_evaluation"
FINAL_TRAIN_END = 49_499
THRESHOLD = 0.5


@dataclass(frozen=True)
class ExperimentHProtocol:
    experiment: str
    experiment_type: str
    comparison_tier: str
    feature_engineering_contract: str
    feature_matrix_version: str
    model_family: str
    reduced_baseline_rows: int
    reduced_benign_rows: int
    reduced_phishing_rows: int
    sampling_strategy: str
    sampling_seed: int
    rwr_window_size: int
    replay_memory_size: int
    replay_seed: int
    recent_holdout_size: int
    stability_guard: float
    decision_threshold: float
    random_state: int
    eval_cadence: int
    window_size: int
    frozen_stream_path: str
    frozen_stream_sha256: str
    h_baseline_corpus: str
    h_adaptive_corpus: str
    xgb_train_from_scratch: bool


DEFAULT_H_PROTOCOL = ExperimentHProtocol(
    experiment="H_reduced_baseline_full",
    experiment_type="coupled_h_baseline_vs_h_adaptive",
    comparison_tier="tier_1_coupled_counterfactual",
    feature_engineering_contract=FEATURE_ENGINEERING_CONTRACT,
    feature_matrix_version=FEATURE_MATRIX_VERSION,
    model_family=ADAPTIVE_MODEL_FAMILY,
    reduced_baseline_rows=200_000,
    reduced_benign_rows=147_881,
    reduced_phishing_rows=52_119,
    sampling_strategy="C_unique_vector_aware_inverse_frequency",
    sampling_seed=42,
    rwr_window_size=DDAP_RWR_WINDOW_SIZE,
    replay_memory_size=REPLAY_MEMORY_SIZE,
    replay_seed=REPLAY_SEED,
    recent_holdout_size=DDAP_RECENT_HOLDOUT_SIZE,
    stability_guard=STABILITY_GUARD,
    decision_threshold=THRESHOLD,
    random_state=RANDOM_STATE,
    eval_cadence=EVAL_CADENCE,
    window_size=WINDOW_SIZE,
    frozen_stream_path=str(FROZEN_PARQUET.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    frozen_stream_sha256=FROZEN_STREAM_SHA256,
    h_baseline_corpus="O_reduced only (200k, all phishing retained)",
    h_adaptive_corpus="O_reduced ∪ R_t ∪ M_t (W=10k, M=5k, SCR seed=42)",
    xgb_train_from_scratch=True,
)


def default_h_ddap_config(protocol: ExperimentHProtocol | None = None) -> DDAPConfig:
    proto = protocol or DEFAULT_H_PROTOCOL
    return DDAPConfig(
        rwr_window_size=int(proto.rwr_window_size),
        recent_holdout_size=int(proto.recent_holdout_size),
        stability_f1_tolerance=float(proto.stability_guard),
        decision_threshold=float(proto.decision_threshold),
        enable_fpr_guard=False,
    )


def _verify_frozen_stream_sha256() -> None:
    meta = json.loads(FROZEN_METADATA.read_text(encoding="utf-8"))
    actual = str(meta.get("parquet_sha256", ""))
    if actual != FROZEN_STREAM_SHA256:
        raise ValueError(f"Frozen stream SHA-256 mismatch: expected {FROZEN_STREAM_SHA256}, got {actual}")


def _attach_global_index(frame: pd.DataFrame, sample_by_id: dict[str, VerifiedStreamSample]) -> pd.DataFrame:
    out = frame.copy()
    out["global_stream_index"] = out["prediction_id"].astype(str).map(
        lambda pid: sample_by_id[pid].global_stream_index
    )
    return out


def _class_counts(frame: pd.DataFrame) -> dict[str, int | float]:
    n = len(frame)
    phish = int(frame[TARGET_COLUMN].sum()) if n else 0
    benign = n - phish
    return {
        "total_rows": n,
        "benign_rows": benign,
        "phishing_rows": phish,
        "phishing_prevalence": float(phish / n) if n else 0.0,
    }


def write_preregistration(report_dir: Path, protocol: ExperimentHProtocol) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    md = "\n".join(
        [
            "# Experiment H Pre-Registration — Reduced Baseline Adaptation",
            "",
            "## Research question",
            "",
            "Does reducing redundant majority-class baseline dominance make adaptive",
            "recent + replay samples more effective (training-corpus representation)?",
            "",
            "## Primary comparison",
            "",
            "H-Adaptive vs H-Baseline on matched temporal holdouts (H=500).",
            "",
            f"- O_reduced = {protocol.reduced_baseline_rows:,} rows",
            f"- Sampling = {protocol.sampling_strategy}, seed={protocol.sampling_seed}",
            f"- W = {protocol.rwr_window_size}, M = {protocol.replay_memory_size}",
            f"- Stability guard = historical F1 ≥ baseline − {protocol.stability_guard}",
            "",
            "## Bootstrap",
            "",
            "B=2000, seed=42 on paired ΔRecent F1.",
            "",
            "## Confound",
            "",
            "Phishing prevalence increases from 6.13% to ~26.06% in O_reduced.",
            "",
        ]
    )
    (report_dir / "preregistration.md").write_text(md, encoding="utf-8")
    _dump_json(report_dir / "configuration.json", asdict(protocol))


def _enrich_prob_metrics(model: Any, frame: pd.DataFrame, metrics: dict[str, Any]) -> dict[str, Any]:
    if frame.empty:
        return metrics
    x = frame.loc[:, list(MODEL_FEATURE_COLUMNS)]
    proba = np.asarray(model.predict_proba(x)[:, 1], dtype=float)
    pred = (proba >= THRESHOLD).astype(int)
    out = dict(metrics)
    out["mean_probability"] = float(proba.mean())
    out["median_probability"] = float(np.median(proba))
    out["predicted_positive_rate"] = float(pred.mean())
    out["tp"] = int(metrics.get("true_positive", metrics.get("tp", 0)))
    out["tn"] = int(metrics.get("true_negative", metrics.get("tn", 0)))
    out["fp"] = int(metrics.get("false_positive", metrics.get("fp", 0)))
    out["fn"] = int(metrics.get("false_negative", metrics.get("fn", 0)))
    return out


def _compare_baseline_to_v1(
    h_baseline_model: Any,
    v1_model: Any,
    validation_df: pd.DataFrame,
    *,
    threshold: float,
) -> dict[str, Any]:
    h_val = _enrich_prob_metrics(
        h_baseline_model,
        validation_df,
        evaluate_model_on_frame(h_baseline_model, validation_df, threshold=threshold),
    )
    v1_val = _enrich_prob_metrics(
        v1_model,
        validation_df,
        evaluate_model_on_frame(v1_model, validation_df, threshold=threshold),
    )
    return {
        "v1_0_historical_f1": float(v1_val["f1"]),
        "h_baseline_historical_f1": float(h_val["f1"]),
        "delta_f1": float(h_val["f1"] - v1_val["f1"]),
        "v1_0": v1_val,
        "h_baseline": h_val,
        "delta_tp": int(h_val["tp"] - v1_val["tp"]),
        "delta_tn": int(h_val["tn"] - v1_val["tn"]),
        "delta_fp": int(h_val["fp"] - v1_val["fp"]),
        "delta_fn": int(h_val["fn"] - v1_val["fn"]),
        "v1_predicted_positive_rate": float(v1_val.get("predicted_positive_rate", np.nan)),
        "h_predicted_positive_rate": float(h_val.get("predicted_positive_rate", np.nan)),
        "v1_mean_probability": float(v1_val.get("mean_probability", np.nan)),
        "h_mean_probability": float(h_val.get("mean_probability", np.nan)),
    }


def _probability_shift_rows(
    model: Any,
    frame: pd.DataFrame,
    *,
    label: str,
    world: str,
) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    m = evaluate_model_on_frame(model, frame, threshold=THRESHOLD)
    x = frame.loc[:, list(MODEL_FEATURE_COLUMNS)]
    proba = np.asarray(model.predict_proba(x)[:, 1], dtype=float)
    rows = []
    for p in proba[:5000]:
        rows.append({"model": label, "world": world, "probability": float(p)})
    rows.append(
        {
            "model": label,
            "world": world,
            "probability": float(m.get("mean_probability", proba.mean())),
            "aggregate": "mean",
        }
    )
    return rows


def _score_model_on_worlds(
    model: Any,
    label: str,
    *,
    historical_path: Path,
    recent_path: Path,
    mixed_path: Path,
) -> list[dict[str, Any]]:
    rows = []
    for world, path in [
        ("historical", historical_path),
        ("recent", recent_path),
        ("mixed", mixed_path),
    ]:
        df = pd.read_parquet(path)
        m = _enrich_prob_metrics(model, df, evaluate_model_on_frame(model, df, threshold=THRESHOLD))
        rows.append({"model": label, "world": world, **{k: m[k] for k in ["accuracy", "precision", "recall", "f1", "tp", "tn", "fp", "fn"] if k in m}})
    return rows


def _finalize_h_evaluations(
    *,
    registry: DDAPRegistry,
    global_index: int,
    h_baseline_model: Any,
    validation_df: pd.DataFrame,
    config: DDAPConfig,
    h_candidates: dict[str, Any],
    h_state: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pending in registry.ready_evaluations(global_index):
        eid = pending.eval_id
        holdout_samples = registry.holdout_samples(pending)
        holdout_frame = registry.samples_to_frame(holdout_samples)
        h_adaptive = h_candidates.get(eid)
        if h_adaptive is None:
            raise RuntimeError(f"Missing H-Adaptive candidate for eval_id={eid}")

        state = h_state[eid]
        training_ids = state["h_training_ids"]
        holdout_ids = set(pending.holdout_prediction_ids)
        overlap = set(training_ids) & holdout_ids
        valid = len(overlap) == 0

        h_base_hist = evaluate_model_on_frame(h_baseline_model, validation_df, threshold=config.decision_threshold)
        h_adapt_hist = evaluate_model_on_frame(h_adaptive, validation_df, threshold=config.decision_threshold)
        h_base_recent = evaluate_model_on_frame(h_baseline_model, holdout_frame, threshold=config.decision_threshold)
        h_adapt_recent = evaluate_model_on_frame(h_adaptive, holdout_frame, threshold=config.decision_threshold)

        pending.status = "evaluated" if valid else "invalid"
        prevalence = float(holdout_frame[TARGET_COLUMN].mean()) if not holdout_frame.empty else None
        hist_delta = float(h_adapt_hist["f1"] - h_base_hist["f1"])
        recent_delta = float(h_adapt_recent["f1"] - h_base_recent["f1"])
        stability_pass = hist_delta >= -config.stability_f1_tolerance

        row = {
            "eval_id": eid,
            "tier": EXTERNAL_STREAM_TIER,
            "cycle_index": pending.cycle_index,
            "train_end_global_index": pending.train_end_global_index,
            "holdout_start_global_index": pending.holdout_start_global_index,
            "holdout_end_global_index": pending.holdout_end_global_index,
            "holdout_prevalence": prevalence,
            **metrics_to_row("h_baseline_historical", h_base_hist),
            **metrics_to_row("h_adaptive_historical", h_adapt_hist),
            **metrics_to_row("h_baseline_recent", h_base_recent),
            **metrics_to_row("h_adaptive_recent", h_adapt_recent),
            "paired_delta_recent_f1": recent_delta,
            "paired_delta_historical_f1": hist_delta,
            "stability_pass": stability_pass,
            "valid": valid,
            "overlap_count": len(overlap),
            "training_row_count": len(training_ids),
            "holdout_row_count": len(holdout_ids),
            **state.get("class_composition", {}),
            **state.get("replay_audit", {}),
            "eligible_adaptive_count": state.get("eligible_adaptive_count"),
            "adaptive_representation_pct": state.get("adaptive_representation_pct"),
        }
        rows.append(row)
    return rows


def _ensure_h_baseline_distribution(exp_deployed: Path, reduced_df: pd.DataFrame) -> None:
    """PSI reference from O_reduced (not full 850k train)."""
    baseline_path = exp_deployed / "baseline_distribution.csv"
    feats = reduced_df.loc[:, list(MODEL_FEATURE_COLUMNS)].copy()
    feats.to_csv(baseline_path, index=False)
    feats.to_csv(exp_deployed / "baseline_v1.0.csv", index=False)


def _coerce_feature_frame(frame: pd.DataFrame, *, copy: bool = True) -> pd.DataFrame:
    out = frame.copy() if copy else frame
    for col in MODEL_FEATURE_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="raise")
    if TARGET_COLUMN in out.columns:
        out[TARGET_COLUMN] = out[TARGET_COLUMN].astype(int)
    return out


def _train_supervised_baseline(reduced_df: pd.DataFrame, validation_df: pd.DataFrame) -> dict[str, Any]:
    """Train H-Baseline on O_reduced only (no empty-adaptive concat dtype bug)."""
    train_frame = _coerce_feature_frame(reduced_df)
    val_frame = _coerce_feature_frame(validation_df)
    x_train = train_frame.loc[:, list(MODEL_FEATURE_COLUMNS)]
    y_train = train_frame[TARGET_COLUMN].astype(int)
    x_val = val_frame.loc[:, list(MODEL_FEATURE_COLUMNS)]
    y_val = val_frame[TARGET_COLUMN].astype(int)
    estimator = create_xgboost(random_state=RANDOM_STATE)
    fitted, _ = train_model(estimator, x_train, y_train)
    evaluation, _, _, _ = evaluate_split(fitted, x_val, y_val, split_name="validation")
    return {
        "candidate_model": fitted,
        "metrics": {
            "accuracy": float(evaluation.accuracy),
            "precision": float(evaluation.precision),
            "recall": float(evaluation.recall),
            "f1_score": float(evaluation.f1),
        },
    }


def _empty_adaptive_frame(reference: pd.DataFrame) -> pd.DataFrame:
    """Empty adaptive frame with dtypes matching the reduced baseline."""
    data = {col: pd.Series(dtype=reference[col].dtype) for col in MODEL_FEATURE_COLUMNS}
    data[TARGET_COLUMN] = pd.Series(dtype=reference[TARGET_COLUMN].dtype)
    return pd.DataFrame(data)


G_FULL_MATCHED = REPORTS_DIR / "experiment_g" / "full" / "matched_f_vs_g.csv"


def _ingest_stream_to_registry(
    registry: DDAPRegistry,
    stream_df: pd.DataFrame,
    features: pd.DataFrame,
) -> None:
    urls = stream_df["url"].astype(str).tolist()
    y_true = stream_df["label"].astype(int).to_numpy()
    fmat = features.loc[:, list(MODEL_FEATURE_COLUMNS)].to_numpy(dtype=float)
    for i in range(len(stream_df)):
        row_vec = fmat[i]
        feat_map = {name: float(row_vec[j]) for j, name in enumerate(MODEL_FEATURE_COLUMNS)}
        registry.append_verified_sample(
            VerifiedStreamSample(
                prediction_id=f"h-stream-{i}",
                global_stream_index=i,
                tier=EXTERNAL_STREAM_TIER,
                row_in_tier=i,
                url=urls[i],
                features=feat_map,
                verified_label=int(y_true[i]),
                prediction=0,
                probability=0.0,
                model_version="v1.0",
            )
        )


def _holdout_frame_at(registry: DDAPRegistry, train_end: int, holdout_size: int) -> pd.DataFrame:
    start = train_end + 1
    end = train_end + holdout_size
    samples = [
        s for s in registry.samples if start <= s.global_stream_index <= end
    ]
    return registry.samples_to_frame(samples)


def _run_g_schedule_evaluations(
    *,
    registry: DDAPRegistry,
    schedule_df: pd.DataFrame,
    reduced_df: pd.DataFrame,
    val_df: pd.DataFrame,
    h_baseline_model: Any,
    engine: RetrainingEngine,
    config: DDAPConfig,
    protocol: ExperimentHProtocol,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    temporal_rows: list[dict[str, Any]] = []
    leakage_rows: list[dict[str, Any]] = []
    class_comp_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []
    training_runtime_rows: list[dict[str, Any]] = []
    h_candidates: dict[str, Any] = {}

    for row in schedule_df.sort_values("train_end_global_index").itertuples(index=False):
        eval_id = str(getattr(row, "eval_id"))
        train_end = int(getattr(row, "train_end_global_index"))
        eligible = registry.training_eligible_samples(train_end)
        if len(eligible) < protocol.rwr_window_size:
            continue

        eligible_frame = registry.samples_to_frame(eligible)
        recent_frame, replay_frame, replay_audit = build_rwr_and_replay_frames(
            eligible_frame,
            rwr_window_size=config.rwr_window_size,
            replay_memory_size=protocol.replay_memory_size,
            train_end_global_index=train_end,
            seed=protocol.replay_seed,
        )
        rwr_train = recent_frame.drop(columns=["prediction_id", "url"], errors="ignore")
        adaptive_train = pd.concat(
            [rwr_train, replay_frame.drop(columns=["prediction_id", "url"], errors="ignore")],
            ignore_index=True,
        )
        h_ids = frozenset(
            recent_frame["prediction_id"].astype(str).tolist()
            + replay_frame["prediction_id"].astype(str).tolist()
        )

        t_h0 = time.perf_counter()
        h_result = engine.train_candidate_model(
            original_training_df=reduced_df,
            adaptive_dataset_df=_coerce_feature_frame(adaptive_train),
            validation_df=val_df,
            feature_columns=list(MODEL_FEATURE_COLUMNS),
        )
        h_train_seconds = time.perf_counter() - t_h0
        h_adaptive = h_result["candidate_model"]
        h_candidates[eval_id] = h_adaptive
        del h_result
        gc.collect()

        holdout_frame = _holdout_frame_at(registry, train_end, config.recent_holdout_size)
        holdout_ids = set(holdout_frame["prediction_id"].astype(str)) if not holdout_frame.empty else set()
        overlap = set(h_ids) & holdout_ids
        valid = len(overlap) == 0

        h_base_hist = evaluate_model_on_frame(h_baseline_model, val_df, threshold=config.decision_threshold)
        h_adapt_hist = evaluate_model_on_frame(h_adaptive, val_df, threshold=config.decision_threshold)
        h_base_recent = evaluate_model_on_frame(h_baseline_model, holdout_frame, threshold=config.decision_threshold)
        h_adapt_recent = evaluate_model_on_frame(h_adaptive, holdout_frame, threshold=config.decision_threshold)

        hist_delta = float(h_adapt_hist["f1"] - h_base_hist["f1"])
        recent_delta = float(h_adapt_recent["f1"] - h_base_recent["f1"])
        prevalence = float(holdout_frame[TARGET_COLUMN].mean()) if not holdout_frame.empty else None

        o_counts = _class_counts(reduced_df)
        r_counts = _class_counts(rwr_train)
        m_counts = _class_counts(replay_frame)
        total_train = o_counts["total_rows"] + r_counts["total_rows"] + m_counts["total_rows"]
        total_phish = o_counts["phishing_rows"] + r_counts["phishing_rows"] + m_counts["phishing_rows"]
        adaptive_pct = (r_counts["total_rows"] + m_counts["total_rows"]) / total_train * 100 if total_train else 0.0

        comp = {
            "eval_id": eval_id,
            "train_end_global_index": train_end,
            "training_phishing_prevalence": total_phish / total_train if total_train else 0.0,
            "adaptive_representation_pct": adaptive_pct,
            "total_training_rows": total_train,
        }
        class_comp_rows.append(comp)

        temporal_rows.append(
            {
                "eval_id": eval_id,
                "train_end_global_index": train_end,
                "holdout_prevalence": prevalence,
                "eligible_adaptive_count": len(eligible),
                **metrics_to_row("h_baseline_historical", h_base_hist),
                **metrics_to_row("h_adaptive_historical", h_adapt_hist),
                **metrics_to_row("h_baseline_recent", h_base_recent),
                **metrics_to_row("h_adaptive_recent", h_adapt_recent),
                "paired_delta_recent_f1": recent_delta,
                "paired_delta_historical_f1": hist_delta,
                "stability_pass": hist_delta >= -config.stability_f1_tolerance,
                "valid": valid,
                "overlap_count": len(overlap),
                "adaptive_representation_pct": adaptive_pct,
                **comp,
                **replay_audit,
            }
        )
        leakage_rows.append(
            {
                "eval_id": eval_id,
                "valid": valid,
                "overlap_count": len(overlap),
                "training_row_count": len(h_ids),
                "holdout_row_count": len(holdout_ids),
            }
        )
        for prefix, label in [("h_baseline_recent", "H-Baseline"), ("h_adaptive_recent", "H-Adaptive")]:
            error_rows.append(
                {
                    "eval_id": eval_id,
                    "model": label,
                    "tp": temporal_rows[-1].get(f"{prefix}_tp"),
                    "tn": temporal_rows[-1].get(f"{prefix}_tn"),
                    "fp": temporal_rows[-1].get(f"{prefix}_fp"),
                    "fn": temporal_rows[-1].get(f"{prefix}_fn"),
                    "f1": temporal_rows[-1].get(f"{prefix}_f1"),
                    "precision": temporal_rows[-1].get(f"{prefix}_precision"),
                    "recall": temporal_rows[-1].get(f"{prefix}_recall"),
                }
            )
        training_runtime_rows.append(
            {
                "eval_id": eval_id,
                "train_end_global_index": train_end,
                "h_train_seconds": h_train_seconds,
                "adaptive_rows": len(adaptive_train),
            }
        )

    return temporal_rows, leakage_rows, class_comp_rows, error_rows, training_runtime_rows, h_candidates


def run_experiment_h(
    *,
    report_dir: Path = EXPERIMENT_H_DIR,
    protocol: ExperimentHProtocol = DEFAULT_H_PROTOCOL,
    ddap_config: DDAPConfig | None = None,
    frozen_parquet: Path = FROZEN_PARQUET,
    max_stream_rows: int | None = None,
    force_baseline: bool = False,
) -> dict[str, Any]:
    """Execute Experiment H on frozen DeepURLBench stream."""
    started = time.perf_counter()
    _verify_frozen_stream_sha256()
    config = ddap_config or default_h_ddap_config(protocol)
    paths = _ensure_dirs(Path(report_dir))
    write_preregistration(paths["root"], protocol)
    _dump_json(paths["root"] / "configuration.json", asdict(protocol))

    manifest = build_reduced_baseline(
        spec=ReducedBaselineSpec(),
        force=force_baseline,
    )
    reduced_df, _ = load_reduced_baseline()

    audit_rows = [
        {"corpus": "O_full", **manifest.get("full_corpus_audit", {})},
        {"corpus": "O_reduced", **manifest.get("reduced_corpus_audit", {})},
    ]
    _safe_write_csv(pd.DataFrame(audit_rows), paths["root"] / "reduced_baseline_audit.csv")

    exp_deployed = paths["root"] / "models" / "deployed"
    exp_archive = paths["root"] / "models" / "archive"
    exp_deployed.mkdir(parents=True, exist_ok=True)
    exp_archive.mkdir(parents=True, exist_ok=True)

    reduced_df = _coerce_feature_frame(reduced_df)
    _ensure_h_baseline_distribution(exp_deployed, reduced_df)
    registry = DDAPRegistry()
    engine = RetrainingEngine(enable_ppaw=False)
    _, val_df = load_train_validation()
    val_df = _coerce_feature_frame(val_df)

    t0 = time.perf_counter()
    h_baseline_result = _train_supervised_baseline(reduced_df, val_df)
    h_baseline_model = h_baseline_result["candidate_model"]
    h_baseline_train_seconds = time.perf_counter() - t0
    joblib.dump(h_baseline_model, paths["root"] / "models" / "h_baseline.joblib")

    v1_model = joblib.load(V1_MODEL_PATH)
    baseline_vs_v1 = _compare_baseline_to_v1(h_baseline_model, v1_model, val_df, threshold=THRESHOLD)
    _dump_json(paths["root"] / "baseline_vs_v1.json", baseline_vs_v1)

    prob_rows = _probability_shift_rows(h_baseline_model, val_df, label="H-Baseline", world="historical_validation")
    prob_rows.extend(_probability_shift_rows(v1_model, val_df, label="v1.0", world="historical_validation"))

    hm = _enrich_prob_metrics(h_baseline_model, val_df, evaluate_model_on_frame(h_baseline_model, val_df, threshold=THRESHOLD))
    historical_rows = [{"model": "H-Baseline", "world": "validation", **{k: hm[k] for k in ["accuracy", "precision", "recall", "f1", "tp", "tn", "fp", "fn"]}}]

    stream_df = pd.read_parquet(frozen_parquet)
    if max_stream_rows is not None:
        stream_df = stream_df.iloc[: int(max_stream_rows)].reset_index(drop=True)
    stream_df["first_seen"] = pd.to_datetime(stream_df["first_seen"])

    cache_path = paths["cache"] / "external_frozen_features.parquet"
    features = extract_or_load_features(stream_df["url"].astype(str).tolist(), cache_path)

    cache_path = paths["cache"] / "external_frozen_features.parquet"
    features = extract_or_load_features(stream_df["url"].astype(str).tolist(), cache_path)
    _ingest_stream_to_registry(registry, stream_df, features)
    del features
    gc.collect()

    if not G_FULL_MATCHED.exists():
        raise FileNotFoundError(f"Experiment G schedule required for matched H replay: {G_FULL_MATCHED}")
    g_schedule = pd.read_csv(G_FULL_MATCHED)
    if max_stream_rows is not None:
        g_schedule = g_schedule[g_schedule["train_end_global_index"] < int(max_stream_rows)]

    temporal_rows, leakage_rows, class_comp_rows, error_rows, training_runtime_rows, h_candidates = _run_g_schedule_evaluations(
        registry=registry,
        schedule_df=g_schedule,
        reduced_df=reduced_df,
        val_df=val_df,
        h_baseline_model=h_baseline_model,
        engine=engine,
        config=config,
        protocol=protocol,
    )
    temporal_df = pd.DataFrame(temporal_rows)
    _safe_write_csv(temporal_df, paths["root"] / "temporal_metrics.csv")
    _safe_write_csv(temporal_df, paths["root"] / "candidate_metrics.csv")
    _safe_write_csv(pd.DataFrame(leakage_rows), paths["root"] / "leakage_audit.csv")
    _safe_write_csv(pd.DataFrame(class_comp_rows), paths["root"] / "class_composition.csv")
    _safe_write_csv(pd.DataFrame(error_rows), paths["root"] / "error_decomposition.csv")
    _safe_write_csv(pd.DataFrame(historical_rows), paths["root"] / "historical_metrics.csv")
    if training_runtime_rows:
        _safe_write_csv(pd.DataFrame(training_runtime_rows), paths["root"] / "training_runtime.csv")

    saturated = temporal_df[temporal_df.get("eligible_adaptive_count", 0).fillna(0) >= 10_000]
    endpoint_h_adaptive = h_baseline_model
    endpoint_rule = "H-Baseline (no saturated eval)" 
    if not saturated.empty:
        final_row = saturated.sort_values("train_end_global_index").iloc[-1]
        final_eid = str(final_row["eval_id"])
        if final_eid in h_candidates:
            endpoint_h_adaptive = h_candidates[final_eid]
            endpoint_rule = f"final saturated eval {final_eid} train_end={int(final_row['train_end_global_index'])}"
    joblib.dump(endpoint_h_adaptive, paths["root"] / "models" / "h_adaptive_endpoint.joblib")

    endpoint_manifest = {
        "endpoint_rule": endpoint_rule,
        "threshold": THRESHOLD,
        "final_train_end": int(saturated["train_end_global_index"].max()) if not saturated.empty else None,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _dump_json(paths["root"] / "models" / "endpoint_manifest.json", endpoint_manifest)

    hist_p = FINAL_EVAL_DIR / "historical_final_test.parquet"
    recent_p = FINAL_EVAL_DIR / "recent_final_test.parquet"
    mixed_p = FINAL_EVAL_DIR / "mixed_final_test.parquet"
    endpoint_rows: list[dict[str, Any]] = []
    endpoint_rows.extend(_score_model_on_worlds(h_baseline_model, "H-Baseline", historical_path=hist_p, recent_path=recent_p, mixed_path=mixed_p))
    endpoint_rows.extend(_score_model_on_worlds(endpoint_h_adaptive, "H-Adaptive", historical_path=hist_p, recent_path=recent_p, mixed_path=mixed_p))
    endpoint_rows.extend(_score_model_on_worlds(v1_model, "v1.0", historical_path=hist_p, recent_path=recent_p, mixed_path=mixed_p))
    if F_MODEL_PATH.exists():
        endpoint_rows.extend(_score_model_on_worlds(joblib.load(F_MODEL_PATH), "F", historical_path=hist_p, recent_path=recent_p, mixed_path=mixed_p))
    if G_RECOVERED_PATH.exists():
        endpoint_rows.extend(_score_model_on_worlds(joblib.load(G_RECOVERED_PATH), "G", historical_path=hist_p, recent_path=recent_p, mixed_path=mixed_p))
    endpoint_df = pd.DataFrame(endpoint_rows)
    _safe_write_csv(endpoint_df, paths["root"] / "endpoint_comparison.csv")

    prob_rows.extend(_probability_shift_rows(endpoint_h_adaptive, val_df, label="H-Adaptive", world="historical_validation"))
    prob_df = pd.DataFrame([r for r in prob_rows if "aggregate" not in r])
    prob_metrics = pd.DataFrame(
        [
            {
                "comparison": "H-Baseline vs v1.0",
                "delta_mean_probability": baseline_vs_v1.get("h_mean_probability", np.nan) - baseline_vs_v1.get("v1_mean_probability", np.nan),
                "delta_predicted_positive_rate": baseline_vs_v1.get("h_predicted_positive_rate", np.nan) - baseline_vs_v1.get("v1_predicted_positive_rate", np.nan),
            }
        ]
    )
    _safe_write_csv(prob_df, paths["root"] / "probability_shift_samples.csv")
    _safe_write_csv(prob_metrics, paths["root"] / "probability_shift_metrics.csv")

    elapsed = time.perf_counter() - started
    analysis = run_experiment_h_analysis(
        report_dir=paths["root"],
        temporal_df=temporal_df,
        historical_df=pd.DataFrame(historical_rows),
        error_df=pd.DataFrame(error_rows),
        prob_df=prob_df,
        endpoint_df=endpoint_df,
        baseline_vs_v1=baseline_vs_v1,
        manifest=manifest,
        elapsed_seconds=elapsed,
    )

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": asdict(protocol),
        "h_baseline_train_seconds": h_baseline_train_seconds,
        "n_evaluations": len(temporal_rows),
        "elapsed_seconds": elapsed,
        "analysis": analysis,
        "endpoint_manifest": endpoint_manifest,
    }
    _dump_json(paths["root"] / "run_summary.json", payload)
    return payload
