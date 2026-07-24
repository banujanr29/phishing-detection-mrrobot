"""Experiment D — Recent-Window Retraining (RWR) orchestration."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.ml.adaptive import AdaptiveExperimentRecorder, AdaptiveLearningPipeline
from src.ml.adaptive.config import (
    ADAPTIVE_MODEL_FAMILY,
    REQUIRED_FEATURE_ENGINEERING_CONTRACT,
    REQUIRED_FEATURE_MATRIX_VERSION,
    WINDOW_SIZE,
)
from src.ml.adaptive.retraining_engine import RetrainingEngine
from src.ml.adaptive.rwr import select_recent_adaptive_window, tier_counts_in_index_range
from src.ml.adaptive.version_manager import VersionManager
from src.ml.constants import (
    FEATURE_ENGINEERING_CONTRACT,
    FEATURE_MATRIX_VERSION,
    MODEL_FEATURE_COLUMNS,
    PROJECT_ROOT,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
)
from src.ml.experiment_d_plots import generate_experiment_d_dev_figures
from src.ml.nb09_experiment import (
    EVAL_CADENCE,
    STREAM_DIR,
    TIER_ORDER,
    _dump_json,
    _ensure_dirs,
    _resolve_baseline_metrics,
    _safe_write_csv,
    extract_or_load_features,
    load_tier_stream,
    load_train_validation,
    metrics_from_arrays,
    stream_context_metrics,
)

logger = logging.getLogger(__name__)

EXPERIMENT_D_DEV_DIR: Path = REPORTS_DIR / "experiment_d" / "dev"
EXP_A_DIR: Path = REPORTS_DIR / "nb09"
SAMPLES_PER_TIER_DEV: int = 10_000
RWR_W_DEV: int = 10_000


@dataclass(frozen=True)
class ExperimentDProtocol:
    experiment: str
    feature_engineering_contract: str
    feature_matrix_version: str
    model_family: str
    promotion_rule: str
    drift_rule: str
    rwr_window_size: int
    ppaw_enabled: bool
    magg_enabled: bool
    stream_order: tuple[str, ...]
    samples_per_tier: int
    total_stream_samples: int
    shuffle: bool
    retrain_corpus: str
    random_state: int
    eval_cadence: int
    window_size: int


DEFAULT_D_PROTOCOL = ExperimentDProtocol(
    experiment="D_dev_RWR",
    feature_engineering_contract=FEATURE_ENGINEERING_CONTRACT,
    feature_matrix_version=FEATURE_MATRIX_VERSION,
    model_family=ADAPTIVE_MODEL_FAMILY,
    promotion_rule="candidate_f1 > current_f1",
    drift_rule="PSI AND KS AND Performance",
    rwr_window_size=RWR_W_DEV,
    ppaw_enabled=False,
    magg_enabled=False,
    stream_order=TIER_ORDER,
    samples_per_tier=SAMPLES_PER_TIER_DEV,
    total_stream_samples=SAMPLES_PER_TIER_DEV * len(TIER_ORDER),
    shuffle=False,
    retrain_corpus="original_train UNION last_W(adaptive_history)",
    random_state=RANDOM_STATE,
    eval_cadence=EVAL_CADENCE,
    window_size=WINDOW_SIZE,
)


def global_stream_row(tier: str, row_in_tier: int, samples_per_tier: int) -> int:
    return TIER_ORDER.index(tier) * samples_per_tier + int(row_in_tier)


def _regime_slice_end(row_in_tier: int, window: int = 500) -> tuple[int, int]:
    end = int(row_in_tier)
    return max(0, end - window + 1), end


def compute_regime_metrics(
    *,
    deployed_model: Any,
    candidate_model: Any,
    features: pd.DataFrame,
    y_true: np.ndarray,
) -> dict[str, Any]:
    if len(y_true) == 0:
        return {"deployed": {}, "candidate": {}, "delta_f1": None}
    x = features.loc[:, list(MODEL_FEATURE_COLUMNS)]
    proba_d = np.asarray(deployed_model.predict_proba(x)[:, 1], dtype=float)
    dep = metrics_from_arrays(y_true, (proba_d >= 0.5).astype(int), proba_d)
    proba_c = np.asarray(candidate_model.predict_proba(x)[:, 1], dtype=float)
    cand = metrics_from_arrays(y_true, (proba_c >= 0.5).astype(int), proba_c)
    return {
        "n_samples": int(len(y_true)),
        "prevalence": float(np.mean(y_true)),
        "deployed": dep,
        "candidate": cand,
        "delta_f1": float(cand["f1"] - dep["f1"]),
        "delta_recall": float(cand["recall"] - dep["recall"]),
        "delta_precision": float(cand["precision"] - dep["precision"]),
        "delta_roc_auc": (
            None
            if dep["roc_auc"] is None or cand["roc_auc"] is None
            else float(cand["roc_auc"] - dep["roc_auc"])
        ),
        "delta_pr_auc": (
            None
            if dep["pr_auc"] is None or cand["pr_auc"] is None
            else float(cand["pr_auc"] - dep["pr_auc"])
        ),
    }


def build_rwr_composition_row(
    *,
    tier: str,
    cycle_index: int,
    row_in_tier: int,
    global_row: int,
    rwr: Mapping[str, Any],
    tier_boundaries: list[tuple[str, int, int]],
    original_train_rows: int,
    rwr_frame: pd.DataFrame | None,
    samples_per_tier: int,
) -> dict[str, Any]:
    start = int(rwr.get("window_start_index", -1))
    end = int(rwr.get("window_end_index", -1))
    counts = tier_counts_in_index_range(start, end, tier_boundaries)
    rwr_phish: float | None = None
    if rwr_frame is not None and not rwr_frame.empty:
        label_col = TARGET_COLUMN if TARGET_COLUMN in rwr_frame.columns else "verified_label"
        if label_col in rwr_frame.columns:
            rwr_phish = float(rwr_frame[label_col].astype(int).mean())
    rwr_n = int(rwr.get("rwr_used_count", 0))
    hard_n = counts.get("hard", 0)
    combined = int(original_train_rows) + rwr_n
    return {
        "tier": tier,
        "cycle_index": cycle_index,
        "row_in_tier": row_in_tier,
        "global_stream_row": global_row,
        "adaptive_total_seen": int(rwr.get("adaptive_total_count", 0)),
        "rwr_window_size_config": int(rwr.get("rwr_window_size") or 0),
        "rwr_used_count": rwr_n,
        "window_start_index": start,
        "window_end_index": end,
        "oldest_sample_index": int(rwr.get("oldest_sample_index", -1)),
        "newest_sample_index": int(rwr.get("newest_sample_index", -1)),
        "rwr_easy_rows": counts.get("easy", 0),
        "rwr_medium_rows": counts.get("medium", 0),
        "rwr_hard_rows": hard_n,
        "rwr_easy_pct": counts.get("easy", 0) / rwr_n if rwr_n else 0.0,
        "rwr_medium_pct": counts.get("medium", 0) / rwr_n if rwr_n else 0.0,
        "rwr_hard_pct": hard_n / rwr_n if rwr_n else 0.0,
        "original_train_rows": original_train_rows,
        "combined_candidate_training_rows": combined,
        "hard_pct_of_rwr": hard_n / rwr_n if rwr_n else 0.0,
        "hard_pct_of_combined": hard_n / combined if combined else 0.0,
        "rwr_phishing_prevalence": rwr_phish,
    }


def _comparison_to_candidate_row(
    *,
    tier: str,
    cycle_index: int,
    row_in_tier: int,
    comparison: Mapping[str, Any],
    candidate_metrics: Mapping[str, Any] | None,
    deployed_metrics: Mapping[str, Any],
    samples_per_tier: int,
) -> dict[str, Any]:
    cand = dict(candidate_metrics or {})
    return {
        "tier": tier,
        "cycle_index": cycle_index,
        "row_in_tier": row_in_tier,
        "global_stream_row": global_stream_row(tier, row_in_tier, samples_per_tier),
        "deployed_f1": float(comparison.get("current_f1", 0)),
        "candidate_f1": float(comparison.get("candidate_f1", cand.get("f1_score", 0))),
        "delta_f1": float(comparison.get("improvement", 0)),
        "deployed_precision": comparison.get("current_precision"),
        "candidate_precision": comparison.get("candidate_precision"),
        "deployed_recall": comparison.get("current_recall"),
        "candidate_recall": comparison.get("candidate_recall"),
        "deployed_roc_auc": comparison.get("current_roc_auc"),
        "candidate_roc_auc": comparison.get("candidate_roc_auc"),
        "candidate_accuracy": cand.get("accuracy"),
        "candidate_pr_auc": cand.get("pr_auc"),
        "rejection_margin": float(comparison.get("improvement", 0)),
        "promoted": bool(comparison.get("candidate_is_better")),
    }


def _parse_comparison(raw: Any) -> dict[str, Any]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return {}
    if isinstance(raw, dict):
        return raw
    return json.loads(str(raw))


def build_matched_exp_a_comparison(
    d_candidate_df: pd.DataFrame,
    samples_per_tier: int = SAMPLES_PER_TIER_DEV,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for tier in TIER_ORDER:
        path = EXP_A_DIR / "cycles" / f"cycles_{tier}.csv"
        if path.exists():
            df = pd.read_csv(path)
            frames.append(df.loc[df["row_in_tier"] < samples_per_tier])
    if not frames or d_candidate_df.empty:
        return pd.DataFrame()
    exp_a = pd.concat(frames, ignore_index=True)
    exp_a_re = exp_a.loc[exp_a["retraining_triggered"].astype(bool)]
    rows: list[dict[str, Any]] = []
    for _, drow in d_candidate_df.iterrows():
        match = exp_a_re.loc[
            (exp_a_re["tier"] == drow["tier"])
            & (exp_a_re["row_in_tier"] == drow["row_in_tier"])
        ]
        if match.empty:
            continue
        acmp = _parse_comparison(match.iloc[0].get("comparison_summary_json"))
        rows.append(
            {
                "tier": drow["tier"],
                "row_in_tier": int(drow["row_in_tier"]),
                "global_stream_row": int(drow["global_stream_row"]),
                "exp_a_candidate_f1": float(acmp.get("candidate_f1", np.nan)),
                "exp_d_candidate_f1": float(drow["candidate_f1"]),
                "d_minus_a_candidate_f1": float(drow["candidate_f1"])
                - float(acmp.get("candidate_f1", 0)),
                "exp_a_rejection_margin": float(acmp.get("improvement", np.nan)),
                "exp_d_rejection_margin": float(drow["rejection_margin"]),
            }
        )
    return pd.DataFrame(rows)


def run_experiment_d_dev(
    *,
    report_dir: Path = EXPERIMENT_D_DEV_DIR,
    stream_dir: Path = STREAM_DIR,
    rwr_window_size: int = RWR_W_DEV,
    samples_per_tier: int = SAMPLES_PER_TIER_DEV,
) -> dict[str, Any]:
    """Execute Experiment D-dev."""
    started = time.perf_counter()
    paths = _ensure_dirs(Path(report_dir))
    protocol = DEFAULT_D_PROTOCOL
    _dump_json(paths["root"] / "configuration.json", asdict(protocol))

    boundaries = [
        ("easy", 0, samples_per_tier),
        ("medium", samples_per_tier, 2 * samples_per_tier),
        ("hard", 2 * samples_per_tier, 3 * samples_per_tier),
    ]

    version_manager = VersionManager()
    baseline_metrics = _resolve_baseline_metrics(version_manager)
    recorder = AdaptiveExperimentRecorder(paths["adaptive_artefacts"])
    pipeline = AdaptiveLearningPipeline(
        version_manager=version_manager,
        experiment_recorder=recorder,
        retraining_engine=RetrainingEngine(enable_ppaw=False),
        persist_experiment_artefacts=True,
        enable_magg=False,
        enable_rwr=True,
        rwr_window_size=int(rwr_window_size),
    )

    train_df, val_df = load_train_validation()
    original_train_rows = len(train_df)
    reference_df = version_manager.get_current_baseline()

    all_cycles: list[dict[str, Any]] = []
    rwr_audit_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    regime_rows: list[dict[str, Any]] = []
    retrain_rows: list[dict[str, Any]] = []
    contexts: dict[str, Any] = {}
    cumulative_offset = 0

    for tier in TIER_ORDER:
        logger.info("===== EXPERIMENT D DEV TIER: %s =====", tier.upper())
        tier_df = load_tier_stream(tier, stream_dir=stream_dir).iloc[:samples_per_tier]
        tier_df = tier_df.reset_index(drop=True)
        cache_path = paths["cache"] / f"{tier}_features.parquet"
        features = extract_or_load_features(tier_df["url"].tolist(), cache_path)
        contexts[tier] = stream_context_metrics(tier_df)

        y_true = tier_df["true_label"].to_numpy(dtype=int)
        urls = tier_df["url"].astype(str).tolist()
        fmat = features.loc[:, list(MODEL_FEATURE_COLUMNS)].to_numpy(dtype=float)
        cycle_rows: list[dict[str, Any]] = []
        samples_since_eval = 0
        cycle_index = 0
        current_baseline = dict(baseline_metrics)
        current_reference = reference_df
        current_model = pipeline.get_deployed_model()
        current_version = pipeline._safe_current_version() or "unknown"
        online_rows: list[dict[str, Any]] = []

        for i in range(len(tier_df)):
            row_vec = fmat[i]
            feat_map = {
                name: float(row_vec[j]) for j, name in enumerate(MODEL_FEATURE_COLUMNS)
            }
            proba = float(current_model.predict_proba(row_vec.reshape(1, -1))[0, 1])
            pred = int(proba >= 0.5)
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
                    "global_stream_row": cumulative_offset + i,
                    "true_label": int(y_true[i]),
                    "predicted_label": pred,
                    "prediction_probability": proba,
                    "model_version": str(current_version),
                }
            )

            if pipeline.sliding_window.is_full() and samples_since_eval >= EVAL_CADENCE:
                cycle_index += 1
                t0 = time.perf_counter()
                status = pipeline.evaluate_adaptive_cycle(
                    original_training_df=train_df,
                    validation_df=val_df,
                    baseline_metrics=current_baseline,
                    reference_df=current_reference,
                    feature_engineering_contract=REQUIRED_FEATURE_ENGINEERING_CONTRACT,
                    feature_matrix_version=REQUIRED_FEATURE_MATRIX_VERSION,
                )
                elapsed = time.perf_counter() - t0
                samples_since_eval = 0
                cmp_ = status.get("comparison_summary") or {}
                cand_val = status.get("candidate_validation_metrics") or {}

                if status.get("candidate_promoted"):
                    current_baseline = _resolve_baseline_metrics(pipeline.version_manager)
                    current_reference = pipeline.version_manager.get_current_baseline()
                    current_model = pipeline.get_deployed_model()
                    current_version = pipeline._safe_current_version() or current_version

                cycle_row = {
                    "tier": tier,
                    "cycle_index": cycle_index,
                    "row_in_tier": i,
                    "global_stream_row": cumulative_offset + i,
                    "processing_time_seconds": elapsed,
                    "drift_detected": status.get("drift_detected"),
                    "retraining_triggered": status.get("retraining_triggered"),
                    "candidate_promoted": status.get("candidate_promoted"),
                    "candidate_rejected": status.get("candidate_rejected"),
                    "adaptive_dataset_size": status.get("adaptive_dataset_size"),
                    "comparison_summary_json": json.dumps(cmp_) if cmp_ else None,
                }
                cycle_rows.append(cycle_row)
                all_cycles.append(cycle_row)

                if status.get("retraining_triggered"):
                    rwr = status.get("rwr") or {}
                    rwr_full = pipeline._adaptive_dataset_frame()
                    rwr_train, _ = select_recent_adaptive_window(rwr_full, rwr_window_size)
                    g_row = cumulative_offset + i
                    rwr_audit_rows.append(
                        build_rwr_composition_row(
                            tier=tier,
                            cycle_index=cycle_index,
                            row_in_tier=i,
                            global_row=g_row,
                            rwr=rwr,
                            tier_boundaries=boundaries,
                            original_train_rows=original_train_rows,
                            rwr_frame=rwr_train,
                            samples_per_tier=samples_per_tier,
                        )
                    )
                    candidate_rows.append(
                        _comparison_to_candidate_row(
                            tier=tier,
                            cycle_index=cycle_index,
                            row_in_tier=i,
                            comparison=cmp_,
                            candidate_metrics=cand_val,
                            deployed_metrics=current_baseline,
                            samples_per_tier=samples_per_tier,
                        )
                    )
                    r_start, r_end = _regime_slice_end(i)
                    cand_model = pipeline._last_candidate_model
                    if cand_model is not None:
                        reg = compute_regime_metrics(
                            deployed_model=current_model,
                            candidate_model=cand_model,
                            features=features.iloc[r_start : r_end + 1],
                            y_true=y_true[r_start : r_end + 1],
                        )
                        reg.update(
                            {
                                "tier": tier,
                                "cycle_index": cycle_index,
                                "row_in_tier": i,
                                "global_stream_row": g_row,
                                "regime_start_row": r_start,
                                "regime_end_row": r_end,
                                "regime_definition": (
                                    "current tier rows [start,end] inclusive, no future labels"
                                ),
                            }
                        )
                        regime_rows.append(reg)
                    retrain_rows.append(
                        {
                            "tier": tier,
                            "cycle_index": cycle_index,
                            "row_in_tier": i,
                            "global_stream_row": g_row,
                            **{k: cmp_.get(k) for k in cmp_},
                            "processing_time_seconds": elapsed,
                        }
                    )

        online_path = paths["per_tier"] / tier / "online_predictions.csv"
        online_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(online_rows).to_csv(online_path, index=False)
        _safe_write_csv(pd.DataFrame(cycle_rows), paths["cycles"] / f"cycles_{tier}.csv")
        cumulative_offset += len(tier_df)

    rwr_df = pd.DataFrame(rwr_audit_rows)
    cand_df = pd.DataFrame(candidate_rows)
    regime_df = pd.DataFrame(regime_rows)
    cycles_df = pd.DataFrame(all_cycles)
    matched_a = build_matched_exp_a_comparison(cand_df, samples_per_tier)

    _safe_write_csv(rwr_df, paths["root"] / "rwr_window_composition.csv")
    _safe_write_csv(cand_df, paths["root"] / "candidate_metrics.csv")
    _safe_write_csv(regime_df, paths["root"] / "regime_metrics.csv")
    _safe_write_csv(pd.DataFrame(retrain_rows), paths["root"] / "retraining_events.csv")
    _safe_write_csv(matched_a, paths["root"] / "matched_experiment_a_comparison.csv")
    if not cycles_df.empty:
        _safe_write_csv(cycles_df, paths["root"] / "cycles_all.csv")

    n_cycles = len(cycles_df)
    n_drift = int(cycles_df["drift_detected"].astype(bool).sum()) if n_cycles else 0
    n_retrain = int(cycles_df["retraining_triggered"].astype(bool).sum()) if n_cycles else 0
    n_promote = int(cycles_df["candidate_promoted"].astype(bool).sum()) if n_cycles else 0
    n_reject = int(cycles_df["candidate_rejected"].astype(bool).sum()) if n_cycles else 0
    delta_f1 = cand_df["delta_f1"].tolist() if not cand_df.empty else []

    promo_stats = {
        "n_candidates": len(cand_df),
        "n_retrains": n_retrain,
        "n_promotions": n_promote,
        "n_rejections": n_reject,
        "promotion_rule": protocol.promotion_rule,
        "mean_delta_f1": float(np.mean(delta_f1)) if delta_f1 else None,
        "median_delta_f1": float(np.median(delta_f1)) if delta_f1 else None,
        "std_delta_f1": float(np.std(delta_f1)) if delta_f1 else None,
        "min_delta_f1": float(np.min(delta_f1)) if delta_f1 else None,
        "max_delta_f1": float(np.max(delta_f1)) if delta_f1 else None,
    }
    _dump_json(paths["root"] / "promotion_statistics.json", promo_stats)

    runtime = {
        "elapsed_seconds": time.perf_counter() - started,
        "n_cycles": n_cycles,
        "n_drift_positive": n_drift,
        "n_retrains": n_retrain,
    }
    _dump_json(paths["root"] / "runtime_statistics.json", runtime)

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": asdict(protocol),
        "contexts": contexts,
        "activity": {
            "n_cycles": n_cycles,
            "n_drift_positive": n_drift,
            "n_retrains": n_retrain,
            "n_promotions": n_promote,
            "n_rejections": n_reject,
            "final_adaptive_dataset_size": pipeline.adaptive_dataset.size(),
        },
        "promotion_statistics": promo_stats,
        "runtime_statistics": runtime,
        "matched_exp_a": {
            "n_paired": len(matched_a),
            "mean_d_minus_a_candidate_f1": float(matched_a["d_minus_a_candidate_f1"].mean())
            if not matched_a.empty
            else None,
        },
        "elapsed_seconds": runtime["elapsed_seconds"],
        "report_dir": (
            str(paths["root"].relative_to(PROJECT_ROOT)).replace("\\", "/")
            if paths["root"].is_relative_to(PROJECT_ROOT)
            else str(paths["root"].resolve()).replace("\\", "/")
        ),
    }
    _dump_json(paths["root"] / "experiment_summary.json", payload)
    (paths["root"] / "experiment_summary.md").write_text(
        _summary_md(payload, promo_stats, matched_a), encoding="utf-8"
    )
    generate_experiment_d_dev_figures(
        rwr_df=rwr_df,
        cand_df=cand_df,
        cycles_df=cycles_df,
        matched_a=matched_a,
        regime_df=regime_df,
        figures_dir=paths["figures"],
    )
    return payload


def _summary_md(
    payload: Mapping[str, Any],
    promo_stats: Mapping[str, Any],
    matched_a: pd.DataFrame,
) -> str:
    return "\n".join(
        [
            "# Experiment D-dev — Recent-Window Retraining",
            "",
            f"Generated (UTC): {payload['created_at_utc']}",
            "",
            f"- Retrains: {payload['activity']['n_retrains']}",
            f"- Promotions: {payload['activity']['n_promotions']}",
            f"- Mean ΔF1: {promo_stats.get('mean_delta_f1')}",
            f"- Paired D−A: {payload['matched_exp_a']['mean_d_minus_a_candidate_f1']}",
            "",
        ]
    )


__all__ = [
    "DEFAULT_D_PROTOCOL",
    "EXPERIMENT_D_DEV_DIR",
    "build_matched_exp_a_comparison",
    "run_experiment_d_dev",
]
