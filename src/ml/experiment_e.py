"""Experiment E — Dual-Distribution Adaptive Promotion (DDAP) orchestration."""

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
    DDAP_RECENT_HOLDOUT_SIZE,
    DDAP_RWR_WINDOW_SIZE,
    DDAP_STABILITY_F1_TOLERANCE,
    REQUIRED_FEATURE_ENGINEERING_CONTRACT,
    REQUIRED_FEATURE_MATRIX_VERSION,
    WINDOW_SIZE,
)
from src.ml.adaptive.ddap import (
    DDAPConfig,
    DDAPRegistry,
    VerifiedStreamSample,
    audit_leakage,
    ddap_promotion_decision,
    evaluate_dual_distribution,
    metrics_to_row,
)
from src.ml.adaptive.model_comparator import ModelComparator
from src.ml.adaptive.retraining_engine import RetrainingEngine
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
from src.ml.experiment_e_plots import generate_experiment_e_dev_figures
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
    stream_context_metrics,
)

logger = logging.getLogger(__name__)

EXPERIMENT_E_DEV_DIR: Path = REPORTS_DIR / "experiment_e" / "dev"
SAMPLES_PER_TIER_DEV: int = 10_000


class _DriftCycleStubRetrain:
    """Placeholder retrain for pipeline drift cycles; DDAP trains externally."""

    def train_candidate_model(self, **_: Any) -> dict[str, Any]:
        from sklearn.tree import DecisionTreeClassifier

        model = DecisionTreeClassifier(max_depth=1, random_state=0)
        model.fit([[0.0], [1.0]], [0, 1])
        return {
            "candidate_model": model,
            "metrics": {"f1_score": 0.0, "accuracy": 0.0, "precision": 0.0, "recall": 0.0},
            "training_size": 0,
            "adaptive_sample_count": 0,
            "model_family": "XGBoost",
        }


class _NeverPromoteComparator(ModelComparator):
    def compare_models(self, current_model_metrics: Mapping[str, Any], candidate_model_metrics: Mapping[str, Any]) -> dict[str, Any]:
        result = super().compare_models(current_model_metrics, candidate_model_metrics)
        result["candidate_is_better"] = False
        result["reason"] = "DDAP experiment — pipeline promotion disabled"
        return result


@dataclass(frozen=True)
class ExperimentEProtocol:
    experiment: str
    feature_engineering_contract: str
    feature_matrix_version: str
    model_family: str
    promotion_rule: str
    rwr_window_size: int
    recent_holdout_size: int
    stability_f1_tolerance: float
    ppaw_enabled: bool
    magg_enabled: bool
    stream_order: tuple[str, ...]
    samples_per_tier: int
    total_stream_samples: int
    shuffle: bool
    decision_threshold: float
    random_state: int
    eval_cadence: int
    window_size: int


DEFAULT_E_PROTOCOL = ExperimentEProtocol(
    experiment="E_dev_DDAP",
    feature_engineering_contract=FEATURE_ENGINEERING_CONTRACT,
    feature_matrix_version=FEATURE_MATRIX_VERSION,
    model_family=ADAPTIVE_MODEL_FAMILY,
    promotion_rule=(
        "candidate_recent_F1 > deployed_recent_F1 "
        "AND candidate_historical_F1 >= deployed_historical_F1 - delta"
    ),
    rwr_window_size=DDAP_RWR_WINDOW_SIZE,
    recent_holdout_size=DDAP_RECENT_HOLDOUT_SIZE,
    stability_f1_tolerance=DDAP_STABILITY_F1_TOLERANCE,
    ppaw_enabled=False,
    magg_enabled=False,
    stream_order=TIER_ORDER,
    samples_per_tier=SAMPLES_PER_TIER_DEV,
    total_stream_samples=SAMPLES_PER_TIER_DEV * len(TIER_ORDER),
    shuffle=False,
    decision_threshold=0.5,
    random_state=RANDOM_STATE,
    eval_cadence=EVAL_CADENCE,
    window_size=WINDOW_SIZE,
)


def default_ddap_config(protocol: ExperimentEProtocol | None = None) -> DDAPConfig:
    proto = protocol or DEFAULT_E_PROTOCOL
    return DDAPConfig(
        rwr_window_size=int(proto.rwr_window_size),
        recent_holdout_size=int(proto.recent_holdout_size),
        stability_f1_tolerance=float(proto.stability_f1_tolerance),
        decision_threshold=float(proto.decision_threshold),
        enable_fpr_guard=False,
    )


def _finalize_pending_evaluations(
    *,
    registry: DDAPRegistry,
    global_index: int,
    tier: str,
    deployed_model: Any,
    validation_df: pd.DataFrame,
    config: DDAPConfig,
) -> list[dict[str, Any]]:
    """Complete DDAP evaluations whose holdout blocks have fully arrived."""
    rows: list[dict[str, Any]] = []
    for pending in registry.ready_evaluations(global_index):
        holdout_samples = registry.holdout_samples(pending)
        holdout_frame = registry.samples_to_frame(holdout_samples)
        if TARGET_COLUMN not in holdout_frame.columns and not holdout_frame.empty:
            raise RuntimeError("Holdout frame missing target column.")
        audit = audit_leakage(pending)
        dep_hist, cand_hist, dep_recent, cand_recent = evaluate_dual_distribution(
            deployed_model=deployed_model,
            candidate_model=pending.candidate_model,
            historical_validation_df=validation_df,
            holdout_frame=holdout_frame,
            config=config,
        )
        decision = ddap_promotion_decision(
            audit=audit,
            dep_hist=dep_hist,
            cand_hist=cand_hist,
            dep_recent=dep_recent,
            cand_recent=cand_recent,
            config=config,
        )
        pending.status = "evaluated" if decision.valid else "invalid"
        prevalence = (
            float(holdout_frame[TARGET_COLUMN].mean()) if not holdout_frame.empty else None
        )
        row = {
            "eval_id": pending.eval_id,
            "tier": tier,
            "cycle_index": pending.cycle_index,
            "train_end_global_index": pending.train_end_global_index,
            "holdout_start_global_index": pending.holdout_start_global_index,
            "holdout_end_global_index": pending.holdout_end_global_index,
            "holdout_prevalence": prevalence,
            **metrics_to_row("deployed_historical", dep_hist),
            **metrics_to_row("candidate_historical", cand_hist),
            **metrics_to_row("deployed_recent", dep_recent),
            **metrics_to_row("candidate_recent", cand_recent),
            **decision.as_dict(),
            **audit.as_dict(),
        }
        rows.append(row)
    return rows


def _enrich_comparison_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for row in rows:
        out = dict(row)
        out["delta_recent_f1"] = float(out["candidate_recent_f1"] - out["deployed_recent_f1"])
        out["delta_historical_f1"] = float(
            out["candidate_historical_f1"] - out["deployed_historical_f1"]
        )
        out["delta_recent_precision"] = float(
            out.get("candidate_recent_precision", 0) - out.get("deployed_recent_precision", 0)
        )
        out["delta_recent_recall"] = float(
            out.get("candidate_recent_recall", 0) - out.get("deployed_recent_recall", 0)
        )
        out["delta_recent_roc_auc"] = (
            None
            if out.get("candidate_recent_roc_auc") is None
            or out.get("deployed_recent_roc_auc") is None
            else float(out["candidate_recent_roc_auc"] - out["deployed_recent_roc_auc"])
        )
        out["delta_recent_pr_auc"] = (
            None
            if out.get("candidate_recent_pr_auc") is None
            or out.get("deployed_recent_pr_auc") is None
            else float(out["candidate_recent_pr_auc"] - out["deployed_recent_pr_auc"])
        )
        out["delta_recent_fp"] = int(out.get("candidate_recent_fp", 0) - out.get("deployed_recent_fp", 0))
        out["delta_recent_fn"] = int(out.get("candidate_recent_fn", 0) - out.get("deployed_recent_fn", 0))
        out["delta_historical_precision"] = float(
            out.get("candidate_historical_precision", 0) - out.get("deployed_historical_precision", 0)
        )
        out["delta_historical_recall"] = float(
            out.get("candidate_historical_recall", 0) - out.get("deployed_historical_recall", 0)
        )
        out["delta_historical_fp"] = int(
            out.get("candidate_historical_fp", 0) - out.get("deployed_historical_fp", 0)
        )
        out["delta_historical_fn"] = int(
            out.get("candidate_historical_fn", 0) - out.get("deployed_historical_fn", 0)
        )
        enriched.append(out)
    return enriched


def _process_finalized_rows(
    finalized: list[dict[str, Any]],
    *,
    registry: DDAPRegistry,
    train_df: pd.DataFrame,
    version_manager: VersionManager,
    protocol: ExperimentEProtocol,
    promotion_rows: list[dict[str, Any]],
    leakage_rows: list[dict[str, Any]],
    historical_rows: list[dict[str, Any]],
    recent_rows: list[dict[str, Any]],
    comparison_rows: list[dict[str, Any]],
    seen_eval_ids: set[str],
    pipeline: AdaptiveLearningPipeline,
    current_model_ref: list[Any],
    current_version_ref: list[str],
) -> None:
    for row in finalized:
        eid = str(row["eval_id"])
        if eid in seen_eval_ids:
            continue
        seen_eval_ids.add(eid)
        promotion_rows.append(row)
        leakage_rows.append(
            {
                "eval_id": eid,
                "valid": row.get("valid"),
                "overlap_count": row.get("overlap_count"),
                "overlapping_prediction_ids": row.get("overlapping_prediction_ids"),
                "training_row_count": row.get("training_row_count"),
                "holdout_row_count": row.get("holdout_row_count"),
                "training_start_index": row.get("training_start_index"),
                "training_end_index": row.get("training_end_index"),
                "holdout_start_index": row.get("holdout_start_index"),
                "holdout_end_index": row.get("holdout_end_index"),
            }
        )
        historical_rows.append(
            {k: v for k, v in row.items() if "historical" in k or k in {"eval_id", "tier", "cycle_index"}}
        )
        recent_rows.append(
            {k: v for k, v in row.items() if "recent" in k or k in {"eval_id", "tier", "holdout_prevalence"}}
        )
        comparison_rows.append(row)
        if row.get("promoted"):
            pending = next(p for p in registry.pending_evaluations if p.eval_id == eid)
            combined = pd.concat(
                [
                    train_df,
                    registry.samples_to_frame(
                        registry.training_eligible_samples(pending.train_end_global_index)
                    ).drop(columns=["prediction_id", "url"], errors="ignore"),
                ],
                ignore_index=True,
            )
            version_manager.promote_candidate(
                candidate_model=pending.candidate_model,
                candidate_metrics={
                    "f1_score": row["candidate_historical_f1"],
                    "f1": row["candidate_historical_f1"],
                    "accuracy": row.get("candidate_historical_accuracy"),
                    "precision": row.get("candidate_historical_precision"),
                    "recall": row.get("candidate_historical_recall"),
                },
                training_df=combined,
                feature_columns=list(MODEL_FEATURE_COLUMNS),
                promotion_reason={"ddap_eval_id": eid, "rule": protocol.promotion_rule},
            )
            current_model_ref[0] = pipeline.get_deployed_model()
            current_version_ref[0] = pipeline._safe_current_version() or current_version_ref[0]


def run_experiment_e_dev(
    *,
    report_dir: Path = EXPERIMENT_E_DEV_DIR,
    stream_dir: Path = STREAM_DIR,
    protocol: ExperimentEProtocol = DEFAULT_E_PROTOCOL,
    ddap_config: DDAPConfig | None = None,
    samples_per_tier: int | None = None,
    execute_stream: bool = True,
) -> dict[str, Any]:
    """Execute Experiment E-dev (DDAP). Set ``execute_stream=False`` for config-only."""
    if not execute_stream:
        paths = _ensure_dirs(Path(report_dir))
        _dump_json(paths["root"] / "configuration.json", asdict(protocol))
        return {"status": "configured_only", "report_dir": str(paths["root"])}

    started = time.perf_counter()
    samples_per_tier = int(samples_per_tier or protocol.samples_per_tier)
    config = ddap_config or default_ddap_config(protocol)
    paths = _ensure_dirs(Path(report_dir))
    _dump_json(paths["root"] / "configuration.json", asdict(protocol))

    version_manager = VersionManager()
    recorder = AdaptiveExperimentRecorder(paths["adaptive_artefacts"])
    engine = RetrainingEngine(enable_ppaw=False)
    pipeline = AdaptiveLearningPipeline(
        version_manager=version_manager,
        experiment_recorder=recorder,
        retraining_engine=_DriftCycleStubRetrain(),  # type: ignore[arg-type]
        model_comparator=_NeverPromoteComparator(),
        persist_experiment_artefacts=True,
        enable_magg=False,
        enable_rwr=False,
    )
    registry = DDAPRegistry()
    train_df, val_df = load_train_validation()
    baseline_metrics = _resolve_baseline_metrics(version_manager)

    promotion_rows: list[dict[str, Any]] = []
    leakage_rows: list[dict[str, Any]] = []
    training_window_rows: list[dict[str, Any]] = []
    holdout_window_rows: list[dict[str, Any]] = []
    historical_rows: list[dict[str, Any]] = []
    recent_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    all_cycles: list[dict[str, Any]] = []
    contexts: dict[str, Any] = {}

    global_offset = 0
    seen_eval_ids: set[str] = set()
    current_model_ref: list[Any] = [pipeline.get_deployed_model()]
    current_version_ref: list[str] = [pipeline._safe_current_version() or "unknown"]
    for tier in TIER_ORDER:
        logger.info("===== EXPERIMENT E DEV TIER: %s =====", tier.upper())
        tier_df = load_tier_stream(tier, stream_dir=stream_dir).iloc[:samples_per_tier]
        tier_df = tier_df.reset_index(drop=True)
        cache_path = paths["cache"] / f"{tier}_features.parquet"
        features = extract_or_load_features(tier_df["url"].tolist(), cache_path)
        contexts[tier] = stream_context_metrics(tier_df)

        y_true = tier_df["true_label"].to_numpy(dtype=int)
        urls = tier_df["url"].astype(str).tolist()
        fmat = features.loc[:, list(MODEL_FEATURE_COLUMNS)].to_numpy(dtype=float)
        cycle_index = 0
        samples_since_eval = 0
        current_model = current_model_ref[0]
        current_version = current_version_ref[0]

        for i in range(len(tier_df)):
            global_index = global_offset + i
            row_vec = fmat[i]
            feat_map = {
                name: float(row_vec[j]) for j, name in enumerate(MODEL_FEATURE_COLUMNS)
            }
            proba = float(current_model.predict_proba(row_vec.reshape(1, -1))[0, 1])
            pred = int(proba >= config.decision_threshold)
            record = pipeline.process_prediction(
                url=urls[i],
                features=feat_map,
                prediction=pred,
                probability=proba,
                model_version=str(current_version),
            )
            pipeline.verify_prediction(record, true_label=int(y_true[i]))
            registry.append_verified_sample(
                VerifiedStreamSample(
                    prediction_id=record.prediction_id,
                    global_stream_index=global_index,
                    tier=tier,
                    row_in_tier=i,
                    url=urls[i],
                    features=feat_map,
                    verified_label=int(y_true[i]),
                    prediction=pred,
                    probability=proba,
                    model_version=str(current_version),
                )
            )

            finalized = _finalize_pending_evaluations(
                registry=registry,
                global_index=global_index,
                tier=tier,
                deployed_model=current_model,
                validation_df=val_df,
                config=config,
            )
            _process_finalized_rows(
                finalized,
                registry=registry,
                train_df=train_df,
                version_manager=version_manager,
                protocol=protocol,
                promotion_rows=promotion_rows,
                leakage_rows=leakage_rows,
                historical_rows=historical_rows,
                recent_rows=recent_rows,
                comparison_rows=comparison_rows,
                seen_eval_ids=seen_eval_ids,
                pipeline=pipeline,
                current_model_ref=current_model_ref,
                current_version_ref=current_version_ref,
            )
            current_model = current_model_ref[0]
            current_version = current_version_ref[0]

            samples_since_eval += 1
            if pipeline.sliding_window.is_full() and samples_since_eval >= EVAL_CADENCE:
                cycle_index += 1
                samples_since_eval = 0
                status = pipeline.evaluate_adaptive_cycle(
                    original_training_df=train_df,
                    validation_df=val_df,
                    baseline_metrics=baseline_metrics,
                    reference_df=version_manager.get_current_baseline(),
                    feature_engineering_contract=REQUIRED_FEATURE_ENGINEERING_CONTRACT,
                    feature_matrix_version=REQUIRED_FEATURE_MATRIX_VERSION,
                )
                cycle_row = {
                    "tier": tier,
                    "cycle_index": cycle_index,
                    "row_in_tier": i,
                    "global_stream_row": global_index,
                    "drift_detected": status.get("drift_detected"),
                    "retraining_triggered": status.get("retraining_triggered"),
                }
                all_cycles.append(cycle_row)

                if status.get("retraining_triggered"):
                    rwr_frame, rwr_audit = registry.build_rwr_training_frame(
                        global_index,
                        config.rwr_window_size,
                    )
                    if "prediction_id" not in rwr_frame.columns:
                        raise RuntimeError("DDAP training frame missing prediction_id.")
                    training_ids = frozenset(rwr_frame["prediction_id"].astype(str).tolist())
                    rwr_train = rwr_frame.drop(columns=["prediction_id", "url"], errors="ignore")
                    candidate_result = engine.train_candidate_model(
                        original_training_df=train_df,
                        adaptive_dataset_df=rwr_train,
                        validation_df=val_df,
                        feature_columns=list(MODEL_FEATURE_COLUMNS),
                    )
                    pending = registry.register_pending_evaluation(
                        tier=tier,
                        cycle_index=cycle_index,
                        train_end_global_index=global_index,
                        holdout_size=config.recent_holdout_size,
                        training_prediction_ids=training_ids,
                        candidate_model=candidate_result["candidate_model"],
                        deployed_model_version=str(current_version),
                    )
                    training_window_rows.append(
                        {
                            "eval_id": pending.eval_id,
                            "tier": tier,
                            "cycle_index": cycle_index,
                            "train_end_global_index": global_index,
                            "eligible_adaptive_count": rwr_audit.get("eligible_adaptive_count"),
                            "rwr_used_count": rwr_audit.get("rwr_used_count"),
                            "training_prediction_id_count": len(training_ids),
                            **rwr_audit,
                        }
                    )
                    holdout_window_rows.append(
                        {
                            "eval_id": pending.eval_id,
                            "holdout_start_global_index": pending.holdout_start_global_index,
                            "holdout_end_global_index": pending.holdout_end_global_index,
                            "holdout_size": config.recent_holdout_size,
                        }
                    )

        global_offset += len(tier_df)

    # Finalize any pending evaluations at stream end (may be incomplete → invalid).
    if registry.samples:
        last_global = registry.samples[-1].global_stream_index
        finalized_tail = _finalize_pending_evaluations(
            registry=registry,
            global_index=last_global,
            tier=TIER_ORDER[-1],
            deployed_model=current_model,
            validation_df=val_df,
            config=config,
        )
        _process_finalized_rows(
            finalized_tail,
            registry=registry,
            train_df=train_df,
            version_manager=version_manager,
            protocol=protocol,
            promotion_rows=promotion_rows,
            leakage_rows=leakage_rows,
            historical_rows=historical_rows,
            recent_rows=recent_rows,
            comparison_rows=comparison_rows,
            seen_eval_ids=seen_eval_ids,
            pipeline=pipeline,
            current_model_ref=current_model_ref,
            current_version_ref=current_version_ref,
        )

    comparison_rows = _enrich_comparison_rows(comparison_rows)
    figures_dir = paths["root"] / "figures"
    generate_experiment_e_dev_figures(
        comparison_df=pd.DataFrame(comparison_rows),
        figures_dir=figures_dir,
    )

    mean_delta_recent = (
        float(np.mean([r["delta_recent_f1"] for r in comparison_rows]))
        if comparison_rows
        else None
    )
    mean_delta_hist = (
        float(np.mean([r["delta_historical_f1"] for r in comparison_rows]))
        if comparison_rows
        else None
    )
    promo_stats = {
        "n_evaluations": len(promotion_rows),
        "n_valid_evaluations": int(sum(1 for r in promotion_rows if r.get("valid"))),
        "n_promotions": int(sum(1 for r in promotion_rows if r.get("promoted"))),
        "n_invalid_leakage": int(sum(1 for r in promotion_rows if not r.get("valid"))),
        "mean_delta_recent_f1": mean_delta_recent,
        "mean_delta_historical_f1": mean_delta_hist,
        "promotion_rule": protocol.promotion_rule,
        "stability_f1_tolerance": config.stability_f1_tolerance,
        "recent_holdout_size": config.recent_holdout_size,
    }
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": asdict(protocol),
        "ddap_config": asdict(config),
        "contexts": contexts,
        "activity": {
            "n_cycles": len(all_cycles),
            "n_retrains": int(sum(1 for c in all_cycles if c.get("retraining_triggered"))),
            "n_ddap_evaluations": len(promotion_rows),
            "n_promotions": promo_stats["n_promotions"],
        },
        "promotion_statistics": promo_stats,
        "elapsed_seconds": time.perf_counter() - started,
        "report_dir": str(paths["root"].relative_to(PROJECT_ROOT)).replace("\\", "/")
        if paths["root"].is_relative_to(PROJECT_ROOT)
        else str(paths["root"]),
    }

    _safe_write_csv(pd.DataFrame(training_window_rows), paths["root"] / "candidate_training_windows.csv")
    _safe_write_csv(pd.DataFrame(holdout_window_rows), paths["root"] / "recent_holdout_windows.csv")
    _safe_write_csv(pd.DataFrame(leakage_rows), paths["root"] / "leakage_audit.csv")
    _safe_write_csv(pd.DataFrame(historical_rows), paths["root"] / "historical_metrics.csv")
    _safe_write_csv(pd.DataFrame(recent_rows), paths["root"] / "recent_metrics.csv")
    _safe_write_csv(pd.DataFrame(comparison_rows), paths["root"] / "dual_distribution_comparison.csv")
    _safe_write_csv(pd.DataFrame(promotion_rows), paths["root"] / "promotion_events.csv")
    _dump_json(paths["root"] / "promotion_statistics.json", promo_stats)
    _dump_json(paths["root"] / "experiment_summary.json", payload)
    (paths["root"] / "experiment_summary.md").write_text(
        _summary_md(payload, promo_stats), encoding="utf-8"
    )
    return payload


def _summary_md(payload: Mapping[str, Any], promo: Mapping[str, Any]) -> str:
    return "\n".join(
        [
            "# Experiment E-dev — Dual-Distribution Adaptive Promotion",
            "",
            f"Generated (UTC): {payload['created_at_utc']}",
            "",
            f"- DDAP evaluations: {promo.get('n_evaluations')}",
            f"- Valid evaluations: {promo.get('n_valid_evaluations')}",
            f"- Promotions: {promo.get('n_promotions')}",
            f"- Mean ΔRecent F1: {promo.get('mean_delta_recent_f1')}",
            f"- Mean ΔHistorical F1: {promo.get('mean_delta_historical_f1')}",
            "",
        ]
    )


__all__ = [
    "DEFAULT_E_PROTOCOL",
    "EXPERIMENT_E_DEV_DIR",
    "default_ddap_config",
    "run_experiment_e_dev",
]
