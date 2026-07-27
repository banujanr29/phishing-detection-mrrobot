"""Experiment F — External temporal validation of frozen DDAP on DeepURLBench."""

from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.ml.adaptive import AdaptiveExperimentRecorder, AdaptiveLearningPipeline
from src.ml.adaptive.config import (
    ADAPTIVE_MODEL_FAMILY,
    ARCHIVE_MODEL_DIR,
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
    TRAIN_CSV_PATH,
)
from src.ml.experiment_e import (
    _DriftCycleStubRetrain,
    _NeverPromoteComparator,
    _enrich_comparison_rows,
    _finalize_pending_evaluations,
)
from src.ml.experiment_f_analysis import run_experiment_f_analysis
from src.ml.experiment_f_freeze import FROZEN_METADATA, FROZEN_PARQUET
from src.ml.nb09_experiment import EVAL_CADENCE, _dump_json, _ensure_dirs, _resolve_baseline_metrics, _safe_write_csv, extract_or_load_features, load_train_validation

logger = logging.getLogger(__name__)

EXPERIMENT_F_DIR = REPORTS_DIR / "experiment_f"
EXTERNAL_STREAM_TIER = "external"
STARTING_MODEL_VERSION = "v1.0"


@dataclass(frozen=True)
class ExperimentFProtocol:
    experiment: str
    experiment_type: str
    feature_engineering_contract: str
    feature_matrix_version: str
    model_family: str
    starting_deployed_version: str
    promotion_rule: str
    rwr_window_size: int
    recent_holdout_size: int
    stability_f1_tolerance: float
    stability_f1_tolerance_rationale: str
    ppaw_enabled: bool
    magg_enabled: bool
    shuffle: bool
    decision_threshold: float
    random_state: int
    eval_cadence: int
    window_size: int
    frozen_stream_path: str
    frozen_stream_metadata_path: str
    retraining_corpus: str
    phiusiil_history_excluded: bool


DEFAULT_F_PROTOCOL = ExperimentFProtocol(
    experiment="F_external_DDAP",
    experiment_type="external_validation",
    feature_engineering_contract=FEATURE_ENGINEERING_CONTRACT,
    feature_matrix_version=FEATURE_MATRIX_VERSION,
    model_family=ADAPTIVE_MODEL_FAMILY,
    starting_deployed_version=STARTING_MODEL_VERSION,
    promotion_rule=(
        "overlap_count==0 AND candidate_recent_F1 > deployed_recent_F1 "
        "AND candidate_historical_F1 >= deployed_historical_F1 - delta"
    ),
    rwr_window_size=DDAP_RWR_WINDOW_SIZE,
    recent_holdout_size=DDAP_RECENT_HOLDOUT_SIZE,
    stability_f1_tolerance=DDAP_STABILITY_F1_TOLERANCE,
    stability_f1_tolerance_rationale=(
        "δ=0.004945 established during Experiment E DDAP development; carried forward "
        "unchanged so DeepURLBench remains external validation, not a tuning dataset."
    ),
    ppaw_enabled=False,
    magg_enabled=False,
    shuffle=False,
    decision_threshold=0.5,
    random_state=RANDOM_STATE,
    eval_cadence=EVAL_CADENCE,
    window_size=WINDOW_SIZE,
    frozen_stream_path=str(FROZEN_PARQUET.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    frozen_stream_metadata_path=str(FROZEN_METADATA.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    retraining_corpus="original_train ∪ latest W=10000 eligible external adaptive rows",
    phiusiil_history_excluded=True,
)


def default_f_ddap_config(protocol: ExperimentFProtocol | None = None) -> DDAPConfig:
    proto = protocol or DEFAULT_F_PROTOCOL
    return DDAPConfig(
        rwr_window_size=int(proto.rwr_window_size),
        recent_holdout_size=int(proto.recent_holdout_size),
        stability_f1_tolerance=float(proto.stability_f1_tolerance),
        decision_threshold=float(proto.decision_threshold),
        enable_fpr_guard=False,
    )


def _experiment_model_dirs(report_dir: Path) -> tuple[Path, Path]:
    deployed = report_dir / "adaptive_models" / "deployed"
    archive = report_dir / "adaptive_models" / "archive"
    deployed.mkdir(parents=True, exist_ok=True)
    archive.mkdir(parents=True, exist_ok=True)
    return deployed, archive


def bootstrap_starting_v1(
    *,
    exp_deployed: Path,
    exp_archive: Path,
    source_archive: Path = ARCHIVE_MODEL_DIR,
    version: str = STARTING_MODEL_VERSION,
) -> None:
    """Seed Experiment F with original supervised champion v1.0 (isolated from E-dev state)."""
    exp_deployed.mkdir(parents=True, exist_ok=True)
    exp_archive.mkdir(parents=True, exist_ok=True)
    if any(exp_deployed.iterdir()) or any(exp_archive.iterdir()):
        return
    src_model = source_archive / f"model_{version}.joblib"
    src_meta = source_archive / f"metadata_{version}.json"
    src_baseline = source_archive / f"baseline_{version}.csv"
    if not src_model.exists():
        raise FileNotFoundError(f"Missing starting model: {src_model}")
    shutil.copy2(src_model, exp_deployed / "current_model.joblib")
    shutil.copy2(src_model, exp_deployed / "champion.joblib")
    if src_baseline.exists():
        shutil.copy2(src_baseline, exp_deployed / "baseline_distribution.csv")
        shutil.copy2(src_baseline, exp_deployed / f"baseline_{version}.csv")
    if src_meta.exists():
        meta = json.loads(src_meta.read_text(encoding="utf-8"))
        meta["model_path"] = str(exp_deployed / "current_model.joblib")
        meta["baseline_distribution_path"] = str(exp_deployed / "baseline_distribution.csv")
        meta["promotion_reason"] = {
            "type": "experiment_f_bootstrap",
            "note": "Original supervised champion v1.0 — not Experiment E final v1.9",
        }
        (exp_deployed / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    shutil.copy2(src_model, exp_archive / f"model_{version}.joblib")
    if src_meta.exists():
        shutil.copy2(src_meta, exp_archive / f"metadata_{version}.json")
    if src_baseline.exists():
        shutil.copy2(src_baseline, exp_archive / f"baseline_{version}.csv")


def _load_train_fe_vectors() -> set[tuple]:
    train = pd.read_csv(TRAIN_CSV_PATH, usecols=["label", *MODEL_FEATURE_COLUMNS])
    return {
        tuple(row)
        for row in train.loc[:, list(MODEL_FEATURE_COLUMNS)].itertuples(index=False, name=None)
    }


def _per_sample_predictions(
    *,
    eval_id: str,
    holdout_samples: list[VerifiedStreamSample],
    deployed_model: Any,
    candidate_model: Any,
    deployed_version: str,
    candidate_version: str,
    threshold: float,
    stream_meta: pd.DataFrame,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sample in holdout_samples:
        x = np.asarray(
            [[float(sample.features[c]) for c in MODEL_FEATURE_COLUMNS]],
            dtype=float,
        )
        dep_proba = float(deployed_model.predict_proba(x)[0, 1])
        cand_proba = float(candidate_model.predict_proba(x)[0, 1])
        meta = stream_meta.iloc[sample.global_stream_index] if sample.global_stream_index < len(stream_meta) else {}
        rows.append(
            {
                "eval_id": eval_id,
                "prediction_id": sample.prediction_id,
                "stream_index": sample.global_stream_index,
                "first_seen": meta.get("first_seen"),
                "true_label": int(sample.verified_label),
                "deployed_version": deployed_version,
                "deployed_probability": dep_proba,
                "deployed_prediction": int(dep_proba >= threshold),
                "candidate_version": candidate_version,
                "candidate_probability": cand_proba,
                "candidate_prediction": int(cand_proba >= threshold),
                "phiusiil_raw_overlap": bool(meta.get("phiusiil_raw_overlap", False)),
                "phiusiil_normalized_overlap": bool(meta.get("phiusiil_normalized_overlap", False)),
            }
        )
    return rows


def write_preregistration(report_dir: Path, protocol: ExperimentFProtocol) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    frozen_meta = json.loads(FROZEN_METADATA.read_text(encoding="utf-8")) if FROZEN_METADATA.exists() else {}
    md = "\n".join(
        [
            "# Experiment F Pre-Registration — External DDAP Validation",
            "",
            "## Status",
            "",
            "Experiment F is an **external validation** of the already-frozen DDAP policy",
            "developed in Experiment E (PhiUSIIL stream). **No parameter may be tuned**",
            "using Experiment F outcomes.",
            "",
            "## Research question",
            "",
            "Can frozen DDAP transfer to an independent chronological DeepURLBench stream",
            "while preserving historical model performance?",
            "",
            "## Frozen stream",
            "",
            f"- Path: `{protocol.frozen_stream_path}`",
            f"- SHA-256: `{frozen_meta.get('parquet_sha256', 'pending')}`",
            f"- Rows: {frozen_meta.get('final_rows', 'pending')}",
            "",
            "## Frozen DDAP parameters",
            "",
            f"- RWR W = {protocol.rwr_window_size}",
            f"- Holdout H = {protocol.recent_holdout_size}",
            f"- δ = {protocol.stability_f1_tolerance}",
            f"- Threshold = {protocol.decision_threshold}",
            f"- PPAW = OFF",
            "",
            "## δ rationale",
            "",
            protocol.stability_f1_tolerance_rationale,
            "",
            "## Starting model",
            "",
            f"- `{protocol.starting_deployed_version}` original supervised champion",
            "- NOT Experiment E final v1.9",
            "",
            "## Promotion rule",
            "",
            protocol.promotion_rule,
            "",
            "## Retraining corpus",
            "",
            protocol.retraining_corpus,
            "",
            f"- PhiUSIIL history excluded: {protocol.phiusiil_history_excluded}",
            "",
        ]
    )
    (report_dir / "preregistration.md").write_text(md, encoding="utf-8")
    _dump_json(report_dir / "configuration.json", asdict(protocol))


def run_experiment_f(
    *,
    report_dir: Path = EXPERIMENT_F_DIR,
    protocol: ExperimentFProtocol = DEFAULT_F_PROTOCOL,
    ddap_config: DDAPConfig | None = None,
    frozen_parquet: Path = FROZEN_PARQUET,
    max_stream_rows: int | None = None,
    execute_stream: bool = True,
) -> dict[str, Any]:
    """Execute Experiment F on the frozen DeepURLBench stream."""
    if not execute_stream:
        write_preregistration(report_dir, protocol)
        _dump_json(report_dir / "configuration.json", asdict(protocol))
        return {"status": "configured_only"}

    if not frozen_parquet.exists():
        raise FileNotFoundError(f"Frozen stream missing: {frozen_parquet}")

    started = time.perf_counter()
    config = ddap_config or default_f_ddap_config(protocol)
    paths = _ensure_dirs(Path(report_dir))
    write_preregistration(paths["root"], protocol)
    _dump_json(paths["root"] / "configuration.json", asdict(protocol))

    exp_deployed, exp_archive = _experiment_model_dirs(paths["root"])
    bootstrap_starting_v1(exp_deployed=exp_deployed, exp_archive=exp_archive)

    version_manager = VersionManager(deployed_dir=exp_deployed, archive_dir=exp_archive)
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
    train_fe_vectors = _load_train_fe_vectors()

    stream_df = pd.read_parquet(frozen_parquet)
    if max_stream_rows is not None:
        stream_df = stream_df.iloc[: int(max_stream_rows)].reset_index(drop=True)
    stream_df["first_seen"] = pd.to_datetime(stream_df["first_seen"])

    cache_path = paths["cache"] / "external_frozen_features.parquet"
    features = extract_or_load_features(stream_df["url"].astype(str).tolist(), cache_path)
    fe_tuples = features.loc[:, list(MODEL_FEATURE_COLUMNS)].apply(tuple, axis=1)
    stream_df["fe_vector_seen_in_train"] = fe_tuples.isin(train_fe_vectors)

    promotion_rows: list[dict[str, Any]] = []
    leakage_rows: list[dict[str, Any]] = []
    training_window_rows: list[dict[str, Any]] = []
    holdout_window_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    all_cycles: list[dict[str, Any]] = []
    per_sample_rows: list[dict[str, Any]] = []
    replaced_snapshots: dict[str, Path] = {}
    promotion_events: list[dict[str, Any]] = []

    seen_eval_ids: set[str] = set()
    current_model_ref: list[Any] = [pipeline.get_deployed_model()]
    current_version_ref: list[str] = [pipeline._safe_current_version() or STARTING_MODEL_VERSION]
    cycle_index = 0
    samples_since_eval = 0

    urls = stream_df["url"].astype(str).tolist()
    y_true = stream_df["label"].astype(int).to_numpy()
    fmat = features.loc[:, list(MODEL_FEATURE_COLUMNS)].to_numpy(dtype=float)

    def _process_rows(finalized: list[dict[str, Any]]) -> None:
        nonlocal current_model_ref, current_version_ref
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
            comparison_rows.append(row)
            pending = next(p for p in registry.pending_evaluations if p.eval_id == eid)
            holdout_samples = registry.holdout_samples(pending)
            cand_ver = f"candidate_{eid[:8]}"
            per_sample_rows.extend(
                _per_sample_predictions(
                    eval_id=eid,
                    holdout_samples=holdout_samples,
                    deployed_model=current_model_ref[0],
                    candidate_model=pending.candidate_model,
                    deployed_version=str(current_version_ref[0]),
                    candidate_version=cand_ver,
                    threshold=config.decision_threshold,
                    stream_meta=stream_df,
                )
            )
            if row.get("promoted"):
                replaced_path = paths["root"] / "replaced_models" / f"replaced_at_{eid}.joblib"
                replaced_path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(current_model_ref[0], replaced_path)
                replaced_snapshots[eid] = replaced_path
                promotion_events.append(
                    {
                        "eval_id": eid,
                        "promoted_from_version": str(current_version_ref[0]),
                        "stream_index": int(row["train_end_global_index"]),
                    }
                )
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
                    promotion_reason={"ddap_eval_id": eid, "experiment": "F_external_DDAP", "rule": protocol.promotion_rule},
                )
                promoted_ver = version_manager.get_current_metadata()["version"]
                promoted_path = exp_archive / f"model_{promoted_ver}.joblib"
                if version_manager.current_model_path.exists():
                    shutil.copy2(version_manager.current_model_path, promoted_path)
                current_model_ref[0] = pipeline.get_deployed_model()
                current_version_ref[0] = pipeline._safe_current_version() or current_version_ref[0]

    for i in range(len(stream_df)):
        global_index = i
        row_vec = fmat[i]
        feat_map = {name: float(row_vec[j]) for j, name in enumerate(MODEL_FEATURE_COLUMNS)}
        current_model = current_model_ref[0]
        current_version = current_version_ref[0]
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
                tier=EXTERNAL_STREAM_TIER,
                row_in_tier=global_index,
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
            tier=EXTERNAL_STREAM_TIER,
            deployed_model=current_model,
            validation_df=val_df,
            config=config,
        )
        _process_rows(finalized)
        current_model = current_model_ref[0]
        current_version = current_version_ref[0]

        samples_since_eval += 1
        if pipeline.sliding_window.is_full() and samples_since_eval >= protocol.eval_cadence:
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
                "tier": EXTERNAL_STREAM_TIER,
                "cycle_index": cycle_index,
                "row_in_tier": i,
                "global_stream_row": global_index,
                "drift_detected": status.get("drift_detected"),
                "retraining_triggered": status.get("retraining_triggered"),
                "psi_summary": status.get("psi_summary"),
                "ks_summary": status.get("ks_summary"),
            }
            all_cycles.append(cycle_row)

            if status.get("retraining_triggered"):
                rwr_frame, rwr_audit = registry.build_rwr_training_frame(
                    global_index,
                    config.rwr_window_size,
                )
                training_ids = frozenset(rwr_frame["prediction_id"].astype(str).tolist())
                rwr_train = rwr_frame.drop(columns=["prediction_id", "url"], errors="ignore")
                candidate_result = engine.train_candidate_model(
                    original_training_df=train_df,
                    adaptive_dataset_df=rwr_train,
                    validation_df=val_df,
                    feature_columns=list(MODEL_FEATURE_COLUMNS),
                )
                pending = registry.register_pending_evaluation(
                    tier=EXTERNAL_STREAM_TIER,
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
                        "tier": EXTERNAL_STREAM_TIER,
                        "cycle_index": cycle_index,
                        "train_end_global_index": global_index,
                        **rwr_audit,
                        "training_prediction_id_count": len(training_ids),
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

    if registry.samples:
        last_global = registry.samples[-1].global_stream_index
        finalized_tail = _finalize_pending_evaluations(
            registry=registry,
            global_index=last_global,
            tier=EXTERNAL_STREAM_TIER,
            deployed_model=current_model_ref[0],
            validation_df=val_df,
            config=config,
        )
        _process_rows(finalized_tail)

    comparison_rows = _enrich_comparison_rows(comparison_rows)
    comparison_df = pd.DataFrame(comparison_rows)

    pred_dir = paths["root"] / "per_sample_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    if per_sample_rows:
        pred_df = pd.DataFrame(per_sample_rows)
        pred_df.to_parquet(pred_dir / "all_evaluations.parquet", index=False)

    _safe_write_csv(pd.DataFrame(all_cycles), paths["root"] / "cycles" / "cycles_all.csv")
    _safe_write_csv(pd.DataFrame(training_window_rows), paths["root"] / "training_windows.csv")
    _safe_write_csv(pd.DataFrame(holdout_window_rows), paths["root"] / "holdout_windows.csv")
    _safe_write_csv(pd.DataFrame(leakage_rows), paths["root"] / "leakage_audit.csv")
    _safe_write_csv(comparison_df, paths["root"] / "dual_distribution_comparison.csv")
    _safe_write_csv(comparison_df, paths["root"] / "promotion_events.csv")

    promo_stats = {
        "n_evaluations": len(comparison_rows),
        "n_valid_evaluations": int(sum(1 for r in comparison_rows if r.get("valid"))),
        "n_promotions": int(sum(1 for r in comparison_rows if r.get("promoted"))),
        "n_invalid_leakage": int(sum(1 for r in comparison_rows if not r.get("valid"))),
        "mean_delta_recent_f1": float(np.mean([r["delta_recent_f1"] for r in comparison_rows])) if comparison_rows else None,
        "mean_delta_historical_f1": float(np.mean([r["delta_historical_f1"] for r in comparison_rows])) if comparison_rows else None,
        "promotion_rule": protocol.promotion_rule,
        "stability_f1_tolerance": config.stability_f1_tolerance,
        "recent_holdout_size": config.recent_holdout_size,
    }
    _dump_json(paths["root"] / "promotion_statistics.json", promo_stats)

    frozen_summary = json.loads(FROZEN_METADATA.read_text(encoding="utf-8")) if FROZEN_METADATA.exists() else {}
    _dump_json(paths["root"] / "frozen_stream_summary.json", frozen_summary)

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": asdict(protocol),
        "ddap_config": asdict(config),
        "starting_model_version": STARTING_MODEL_VERSION,
        "final_model_version": version_manager.get_current_metadata()["version"],
        "activity": {
            "n_cycles": len(all_cycles),
            "n_retrains": int(sum(1 for c in all_cycles if c.get("retraining_triggered"))),
            "n_ddap_evaluations": len(comparison_rows),
            "n_promotions": promo_stats["n_promotions"],
            "stream_rows": len(stream_df),
        },
        "promotion_statistics": promo_stats,
        "elapsed_seconds": time.perf_counter() - started,
    }
    _dump_json(paths["root"] / "experiment_summary.json", payload)
    (paths["root"] / "experiment_summary.md").write_text(
        "\n".join(
            [
                "# Experiment F — External DDAP Validation",
                "",
                f"Generated (UTC): {payload['created_at_utc']}",
                "",
                f"- Stream rows: {len(stream_df)}",
                f"- DDAP evaluations: {promo_stats['n_evaluations']}",
                f"- Promotions: {promo_stats['n_promotions']}",
                f"- Starting model: {STARTING_MODEL_VERSION}",
                f"- Final model: {payload['final_model_version']}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    scoring_df = features.copy()
    scoring_df[TARGET_COLUMN] = stream_df["label"].astype(int).values
    scoring_df["stream_index"] = stream_df.index.astype(int)

    analysis = run_experiment_f_analysis(
        report_dir=paths["root"],
        comparison_df=comparison_df,
        stream_df=stream_df,
        cycles_df=pd.DataFrame(all_cycles),
        per_sample_df=pd.DataFrame(per_sample_rows) if per_sample_rows else pd.DataFrame(),
        replaced_snapshots=replaced_snapshots,
        val_df=val_df,
        train_fe_vectors=train_fe_vectors,
        protocol=protocol,
        scoring_df=scoring_df,
    )
    payload["analysis"] = analysis
    _dump_json(paths["root"] / "experiment_summary.json", payload)
    return payload


__all__ = [
    "DEFAULT_F_PROTOCOL",
    "EXPERIMENT_F_DIR",
    "bootstrap_starting_v1",
    "default_f_ddap_config",
    "run_experiment_f",
    "write_preregistration",
]
