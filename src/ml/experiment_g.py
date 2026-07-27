"""Experiment G — Bounded replay memory (coupled F vs G counterfactual on DeepURLBench)."""

from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
    LeakageAuditResult,
    VerifiedStreamSample,
    audit_leakage,
    ddap_promotion_decision,
    evaluate_dual_distribution,
    evaluate_model_on_frame,
    metrics_to_row,
)
from src.ml.adaptive.replay_memory import (
    build_rwr_and_replay_frames,
    classify_holdout_memory_category,
    fe_vector_tuples,
)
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
from src.ml.experiment_e import _DriftCycleStubRetrain, _NeverPromoteComparator
from src.ml.experiment_f import STARTING_MODEL_VERSION, bootstrap_starting_v1
from src.ml.experiment_f_freeze import FROZEN_METADATA, FROZEN_PARQUET
from src.ml.experiment_g_analysis import run_experiment_g_analysis
from src.ml.nb09_experiment import EVAL_CADENCE, _dump_json, _ensure_dirs, _resolve_baseline_metrics, _safe_write_csv, extract_or_load_features, load_train_validation

logger = logging.getLogger(__name__)

EXPERIMENT_G_DEV_DIR = REPORTS_DIR / "experiment_g" / "dev"
EXPERIMENT_G_FULL_DIR = REPORTS_DIR / "experiment_g" / "full"
EXTERNAL_STREAM_TIER = "external"
REPLAY_MEMORY_SIZE = 5_000
REPLAY_SEED = 42
G_DEV_MAX_ROWS = 25_000
FROZEN_STREAM_SHA256 = "496adde22e57a4f7e5f0e90d5f534f2de4d47b6b701775b5fd6b80fe257e8640"


@dataclass(frozen=True)
class ExperimentGProtocol:
    experiment: str
    experiment_type: str
    comparison_tier: str
    feature_engineering_contract: str
    feature_matrix_version: str
    model_family: str
    starting_deployed_version: str
    promotion_rule: str
    rwr_window_size: int
    replay_memory_size: int
    replay_algorithm: str
    replay_seed: int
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
    frozen_stream_sha256: str
    f_retraining_corpus: str
    g_retraining_corpus: str
    phiusiil_history_excluded: bool
    g_dev_max_rows: int
    xgb_train_from_scratch: bool
    xgb_model_continuation: bool


DEFAULT_G_PROTOCOL = ExperimentGProtocol(
    experiment="G_replay_memory_dev",
    experiment_type="coupled_f_vs_g_counterfactual",
    comparison_tier="tier_1_coupled_counterfactual",
    feature_engineering_contract=FEATURE_ENGINEERING_CONTRACT,
    feature_matrix_version=FEATURE_MATRIX_VERSION,
    model_family=ADAPTIVE_MODEL_FAMILY,
    starting_deployed_version=STARTING_MODEL_VERSION,
    promotion_rule=(
        "overlap_count==0 AND candidate_recent_F1 > deployed_recent_F1 "
        "AND candidate_historical_F1 >= deployed_historical_F1 - delta "
        "(F-candidate only; G is counterfactual for deployment)"
    ),
    rwr_window_size=DDAP_RWR_WINDOW_SIZE,
    replay_memory_size=REPLAY_MEMORY_SIZE,
    replay_algorithm="stratified_chronological_reservoir",
    replay_seed=REPLAY_SEED,
    recent_holdout_size=DDAP_RECENT_HOLDOUT_SIZE,
    stability_f1_tolerance=DDAP_STABILITY_F1_TOLERANCE,
    stability_f1_tolerance_rationale=(
        "δ=0.004945 established during Experiment E DDAP development; unchanged in G "
        "to isolate replay memory as the sole candidate-training factor."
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
    frozen_stream_sha256=FROZEN_STREAM_SHA256,
    f_retraining_corpus="original_train ∪ latest W=10000 eligible adaptive rows",
    g_retraining_corpus="original_train ∪ latest W=10000 ∪ replay M=5000 from A_old",
    phiusiil_history_excluded=True,
    g_dev_max_rows=G_DEV_MAX_ROWS,
    xgb_train_from_scratch=True,
    xgb_model_continuation=False,
)


def default_g_ddap_config(protocol: ExperimentGProtocol | None = None) -> DDAPConfig:
    proto = protocol or DEFAULT_G_PROTOCOL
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


def _verify_frozen_stream_sha256() -> None:
    if not FROZEN_METADATA.exists():
        raise FileNotFoundError(f"Frozen metadata missing: {FROZEN_METADATA}")
    meta = json.loads(FROZEN_METADATA.read_text(encoding="utf-8"))
    actual = str(meta.get("parquet_sha256", ""))
    if actual != FROZEN_STREAM_SHA256:
        raise ValueError(
            f"Frozen stream SHA-256 mismatch: expected {FROZEN_STREAM_SHA256}, got {actual}"
        )


def _audit_g_leakage(
    *,
    eval_id: str,
    f_training_ids: frozenset[str],
    g_training_ids: frozenset[str],
    holdout_ids: set[str],
    pending: Any,
) -> dict[str, Any]:
    f_overlap = set(f_training_ids) & holdout_ids
    g_overlap = set(g_training_ids) & holdout_ids
    base = audit_leakage(pending)
    valid = len(f_overlap) == 0 and len(g_overlap) == 0
    return {
        "eval_id": eval_id,
        "valid": valid,
        "overlap_count": len(g_overlap),
        "f_overlap_count": len(f_overlap),
        "g_overlap_count": len(g_overlap),
        "overlapping_prediction_ids": tuple(sorted(g_overlap)),
        "f_overlapping_prediction_ids": tuple(sorted(f_overlap)),
        "training_row_count_f": len(f_training_ids),
        "training_row_count_g": len(g_training_ids),
        "holdout_row_count": len(holdout_ids),
        "training_start_index": base.training_start_index,
        "training_end_index": base.training_end_index,
        "holdout_start_index": base.holdout_start_index,
        "holdout_end_index": base.holdout_end_index,
    }


def _temporal_block(global_index: int, block_size: int) -> int:
    return int(global_index) // int(block_size)


def _replay_temporal_origin(
    replay_frame: pd.DataFrame,
    eligible_frame: pd.DataFrame,
    *,
    block_size: int,
    eval_id: str,
    train_end_global_index: int,
) -> list[dict[str, Any]]:
    if replay_frame.empty:
        return []
    block_counts: dict[int, int] = {}
    for gidx in replay_frame["global_stream_index"].astype(int):
        blk = _temporal_block(int(gidx), block_size)
        block_counts[blk] = block_counts.get(blk, 0) + 1

    eligible_blocks: dict[int, int] = {}
    for gidx in eligible_frame["global_stream_index"].astype(int):
        blk = _temporal_block(int(gidx), block_size)
        eligible_blocks[blk] = eligible_blocks.get(blk, 0) + 1

    rows: list[dict[str, Any]] = []
    for blk in sorted(set(eligible_blocks) | set(block_counts)):
        elig = eligible_blocks.get(blk, 0)
        rep = block_counts.get(blk, 0)
        rows.append(
            {
                "eval_id": eval_id,
                "current_index": train_end_global_index,
                "source_block": blk,
                "eligible_rows_from_block": elig,
                "replay_rows_from_block": rep,
                "replay_fraction_from_block": float(rep / elig) if elig else None,
            }
        )
    return rows


def _g_leakage_audit_result(
    *,
    eval_id: str,
    training_ids: frozenset[str],
    holdout_ids: set[str],
    pending: Any,
) -> LeakageAuditResult:
    overlap = set(training_ids) & holdout_ids
    return LeakageAuditResult(
        eval_id=eval_id,
        overlap_count=len(overlap),
        overlapping_prediction_ids=tuple(sorted(overlap)),
        training_row_count=len(training_ids),
        holdout_row_count=len(holdout_ids),
        training_start_index=0,
        training_end_index=pending.train_end_global_index,
        holdout_start_index=pending.holdout_start_global_index,
        holdout_end_index=pending.holdout_end_global_index,
        valid=len(overlap) == 0,
    )


def _finalize_g_evaluations(
    *,
    registry: DDAPRegistry,
    global_index: int,
    tier: str,
    deployed_model: Any,
    validation_df: pd.DataFrame,
    config: DDAPConfig,
    g_candidates: dict[str, Any],
    replay_state: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pending in registry.ready_evaluations(global_index):
        eid = pending.eval_id
        holdout_samples = registry.holdout_samples(pending)
        holdout_frame = registry.samples_to_frame(holdout_samples)
        g_cand = g_candidates.get(eid)
        if g_cand is None:
            raise RuntimeError(f"Missing G candidate for eval_id={eid}")

        state = replay_state[eid]
        f_training_ids = state["f_training_ids"]
        g_training_ids = state["g_training_ids"]
        holdout_ids = set(pending.holdout_prediction_ids)
        audit = _audit_g_leakage(
            eval_id=eid,
            f_training_ids=f_training_ids,
            g_training_ids=g_training_ids,
            holdout_ids=holdout_ids,
            pending=pending,
        )

        dep_hist, f_cand_hist, dep_recent, f_cand_recent = evaluate_dual_distribution(
            deployed_model=deployed_model,
            candidate_model=pending.candidate_model,
            historical_validation_df=validation_df,
            holdout_frame=holdout_frame,
            config=config,
        )
        g_cand_hist = evaluate_model_on_frame(
            g_cand, validation_df, threshold=config.decision_threshold
        )
        g_cand_recent = evaluate_model_on_frame(
            g_cand, holdout_frame, threshold=config.decision_threshold
        )

        f_decision = ddap_promotion_decision(
            audit=audit_leakage(pending),
            dep_hist=dep_hist,
            cand_hist=f_cand_hist,
            dep_recent=dep_recent,
            cand_recent=f_cand_recent,
            config=config,
        )
        g_audit = _g_leakage_audit_result(
            eval_id=eid,
            training_ids=g_training_ids,
            holdout_ids=holdout_ids,
            pending=pending,
        )
        g_decision = ddap_promotion_decision(
            audit=g_audit,
            dep_hist=dep_hist,
            cand_hist=g_cand_hist,
            dep_recent=dep_recent,
            cand_recent=g_cand_recent,
            config=config,
        )
        pending.status = "evaluated" if audit["valid"] else "invalid"

        prevalence = float(holdout_frame[TARGET_COLUMN].mean()) if not holdout_frame.empty else None
        paired_delta_recent_f1 = float(g_cand_recent["f1"] - f_cand_recent["f1"])
        paired_delta_historical_f1 = float(g_cand_hist["f1"] - f_cand_hist["f1"])

        row = {
            "eval_id": eid,
            "tier": tier,
            "cycle_index": pending.cycle_index,
            "train_end_global_index": pending.train_end_global_index,
            "holdout_start_global_index": pending.holdout_start_global_index,
            "holdout_end_global_index": pending.holdout_end_global_index,
            "holdout_prevalence": prevalence,
            **metrics_to_row("deployed_historical", dep_hist),
            **metrics_to_row("f_candidate_historical", f_cand_hist),
            **metrics_to_row("g_candidate_historical", g_cand_hist),
            **metrics_to_row("deployed_recent", dep_recent),
            **metrics_to_row("f_candidate_recent", f_cand_recent),
            **metrics_to_row("g_candidate_recent", g_cand_recent),
            "paired_delta_recent_f1": paired_delta_recent_f1,
            "paired_delta_historical_f1": paired_delta_historical_f1,
            "promoted": f_decision.promoted if audit["valid"] else False,
            "valid": audit["valid"],
            "recent_pass": f_decision.recent_pass if audit["valid"] else False,
            "stability_pass": f_decision.stability_pass if audit["valid"] else False,
            "overlap_pass": audit["valid"],
            "delta_recent_f1": f_decision.delta_recent_f1,
            "delta_historical_f1": f_decision.delta_historical_f1,
            "g_counterfactual_promoted": g_decision.promoted if audit["valid"] else False,
            "g_counterfactual_recent_pass": g_decision.recent_pass if audit["valid"] else False,
            "g_counterfactual_stability_pass": g_decision.stability_pass if audit["valid"] else False,
            **audit,
            **state.get("replay_audit", {}),
            "eligible_adaptive_count": state.get("eligible_adaptive_count"),
            "replay_old_vector_coverage": state.get("replay_old_vector_coverage"),
            "replay_novel_vector_fraction": state.get("replay_novel_vector_fraction"),
            "replay_fe_vector_redundancy_pct": state.get("replay_fe_vector_redundancy_pct"),
        }
        rows.append(row)
    return rows


def write_preregistration(report_dir: Path, protocol: ExperimentGProtocol) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    frozen_meta = json.loads(FROZEN_METADATA.read_text(encoding="utf-8")) if FROZEN_METADATA.exists() else {}
    md = "\n".join(
        [
            "# Experiment G Pre-Registration — Bounded Replay Memory (G-dev)",
            "",
            "## Status",
            "",
            "Pre-registered before G-dev execution. Single-knob causal test:",
            "Experiment F corpus O ∪ R_t vs Experiment G corpus O ∪ R_t ∪ M_t.",
            "",
            "## Research question",
            "",
            "Does bounded replay memory from older adaptive history improve recent",
            "generalization and reduce volatility without materially damaging historical F1?",
            "",
            f"## Comparison tier: {protocol.comparison_tier}",
            "",
            "Deployment follows F-candidate DDAP only; G-candidate is counterfactual.",
            "",
            "## Frozen stream",
            "",
            f"- Path: `{protocol.frozen_stream_path}`",
            f"- SHA-256: `{protocol.frozen_stream_sha256}`",
            f"- G-dev prefix rows: {protocol.g_dev_max_rows}",
            "",
            f"- W = {protocol.rwr_window_size}",
            f"- M = {protocol.replay_memory_size}",
            f"- Algorithm = {protocol.replay_algorithm}",
            f"- Replay seed = {protocol.replay_seed}",
            f"- H = {protocol.recent_holdout_size}",
            f"- δ = {protocol.stability_f1_tolerance}",
            "",
            "## Primary endpoint",
            "",
            "Paired mean ΔRecent F1 (G − F) with bootstrap 95% CI (B=2000, seed=42).",
            "",
        ]
    )
    (report_dir / "preregistration.md").write_text(md, encoding="utf-8")
    _dump_json(report_dir / "configuration.json", asdict(protocol))


def _attach_global_index(
    frame: pd.DataFrame,
    sample_by_id: dict[str, VerifiedStreamSample],
) -> pd.DataFrame:
    out = frame.copy()
    out["global_stream_index"] = out["prediction_id"].astype(str).map(
        lambda pid: sample_by_id[pid].global_stream_index
    )
    return out


def _ensure_baseline_distribution(exp_deployed: Path) -> None:
    """Ensure baseline_distribution.csv exists for PSI drift detection."""
    baseline_path = exp_deployed / "baseline_distribution.csv"
    if baseline_path.exists():
        return
    fallbacks = [
        REPORTS_DIR / "experiment_f" / "adaptive_models" / "deployed" / "baseline_distribution.csv",
        REPORTS_DIR / "experiment_f" / "adaptive_models" / "deployed" / "baseline_v1.0.csv",
        REPORTS_DIR / "experiment_f" / "adaptive_models" / "archive" / "baseline_v1.0.csv",
    ]
    for src in fallbacks:
        if src.exists():
            shutil.copy2(src, baseline_path)
            shutil.copy2(src, exp_deployed / "baseline_v1.0.csv")
            return
    # Fallback: derive PSI baseline from frozen original training features (v1.0 corpus).
    train_feats = pd.read_csv(TRAIN_CSV_PATH, usecols=list(MODEL_FEATURE_COLUMNS))
    train_feats.to_csv(baseline_path, index=False)
    train_feats.to_csv(exp_deployed / "baseline_v1.0.csv", index=False)
    logger.info("Generated baseline_distribution.csv from frozen train.csv (%d rows)", len(train_feats))


def run_experiment_g(
    *,
    report_dir: Path = EXPERIMENT_G_DEV_DIR,
    protocol: ExperimentGProtocol = DEFAULT_G_PROTOCOL,
    ddap_config: DDAPConfig | None = None,
    frozen_parquet: Path = FROZEN_PARQUET,
    max_stream_rows: int | None = G_DEV_MAX_ROWS,
    stage: str = "dev",
    execute_stream: bool = True,
) -> dict[str, Any]:
    """Execute Experiment G (coupled F vs G) on frozen DeepURLBench."""
    if not execute_stream:
        write_preregistration(report_dir, protocol)
        _dump_json(report_dir / "configuration.json", asdict(protocol))
        return {"status": "configured_only"}

    _verify_frozen_stream_sha256()
    if not frozen_parquet.exists():
        raise FileNotFoundError(f"Frozen stream missing: {frozen_parquet}")

    started = time.perf_counter()
    config = ddap_config or default_g_ddap_config(protocol)
    paths = _ensure_dirs(Path(report_dir))
    write_preregistration(paths["root"], protocol)
    _dump_json(paths["root"] / "configuration.json", asdict(protocol))

    exp_deployed, exp_archive = _experiment_model_dirs(paths["root"])
    bootstrap_starting_v1(exp_deployed=exp_deployed, exp_archive=exp_archive)
    _ensure_baseline_distribution(exp_deployed)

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

    stream_df = pd.read_parquet(frozen_parquet)
    if max_stream_rows is not None:
        stream_df = stream_df.iloc[: int(max_stream_rows)].reset_index(drop=True)
    stream_df["first_seen"] = pd.to_datetime(stream_df["first_seen"])

    cache_path = paths["cache"] / "external_frozen_features.parquet"
    features = extract_or_load_features(stream_df["url"].astype(str).tolist(), cache_path)

    g_candidates: dict[str, Any] = {}
    replay_state: dict[str, dict[str, Any]] = {}
    leakage_rows: list[dict[str, Any]] = []
    training_window_rows: list[dict[str, Any]] = []
    replay_composition_rows: list[dict[str, Any]] = []
    replay_temporal_rows: list[dict[str, Any]] = []
    replay_coverage_rows: list[dict[str, Any]] = []
    replay_redundancy_rows: list[dict[str, Any]] = []
    holdout_category_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    all_cycles: list[dict[str, Any]] = []
    promotion_events: list[dict[str, Any]] = []
    training_runtime_rows: list[dict[str, Any]] = []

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
            comparison_rows.append(row)
            leakage_rows.append(
                {
                    "eval_id": eid,
                    "valid": row.get("valid"),
                    "overlap_count": row.get("overlap_count"),
                    "f_overlap_count": row.get("f_overlap_count"),
                    "g_overlap_count": row.get("g_overlap_count"),
                    "overlapping_prediction_ids": row.get("overlapping_prediction_ids"),
                    "training_row_count_f": row.get("training_row_count_f"),
                    "training_row_count_g": row.get("training_row_count_g"),
                    "holdout_row_count": row.get("holdout_row_count"),
                    "training_start_index": row.get("training_start_index"),
                    "training_end_index": row.get("training_end_index"),
                    "holdout_start_index": row.get("holdout_start_index"),
                    "holdout_end_index": row.get("holdout_end_index"),
                }
            )
            pending = next(p for p in registry.pending_evaluations if p.eval_id == eid)
            holdout_samples = registry.holdout_samples(pending)
            state = replay_state[eid]
            g_cand = g_candidates[eid]
            for sample in holdout_samples:
                fe = tuple(float(sample.features[c]) for c in MODEL_FEATURE_COLUMNS)
                cat = classify_holdout_memory_category(
                    fe,
                    v_recent=state["v_recent"],
                    v_replay=state["v_replay"],
                    v_old=state["v_old"],
                )
                x = np.asarray([[float(sample.features[c]) for c in MODEL_FEATURE_COLUMNS]], dtype=float)
                f_proba = float(pending.candidate_model.predict_proba(x)[0, 1])
                g_proba = float(g_cand.predict_proba(x)[0, 1])
                holdout_category_rows.append(
                    {
                        "eval_id": eid,
                        "prediction_id": sample.prediction_id,
                        "stream_index": sample.global_stream_index,
                        "memory_category": cat,
                        "true_label": int(sample.verified_label),
                        "f_candidate_probability": f_proba,
                        "g_candidate_probability": g_proba,
                        "f_candidate_prediction": int(f_proba >= config.decision_threshold),
                        "g_candidate_prediction": int(g_proba >= config.decision_threshold),
                    }
                )
            if row.get("promoted"):
                promotion_events.append(
                    {
                        "eval_id": eid,
                        "promoted_from_version": str(current_version_ref[0]),
                        "stream_index": int(row["train_end_global_index"]),
                        "candidate_type": "F",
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
                        "f1_score": row["f_candidate_historical_f1"],
                        "f1": row["f_candidate_historical_f1"],
                    },
                    training_df=combined,
                    feature_columns=list(MODEL_FEATURE_COLUMNS),
                    promotion_reason={"ddap_eval_id": eid, "experiment": "G_replay_memory"},
                )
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

        finalized = _finalize_g_evaluations(
            registry=registry,
            global_index=global_index,
            tier=EXTERNAL_STREAM_TIER,
            deployed_model=current_model,
            validation_df=val_df,
            config=config,
            g_candidates=g_candidates,
            replay_state=replay_state,
        )
        _process_rows(finalized)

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
            all_cycles.append(
                {
                    "tier": EXTERNAL_STREAM_TIER,
                    "cycle_index": cycle_index,
                    "global_stream_row": global_index,
                    "drift_detected": status.get("drift_detected"),
                    "retraining_triggered": status.get("retraining_triggered"),
                }
            )

            if status.get("retraining_triggered"):
                eligible = registry.training_eligible_samples(global_index)
                sample_by_id = {s.prediction_id: s for s in eligible}
                eligible_frame = registry.samples_to_frame(eligible)

                recent_frame, replay_frame, replay_audit = build_rwr_and_replay_frames(
                    eligible_frame,
                    rwr_window_size=config.rwr_window_size,
                    replay_memory_size=protocol.replay_memory_size,
                    train_end_global_index=global_index,
                    seed=protocol.replay_seed,
                )
                recent_frame = _attach_global_index(recent_frame, sample_by_id)
                replay_frame = _attach_global_index(replay_frame, sample_by_id)
                eligible_frame = _attach_global_index(eligible_frame, sample_by_id)

                f_ids = frozenset(recent_frame["prediction_id"].astype(str).tolist())
                m_ids = frozenset(replay_frame["prediction_id"].astype(str).tolist())
                g_ids = frozenset(f_ids | m_ids)

                rwr_train = recent_frame.drop(columns=["prediction_id", "url", "global_stream_index"], errors="ignore")
                t_f0 = time.perf_counter()
                f_result = engine.train_candidate_model(
                    original_training_df=train_df,
                    adaptive_dataset_df=rwr_train,
                    validation_df=val_df,
                    feature_columns=list(MODEL_FEATURE_COLUMNS),
                )
                f_train_seconds = time.perf_counter() - t_f0
                g_adaptive = pd.concat(
                    [
                        rwr_train,
                        replay_frame.drop(columns=["prediction_id", "url", "global_stream_index"], errors="ignore"),
                    ],
                    ignore_index=True,
                )
                t_g0 = time.perf_counter()
                g_result = engine.train_candidate_model(
                    original_training_df=train_df,
                    adaptive_dataset_df=g_adaptive,
                    validation_df=val_df,
                    feature_columns=list(MODEL_FEATURE_COLUMNS),
                )
                g_train_seconds = time.perf_counter() - t_g0

                pending = registry.register_pending_evaluation(
                    tier=EXTERNAL_STREAM_TIER,
                    cycle_index=cycle_index,
                    train_end_global_index=global_index,
                    holdout_size=config.recent_holdout_size,
                    training_prediction_ids=f_ids,
                    candidate_model=f_result["candidate_model"],
                    deployed_model_version=str(current_version),
                )
                g_candidates[pending.eval_id] = g_result["candidate_model"]

                old_pool = eligible_frame.iloc[: max(0, len(eligible_frame) - len(recent_frame))]
                v_r = fe_vector_tuples(recent_frame)
                v_m = fe_vector_tuples(replay_frame)
                v_old = fe_vector_tuples(old_pool)
                replay_old_cov = len(v_m & v_old) / len(v_old) if v_old else None
                novel_frac = len(v_m - v_r) / len(v_m) if v_m else None
                replay_rows = len(replay_frame)
                replay_unique_fe = len(v_m)
                fe_redundancy = (1 - replay_unique_fe / replay_rows) * 100 if replay_rows else None

                replay_state[pending.eval_id] = {
                    "f_training_ids": f_ids,
                    "g_training_ids": g_ids,
                    "replay_audit": replay_audit,
                    "eligible_adaptive_count": len(eligible),
                    "v_recent": v_r,
                    "v_replay": v_m,
                    "v_old": v_old,
                    "replay_old_vector_coverage": replay_old_cov,
                    "replay_novel_vector_fraction": novel_frac,
                    "replay_fe_vector_redundancy_pct": fe_redundancy,
                }

                replay_composition_rows.append({"eval_id": pending.eval_id, "train_end_global_index": global_index, **replay_audit})
                replay_temporal_rows.extend(
                    _replay_temporal_origin(
                        replay_frame,
                        eligible_frame,
                        block_size=config.recent_holdout_size,
                        eval_id=pending.eval_id,
                        train_end_global_index=global_index,
                    )
                )
                replay_coverage_rows.append(
                    {
                        "eval_id": pending.eval_id,
                        "train_end_global_index": global_index,
                        "recent_unique_vectors": len(v_r),
                        "replay_unique_vectors": replay_unique_fe,
                        "old_unique_vectors": len(v_old),
                        "replay_old_vector_coverage": replay_old_cov,
                        "replay_novel_vector_fraction": novel_frac,
                        "overlap_v_m_v_r": len(v_m & v_r),
                    }
                )
                replay_redundancy_rows.append(
                    {
                        "eval_id": pending.eval_id,
                        "replay_rows": replay_rows,
                        "replay_unique_raw_urls": replay_frame["url"].astype(str).nunique() if replay_rows else 0,
                        "replay_unique_fe_vectors": replay_unique_fe,
                        "replay_fe_vector_redundancy_pct": fe_redundancy,
                        "overlap_v_m_v_r": len(v_m & v_r),
                        "replay_novel_vector_fraction": novel_frac,
                    }
                )
                training_window_rows.append(
                    {
                        "eval_id": pending.eval_id,
                        "train_end_global_index": global_index,
                        "f_training_ids": len(f_ids),
                        "g_training_ids": len(g_ids),
                        "replay_memory_count": replay_audit.get("replay_memory_count"),
                        "recent_window_count": replay_audit.get("recent_window_count"),
                        "old_pool_count": replay_audit.get("old_pool_count"),
                    }
                )
                training_runtime_rows.append(
                    {
                        "eval_id": pending.eval_id,
                        "train_end_global_index": global_index,
                        "f_train_seconds": f_train_seconds,
                        "g_train_seconds": g_train_seconds,
                        "g_overhead_seconds": g_train_seconds - f_train_seconds,
                        "g_overhead_pct": (g_train_seconds - f_train_seconds) / f_train_seconds * 100 if f_train_seconds else None,
                        "f_adaptive_rows": len(rwr_train),
                        "g_adaptive_rows": len(g_adaptive),
                    }
                )

    if registry.samples:
        last_global = registry.samples[-1].global_stream_index
        finalized_tail = _finalize_g_evaluations(
            registry=registry,
            global_index=last_global,
            tier=EXTERNAL_STREAM_TIER,
            deployed_model=current_model_ref[0],
            validation_df=val_df,
            config=config,
            g_candidates=g_candidates,
            replay_state=replay_state,
        )
        _process_rows(finalized_tail)

    comparison_df = pd.DataFrame(comparison_rows)
    _safe_write_csv(comparison_df, paths["root"] / "matched_f_vs_g.csv")
    _safe_write_csv(comparison_df, paths["root"] / "candidate_metrics.csv")
    _safe_write_csv(pd.DataFrame(leakage_rows), paths["root"] / "leakage_audit.csv")
    _safe_write_csv(pd.DataFrame(replay_composition_rows), paths["root"] / "replay_memory_composition.csv")
    _safe_write_csv(pd.DataFrame(replay_temporal_rows), paths["root"] / "replay_temporal_origin.csv")
    _safe_write_csv(pd.DataFrame(replay_coverage_rows), paths["root"] / "replay_vector_coverage.csv")
    _safe_write_csv(pd.DataFrame(replay_redundancy_rows), paths["root"] / "replay_redundancy.csv")
    _safe_write_csv(pd.DataFrame(holdout_category_rows), paths["root"] / "holdout_memory_categories.csv")
    _safe_write_csv(pd.DataFrame(training_window_rows), paths["root"] / "training_windows.csv")
    _safe_write_csv(pd.DataFrame(all_cycles), paths["root"] / "cycles" / "cycles_all.csv")
    _safe_write_csv(pd.DataFrame(promotion_events), paths["root"] / "promotion_events.csv")
    runtime_df = pd.DataFrame(training_runtime_rows)
    if not runtime_df.empty:
        _safe_write_csv(runtime_df, paths["root"] / "training_runtime.csv")

    elapsed = time.perf_counter() - started
    runtime_stats = {
        "elapsed_seconds": elapsed,
        "stream_rows": len(stream_df),
        "n_evaluations": len(comparison_rows),
        "stage": stage,
        "mean_f_train_seconds": float(runtime_df["f_train_seconds"].mean()) if not runtime_df.empty else None,
        "mean_g_train_seconds": float(runtime_df["g_train_seconds"].mean()) if not runtime_df.empty else None,
        "mean_g_overhead_pct": float(runtime_df["g_overhead_pct"].mean()) if not runtime_df.empty else None,
        "total_f_train_seconds": float(runtime_df["f_train_seconds"].sum()) if not runtime_df.empty else None,
        "total_g_train_seconds": float(runtime_df["g_train_seconds"].sum()) if not runtime_df.empty else None,
    }
    _dump_json(paths["root"] / "runtime_statistics.json", runtime_stats)

    promo_stats = {
        "n_evaluations": len(comparison_rows),
        "n_promotions_f": int(sum(1 for r in comparison_rows if r.get("promoted"))),
        "n_promotions_g_counterfactual": int(sum(1 for r in comparison_rows if r.get("g_counterfactual_promoted"))),
        "n_rejections_f": int(sum(1 for r in comparison_rows if not r.get("promoted"))),
        "n_rejections_g_counterfactual": int(sum(1 for r in comparison_rows if not r.get("g_counterfactual_promoted"))),
    }
    _dump_json(paths["root"] / "promotion_statistics.json", promo_stats)

    analysis = run_experiment_g_analysis(
        report_dir=paths["root"],
        comparison_df=comparison_df,
        holdout_categories_df=pd.DataFrame(holdout_category_rows),
        replay_temporal_df=pd.DataFrame(replay_temporal_rows),
        replay_coverage_df=pd.DataFrame(replay_coverage_rows),
        replay_redundancy_df=pd.DataFrame(replay_redundancy_rows),
        runtime_df=runtime_df,
        protocol=protocol,
        val_df=val_df,
        elapsed_seconds=elapsed,
        stage=stage,
    )

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": asdict(protocol),
        "activity": {
            "n_evaluations": len(comparison_rows),
            "n_promotions": int(sum(1 for r in comparison_rows if r.get("promoted"))),
            "stream_rows": len(stream_df),
        },
        "elapsed_seconds": elapsed,
        "analysis": analysis,
    }
    _dump_json(paths["root"] / "experiment_summary.json", payload)
    stage_label = "Full confirmatory Experiment G" if stage == "full" else "Experiment G-dev"
    (paths["root"] / "experiment_summary.md").write_text(
        f"# {stage_label}\n\nVerdict: {analysis.get('replay_hypothesis_verdict', analysis.get('verdict_classification'))}\n"
        f"Architecture: {analysis.get('architecture_verdict', 'N/A')}\n"
        f"Replication: {analysis.get('dev_full_replication', 'N/A')}\n",
        encoding="utf-8",
    )
    return payload


__all__ = [
    "DEFAULT_G_PROTOCOL",
    "EXPERIMENT_G_DEV_DIR",
    "EXPERIMENT_G_FULL_DIR",
    "G_DEV_MAX_ROWS",
    "REPLAY_MEMORY_SIZE",
    "REPLAY_SEED",
    "default_g_ddap_config",
    "run_experiment_g",
    "write_preregistration",
]
