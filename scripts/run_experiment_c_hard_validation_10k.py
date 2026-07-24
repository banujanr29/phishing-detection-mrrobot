"""Hard-stream 10k PPAW validation (NOT official Experiment C).

Runs ONLY the first 10,000 Hard-stream samples with PPAW enabled and MAGG
disabled. Writes isolated outputs under ``reports/experiment_c/hard_validation_10k/``.

Does not overwrite Experiment A (``reports/nb09``), Experiment B, or a future
full Experiment C directory.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.ml.adaptive.adaptive_pipeline import AdaptiveLearningPipeline
from src.ml.adaptive.config import (
    ADAPTIVE_MODEL_FAMILY,
    AUTHORITATIVE_DEPLOYED_MODEL_ARTEFACT,
    ENABLE_PPAW,
    PPAW_MIN_ADAPTIVE_ROWS,
    PPAW_TARGET_ADAPTIVE_SHARE,
    PPAW_TARGET_PRIOR,
    PPAW_WEIGHT_DYNAMISM_CAP,
    WINDOW_SIZE,
)
from src.ml.adaptive.experiment_recorder import AdaptiveExperimentRecorder
from src.ml.adaptive.retraining_engine import RetrainingEngine
from src.ml.adaptive.version_manager import VersionManager
from src.ml.constants import (
    FEATURE_ENGINEERING_CONTRACT,
    FEATURE_MATRIX_VERSION,
    MODEL_FEATURE_COLUMNS,
    PROJECT_ROOT,
    RANDOM_STATE,
    TARGET_COLUMN,
)
from src.ml.nb09_experiment import (
    EVAL_CADENCE,
    STREAM_DIR,
    _dump_json,
    _ensure_dirs,
    _resolve_baseline_metrics,
    _safe_write_csv,
    extract_or_load_features,
    load_tier_stream,
    load_train_validation,
    metrics_from_arrays,
    run_adaptive_tier,
    stream_context_metrics,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("hard_validation_10k")

OUT_DIR = PROJECT_ROOT / "reports" / "experiment_c" / "hard_validation_10k"
EXP_A_ROOT = PROJECT_ROOT / "reports" / "nb09"
HARD_CACHE = EXP_A_ROOT / "cache" / "hard_features.csv"
N_SAMPLES = 10_000


def _load_json_dir_cycles(cycles_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not cycles_dir.exists():
        return rows
    for path in sorted(cycles_dir.glob("cycle_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        status = payload.get("status", payload)
        extras = payload.get("extras", {})
        rows.append(
            {
                "path": str(path),
                "recorded_at_utc": payload.get("recorded_at_utc"),
                "status": status,
                "extras": extras,
                "ppaw": status.get("ppaw") or extras.get("ppaw"),
            }
        )
    return rows


def _prediction_metrics(online: pd.DataFrame) -> dict[str, float | None]:
    y_true = online["true_label"].to_numpy(dtype=int)
    y_pred = online["predicted_label"].to_numpy(dtype=int)
    y_prob = online["prediction_probability"].to_numpy(dtype=float)
    return metrics_from_arrays(y_true, y_pred, y_prob)


def _exp_a_hard_first_10k() -> dict[str, Any]:
    online_path = EXP_A_ROOT / "per_tier" / "hard" / "online_predictions_full.csv"
    if not online_path.exists():
        online_path = EXP_A_ROOT / "per_tier" / "hard" / "online_predictions.csv"
    online = pd.read_csv(online_path)
    online = online.loc[online["row_in_tier"] < N_SAMPLES].copy()
    cycles = pd.read_csv(EXP_A_ROOT / "cycles" / "cycles_hard.csv")
    cycles = cycles.loc[cycles["row_in_tier"] < N_SAMPLES].copy()

    retrain = cycles.loc[cycles["retraining_triggered"].astype(bool)]
    cand_f1: list[float] = []
    delta_f1: list[float] = []
    for _, row in retrain.iterrows():
        raw = row.get("comparison_summary_json")
        if pd.isna(raw) or not raw:
            continue
        cmp_ = json.loads(str(raw))
        if "candidate_f1" in cmp_:
            cand_f1.append(float(cmp_["candidate_f1"]))
        if "improvement" in cmp_:
            delta_f1.append(float(cmp_["improvement"]))

    return {
        "n_samples": int(len(online)),
        "online_source": str(online_path.as_posix()),
        "activity": {
            "adaptive_cycles": int(len(cycles)),
            "drift_positive_cycles": int(cycles["drift_detected"].astype(bool).sum()),
            "retraining_events": int(cycles["retraining_triggered"].astype(bool).sum()),
            "promotions": int(cycles["candidate_promoted"].astype(bool).sum()),
            "rejections": int(cycles["candidate_rejected"].astype(bool).sum()),
        },
        "prediction_metrics": _prediction_metrics(online),
        "candidate_f1": {
            "n": len(cand_f1),
            "mean": float(np.mean(cand_f1)) if cand_f1 else None,
            "median": float(np.median(cand_f1)) if cand_f1 else None,
            "min": float(np.min(cand_f1)) if cand_f1 else None,
            "max": float(np.max(cand_f1)) if cand_f1 else None,
        },
        "delta_f1_vs_deployed": {
            "n": len(delta_f1),
            "mean": float(np.mean(delta_f1)) if delta_f1 else None,
            "median": float(np.median(delta_f1)) if delta_f1 else None,
            "best_improvement": float(np.max(delta_f1)) if delta_f1 else None,
            "worst_degradation": float(np.min(delta_f1)) if delta_f1 else None,
        },
        "cycles": cycles,
        "online": online,
        "protocol_note": (
            "Experiment A Hard first 10k occurred after Easy+Medium accumulation "
            "(adaptive_n ≈ 157k+). This validation is Hard-isolated (adaptive starts empty)."
        ),
    }


def _summarize_ppaw(cycle_artefacts: list[dict[str, Any]]) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for item in cycle_artefacts:
        status = item["status"]
        if not status.get("retraining_triggered"):
            continue
        ppaw = item.get("ppaw")
        if not ppaw:
            continue
        records.append(dict(ppaw))

    if not records:
        return {
            "n_retrain_with_ppaw_log": 0,
            "branch_counts": {},
            "note": "No PPAW diagnostics found on retrain cycles.",
        }

    frame = pd.DataFrame(records)
    lambdas = frame["lambda_star"].dropna().astype(float)
    mus = frame["mu_star"].dropna().astype(float)
    priors = frame["weighted_phishing_prior"].dropna().astype(float)
    shares = frame["adaptive_weight_share"].dropna().astype(float)
    dyn = frame["weight_dynamism"].dropna().astype(float)
    branches = frame["branch"].value_counts().to_dict()

    def _stat(s: pd.Series) -> dict[str, float | int | None]:
        if s.empty:
            return {"n": 0, "mean": None, "median": None, "min": None, "max": None, "std": None}
        return {
            "n": int(len(s)),
            "mean": float(s.mean()),
            "median": float(s.median()),
            "min": float(s.min()),
            "max": float(s.max()),
            "std": float(s.std(ddof=0)),
        }

    return {
        "n_retrain_with_ppaw_log": int(len(records)),
        "branch_counts": {str(k): int(v) for k, v in branches.items()},
        "fallback_usage": {
            "ppaw_exact": int(branches.get("ppaw_exact", 0)),
            "ppaw_class_only": int(branches.get("ppaw_class_only", 0)),
            "uniform": int(branches.get("uniform", 0)),
        },
        "lambda_star": _stat(lambdas),
        "mu_star": _stat(mus),
        "weighted_phishing_prior": _stat(priors),
        "adaptive_weight_share": _stat(shares),
        "weight_dynamism": _stat(dyn),
        "target_prior": PPAW_TARGET_PRIOR,
        "target_adaptive_share": PPAW_TARGET_ADAPTIVE_SHARE,
        "prior_match_rate": float(frame.get("target_prior_match", pd.Series(dtype=bool)).astype(bool).mean())
        if "target_prior_match" in frame
        else None,
        "share_match_rate": float(
            frame.get("target_adaptive_share_match", pd.Series(dtype=bool)).astype(bool).mean()
        )
        if "target_adaptive_share_match" in frame
        else None,
        "per_retrain": records,
    }


def _paired_delta_f1(
    val_cycles: pd.DataFrame,
    exp_a_cycles: pd.DataFrame,
) -> dict[str, Any]:
    """Pair retrains by Hard row_in_tier and compute ΔF1 (validation − Exp A)."""
    def _cand_f1(row: pd.Series) -> float | None:
        raw = row.get("comparison_summary_json")
        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
            cmp_ = row.get("comparison_summary")
            if isinstance(cmp_, dict) and "candidate_f1" in cmp_:
                return float(cmp_["candidate_f1"])
            return None
        try:
            cmp_ = json.loads(str(raw))
        except (TypeError, json.JSONDecodeError):
            return None
        if "candidate_f1" not in cmp_:
            return None
        return float(cmp_["candidate_f1"])

    val = val_cycles.loc[val_cycles["retraining_triggered"].astype(bool)].copy()
    exp = exp_a_cycles.loc[exp_a_cycles["retraining_triggered"].astype(bool)].copy()
    val["candidate_f1"] = val.apply(_cand_f1, axis=1)
    exp["candidate_f1"] = exp.apply(_cand_f1, axis=1)
    merged = val[["row_in_tier", "candidate_f1"]].merge(
        exp[["row_in_tier", "candidate_f1"]],
        on="row_in_tier",
        how="inner",
        suffixes=("_val", "_a"),
    )
    merged = merged.dropna()
    if merged.empty:
        return {
            "n_paired": 0,
            "mean_delta_f1": None,
            "median_delta_f1": None,
            "best_improvement": None,
            "worst_degradation": None,
            "pairs": [],
        }
    delta = merged["candidate_f1_val"] - merged["candidate_f1_a"]
    pairs = [
        {
            "row_in_tier": int(r.row_in_tier),
            "candidate_f1_validation": float(r.candidate_f1_val),
            "candidate_f1_experiment_a": float(r.candidate_f1_a),
            "delta_f1": float(r.candidate_f1_val - r.candidate_f1_a),
        }
        for r in merged.itertuples(index=False)
    ]
    return {
        "n_paired": int(len(delta)),
        "mean_delta_f1": float(delta.mean()),
        "median_delta_f1": float(delta.median()),
        "best_improvement": float(delta.max()),
        "worst_degradation": float(delta.min()),
        "pairs": pairs,
    }


def run() -> dict[str, Any]:
    if not ENABLE_PPAW:
        raise RuntimeError("ENABLE_PPAW must be True for this validation.")

    started = time.perf_counter()
    paths = _ensure_dirs(OUT_DIR)

    version_manager = VersionManager()
    recorder = AdaptiveExperimentRecorder(paths["adaptive_artefacts"])
    engine = RetrainingEngine(enable_ppaw=True)
    pipeline = AdaptiveLearningPipeline(
        version_manager=version_manager,
        experiment_recorder=recorder,
        persist_experiment_artefacts=True,
        feature_columns=MODEL_FEATURE_COLUMNS,
        enable_magg=False,
        retraining_engine=engine,
    )

    train_df, val_df = load_train_validation()
    baseline_metrics = _resolve_baseline_metrics(version_manager)
    reference_df = version_manager.get_current_baseline()
    initial_version = version_manager.get_current_metadata().get("version")

    tier_df = load_tier_stream("hard", stream_dir=STREAM_DIR).iloc[:N_SAMPLES].reset_index(
        drop=True
    )
    cache_path = HARD_CACHE if HARD_CACHE.exists() else paths["cache"] / "hard_features.csv"
    # Cache is full Hard stream; slice to match truncated tier.
    features_full = extract_or_load_features(load_tier_stream("hard")["url"].tolist(), cache_path)
    features = features_full.iloc[:N_SAMPLES].reset_index(drop=True)
    if len(features) != len(tier_df):
        raise RuntimeError("Hard feature/tier length mismatch after 10k truncate.")

    logger.info(
        "Hard 10k PPAW validation | n=%d | PPAW=%s | MAGG=off | out=%s",
        len(tier_df),
        ENABLE_PPAW,
        OUT_DIR,
    )

    pre, cycle_rows, post, baseline_metrics, reference_df = run_adaptive_tier(
        pipeline=pipeline,
        tier="hard",
        tier_df=tier_df,
        features=features,
        original_training_df=train_df,
        validation_df=val_df,
        baseline_metrics=baseline_metrics,
        reference_df=reference_df,
        paths=paths,
        eval_cadence=EVAL_CADENCE,
    )

    cycles_df = pd.DataFrame(cycle_rows)

    # Flatten cycle CSV with comparison JSON (same style as NB09).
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
        flat_cycles.append(flat)
    cycles_flat = pd.DataFrame(flat_cycles)
    _safe_write_csv(cycles_flat, paths["cycles"] / "cycles_hard.csv")

    online_path = paths["per_tier"] / "hard" / "online_predictions.csv"
    online_full = paths["per_tier"] / "hard" / "online_predictions_full.csv"
    if online_full.exists():
        online = pd.read_csv(online_full)
    else:
        online = pd.read_csv(online_path)
    if len(online) != N_SAMPLES:
        logger.warning(
            "Online predictions length %d != %d (expected Hard 10k)",
            len(online),
            N_SAMPLES,
        )

    pred_metrics = _prediction_metrics(online)
    cycle_artefacts = _load_json_dir_cycles(paths["adaptive_artefacts"] / "cycles")
    ppaw_stats = _summarize_ppaw(cycle_artefacts)

    retrain_mask = cycles_flat["retraining_triggered"].astype(bool)
    promo_mask = cycles_flat["candidate_promoted"].astype(bool)
    reject_mask = cycles_flat["candidate_rejected"].astype(bool)
    drift_mask = cycles_flat["drift_detected"].astype(bool)

    cand_f1_vals: list[float] = []
    delta_vs_deployed: list[float] = []
    for _, row in cycles_flat.loc[retrain_mask].iterrows():
        raw = row.get("comparison_summary_json")
        if pd.isna(raw) or not raw:
            continue
        cmp_ = json.loads(str(raw))
        if "candidate_f1" in cmp_:
            cand_f1_vals.append(float(cmp_["candidate_f1"]))
        if "improvement" in cmp_:
            delta_vs_deployed.append(float(cmp_["improvement"]))

    runtime = {
        "elapsed_seconds_total": time.perf_counter() - started,
        "n_samples": int(len(tier_df)),
        "n_cycles": int(len(cycles_flat)),
        "cycle_processing_time_total": float(
            cycles_flat["processing_time_seconds"].astype(float).sum()
        )
        if not cycles_flat.empty
        else 0.0,
        "mean_cycle_seconds": float(
            cycles_flat["processing_time_seconds"].astype(float).mean()
        )
        if not cycles_flat.empty
        else None,
        "mean_retrain_cycle_seconds": float(
            cycles_flat.loc[retrain_mask, "processing_time_seconds"].astype(float).mean()
        )
        if retrain_mask.any()
        else None,
        "mean_non_retrain_cycle_seconds": float(
            cycles_flat.loc[~retrain_mask, "processing_time_seconds"].astype(float).mean()
        )
        if (~retrain_mask).any()
        else None,
        "window_size": WINDOW_SIZE,
        "eval_cadence": EVAL_CADENCE,
    }

    retraining_statistics = {
        "adaptive_cycles": int(len(cycles_flat)),
        "drift_positive_cycles": int(drift_mask.sum()),
        "retraining_events": int(retrain_mask.sum()),
        "promotions": int(promo_mask.sum()),
        "rejections": int(reject_mask.sum()),
        "final_model_version": pipeline._safe_current_version(),
        "final_adaptive_dataset_size": int(pipeline.adaptive_dataset.size()),
        "mean_candidate_f1": float(np.mean(cand_f1_vals)) if cand_f1_vals else None,
        "median_candidate_f1": float(np.median(cand_f1_vals)) if cand_f1_vals else None,
        "mean_delta_f1_vs_deployed": float(np.mean(delta_vs_deployed))
        if delta_vs_deployed
        else None,
        "median_delta_f1_vs_deployed": float(np.median(delta_vs_deployed))
        if delta_vs_deployed
        else None,
        "best_delta_f1_vs_deployed": float(np.max(delta_vs_deployed))
        if delta_vs_deployed
        else None,
        "worst_delta_f1_vs_deployed": float(np.min(delta_vs_deployed))
        if delta_vs_deployed
        else None,
    }

    promotion_statistics = {
        "promotions": int(promo_mask.sum()),
        "rejections": int(reject_mask.sum()),
        "promotion_rate_among_retrains": (
            float(promo_mask.sum() / retrain_mask.sum()) if retrain_mask.any() else None
        ),
        "initial_model_version": initial_version,
        "final_model_version": pipeline._safe_current_version(),
        "any_promotion": bool(promo_mask.any()),
    }

    exp_a = _exp_a_hard_first_10k()
    paired = _paired_delta_f1(cycles_flat, exp_a["cycles"])

    # Prediction metric deltas (validation − Exp A) on the same Hard URL window.
    pred_delta = {}
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
        a = exp_a["prediction_metrics"].get(key)
        b = pred_metrics.get(key)
        pred_delta[f"delta_{key}"] = (
            None if a is None or b is None else float(b) - float(a)
        )

    comparison_rows = [
        {
            "section": "activity",
            "metric": "adaptive_cycles",
            "experiment_a_hard_10k": exp_a["activity"]["adaptive_cycles"],
            "ppaw_hard_validation_10k": retraining_statistics["adaptive_cycles"],
            "delta": retraining_statistics["adaptive_cycles"]
            - exp_a["activity"]["adaptive_cycles"],
        },
        {
            "section": "activity",
            "metric": "drift_positive_cycles",
            "experiment_a_hard_10k": exp_a["activity"]["drift_positive_cycles"],
            "ppaw_hard_validation_10k": retraining_statistics["drift_positive_cycles"],
            "delta": retraining_statistics["drift_positive_cycles"]
            - exp_a["activity"]["drift_positive_cycles"],
        },
        {
            "section": "activity",
            "metric": "retraining_events",
            "experiment_a_hard_10k": exp_a["activity"]["retraining_events"],
            "ppaw_hard_validation_10k": retraining_statistics["retraining_events"],
            "delta": retraining_statistics["retraining_events"]
            - exp_a["activity"]["retraining_events"],
        },
        {
            "section": "activity",
            "metric": "promotions",
            "experiment_a_hard_10k": exp_a["activity"]["promotions"],
            "ppaw_hard_validation_10k": retraining_statistics["promotions"],
            "delta": retraining_statistics["promotions"] - exp_a["activity"]["promotions"],
        },
        {
            "section": "activity",
            "metric": "rejections",
            "experiment_a_hard_10k": exp_a["activity"]["rejections"],
            "ppaw_hard_validation_10k": retraining_statistics["rejections"],
            "delta": retraining_statistics["rejections"] - exp_a["activity"]["rejections"],
        },
    ]
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
        comparison_rows.append(
            {
                "section": "prediction_metrics",
                "metric": key,
                "experiment_a_hard_10k": exp_a["prediction_metrics"].get(key),
                "ppaw_hard_validation_10k": pred_metrics.get(key),
                "delta": pred_delta[f"delta_{key}"],
            }
        )
    comparison_rows.extend(
        [
            {
                "section": "candidate_quality",
                "metric": "mean_candidate_f1",
                "experiment_a_hard_10k": exp_a["candidate_f1"]["mean"],
                "ppaw_hard_validation_10k": retraining_statistics["mean_candidate_f1"],
                "delta": (
                    None
                    if exp_a["candidate_f1"]["mean"] is None
                    or retraining_statistics["mean_candidate_f1"] is None
                    else retraining_statistics["mean_candidate_f1"]
                    - exp_a["candidate_f1"]["mean"]
                ),
            },
            {
                "section": "candidate_quality",
                "metric": "mean_delta_f1_paired_by_row",
                "experiment_a_hard_10k": 0.0,
                "ppaw_hard_validation_10k": paired["mean_delta_f1"],
                "delta": paired["mean_delta_f1"],
            },
            {
                "section": "candidate_quality",
                "metric": "median_delta_f1_paired_by_row",
                "experiment_a_hard_10k": 0.0,
                "ppaw_hard_validation_10k": paired["median_delta_f1"],
                "delta": paired["median_delta_f1"],
            },
            {
                "section": "candidate_quality",
                "metric": "best_improvement_paired",
                "experiment_a_hard_10k": None,
                "ppaw_hard_validation_10k": paired["best_improvement"],
                "delta": paired["best_improvement"],
            },
            {
                "section": "candidate_quality",
                "metric": "worst_degradation_paired",
                "experiment_a_hard_10k": None,
                "ppaw_hard_validation_10k": paired["worst_degradation"],
                "delta": paired["worst_degradation"],
            },
        ]
    )
    comparison_df = pd.DataFrame(comparison_rows)
    _safe_write_csv(comparison_df, paths["root"] / "comparison_tables.csv")

    # Readiness / conclusion heuristics
    mean_paired = paired["mean_delta_f1"]
    improves_candidates = (
        mean_paired is not None and mean_paired > 0
    ) or (
        retraining_statistics["mean_candidate_f1"] is not None
        and exp_a["candidate_f1"]["mean"] is not None
        and retraining_statistics["mean_candidate_f1"] > exp_a["candidate_f1"]["mean"]
    )
    # Smaller rejection margins ⇒ ΔF1 vs deployed closer to 0 (less negative).
    val_margin = retraining_statistics["mean_delta_f1_vs_deployed"]
    a_margin = exp_a["delta_f1_vs_deployed"]["mean"]
    smaller_margins = (
        val_margin is not None
        and a_margin is not None
        and val_margin > a_margin  # e.g. -0.004 > -0.007
    )
    any_promo = promotion_statistics["any_promotion"]
    helping = bool(improves_candidates or smaller_margins or any_promo)

    conclusion = {
        "q1_ppaw_improves_candidate_quality_on_hard": bool(improves_candidates),
        "q2_rejection_margins_smaller_than_experiment_a": bool(smaller_margins),
        "q3_any_promotions": bool(any_promo),
        "q4_evidence_ppaw_helping_before_full_exp_c": bool(helping),
        "evidence_notes": [
            f"Mean paired ΔF1 (PPAW − Exp A) at matched Hard row_in_tier: {mean_paired}",
            f"Mean candidate F1 PPAW={retraining_statistics['mean_candidate_f1']} vs "
            f"Exp A={exp_a['candidate_f1']['mean']}",
            f"Mean ΔF1 vs deployed: PPAW={val_margin} vs Exp A={a_margin}",
            f"Promotions: {promotion_statistics['promotions']}",
            exp_a["protocol_note"],
        ],
    }

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "label": "experiment_c_hard_validation_10k",
        "official_experiment_c": False,
        "scope": {
            "tier": "hard",
            "n_samples": N_SAMPLES,
            "stop_after": "10_000th Hard sample",
            "ppaw_enabled": True,
            "magg_enabled": False,
        },
        "protocol": {
            "feature_engineering_contract": FEATURE_ENGINEERING_CONTRACT,
            "feature_matrix_version": FEATURE_MATRIX_VERSION,
            "model_family": ADAPTIVE_MODEL_FAMILY,
            "authoritative_model_artefact": AUTHORITATIVE_DEPLOYED_MODEL_ARTEFACT,
            "drift_rule": "PSI AND KS AND Performance",
            "promotion_rule": "candidate_f1 > current_f1",
            "window_size": WINDOW_SIZE,
            "eval_cadence": EVAL_CADENCE,
            "retrain_corpus": "original_train UNION entire_adaptive_dataset",
            "adaptive_strategy": "PPAW-Exact only",
            "random_state": RANDOM_STATE,
            "ppaw_target_prior": PPAW_TARGET_PRIOR,
            "ppaw_target_adaptive_share": PPAW_TARGET_ADAPTIVE_SHARE,
            "ppaw_min_adaptive_rows": PPAW_MIN_ADAPTIVE_ROWS,
            "ppaw_weight_dynamism_cap": PPAW_WEIGHT_DYNAMISM_CAP,
        },
        "context": stream_context_metrics(tier_df),
        "pre_adaptation": pre,
        "post_adaptation": post,
        "prediction_metrics": pred_metrics,
        "runtime_statistics": runtime,
        "retraining_statistics": retraining_statistics,
        "promotion_statistics": promotion_statistics,
        "ppaw_statistics": {
            k: v for k, v in ppaw_stats.items() if k != "per_retrain"
        },
        "experiment_a_hard_10k": {
            "activity": exp_a["activity"],
            "prediction_metrics": exp_a["prediction_metrics"],
            "candidate_f1": exp_a["candidate_f1"],
            "delta_f1_vs_deployed": exp_a["delta_f1_vs_deployed"],
            "protocol_note": exp_a["protocol_note"],
            "n_samples": exp_a["n_samples"],
        },
        "paired_candidate_f1_delta": {
            k: v for k, v in paired.items() if k != "pairs"
        },
        "prediction_metric_deltas_vs_exp_a": pred_delta,
        "conclusion": conclusion,
        "report_dir": str(OUT_DIR.resolve().relative_to(PROJECT_ROOT.resolve())).replace(
            "\\", "/"
        ),
    }

    _dump_json(paths["root"] / "experiment_summary.json", summary)
    _dump_json(paths["root"] / "runtime_statistics.json", runtime)
    _dump_json(paths["root"] / "retraining_statistics.json", retraining_statistics)
    _dump_json(paths["root"] / "promotion_statistics.json", promotion_statistics)
    _dump_json(
        paths["root"] / "ppaw_statistics.json",
        {**{k: v for k, v in ppaw_stats.items() if k != "per_retrain"}, "per_retrain": ppaw_stats.get("per_retrain", [])},
    )
    _write_markdown(paths["root"] / "experiment_summary.md", summary, paired)
    logger.info("Hard 10k validation complete → %s", paths["root"])
    return summary


def _write_markdown(
    path: Path,
    summary: dict[str, Any],
    paired: dict[str, Any],
) -> None:
    c = summary["conclusion"]
    r = summary["retraining_statistics"]
    p = summary["prediction_metrics"]
    a = summary["experiment_a_hard_10k"]
    ppaw = summary["ppaw_statistics"]
    rt = summary["runtime_statistics"]

    def fmt(x: Any, d: int = 6) -> str:
        if x is None:
            return "N/A"
        if isinstance(x, float):
            return f"{x:.{d}g}"
        return str(x)

    lines = [
        "# Experiment C — Hard 10k PPAW Validation",
        "",
        f"**Created (UTC):** {summary['created_at_utc']}  ",
        f"**Official Experiment C:** `{summary['official_experiment_c']}`  ",
        f"**Scope:** Hard stream only, first {N_SAMPLES:,} samples  ",
        f"**Output:** `{summary['report_dir']}`  ",
        "",
        "> This is a **validation** run only. It does **not** overwrite Experiment A, "
        "Experiment B, or the future full Experiment C directory.",
        "",
        "## Protocol",
        "",
        "- FE v2 / XGBoost / champion hyperparameters / drift / promotion / window / cadence unchanged",
        "- Corpus membership unchanged (`original ∪ all adaptive`)",
        "- Adaptive strategy: **PPAW-Exact only** (MAGG off)",
        "",
        "## Activity",
        "",
        "| Metric | Exp A Hard 10k | PPAW Hard val 10k | Δ |",
        "|--------|---------------:|------------------:|--:|",
        f"| Adaptive cycles | {a['activity']['adaptive_cycles']} | {r['adaptive_cycles']} | {r['adaptive_cycles']-a['activity']['adaptive_cycles']} |",
        f"| Drift-positive | {a['activity']['drift_positive_cycles']} | {r['drift_positive_cycles']} | {r['drift_positive_cycles']-a['activity']['drift_positive_cycles']} |",
        f"| Retrains | {a['activity']['retraining_events']} | {r['retraining_events']} | {r['retraining_events']-a['activity']['retraining_events']} |",
        f"| Promotions | {a['activity']['promotions']} | {r['promotions']} | {r['promotions']-a['activity']['promotions']} |",
        f"| Rejections | {a['activity']['rejections']} | {r['rejections']} | {r['rejections']-a['activity']['rejections']} |",
        "",
        "## Online prediction metrics (first 10k Hard URLs)",
        "",
        "| Metric | Exp A | PPAW val | Δ (val − A) |",
        "|--------|------:|---------:|------------:|",
    ]
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
        av = a["prediction_metrics"].get(key)
        bv = p.get(key)
        dv = None if av is None or bv is None else bv - av
        lines.append(f"| {key} | {fmt(av)} | {fmt(bv)} | {fmt(dv)} |")

    lines += [
        "",
        "## Candidate quality",
        "",
        f"| Metric | Exp A | PPAW val |",
        f"|--------|------:|---------:|",
        f"| Mean candidate F1 | {fmt(a['candidate_f1']['mean'])} | {fmt(r['mean_candidate_f1'])} |",
        f"| Mean ΔF1 vs deployed | {fmt(a['delta_f1_vs_deployed']['mean'])} | {fmt(r['mean_delta_f1_vs_deployed'])} |",
        f"| Median ΔF1 vs deployed | {fmt(a['delta_f1_vs_deployed']['median'])} | {fmt(r['median_delta_f1_vs_deployed'])} |",
        "",
        "### Paired by Hard `row_in_tier` (PPAW − Exp A candidate F1)",
        "",
        f"- Paired retrains: **{paired['n_paired']}**",
        f"- Mean ΔF1: **{fmt(paired['mean_delta_f1'])}**",
        f"- Median ΔF1: **{fmt(paired['median_delta_f1'])}**",
        f"- Best improvement: **{fmt(paired['best_improvement'])}**",
        f"- Worst degradation: **{fmt(paired['worst_degradation'])}**",
        "",
        "## PPAW diagnostics",
        "",
        f"- Retrains with PPAW log: **{ppaw.get('n_retrain_with_ppaw_log')}**",
        f"- Branch counts: `{ppaw.get('branch_counts')}`",
        f"- Fallback usage: `{ppaw.get('fallback_usage')}`",
        f"- λ* mean/median/min/max: "
        f"{fmt(ppaw.get('lambda_star', {}).get('mean'))} / "
        f"{fmt(ppaw.get('lambda_star', {}).get('median'))} / "
        f"{fmt(ppaw.get('lambda_star', {}).get('min'))} / "
        f"{fmt(ppaw.get('lambda_star', {}).get('max'))}",
        f"- μ* mean/median/min/max: "
        f"{fmt(ppaw.get('mu_star', {}).get('mean'))} / "
        f"{fmt(ppaw.get('mu_star', {}).get('median'))} / "
        f"{fmt(ppaw.get('mu_star', {}).get('min'))} / "
        f"{fmt(ppaw.get('mu_star', {}).get('max'))}",
        f"- Weighted prior mean: {fmt(ppaw.get('weighted_phishing_prior', {}).get('mean'))} "
        f"(target {fmt(ppaw.get('target_prior'))})",
        f"- Adaptive share mean: {fmt(ppaw.get('adaptive_weight_share', {}).get('mean'))} "
        f"(target {fmt(ppaw.get('target_adaptive_share'))})",
        f"- Weight dynamism mean/max: "
        f"{fmt(ppaw.get('weight_dynamism', {}).get('mean'))} / "
        f"{fmt(ppaw.get('weight_dynamism', {}).get('max'))}",
        "",
        "## Runtime",
        "",
        f"- Total elapsed: **{fmt(rt['elapsed_seconds_total'], 1)} s**",
        f"- Mean retrain cycle: **{fmt(rt['mean_retrain_cycle_seconds'], 2)} s**",
        f"- Mean non-retrain cycle: **{fmt(rt['mean_non_retrain_cycle_seconds'], 2)} s**",
        "",
        "## Conclusion",
        "",
        f"1. Does PPAW improve candidate quality on Hard? **{c['q1_ppaw_improves_candidate_quality_on_hard']}**",
        f"2. Are rejection margins smaller than Experiment A? **{c['q2_rejection_margins_smaller_than_experiment_a']}**",
        f"3. Are there any promotions? **{c['q3_any_promotions']}**",
        f"4. Evidence PPAW is helping before full Exp C? **{c['q4_evidence_ppaw_helping_before_full_exp_c']}**",
        "",
    ]
    for note in c["evidence_notes"]:
        lines.append(f"- {note}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run()
