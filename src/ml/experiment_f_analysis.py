"""Post-run analysis for Experiment F external DDAP validation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.ml.adaptive.config import DDAP_RECENT_HOLDOUT_SIZE, DDAP_STABILITY_F1_TOLERANCE
from src.ml.constants import MODEL_FEATURE_COLUMNS, REPORTS_DIR, TARGET_COLUMN
from src.ml.experiment_f_plots import generate_experiment_f_figures
from src.ml.nb09_experiment import _dump_json, _safe_write_csv, metrics_from_arrays

logger = logging.getLogger(__name__)

BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 42
EXPERIMENT_E_DEV_DIR = REPORTS_DIR / "experiment_e" / "dev"


def _paired_bootstrap_f1_diff(
    y_true: np.ndarray,
    pred_deployed: np.ndarray,
    pred_candidate: np.ndarray,
    *,
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        f1_d = f1_score(y_true[idx], pred_deployed[idx], zero_division=0)
        f1_c = f1_score(y_true[idx], pred_candidate[idx], zero_division=0)
        diffs[b] = f1_c - f1_d
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "point_delta_f1": float(
            f1_score(y_true, pred_candidate, zero_division=0)
            - f1_score(y_true, pred_deployed, zero_division=0)
        ),
        "bootstrap_ci_low": float(lo),
        "bootstrap_ci_high": float(hi),
        "bootstrap_mean": float(diffs.mean()),
        "bootstrap_std": float(diffs.std()),
        "n_bootstrap": n_boot,
        "random_seed": seed,
    }


def _load_version_timeline(report_dir: Path, comparison_df: pd.DataFrame) -> pd.DataFrame:
    archive = report_dir / "adaptive_models" / "archive"
    deployed_meta = report_dir / "adaptive_models" / "deployed" / "metadata.json"
    v10_f1 = float(comparison_df.iloc[0]["deployed_historical_f1"]) if not comparison_df.empty else None
    rows: list[dict[str, Any]] = []

    def _ver_key(v: str) -> tuple[int, ...]:
        return tuple(int(p) for p in v.lstrip("v").split("."))

    for path in sorted(archive.glob("metadata_v*.json"), key=lambda p: _ver_key(p.stem.replace("metadata_", ""))):
        payload = json.loads(path.read_text(encoding="utf-8"))
        version = str(payload["version"])
        reason = payload.get("promotion_reason") or {}
        hist = v10_f1 if version == "v1.0" else float(payload.get("metrics", {}).get("f1", 0))
        promo_row = comparison_df[comparison_df["eval_id"] == reason.get("ddap_eval_id")]
        stream_idx = int(promo_row.iloc[0]["train_end_global_index"]) if not promo_row.empty else None
        rows.append(
            {
                "version": version,
                "previous_version": payload.get("previous_version"),
                "eval_id": reason.get("ddap_eval_id"),
                "stream_index": stream_idx,
                "historical_f1": hist,
                "promoted": version != "v1.0",
            }
        )
    if deployed_meta.exists():
        payload = json.loads(deployed_meta.read_text(encoding="utf-8"))
        version = str(payload["version"])
        if not any(r["version"] == version for r in rows):
            rows.append(
                {
                    "version": version,
                    "previous_version": payload.get("previous_version"),
                    "eval_id": (payload.get("promotion_reason") or {}).get("ddap_eval_id"),
                    "stream_index": None,
                    "historical_f1": float(payload.get("metrics", {}).get("f1", 0)),
                    "promoted": True,
                }
            )
    return pd.DataFrame(rows).sort_values("version", key=lambda s: s.map(lambda v: _ver_key(str(v))))


def _persistence_analysis(
    *,
    comparison_df: pd.DataFrame,
    per_sample_df: pd.DataFrame,
    replaced_snapshots: dict[str, Path],
    scoring_df: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    """Score promoted vs replaced models on subsequent unseen holdout blocks."""
    if comparison_df.empty or per_sample_df.empty:
        return pd.DataFrame()

    promoted = comparison_df[comparison_df["promoted"] == True].sort_values("train_end_global_index")  # noqa: E712
    rows: list[dict[str, Any]] = []
    holdout_size = DDAP_RECENT_HOLDOUT_SIZE

    for _, promo in promoted.iterrows():
        eid = str(promo["eval_id"])
        replaced_path = replaced_snapshots.get(eid)
        if replaced_path is None or not replaced_path.exists():
            continue
        promoted_model_path = None
        archive = replaced_path.parent.parent / "archive"
        for meta_path in archive.glob("metadata_v*.json"):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("promotion_reason", {}).get("ddap_eval_id") == eid:
                promoted_model_path = archive / f"model_{meta['version']}.joblib"
                break
        if promoted_model_path is None or not promoted_model_path.exists():
            continue

        replaced_model = joblib.load(replaced_path)
        promoted_model = joblib.load(promoted_model_path)
        promo_end = int(promo["holdout_end_global_index"])

        future_starts = comparison_df[
            comparison_df["holdout_start_global_index"] > promo_end
        ]["holdout_start_global_index"].unique()

        for fstart in sorted(future_starts):
            fend = int(fstart) + holdout_size - 1
            subset = scoring_df[scoring_df["stream_index"].between(int(fstart), fend)]
            if len(subset) < holdout_size // 2:
                continue
            x = subset.loc[:, list(MODEL_FEATURE_COLUMNS)].to_numpy(dtype=float)
            y = subset[TARGET_COLUMN].astype(int).to_numpy()
            proba_r = replaced_model.predict_proba(x)[:, 1]
            proba_p = promoted_model.predict_proba(x)[:, 1]
            pred_r = (proba_r >= threshold).astype(int)
            pred_p = (proba_p >= threshold).astype(int)
            m_r = metrics_from_arrays(y, pred_r, proba_r)
            m_p = metrics_from_arrays(y, pred_p, proba_p)
            rows.append(
                {
                    "source_eval_id": eid,
                    "future_holdout_start": int(fstart),
                    "future_holdout_end": fend,
                    "replaced_f1": m_r["f1"],
                    "promoted_f1": m_p["f1"],
                    "delta_f1_promoted_vs_replaced": float(m_p["f1"] - m_r["f1"]),
                    "replaced_fp": m_r["false_positive"],
                    "promoted_fp": m_p["false_positive"],
                    "replaced_fn": m_r["false_negative"],
                    "promoted_fn": m_p["false_negative"],
                }
            )
    return pd.DataFrame(rows)


def _fe_seen_unseen_analysis(per_sample_df: pd.DataFrame, stream_df: pd.DataFrame) -> pd.DataFrame:
    if per_sample_df.empty or "fe_vector_seen_in_train" not in stream_df.columns:
        return pd.DataFrame()
    merged = per_sample_df.merge(
        stream_df[["stream_index", "fe_vector_seen_in_train"]].rename(columns={"stream_index": "stream_index"}),
        left_on="stream_index",
        right_on="stream_index",
        how="left",
    )
    rows: list[dict[str, Any]] = []
    for segment, flag in [("seen_in_train", True), ("unseen_in_train", False)]:
        sub = merged[merged["fe_vector_seen_in_train"] == flag]
        if sub.empty:
            continue
        y = sub["true_label"].to_numpy(dtype=int)
        dep = sub["deployed_prediction"].to_numpy(dtype=int)
        cand = sub["candidate_prediction"].to_numpy(dtype=int)
        rows.append(
            {
                "segment": segment,
                "n_samples": len(sub),
                "deployed_f1": float(f1_score(y, dep, zero_division=0)),
                "candidate_f1": float(f1_score(y, cand, zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def _phiusiil_sensitivity(per_sample_df: pd.DataFrame) -> pd.DataFrame:
    if per_sample_df.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for label, mask_col in [
        ("all", None),
        ("exclude_phiusiil_raw", "phiusiil_raw_overlap"),
        ("exclude_phiusiil_normalized", "phiusiil_normalized_overlap"),
    ]:
        sub = per_sample_df.copy()
        if mask_col:
            sub = sub[~sub[mask_col].astype(bool)]
        if sub.empty:
            continue
        y = sub["true_label"].to_numpy(dtype=int)
        dep = sub["deployed_prediction"].to_numpy(dtype=int)
        cand = sub["candidate_prediction"].to_numpy(dtype=int)
        rows.append(
            {
                "subset": label,
                "n_samples": len(sub),
                "deployed_f1": float(f1_score(y, dep, zero_division=0)),
                "candidate_f1": float(f1_score(y, cand, zero_division=0)),
                "delta_f1": float(f1_score(y, cand, zero_division=0) - f1_score(y, dep, zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def _classify_verdict(
    *,
    comparison_df: pd.DataFrame,
    persistence_df: pd.DataFrame,
    leakage_violations: int,
) -> str:
    if leakage_violations > 0:
        return "INCONCLUSIVE"
    n_promo = int((comparison_df["promoted"] == True).sum()) if not comparison_df.empty else 0  # noqa: E712
    if n_promo == 0:
        return "NO EXTERNAL SUPPORT"
    promoted = comparison_df[comparison_df["promoted"] == True]  # noqa: E712
    mean_delta = float(promoted["delta_recent_f1"].mean())
    if mean_delta >= 0.01 and not persistence_df.empty:
        persist_pos = (persistence_df["delta_f1_promoted_vs_replaced"] > 0).mean()
        if persist_pos >= 0.6:
            return "STRONG EXTERNAL SUPPORT"
    if mean_delta >= 0.003:
        return "MODERATE EXTERNAL SUPPORT"
    if mean_delta > 0:
        return "WEAK / PARTIAL EXTERNAL SUPPORT"
    return "NO EXTERNAL SUPPORT"


def _compare_with_experiment_e(report_dir: Path) -> dict[str, Any]:
    e_stats_path = EXPERIMENT_E_DEV_DIR / "promotion_statistics.json"
    f_stats_path = report_dir / "promotion_statistics.json"
    e_stats = json.loads(e_stats_path.read_text(encoding="utf-8")) if e_stats_path.exists() else {}
    f_stats = json.loads(f_stats_path.read_text(encoding="utf-8")) if f_stats_path.exists() else {}
    return {
        "experiment_e": {
            "dataset": "PhiUSIIL tiered stream",
            "evaluations": e_stats.get("n_evaluations"),
            "promotions": e_stats.get("n_promotions"),
            "mean_delta_recent_f1": e_stats.get("mean_delta_recent_f1"),
            "mean_delta_historical_f1": e_stats.get("mean_delta_historical_f1"),
        },
        "experiment_f": {
            "dataset": "DeepURLBench external frozen stream",
            "evaluations": f_stats.get("n_evaluations"),
            "promotions": f_stats.get("n_promotions"),
            "mean_delta_recent_f1": f_stats.get("mean_delta_recent_f1"),
            "mean_delta_historical_f1": f_stats.get("mean_delta_historical_f1"),
        },
        "note": "Descriptive comparison only — distributions differ; promotion counts are not directly comparable.",
    }


def run_experiment_f_analysis(
    *,
    report_dir: Path,
    comparison_df: pd.DataFrame,
    stream_df: pd.DataFrame,
    cycles_df: pd.DataFrame,
    per_sample_df: pd.DataFrame,
    replaced_snapshots: dict[str, Path],
    val_df: pd.DataFrame,
    train_fe_vectors: set[tuple],
    protocol: Any,
    scoring_df: pd.DataFrame | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Generate all Experiment F analysis artefacts."""
    report_dir = Path(report_dir)
    figures_dir = report_dir / "figures"
    delta = DDAP_STABILITY_F1_TOLERANCE

    historical_rows = [
        {k: v for k, v in row.items() if "historical" in k or k in {"eval_id", "tier", "cycle_index"}}
        for row in comparison_df.to_dict(orient="records")
    ]
    recent_rows = [
        {k: v for k, v in row.items() if "recent" in k or k in {"eval_id", "tier", "holdout_prevalence"}}
        for row in comparison_df.to_dict(orient="records")
    ]
    _safe_write_csv(pd.DataFrame(historical_rows), report_dir / "historical_metrics.csv")
    _safe_write_csv(pd.DataFrame(recent_rows), report_dir / "recent_metrics.csv")

    model_timeline = _load_version_timeline(report_dir, comparison_df)
    _safe_write_csv(model_timeline, report_dir / "model_version_timeline.csv")

    v10_f1 = float(comparison_df.iloc[0]["deployed_historical_f1"]) if not comparison_df.empty else None
    hist_stability_rows: list[dict[str, Any]] = []
    for _, row in model_timeline.iterrows():
        hf1 = float(row["historical_f1"])
        hist_stability_rows.append(
            {
                "version": row["version"],
                "historical_f1": hf1,
                "delta_from_v1_0": None if v10_f1 is None else hf1 - v10_f1,
                "max_degradation_violates_delta": None
                if v10_f1 is None
                else bool(v10_f1 - hf1 > delta),
            }
        )
    hist_stability = pd.DataFrame(hist_stability_rows)
    _safe_write_csv(hist_stability, report_dir / "historical_stability.csv")

    max_degradation = None
    sequential_delta_accum = False
    if v10_f1 is not None and not hist_stability.empty:
        deltas = hist_stability["delta_from_v1_0"].dropna()
        max_degradation = float(-deltas.min()) if len(deltas) else 0.0
        sequential_delta_accum = bool(max_degradation > delta)

    uncertainty_rows: list[dict[str, Any]] = []
    holdout_sensitivity_rows: list[dict[str, Any]] = []
    for _, row in comparison_df[comparison_df["promoted"] == True].iterrows():  # noqa: E712
        eid = str(row["eval_id"])
        sub = per_sample_df[per_sample_df["eval_id"] == eid]
        if sub.empty:
            continue
        y = sub["true_label"].to_numpy(dtype=int)
        dep = sub["deployed_prediction"].to_numpy(dtype=int)
        cand = sub["candidate_prediction"].to_numpy(dtype=int)
        boot = _paired_bootstrap_f1_diff(y, dep, cand)
        uncertainty_rows.append({"eval_id": eid, **boot})
        n_diff = int((dep != cand).sum())
        holdout_sensitivity_rows.append(
            {
                "eval_id": eid,
                "prediction_differences": n_diff,
                "delta_tp": int(row.get("candidate_recent_tp", 0) - row.get("deployed_recent_tp", 0)),
                "delta_tn": int(row.get("candidate_recent_tn", 0) - row.get("deployed_recent_tn", 0)),
                "delta_fp": int(row.get("delta_recent_fp", 0)),
                "delta_fn": int(row.get("delta_recent_fn", 0)),
                "holdout_prevalence": row.get("holdout_prevalence"),
            }
        )
    uncertainty_df = pd.DataFrame(uncertainty_rows)
    holdout_sensitivity_df = pd.DataFrame(holdout_sensitivity_rows)
    _safe_write_csv(uncertainty_df, report_dir / "statistical_uncertainty.csv")
    _safe_write_csv(holdout_sensitivity_df, report_dir / "holdout_sensitivity.csv")

    scoring = scoring_df if scoring_df is not None else stream_df
    persistence_df = _persistence_analysis(
        comparison_df=comparison_df,
        per_sample_df=per_sample_df,
        replaced_snapshots=replaced_snapshots,
        scoring_df=scoring,
        threshold=threshold,
    )
    _safe_write_csv(persistence_df, report_dir / "persistence_analysis.csv")

    fe_analysis_df = _fe_seen_unseen_analysis(per_sample_df, stream_df)
    _safe_write_csv(fe_analysis_df, report_dir / "fe_seen_unseen_analysis.csv")

    phiusiil_df = _phiusiil_sensitivity(per_sample_df)
    _safe_write_csv(phiusiil_df, report_dir / "phiusiil_overlap_sensitivity.csv")

    leakage_violations = int((comparison_df["valid"] == False).sum()) if "valid" in comparison_df.columns else 0  # noqa: E712
    verdict = _classify_verdict(
        comparison_df=comparison_df,
        persistence_df=persistence_df,
        leakage_violations=leakage_violations,
    )

    e_comparison = _compare_with_experiment_e(report_dir)

    figure_names = generate_experiment_f_figures(
        comparison_df=comparison_df,
        stream_df=stream_df,
        cycles_df=cycles_df,
        persistence_df=persistence_df,
        fe_analysis_df=fe_analysis_df,
        model_timeline_df=model_timeline,
        figures_dir=figures_dir,
    )

    analysis = {
        "verdict_classification": verdict,
        "max_historical_degradation_from_v1_0": max_degradation,
        "sequential_delta_accumulation": sequential_delta_accum,
        "leakage_violations": leakage_violations,
        "experiment_e_comparison": e_comparison,
        "figures_generated": figure_names,
        "safe_to_claim": [
            "The frozen DDAP framework was externally evaluated on an independent chronological URL dataset without retuning.",
            "Experiment F used a leakage-cleaned DeepURLBench stream with zero internal train/val/test URL overlap.",
            f"Starting model was original supervised champion v1.0 (δ={delta} frozen from Experiment E).",
        ],
        "not_safe_to_claim": [
            "DDAP generalized successfully across phishing datasets without qualification.",
            "External promotions prove practical deployment benefit on DeepURLBench.",
            "PhiUSIIL overlap rows were excluded from the primary external stream.",
        ],
    }
    _dump_json(report_dir / "analysis_summary.json", analysis)
    return analysis
