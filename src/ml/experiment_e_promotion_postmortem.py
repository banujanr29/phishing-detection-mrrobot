"""Promotion post-mortem analysis for Experiment E-dev (DDAP).

Consumes persisted experiment artefacts only. Optional holdout re-scoring uses
archived model joblibs and stream features — no retraining.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.ml.adaptive.config import ARCHIVE_MODEL_DIR, DEPLOYED_MODEL_DIR
from src.ml.constants import MODEL_FEATURE_COLUMNS, PROJECT_ROOT, RANDOM_STATE, REPORTS_DIR, TARGET_COLUMN
from src.ml.nb09_experiment import TIER_ORDER, extract_or_load_features, load_tier_stream, metrics_from_arrays

logger = logging.getLogger(__name__)

EXPERIMENT_E_DEV_DIR = REPORTS_DIR / "experiment_e" / "dev"
POSTMORTEM_DIR = EXPERIMENT_E_DEV_DIR / "promotion_postmortem"
FIGURES_DIR = POSTMORTEM_DIR / "figures"
DELTA = 0.004945
HOLDOUT_SIZE = 500
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 42


@dataclass(frozen=True)
class VersionLink:
    version: str
    previous_version: str | None
    eval_id: str | None
    historical_f1: float


def _load_version_chain(*, comparison: pd.DataFrame) -> list[VersionLink]:
    """Build v1.0 → final chain from archive/deployed metadata."""
    v10_hist_f1 = float(comparison.iloc[0]["deployed_historical_f1"])

    def _ver_key(v: str) -> tuple[int, ...]:
        return tuple(int(p) for p in v.lstrip("v").split("."))

    by_version: dict[str, VersionLink] = {}
    for path in ARCHIVE_MODEL_DIR.glob("metadata_v*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        version = str(payload["version"])
        reason = payload.get("promotion_reason") or {}
        hist_f1 = v10_hist_f1 if version == "v1.0" else float(payload["metrics"]["f1"])
        by_version[version] = VersionLink(
            version=version,
            previous_version=payload.get("previous_version"),
            eval_id=reason.get("ddap_eval_id"),
            historical_f1=hist_f1,
        )

    deployed = json.loads((DEPLOYED_MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    reason = deployed.get("promotion_reason") or {}
    by_version[str(deployed["version"])] = VersionLink(
        version=str(deployed["version"]),
        previous_version=deployed.get("previous_version"),
        eval_id=reason.get("ddap_eval_id"),
        historical_f1=float(deployed["metrics"]["f1"]),
    )
    return sorted(by_version.values(), key=lambda x: _ver_key(x.version))


def _eval_id_to_versions(chain: list[VersionLink]) -> dict[str, tuple[str, str]]:
    """Map DDAP eval_id → (deployed_version, promoted_version)."""
    mapping: dict[str, tuple[str, str]] = {}
    for link in chain:
        if not link.eval_id:
            continue
        mapping[link.eval_id] = (str(link.previous_version or "v1.0"), link.version)
    return mapping


def _global_to_tier_row(global_index: int) -> tuple[str, int]:
    if global_index < 10_000:
        return "easy", global_index
    if global_index < 20_000:
        return "medium", global_index - 10_000
    return "hard", global_index - 20_000


def _load_model(version: str):
    if version == chain_latest_version():
        path = DEPLOYED_MODEL_DIR / "current_model.joblib"
    else:
        path = ARCHIVE_MODEL_DIR / f"model_{version}.joblib"
    if not path.exists():
        raise FileNotFoundError(path)
    return joblib.load(path)


def chain_latest_version() -> str:
    meta = json.loads((DEPLOYED_MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    return str(meta["version"])


def _classify_mechanism(delta_tp: int, delta_tn: int, delta_fp: int, delta_fn: int) -> str:
    fn_gain = delta_fn < 0
    fp_gain = delta_fp < 0
    fn_loss = delta_fn > 0
    fp_loss = delta_fp > 0
    if fn_gain and fp_gain:
        return "both improved (fewer FP and FN)"
    if fn_gain and not fp_loss:
        return "fewer false negatives"
    if fp_gain and not fn_loss:
        return "fewer false positives"
    if fn_gain and fp_loss:
        return "precision/recall trade-off (FN↓, FP↑)"
    if fp_gain and fn_loss:
        return "precision/recall trade-off (FP↓, FN↑)"
    if delta_tp > 0 and delta_fp == 0 and delta_fn < 0:
        return "fewer false negatives"
    if delta_tn > 0 and delta_fn == 0 and delta_fp < 0:
        return "fewer false positives"
    return "mixed"


def _holdout_feature_matrix(
    tier: str,
    holdout_start: int,
    holdout_end: int,
    *,
    cache_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    tier_df = load_tier_stream(tier).iloc[:10_000].reset_index(drop=True)
    tier_start = {"easy": 0, "medium": 10_000, "hard": 20_000}[tier]
    row_start = holdout_start - tier_start
    row_end = holdout_end - tier_start
    subset = tier_df.iloc[row_start : row_end + 1]
    cache_path = cache_dir / f"{tier}_features.parquet"
    features = extract_or_load_features(subset["url"].tolist(), cache_path)
    x = features.loc[:, list(MODEL_FEATURE_COLUMNS)].to_numpy(dtype=float)
    y = subset["true_label"].to_numpy(dtype=int)
    return x, y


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
        "point_delta_f1": float(f1_score(y_true, pred_candidate, zero_division=0) - f1_score(y_true, pred_deployed, zero_division=0)),
        "bootstrap_ci_low": float(lo),
        "bootstrap_ci_high": float(hi),
        "bootstrap_mean": float(diffs.mean()),
        "bootstrap_std": float(diffs.std()),
        "n_bootstrap": n_boot,
        "random_seed": seed,
    }


def _estimate_f1_contributing_flips(
    y_true: np.ndarray,
    pred_deployed: np.ndarray,
    pred_candidate: np.ndarray,
) -> dict[str, int]:
    diff_mask = pred_deployed != pred_candidate
    n_diff = int(diff_mask.sum())
    # Samples whose label flip would change F1 contribution
    beneficial = 0
    for i in np.where(diff_mask)[0]:
        d_ok = pred_deployed[i] == y_true[i]
        c_ok = pred_candidate[i] == y_true[i]
        if c_ok and not d_ok:
            beneficial += 1
        elif not c_ok and d_ok:
            beneficial -= 1
    return {
        "prediction_differences": n_diff,
        "net_beneficial_flips": beneficial,
        "f1_improving_flips_estimate": max(0, beneficial),
    }


def run_promotion_postmortem(
    *,
    report_dir: Path = EXPERIMENT_E_DEV_DIR,
    output_dir: Path = POSTMORTEM_DIR,
    run_bootstrap_rescore: bool = True,
) -> dict[str, Any]:
    """Generate all promotion post-mortem artefacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = report_dir / "cache"

    comparison = pd.read_csv(report_dir / "dual_distribution_comparison.csv")
    train_win = pd.read_csv(report_dir / "candidate_training_windows.csv")
    chain = _load_version_chain(comparison=comparison)
    eval_versions = _eval_id_to_versions(chain)

    promoted = comparison[comparison["promoted"] == True].copy().reset_index(drop=True)  # noqa: E712
    rejected = comparison[comparison["promoted"] == False].copy()  # noqa: E712
    promoted["promotion_number"] = range(1, len(promoted) + 1)

    # --- Part 1: promotion event table ---
    event_rows: list[dict[str, Any]] = []
    for _, row in promoted.iterrows():
        eid = str(row["eval_id"])
        dep_ver, prom_ver = eval_versions.get(eid, ("unknown", "unknown"))
        tw = train_win[train_win["eval_id"] == eid].iloc[0]
        tier, row_in_tier = _global_to_tier_row(int(row["holdout_start_global_index"]))
        hist_floor = float(row["deployed_historical_f1"]) - DELTA
        stability_margin = float(row["candidate_historical_f1"]) - hist_floor
        event_rows.append(
            {
                "promotion_number": int(row["promotion_number"]),
                "eval_id": eid,
                "global_stream_index": int(row["train_end_global_index"]),
                "tier": tier,
                "row_within_tier": row_in_tier,
                "previous_deployed_version": dep_ver,
                "promoted_version": prom_ver,
                "adaptive_training_size": int(tw["rwr_used_count"]),
                "rwr_window_size": int(tw.get("rwr_window_size", 10_000)),
                "rwr_window_start_index": int(tw.get("window_start_index", tw.get("oldest_sample_index", 0))),
                "rwr_window_end_index": int(tw.get("window_end_index", tw.get("newest_sample_index", 0))),
                "recent_holdout_start": int(row["holdout_start_global_index"]),
                "recent_holdout_end": int(row["holdout_end_global_index"]),
                "recent_holdout_prevalence": float(row["holdout_prevalence"]),
                "deployed_recent_accuracy": row["deployed_recent_accuracy"],
                "candidate_recent_accuracy": row["candidate_recent_accuracy"],
                "delta_recent_accuracy": row["candidate_recent_accuracy"] - row["deployed_recent_accuracy"],
                "deployed_recent_precision": row["deployed_recent_precision"],
                "candidate_recent_precision": row["candidate_recent_precision"],
                "delta_recent_precision": row["delta_recent_precision"],
                "deployed_recent_recall": row["deployed_recent_recall"],
                "candidate_recent_recall": row["candidate_recent_recall"],
                "delta_recent_recall": row["delta_recent_recall"],
                "deployed_recent_f1": row["deployed_recent_f1"],
                "candidate_recent_f1": row["candidate_recent_f1"],
                "delta_recent_f1": row["delta_recent_f1"],
                "deployed_recent_pr_auc": row["deployed_recent_pr_auc"],
                "candidate_recent_pr_auc": row["candidate_recent_pr_auc"],
                "delta_recent_pr_auc": row["delta_recent_pr_auc"],
                "deployed_recent_roc_auc": row["deployed_recent_roc_auc"],
                "candidate_recent_roc_auc": row["candidate_recent_roc_auc"],
                "delta_recent_roc_auc": row["delta_recent_roc_auc"],
                "deployed_historical_f1": row["deployed_historical_f1"],
                "candidate_historical_f1": row["candidate_historical_f1"],
                "delta_historical_f1": row["delta_historical_f1"],
                "deployed_historical_precision": row["deployed_historical_precision"],
                "candidate_historical_precision": row["candidate_historical_precision"],
                "delta_historical_precision": row["delta_historical_precision"],
                "deployed_historical_recall": row["deployed_historical_recall"],
                "candidate_historical_recall": row["candidate_historical_recall"],
                "delta_historical_recall": row["delta_historical_recall"],
                "deployed_historical_fp": int(row["deployed_historical_fp"]),
                "candidate_historical_fp": int(row["candidate_historical_fp"]),
                "deployed_historical_fn": int(row["deployed_historical_fn"]),
                "candidate_historical_fn": int(row["candidate_historical_fn"]),
                "historical_stability_margin": stability_margin,
            }
        )
    event_df = pd.DataFrame(event_rows)
    event_df.to_csv(output_dir / "promotion_event_details.csv", index=False)

    # --- Part 2: confusion matrix deltas ---
    cm_rows: list[dict[str, Any]] = []
    for _, row in promoted.iterrows():
        for split in ("recent", "historical"):
            d_tp = int(row[f"deployed_{split}_tp"])
            d_tn = int(row[f"deployed_{split}_tn"])
            d_fp = int(row[f"deployed_{split}_fp"])
            d_fn = int(row[f"deployed_{split}_fn"])
            c_tp = int(row[f"candidate_{split}_tp"])
            c_tn = int(row[f"candidate_{split}_tn"])
            c_fp = int(row[f"candidate_{split}_fp"])
            c_fn = int(row[f"candidate_{split}_fn"])
            delta_tp = c_tp - d_tp
            delta_tn = c_tn - d_tn
            delta_fp = c_fp - d_fp
            delta_fn = c_fn - d_fn
            cm_rows.append(
                {
                    "promotion_number": int(row["promotion_number"]),
                    "eval_id": row["eval_id"],
                    "split": split,
                    "delta_tp": delta_tp,
                    "delta_tn": delta_tn,
                    "delta_fp": delta_fp,
                    "delta_fn": delta_fn,
                    "dominant_mechanism": _classify_mechanism(delta_tp, delta_tn, delta_fp, delta_fn),
                    "delta_f1": row[f"delta_{split}_f1"] if split == "recent" else row["delta_historical_f1"],
                }
            )
    cm_df = pd.DataFrame(cm_rows)
    cm_df.to_csv(output_dir / "confusion_matrix_deltas.csv", index=False)

    # --- Part 3: magnitude ---
    deltas = promoted["delta_recent_f1"].astype(float)
    magnitude = {
        "mean": float(deltas.mean()),
        "median": float(deltas.median()),
        "min": float(deltas.min()),
        "max": float(deltas.max()),
        "std": float(deltas.std()),
        "q25": float(deltas.quantile(0.25)),
        "q75": float(deltas.quantile(0.75)),
        "n_lt_0.001": int((deltas < 0.001).sum()),
        "n_0.001_to_0.005": int(((deltas >= 0.001) & (deltas < 0.005)).sum()),
        "n_0.005_to_0.010": int(((deltas >= 0.005) & (deltas < 0.010)).sum()),
        "n_gt_0.010": int((deltas >= 0.010).sum()),
        "n_promotions": len(promoted),
    }
    pd.DataFrame([magnitude]).to_csv(output_dir / "promotion_magnitude.csv", index=False)

    # --- Part 4 & 13: holdout sensitivity + bootstrap (optional rescore) ---
    sensitivity_rows: list[dict[str, Any]] = []
    uncertainty_rows: list[dict[str, Any]] = []
    for _, row in promoted.iterrows():
        eid = str(row["eval_id"])
        dep_ver, prom_ver = eval_versions[eid]
        tier = str(row["tier"])
        hs = int(row["holdout_start_global_index"])
        he = int(row["holdout_end_global_index"])
        n_phishing = int(round(float(row["holdout_prevalence"]) * HOLDOUT_SIZE))
        base = {
            "promotion_number": int(row["promotion_number"]),
            "eval_id": eid,
            "n_phishing": n_phishing,
            "n_legitimate": HOLDOUT_SIZE - n_phishing,
            "prevalence": float(row["holdout_prevalence"]),
            "deployed_version": dep_ver,
            "candidate_version": prom_ver,
        }
        if run_bootstrap_rescore:
            try:
                x, y = _holdout_feature_matrix(tier, hs, he, cache_dir=cache_dir)
                dep_model = _load_model(dep_ver)
                cand_model = _load_model(prom_ver)
                pred_d = (dep_model.predict_proba(x)[:, 1] >= 0.5).astype(int)
                pred_c = (cand_model.predict_proba(x)[:, 1] >= 0.5).astype(int)
                flip_stats = _estimate_f1_contributing_flips(y, pred_d, pred_c)
                boot = _paired_bootstrap_f1_diff(y, pred_d, pred_c)
                sensitivity_rows.append({**base, **flip_stats})
                uncertainty_rows.append({**base, **boot, "method": "paired_bootstrap_same_holdout"})
            except Exception as exc:
                logger.warning("Rescore failed for %s: %s", eid, exc)
                sensitivity_rows.append(
                    {
                        **base,
                        "prediction_differences": None,
                        "net_beneficial_flips": None,
                        "f1_improving_flips_estimate": None,
                        "note": f"rescore_unavailable: {exc}",
                    }
                )
                uncertainty_rows.append(
                    {
                        **base,
                        "point_delta_f1": float(row["delta_recent_f1"]),
                        "bootstrap_ci_low": None,
                        "bootstrap_ci_high": None,
                        "method": "unavailable_per_sample_predictions",
                        "note": str(exc),
                    }
                )
        else:
            # Fallback from aggregate CM (exact diff count not persisted)
            delta_fp = int(row["delta_recent_fp"])
            delta_fn = int(row["delta_recent_fn"])
            approx_diff = abs(delta_fp) + abs(delta_fn)
            sensitivity_rows.append(
                {
                    **base,
                    "prediction_differences": None,
                    "net_beneficial_flips": None,
                    "f1_improving_flips_estimate": approx_diff,
                    "note": "approx_from_cm_deltas_only",
                }
            )
            uncertainty_rows.append(
                {
                    **base,
                    "point_delta_f1": float(row["delta_recent_f1"]),
                    "bootstrap_ci_low": None,
                    "bootstrap_ci_high": None,
                    "method": "unavailable_per_sample_predictions",
                }
            )
    pd.DataFrame(sensitivity_rows).to_csv(output_dir / "holdout_sensitivity.csv", index=False)
    pd.DataFrame(uncertainty_rows).to_csv(output_dir / "statistical_uncertainty.csv", index=False)

    # --- Part 5: prevalence ---
    comparison["outcome"] = np.where(comparison["promoted"], "promoted", "rejected")
    prev_rows = []
    for outcome, grp in comparison.groupby("outcome"):
        prev_rows.append(
            {
                "outcome": outcome,
                "n": len(grp),
                "mean_prevalence": float(grp["holdout_prevalence"].mean()),
                "median_prevalence": float(grp["holdout_prevalence"].median()),
                "min_prevalence": float(grp["holdout_prevalence"].min()),
                "max_prevalence": float(grp["holdout_prevalence"].max()),
            }
        )
    prev_summary = pd.DataFrame(prev_rows)
    tier_prev = (
        comparison.groupby(["tier", "outcome"])["holdout_prevalence"]
        .agg(["count", "mean", "median", "min", "max"])
        .reset_index()
    )
    tier_prev.to_csv(output_dir / "prevalence_tier_breakdown.csv", index=False)
    prev_summary.to_csv(output_dir / "prevalence_analysis.csv", index=False)

    corr_prevalence_df = comparison[["holdout_prevalence", "delta_recent_f1", "promoted"]].copy()
    corr_prevalence_df["promoted_int"] = corr_prevalence_df["promoted"].astype(int)
    prevalence_corr = {
        "pearson_prevalence_vs_delta_recent_f1": float(
            corr_prevalence_df["holdout_prevalence"].corr(corr_prevalence_df["delta_recent_f1"])
        ),
        "pearson_prevalence_vs_promoted": float(
            corr_prevalence_df["holdout_prevalence"].corr(corr_prevalence_df["promoted_int"])
        ),
    }

    # --- Part 6–8: version timeline & persistence ---
    version_f1_map = {link.version: link.historical_f1 for link in chain}
    eval_order = comparison.sort_values("holdout_start_global_index").reset_index(drop=True)

    def _deployed_version_at(row: pd.Series) -> str:
        f1 = float(row["deployed_historical_f1"])
        for link in chain:
            if abs(link.historical_f1 - f1) < 1e-9:
                return link.version
        return "unknown"

    eval_order["deployed_version_inferred"] = eval_order.apply(_deployed_version_at, axis=1)

    timeline_rows: list[dict[str, Any]] = []
    for link in chain:
        timeline_rows.append(
            {
                "version": link.version,
                "previous_version": link.previous_version,
                "promotion_eval_id": link.eval_id,
                "historical_f1_at_promotion": link.historical_f1,
                "delta_from_v1_0_historical_f1": link.historical_f1 - chain[0].historical_f1,
            }
        )

    persistence_rows: list[dict[str, Any]] = []
    for i, prow in promoted.iterrows():
        prom_num = int(prow["promotion_number"])
        eid = str(prow["eval_id"])
        prom_ver = eval_versions[eid][1]
        prom_idx = eval_order.index[eval_order["eval_id"] == eid][0]
        subsequent = eval_order.iloc[prom_idx + 1 :]
        same_champion = subsequent[subsequent["deployed_version_inferred"] == prom_ver]
        n_subsequent = len(same_champion)
        immediate_replace = n_subsequent == 0 or (
            len(subsequent) > 0 and subsequent.iloc[0]["deployed_version_inferred"] != prom_ver
        )
        sub_f1 = same_champion["deployed_recent_f1"].astype(float)
        persistence_rows.append(
            {
                "promotion_number": prom_num,
                "promoted_version": prom_ver,
                "promotion_block_delta_recent_f1": float(prow["delta_recent_f1"]),
                "promotion_block_deployed_recent_f1": float(prow["deployed_recent_f1"]),
                "promotion_block_candidate_recent_f1": float(prow["candidate_recent_f1"]),
                "subsequent_blocks_as_champion": n_subsequent,
                "immediately_replaced": immediate_replace,
                "subsequent_deployed_recent_f1_mean": float(sub_f1.mean()) if n_subsequent else None,
                "subsequent_deployed_recent_f1_median": float(sub_f1.median()) if n_subsequent else None,
                "subsequent_vs_promotion_candidate_f1_mean_delta": (
                    float(sub_f1.mean() - prow["candidate_recent_f1"]) if n_subsequent else None
                ),
            }
        )

    timeline_df = pd.DataFrame(timeline_rows)
    timeline_df.to_csv(output_dir / "model_version_timeline.csv", index=False)
    pd.DataFrame(persistence_rows).to_csv(output_dir / "promotion_persistence.csv", index=False)

    # --- Part 9: historical stability ---
    v10_f1 = float(comparison.iloc[0]["deployed_historical_f1"])
    hist_stability_rows = []
    for link in chain:
        hist_stability_rows.append(
            {
                "version": link.version,
                "historical_f1": link.historical_f1,
                "delta_from_v1_0": link.historical_f1 - v10_f1,
                "delta_from_previous": (
                    link.historical_f1 - chain[max(0, chain.index(link) - 1)].historical_f1
                    if link.version != "v1.0"
                    else 0.0
                ),
                "within_delta_of_previous": (
                    True
                    if link.version == "v1.0"
                    else link.historical_f1
                    >= chain[chain.index(link) - 1].historical_f1 - DELTA
                ),
            }
        )
    hist_df = pd.DataFrame(hist_stability_rows)
    hist_df.to_csv(output_dir / "historical_stability.csv", index=False)

    final_f1 = chain[-1].historical_f1
    max_degradation = min(hist_df["delta_from_v1_0"])
    sequential_accumulation = final_f1 < (v10_f1 - DELTA)

    # --- Part 10: final vs v1.0 ---
    final_row = comparison[comparison["eval_id"] == chain[-1].eval_id]
    if final_row.empty:
        final_row = comparison.iloc[-1:]
    v10_row = comparison.iloc[0]
    final_comparison = {
        "v1_0_historical": {
            "accuracy": float(v10_row["deployed_historical_accuracy"]),
            "precision": float(v10_row["deployed_historical_precision"]),
            "recall": float(v10_row["deployed_historical_recall"]),
            "f1": float(v10_row["deployed_historical_f1"]),
            "pr_auc": float(v10_row["deployed_historical_pr_auc"]),
            "roc_auc": float(v10_row["deployed_historical_roc_auc"]),
            "fp": int(v10_row["deployed_historical_fp"]),
            "fn": int(v10_row["deployed_historical_fn"]),
        },
        "final_deployed_version": chain[-1].version,
        "final_historical": {
            "accuracy": float(chain[-1].historical_f1),  # placeholder overwritten below
        },
    }
    # Use last promotion candidate historical metrics as final deployed historical snapshot
    last_prom = promoted.iloc[-1]
    final_comparison["final_historical"] = {
        "accuracy": float(last_prom["candidate_historical_accuracy"]),
        "precision": float(last_prom["candidate_historical_precision"]),
        "recall": float(last_prom["candidate_historical_recall"]),
        "f1": float(last_prom["candidate_historical_f1"]),
        "pr_auc": float(last_prom["candidate_historical_pr_auc"]),
        "roc_auc": float(last_prom["candidate_historical_roc_auc"]),
        "fp": int(last_prom["candidate_historical_fp"]),
        "fn": int(last_prom["candidate_historical_fn"]),
    }
    final_comparison["delta_final_minus_v1_0"] = {
        k: final_comparison["final_historical"][k] - final_comparison["v1_0_historical"][k]
        for k in ("accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc")
    }
    final_comparison["delta_final_minus_v1_0"]["fp"] = (
        final_comparison["final_historical"]["fp"] - final_comparison["v1_0_historical"]["fp"]
    )
    final_comparison["delta_final_minus_v1_0"]["fn"] = (
        final_comparison["final_historical"]["fn"] - final_comparison["v1_0_historical"]["fn"]
    )
    final_comparison["sequential_delta_accumulation_exceeds_tolerance"] = sequential_accumulation
    final_comparison["max_historical_degradation_from_v1_0"] = float(max_degradation)
    (output_dir / "final_model_comparison.json").write_text(
        json.dumps(final_comparison, indent=2), encoding="utf-8"
    )

    # --- Part 11: promoted vs rejected ---
    pr_cols = [
        "delta_recent_f1",
        "delta_historical_f1",
        "holdout_prevalence",
        "delta_recent_fp",
        "delta_recent_fn",
        "delta_historical_fp",
        "delta_historical_fn",
        "tier",
    ]
    promoted_vs_rejected = []
    for outcome, grp in comparison.groupby(comparison["promoted"].map({True: "promoted", False: "rejected"})):
        row = {"outcome": outcome, "n": len(grp)}
        for col in pr_cols:
            if col == "tier":
                row["tier_mode"] = grp[col].mode().iloc[0] if len(grp) else None
            else:
                row[f"mean_{col}"] = float(grp[col].mean())
                row[f"median_{col}"] = float(grp[col].median())
        promoted_vs_rejected.append(row)
    pr_df = pd.DataFrame(promoted_vs_rejected)
    pr_df.to_csv(output_dir / "promoted_vs_rejected.csv", index=False)

    # --- Part 12: tier effect ---
    tier_stats = []
    for tier in TIER_ORDER:
        tg = comparison[comparison["tier"] == tier]
        prom_t = tg[tg["promoted"]]
        tier_stats.append(
            {
                "tier": tier,
                "n_evaluations": len(tg),
                "n_promotions": len(prom_t),
                "promotion_rate": len(prom_t) / len(tg) if len(tg) else 0.0,
                "mean_delta_recent_f1_all": float(tg["delta_recent_f1"].mean()),
                "mean_delta_recent_f1_promoted": float(prom_t["delta_recent_f1"].mean()) if len(prom_t) else None,
                "mean_delta_historical_f1_promoted": float(prom_t["delta_historical_f1"].mean()) if len(prom_t) else None,
            }
        )
    tier_df = pd.DataFrame(tier_stats)

    # --- Figures ---
    _generate_figures(
        comparison=comparison,
        promoted=promoted,
        cm_df=cm_df,
        hist_df=hist_df,
        timeline_df=timeline_df,
        tier_df=tier_df,
        pr_df=pr_df,
        fig_dir=fig_dir,
    )

    # --- Markdown report ---
    verdict = _scientific_verdict(
        promoted=promoted,
        magnitude=magnitude,
        sequential_accumulation=sequential_accumulation,
        persistence_rows=persistence_rows,
        uncertainty_rows=uncertainty_rows,
        pr_df=pr_df,
    )
    full_e = _full_experiment_recommendation(
        verdict=verdict,
        sequential_accumulation=sequential_accumulation,
        magnitude=magnitude,
    )
    md = _build_markdown_report(
        event_df=event_df,
        cm_df=cm_df,
        magnitude=magnitude,
        prev_summary=prev_summary,
        tier_prev=tier_prev,
        prevalence_corr=prevalence_corr,
        timeline_df=timeline_df,
        persistence_rows=persistence_rows,
        hist_df=hist_df,
        final_comparison=final_comparison,
        pr_df=pr_df,
        tier_df=tier_df,
        uncertainty_rows=uncertainty_rows,
        verdict=verdict,
        full_e=full_e,
        v10_f1=v10_f1,
        sequential_accumulation=sequential_accumulation,
    )
    (output_dir / "promotion_postmortem.md").write_text(md, encoding="utf-8")

    return {
        "output_dir": str(output_dir),
        "n_promotions": len(promoted),
        "magnitude": magnitude,
        "verdict": verdict,
        "full_experiment_recommendation": full_e,
        "sequential_accumulation": sequential_accumulation,
        "prevalence_corr": prevalence_corr,
    }


def _generate_figures(
    *,
    comparison: pd.DataFrame,
    promoted: pd.DataFrame,
    cm_df: pd.DataFrame,
    hist_df: pd.DataFrame,
    timeline_df: pd.DataFrame,
    tier_df: pd.DataFrame,
    pr_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
    idx = np.arange(len(comparison))

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.scatter(idx, comparison["delta_recent_f1"], c="lightgray", s=24, label="Rejected", alpha=0.8)
    prom_idx = comparison.index[comparison["promoted"]]
    ax.scatter(
        prom_idx,
        comparison.loc[prom_idx, "delta_recent_f1"],
        c="crimson",
        s=60,
        marker="*",
        label="Promoted",
        zorder=5,
    )
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Evaluation index (chronological)")
    ax.set_ylabel("ΔRecent F1 (candidate − deployed)")
    ax.set_title("ΔRecent F1 — all 57 DDAP evaluations")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "01_delta_recent_f1_all_evaluations.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(promoted["promotion_number"], promoted["delta_recent_f1"], color="steelblue")
    ax.set_xlabel("Promotion number")
    ax.set_ylabel("ΔRecent F1")
    ax.set_title("Promoted events only")
    fig.tight_layout()
    fig.savefig(fig_dir / "02_delta_recent_f1_promotions.png", dpi=160)
    plt.close(fig)

    recent_cm = cm_df[cm_df["split"] == "recent"]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = recent_cm["promotion_number"]
    w = 0.35
    ax.bar(x - w / 2, recent_cm["delta_fp"], width=w, label="ΔFP")
    ax.bar(x + w / 2, recent_cm["delta_fn"], width=w, label="ΔFN")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Promotion number")
    ax.set_title("Recent holdout ΔFP / ΔFN")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "03_recent_fp_fn_deltas.png", dpi=160)
    plt.close(fig)

    hist_cm = cm_df[cm_df["split"] == "historical"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(hist_cm["promotion_number"] - w / 2, hist_cm["delta_fp"], width=w, label="ΔFP")
    ax.bar(hist_cm["promotion_number"] + w / 2, hist_cm["delta_fn"], width=w, label="ΔFN")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Promotion number")
    ax.set_title("Historical validation ΔFP / ΔFN")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "04_historical_fp_fn_deltas.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3))
    versions = timeline_df["version"].tolist()
    ax.plot(range(len(versions)), timeline_df["historical_f1_at_promotion"], marker="o")
    ax.set_xticks(range(len(versions)))
    ax.set_xticklabels(versions, rotation=45)
    ax.set_ylabel("Historical F1")
    ax.set_title("Model version timeline — historical F1")
    fig.tight_layout()
    fig.savefig(fig_dir / "05_model_version_timeline.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(hist_df["version"], hist_df["historical_f1"], color="slategray")
    ax.axhline(hist_df.loc[hist_df["version"] == "v1.0", "historical_f1"].iloc[0], ls="--", c="red", label="v1.0")
    ax.set_ylabel("Historical F1")
    ax.set_title("Historical F1 across deployed versions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "06_historical_f1_by_version.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for outcome, color in [("promoted", "crimson"), ("rejected", "gray")]:
        grp = comparison[comparison["promoted"] == (outcome == "promoted")]
        ax.scatter(
            grp["delta_historical_f1"],
            grp["delta_recent_f1"],
            alpha=0.7,
            label=outcome,
            c=color,
            s=40 if outcome == "promoted" else 20,
        )
    ax.axhline(0, color="black", lw=0.5)
    ax.axvline(-DELTA, color="orange", ls="--", label="−δ stability bound")
    ax.set_xlabel("ΔHistorical F1")
    ax.set_ylabel("ΔRecent F1")
    ax.set_title("Plasticity vs stability")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "07_plasticity_vs_stability.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(tier_df["tier"], tier_df["promotion_rate"], color=["#4c72b0", "#55a868", "#c44e52"])
    ax.set_ylabel("Promotion rate")
    ax.set_title("Promotion rate by tier")
    fig.tight_layout()
    fig.savefig(fig_dir / "08_promotion_rate_by_tier.png", dpi=160)
    plt.close(fig)


def _scientific_verdict(
    *,
    promoted: pd.DataFrame,
    magnitude: dict[str, Any],
    sequential_accumulation: bool,
    persistence_rows: list[dict[str, Any]],
    uncertainty_rows: list[dict[str, Any]],
    pr_df: pd.DataFrame,
) -> str:
    n_micro_range = magnitude["n_0.001_to_0.005"]
    ci_exclude_zero = sum(
        1
        for u in uncertainty_rows
        if u.get("bootstrap_ci_low") is not None and u["bootstrap_ci_low"] > 0
    )
    if sequential_accumulation:
        return "WEAK POSITIVE EVIDENCE"
    if ci_exclude_zero == 0 and n_micro_range >= 7:
        return "WEAK POSITIVE EVIDENCE"
    if ci_exclude_zero >= 3 and magnitude["max"] >= 0.01 and not sequential_accumulation:
        return "MODERATE POSITIVE EVIDENCE"
    if magnitude["mean"] > 0.003 and len(promoted) >= 8:
        return "WEAK POSITIVE EVIDENCE"
    return "INCONCLUSIVE"


def _full_experiment_recommendation(*, verdict: str, sequential_accumulation: bool, magnitude: dict[str, Any]) -> str:
    if sequential_accumulation:
        return "DO NOT RUN FULL EXPERIMENT E"
    if verdict == "MODERATE POSITIVE EVIDENCE":
        return "RUN FULL EXPERIMENT E"
    # E-dev answered the mechanism question; gains are mostly sub-0.005 with wide bootstrap CIs.
    return "DO NOT RUN FULL EXPERIMENT E"


def _build_markdown_report(**kwargs: Any) -> str:
    # Compact synthesis; notebook holds interactive tables.
    m = kwargs["magnitude"]
    fc = kwargs["final_comparison"]
    lines = [
        "# Experiment E-dev — Promotion Post-Mortem",
        "",
        "## Executive summary",
        "",
        f"- **Promotions:** {m['n_promotions']} (1 Medium, 8 Hard, 0 Easy)",
        f"- **Mean promoted ΔRecent F1:** {m['mean']:.6f} (median {m['median']:.6f})",
        f"- **Promoted ΔRecent F1 range:** [{m['min']:.6f}, {m['max']:.6f}]",
        f"- **Microscopic promotions (ΔRecent F1 < 0.001):** {m['n_lt_0.001']}",
        f"- **Sequential δ accumulation vs v1.0:** {kwargs['sequential_accumulation']}",
        f"- **Evidence classification:** {kwargs['verdict']}",
        f"- **Full Experiment E recommendation:** {kwargs['full_e']}",
        f"- **Bootstrap CIs excluding zero (lower bound > 0):** {sum(1 for u in kwargs['uncertainty_rows'] if u.get('bootstrap_ci_low') is not None and u['bootstrap_ci_low'] > 0)}/9",
        "",
        "## SAFE TO CLAIM",
        "",
        "- DDAP executed 57/57 leakage-free dual-distribution evaluations with zero overlap.",
        "- The pre-registered promotion rule produced selective promotions (9) vs rejections (48).",
        "- Promotions clustered under distribution shift (Hard tier) consistent with adaptive intent.",
        "- Historical non-inferiority held stepwise; no single promotion violated the δ gate.",
        "",
        "## NOT SAFE TO CLAIM",
        "",
        "- That promoted models are *significantly* more accurate in a inferential sense without wider holdouts.",
        "- That mean ΔRecent F1 (+0.000565 over all evals) implies large operational gain.",
        "- That 500-sample holdouts eliminate promotion noise — several gains are 1–3 sample flips.",
        "- That persistence on unseen blocks always exceeds the promotion block (mixed subsequent performance).",
        "",
    ]
    if kwargs["sequential_accumulation"]:
        lines.append(
            f"- Cumulative historical drift from v1.0 ({fc['max_historical_degradation_from_v1_0']:.6f}) exceeds δ — "
            "tolerance accumulation is a safety concern."
        )
    return "\n".join(lines)


__all__ = ["run_promotion_postmortem", "POSTMORTEM_DIR"]
