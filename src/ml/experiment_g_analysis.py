"""Post-run analysis for Experiment G (bounded replay memory)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from src.ml.constants import REPORTS_DIR
from src.ml.experiment_g_plots import generate_experiment_g_figures
from src.ml.nb09_experiment import _dump_json, _safe_write_csv

logger = logging.getLogger(__name__)

BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 42
LOW_F1_THRESHOLD = 0.20
VOLATILITY_GUARD = 0.02
SATURATED_WINDOW = 10_000
EXPERIMENT_G_DEV_DIR = REPORTS_DIR / "experiment_g" / "dev"


def _paired_bootstrap_mean(deltas: np.ndarray, *, n_boot: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(deltas)
    if n == 0:
        return {
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "min": np.nan,
            "max": np.nan,
            "q1": np.nan,
            "q3": np.nan,
            "bootstrap_ci_low": np.nan,
            "bootstrap_ci_high": np.nan,
            "n_evaluations": 0,
        }
    samples = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        samples[b] = deltas[idx].mean()
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {
        "mean": float(deltas.mean()),
        "median": float(np.median(deltas)),
        "std": float(deltas.std()),
        "min": float(deltas.min()),
        "max": float(deltas.max()),
        "q1": float(np.percentile(deltas, 25)),
        "q3": float(np.percentile(deltas, 75)),
        "bootstrap_ci_low": float(lo),
        "bootstrap_ci_high": float(hi),
        "n_bootstrap": n_boot,
        "random_seed": seed,
        "n_evaluations": n,
    }


def _category_metrics(holdout_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (eid, cat), grp in holdout_df.groupby(["eval_id", "memory_category"]):
        if grp.empty:
            continue
        y = grp["true_label"].astype(int).to_numpy()
        f_pred = grp["f_candidate_prediction"].astype(int).to_numpy()
        g_pred = grp["g_candidate_prediction"].astype(int).to_numpy()
        rows.append(
            {
                "eval_id": eid,
                "memory_category": cat,
                "row_count": len(grp),
                "prevalence": float(y.mean()) if len(y) else None,
                "f_candidate_f1": float(f1_score(y, f_pred, zero_division=0)),
                "g_candidate_f1": float(f1_score(y, g_pred, zero_division=0)),
                "delta_f1": float(f1_score(y, g_pred, zero_division=0) - f1_score(y, f_pred, zero_division=0)),
                "f_precision": float(precision_score(y, f_pred, zero_division=0)),
                "g_precision": float(precision_score(y, g_pred, zero_division=0)),
                "f_recall": float(recall_score(y, f_pred, zero_division=0)),
                "g_recall": float(recall_score(y, g_pred, zero_division=0)),
                "f_fp": int(((f_pred == 1) & (y == 0)).sum()),
                "f_fn": int(((f_pred == 0) & (y == 1)).sum()),
                "g_fp": int(((g_pred == 1) & (y == 0)).sum()),
                "g_fn": int(((g_pred == 0) & (y == 1)).sum()),
            }
        )
    return pd.DataFrame(rows)


def _aggregate_category_metrics(category_df: pd.DataFrame) -> pd.DataFrame:
    if category_df.empty:
        return category_df
    agg_rows: list[dict[str, Any]] = []
    for cat, grp in category_df.groupby("memory_category"):
        total_rows = int(grp["row_count"].sum())
        if total_rows == 0:
            continue
        w = grp["row_count"].astype(float)
        agg_rows.append(
            {
                "memory_category": cat,
                "total_row_count": total_rows,
                "mean_prevalence": float(np.average(grp["prevalence"].fillna(0), weights=w)),
                "weighted_f_candidate_f1": float(np.average(grp["f_candidate_f1"], weights=w)),
                "weighted_g_candidate_f1": float(np.average(grp["g_candidate_f1"], weights=w)),
                "weighted_delta_f1": float(np.average(grp["delta_f1"], weights=w)),
                "n_evaluations_with_support": len(grp),
            }
        )
    return pd.DataFrame(agg_rows)


def _c2_consistency(category_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    c2 = category_df[category_df["memory_category"] == "C2_replay_only"].copy()
    if c2.empty:
        return c2, {}
    c2["outcome"] = np.where(
        c2["delta_f1"] > 0,
        "G_gt_F",
        np.where(c2["delta_f1"] == 0, "G_eq_F", "G_lt_F"),
    )
    summary = {
        "total_c2_support_rows": int(c2["row_count"].sum()),
        "n_evaluations_with_c2": len(c2),
        "n_g_gt_f": int((c2["outcome"] == "G_gt_F").sum()),
        "n_g_eq_f": int((c2["outcome"] == "G_eq_F").sum()),
        "n_g_lt_f": int((c2["outcome"] == "G_lt_F").sum()),
        "aggregate_c2_delta_f1_weighted": float(
            np.average(c2["delta_f1"], weights=c2["row_count"].astype(float))
        ),
    }
    return c2, summary


def _volatility_metrics(f1_series: pd.Series) -> dict[str, float]:
    s = f1_series.dropna()
    if len(s) < 2:
        return {"std": float(s.std()) if len(s) else np.nan, "mean_adjacent_abs_delta": np.nan}
    adj = s.diff().abs().dropna()
    return {"std": float(s.std()), "mean_adjacent_abs_delta": float(adj.mean())}


def _block_outcomes(saturated: pd.DataFrame) -> dict[str, int]:
    if saturated.empty:
        return {"g_wins": 0, "ties": 0, "g_losses": 0}
    d = saturated["paired_delta_recent_f1"].astype(float)
    return {
        "g_wins": int((d > 0).sum()),
        "ties": int((d == 0).sum()),
        "g_losses": int((d < 0).sum()),
    }


def _coverage_phases(replay_coverage_df: pd.DataFrame) -> dict[str, Any]:
    if replay_coverage_df.empty:
        return {}
    df = replay_coverage_df.dropna(subset=["replay_old_vector_coverage"]).copy()
    if df.empty:
        return {}
    n = len(df)
    t1, t2 = n // 3, 2 * n // 3
    phases = {
        "early": df.iloc[: max(t1, 1)],
        "middle": df.iloc[t1:t2] if t2 > t1 else df.iloc[:0],
        "late": df.iloc[t2:] if t2 < n else df.iloc[:0],
    }
    out: dict[str, Any] = {}
    for name, part in phases.items():
        if part.empty:
            continue
        out[name] = {
            "mean_old_vector_coverage": float(part["replay_old_vector_coverage"].mean()),
            "mean_novel_vector_fraction": float(part["replay_novel_vector_fraction"].mean()),
            "n_evaluations": len(part),
        }
    return out


def _classify_dev_verdict(primary: dict[str, float], vol_f: dict, vol_g: dict) -> tuple[str, str]:
    mean_delta = primary.get("mean", np.nan)
    ci_low = primary.get("bootstrap_ci_low", np.nan)
    s1_f = vol_f.get("std", np.nan)
    s1_g = vol_g.get("std", np.nan)
    volatility_ok = s1_g <= s1_f + VOLATILITY_GUARD if not np.isnan(s1_f) else True
    if np.isnan(mean_delta):
        return "G-DEV INCONCLUSIVE — INVESTIGATE PROTOCOL ISSUE", "G-DEV INCONCLUSIVE — INVESTIGATE PROTOCOL ISSUE"
    if mean_delta > 0 and ci_low > 0 and volatility_ok:
        return "SUPPORT H_G", "PROCEED TO FULL G"
    if mean_delta > 0:
        return "PARTIAL SUPPORT", "DO NOT PROCEED TO FULL G"
    return "FAIL TO SUPPORT H_G", "DO NOT PROCEED TO FULL G"


def _classify_replication(dev_primary: dict[str, float], full_primary: dict[str, float]) -> str:
    full_mean = full_primary.get("mean", np.nan)
    full_lo = full_primary.get("bootstrap_ci_low", np.nan)
    dev_lo = dev_primary.get("bootstrap_ci_low", np.nan)
    dev_hi = dev_primary.get("bootstrap_ci_high", np.nan)
    if np.isnan(full_mean):
        return "NOT REPLICATED"
    if full_mean > 0 and full_lo > 0:
        return "REPLICATED"
    if full_mean > 0 and dev_lo <= full_mean <= dev_hi:
        return "PARTIALLY REPLICATED"
    if full_mean > 0:
        return "PARTIALLY REPLICATED"
    return "NOT REPLICATED"


def _classify_final_verdict(
    *,
    leakage_ok: bool,
    primary: dict[str, float],
    vol_f: dict,
    vol_g: dict,
    replication: str,
    c2_summary: dict[str, Any],
) -> str:
    if not leakage_ok:
        return "INVALID DUE TO PROTOCOL FAILURE"
    mean_delta = primary.get("mean", np.nan)
    ci_low = primary.get("bootstrap_ci_low", np.nan)
    s1_g = vol_g.get("std", np.nan)
    s1_f = vol_f.get("std", np.nan)
    volatility_ok = s1_g <= s1_f + VOLATILITY_GUARD if not np.isnan(s1_f) else True
    c2_positive = c2_summary.get("aggregate_c2_delta_f1_weighted", 0) > 0
    if mean_delta > 0 and ci_low > 0 and volatility_ok and replication == "REPLICATED" and c2_positive:
        if mean_delta >= 0.015:
            return "STRONGLY SUPPORTED"
        return "SUPPORTED"
    if mean_delta > 0 and ci_low > 0 and volatility_ok:
        return "SUPPORTED"
    if mean_delta > 0 and (ci_low <= 0 or replication == "PARTIALLY REPLICATED"):
        return "PARTIALLY SUPPORTED"
    if mean_delta <= 0:
        return "NOT SUPPORTED"
    return "PARTIALLY SUPPORTED"


def _architecture_verdict(final_verdict: str, primary: dict, comparison_df: pd.DataFrame) -> str:
    if final_verdict in {"NOT SUPPORTED", "INVALID DUE TO PROTOCOL FAILURE"}:
        return "NO — RETAIN F-STYLE RECENT WINDOW ONLY"
    if final_verdict in {"STRONGLY SUPPORTED", "SUPPORTED"}:
        if not comparison_df.empty:
            last = comparison_df.iloc[-1]
            f_hist = float(last.get("f_candidate_historical_f1", 0))
            g_hist = float(last.get("g_candidate_historical_f1", 0))
            if g_hist < f_hist - 0.005:
                return "INCONCLUSIVE"
        return "YES — RETAIN REPLAY MEMORY"
    return "INCONCLUSIVE"


def run_experiment_g_analysis(
    *,
    report_dir: Path,
    comparison_df: pd.DataFrame,
    holdout_categories_df: pd.DataFrame,
    replay_temporal_df: pd.DataFrame,
    replay_coverage_df: pd.DataFrame,
    replay_redundancy_df: pd.DataFrame | None = None,
    runtime_df: pd.DataFrame | None = None,
    protocol: Any,
    val_df: pd.DataFrame,
    elapsed_seconds: float,
    stage: str = "dev",
) -> dict[str, Any]:
    report_dir = Path(report_dir)
    figures_dir = report_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    valid_df = comparison_df[comparison_df["valid"] == True] if not comparison_df.empty else comparison_df  # noqa: E712
    saturated = valid_df[valid_df["eligible_adaptive_count"].fillna(0) >= SATURATED_WINDOW] if not valid_df.empty else valid_df
    leakage_ok = bool((comparison_df["overlap_count"].max() == 0) if not comparison_df.empty and "overlap_count" in comparison_df.columns else True)

    deltas = saturated["paired_delta_recent_f1"].astype(float).to_numpy() if not saturated.empty else np.array([])
    primary = _paired_bootstrap_mean(deltas)
    _dump_json(report_dir / "bootstrap_results.json", primary)

    vol_f = _volatility_metrics(valid_df["f_candidate_recent_f1"]) if not valid_df.empty else {"std": np.nan, "mean_adjacent_abs_delta": np.nan}
    vol_g = _volatility_metrics(valid_df["g_candidate_recent_f1"]) if not valid_df.empty else {"std": np.nan, "mean_adjacent_abs_delta": np.nan}
    low_f_blocks_f = int((valid_df["f_candidate_recent_f1"] < LOW_F1_THRESHOLD).sum()) if not valid_df.empty else 0
    low_f_blocks_g = int((valid_df["g_candidate_recent_f1"] < LOW_F1_THRESHOLD).sum()) if not valid_df.empty else 0
    block_outcomes = _block_outcomes(saturated)

    category_df = _category_metrics(holdout_categories_df) if not holdout_categories_df.empty else pd.DataFrame()
    category_agg = _aggregate_category_metrics(category_df)
    _safe_write_csv(category_df, report_dir / "category_metrics.csv")

    c2_df, c2_summary = _c2_consistency(category_df) if not category_df.empty else (pd.DataFrame(), {})
    if not c2_df.empty:
        _safe_write_csv(c2_df, report_dir / "c2_consistency_analysis.csv")

    v10_f1 = float(valid_df.iloc[0]["deployed_historical_f1"]) if not valid_df.empty else None
    hist_rows: list[dict[str, Any]] = []
    for _, row in valid_df.iterrows():
        hist_rows.append(
            {
                "eval_id": row["eval_id"],
                "train_end_global_index": row["train_end_global_index"],
                "deployed_historical_f1": row.get("deployed_historical_f1"),
                "f_candidate_historical_f1": row.get("f_candidate_historical_f1"),
                "g_candidate_historical_f1": row.get("g_candidate_historical_f1"),
                "deployed_vs_v10_delta": float(row["deployed_historical_f1"] - v10_f1) if v10_f1 is not None else None,
                "f_candidate_vs_v10_delta": float(row["f_candidate_historical_f1"] - v10_f1) if v10_f1 is not None else None,
                "g_candidate_vs_v10_delta": float(row["g_candidate_historical_f1"] - v10_f1) if v10_f1 is not None else None,
            }
        )
    historical_df = pd.DataFrame(hist_rows)
    _safe_write_csv(historical_df, report_dir / "historical_metrics.csv")

    coverage_phases = _coverage_phases(replay_coverage_df)

    if stage == "dev":
        verdict, full_g_decision = _classify_dev_verdict(primary, vol_f, vol_g)
        replication = None
        final_verdict = verdict
        arch_verdict = None
    else:
        dev_analysis_path = EXPERIMENT_G_DEV_DIR / "analysis_summary.json"
        dev_primary = {}
        dev_a: dict[str, Any] = {}
        if dev_analysis_path.exists():
            dev_a = json.loads(dev_analysis_path.read_text(encoding="utf-8"))
            dev_primary = dev_a.get("primary_endpoint", {})
        replication = _classify_replication(dev_primary, primary)
        dev_matched = EXPERIMENT_G_DEV_DIR / "matched_f_vs_g.csv"
        dev_sat_mean_f = dev_sat_mean_g = None
        if dev_matched.exists():
            dev_m = pd.read_csv(dev_matched)
            dev_sat = dev_m[dev_m["eligible_adaptive_count"].fillna(0) >= SATURATED_WINDOW]
            if not dev_sat.empty:
                dev_sat_mean_f = float(dev_sat["f_candidate_recent_f1"].mean())
                dev_sat_mean_g = float(dev_sat["g_candidate_recent_f1"].mean())
        dev_full_rows = [
            {"metric": "mean_paired_delta_recent_f1", "g_dev": dev_primary.get("mean"), "full_g": primary.get("mean")},
            {"metric": "bootstrap_ci_low", "g_dev": dev_primary.get("bootstrap_ci_low"), "full_g": primary.get("bootstrap_ci_low")},
            {"metric": "bootstrap_ci_high", "g_dev": dev_primary.get("bootstrap_ci_high"), "full_g": primary.get("bootstrap_ci_high")},
            {"metric": "f_recent_f1_mean_saturated", "g_dev": dev_sat_mean_f, "full_g": float(saturated["f_candidate_recent_f1"].mean()) if not saturated.empty else None},
            {"metric": "g_recent_f1_mean_saturated", "g_dev": dev_sat_mean_g, "full_g": float(saturated["g_candidate_recent_f1"].mean()) if not saturated.empty else None},
            {"metric": "f_volatility_std", "g_dev": dev_a.get("volatility", {}).get("f_candidate", {}).get("std"), "full_g": vol_f.get("std")},
            {"metric": "g_volatility_std", "g_dev": dev_a.get("volatility", {}).get("g_candidate", {}).get("std"), "full_g": vol_g.get("std")},
            {"metric": "f_low_f1_blocks", "g_dev": dev_a.get("low_f1_blocks", {}).get("f_candidate"), "full_g": low_f_blocks_f},
            {"metric": "g_low_f1_blocks", "g_dev": dev_a.get("low_f1_blocks", {}).get("g_candidate"), "full_g": low_f_blocks_g},
            {"metric": "replication_classification", "g_dev": "SUPPORT H_G", "full_g": None},
        ]
        dev_full_rows[-1]["full_g"] = replication
        _safe_write_csv(pd.DataFrame(dev_full_rows), report_dir / "dev_vs_full_comparison.csv")
        final_verdict = _classify_final_verdict(
            leakage_ok=leakage_ok,
            primary=primary,
            vol_f=vol_f,
            vol_g=vol_g,
            replication=replication,
            c2_summary=c2_summary,
        )
        arch_verdict = _architecture_verdict(final_verdict, primary, valid_df)
        verdict = final_verdict
        full_g_decision = None

    figure_names = generate_experiment_g_figures(
        comparison_df=valid_df,
        saturated_df=saturated,
        replay_temporal_df=replay_temporal_df,
        replay_coverage_df=replay_coverage_df,
        category_agg_df=category_agg,
        runtime_df=runtime_df,
        figures_dir=figures_dir,
    )

    recent_summary = {
        "f_mean": float(valid_df["f_candidate_recent_f1"].mean()) if not valid_df.empty else None,
        "g_mean": float(valid_df["g_candidate_recent_f1"].mean()) if not valid_df.empty else None,
        "f_median": float(valid_df["f_candidate_recent_f1"].median()) if not valid_df.empty else None,
        "g_median": float(valid_df["g_candidate_recent_f1"].median()) if not valid_df.empty else None,
        "f_std": vol_f.get("std"),
        "g_std": vol_g.get("std"),
    }

    analysis: dict[str, Any] = {
        "stage": stage,
        "primary_endpoint": primary,
        "recent_summary": recent_summary,
        "volatility": {"f_candidate": vol_f, "g_candidate": vol_g, "non_inferior": vol_g.get("std", np.nan) <= vol_f.get("std", np.nan) + VOLATILITY_GUARD if not np.isnan(vol_f.get("std", np.nan)) else None},
        "low_f1_blocks": {"f_candidate": low_f_blocks_f, "g_candidate": low_f_blocks_g, "threshold": LOW_F1_THRESHOLD},
        "block_outcomes": block_outcomes,
        "n_valid_evaluations": int(len(valid_df)),
        "n_saturated_evaluations": int(len(saturated)),
        "verdict_classification": verdict,
        "full_g_decision": full_g_decision,
        "replay_hypothesis_verdict": final_verdict if stage == "full" else verdict,
        "architecture_verdict": arch_verdict,
        "dev_full_replication": replication,
        "coverage_phases": coverage_phases,
        "c2_summary": c2_summary,
        "category_aggregate": category_agg.to_dict(orient="records") if not category_agg.empty else [],
        "figures": figure_names,
        "elapsed_seconds": elapsed_seconds,
        "leakage_ok": leakage_ok,
    }
    if not historical_df.empty and v10_f1 is not None:
        analysis["historical_drift"] = {
            "v10_baseline": v10_f1,
            "final_deployed_f1": float(valid_df.iloc[-1]["deployed_historical_f1"]),
            "final_f_candidate_hist_f1": float(valid_df.iloc[-1]["f_candidate_historical_f1"]),
            "final_g_candidate_hist_f1": float(valid_df.iloc[-1]["g_candidate_historical_f1"]),
            "max_deployed_degradation_vs_v10": float((valid_df["deployed_historical_f1"] - v10_f1).min()),
        }
    _dump_json(report_dir / "analysis_summary.json", analysis)
    _dump_json(report_dir / "statistical_uncertainty.json", primary)
    return analysis
