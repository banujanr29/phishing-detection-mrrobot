"""Post-run analysis for Experiment H (reduced baseline adaptation)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ml.constants import REPORTS_DIR
from src.ml.experiment_h_plots import generate_experiment_h_figures
from src.ml.nb09_experiment import _dump_json, _safe_write_csv

logger = logging.getLogger(__name__)

BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 42
SATURATED_WINDOW = 10_000
STABILITY_GUARD = 0.03
EXPERIMENT_H_DIR = REPORTS_DIR / "experiment_h"
G_FULL_MATCHED = REPORTS_DIR / "experiment_g" / "full" / "matched_f_vs_g.csv"


def paired_bootstrap_mean(
    deltas: np.ndarray,
    *,
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(deltas)
    if n == 0:
        return {
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "min": np.nan,
            "max": np.nan,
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
        "bootstrap_ci_low": float(lo),
        "bootstrap_ci_high": float(hi),
        "n_bootstrap": n_boot,
        "random_seed": seed,
        "n_evaluations": n,
    }


def classify_verdict(
    primary: dict[str, float],
    stability_pass_rate: float,
    *,
    stability_guard: float = STABILITY_GUARD,
) -> str:
    mean_d = primary.get("mean", np.nan)
    ci_lo = primary.get("bootstrap_ci_low", np.nan)
    if np.isnan(mean_d):
        return "NOT SUPPORTED"
    plasticity = mean_d > 0 and ci_lo > 0
    stability = stability_pass_rate >= 0.5
    if plasticity and stability:
        return "SUPPORTED"
    if plasticity or (mean_d > 0 and not np.isnan(mean_d)):
        return "PARTIALLY SUPPORTED"
    return "NOT SUPPORTED"


def merge_g_comparison(temporal_df: pd.DataFrame) -> pd.DataFrame:
    if not G_FULL_MATCHED.exists():
        return pd.DataFrame()
    g = pd.read_csv(G_FULL_MATCHED)
    cols = [
        "eval_id",
        "train_end_global_index",
        "g_candidate_recent_f1",
        "g_candidate_recent_precision",
        "g_candidate_recent_recall",
        "g_candidate_recent_fp",
        "g_candidate_recent_fn",
        "f_candidate_recent_f1",
    ]
    g = g[[c for c in cols if c in g.columns]].copy()
    h_cols = [
        "eval_id",
        "h_adaptive_recent_f1",
        "h_baseline_recent_f1",
        "paired_delta_recent_f1",
        "h_adaptive_recent_precision",
        "h_adaptive_recent_recall",
        "h_adaptive_recent_fp",
        "h_adaptive_recent_fn",
    ]
    merged = temporal_df[[c for c in h_cols if c in temporal_df.columns]].merge(
        g, on="eval_id", how="inner"
    )
    if not merged.empty and "g_candidate_recent_f1" in merged.columns:
        merged["delta_h_vs_g_recent_f1"] = (
            merged["h_adaptive_recent_f1"] - merged["g_candidate_recent_f1"]
        )
    return merged


def run_experiment_h_analysis(
    *,
    report_dir: Path,
    temporal_df: pd.DataFrame,
    historical_df: pd.DataFrame,
    error_df: pd.DataFrame,
    prob_df: pd.DataFrame,
    endpoint_df: pd.DataFrame,
    baseline_vs_v1: dict[str, Any],
    manifest: dict[str, Any],
    elapsed_seconds: float,
) -> dict[str, Any]:
    report_dir.mkdir(parents=True, exist_ok=True)
    saturated = temporal_df[
        temporal_df.get("eligible_adaptive_count", 0).fillna(0) >= SATURATED_WINDOW
    ].copy()
    if saturated.empty:
        saturated = temporal_df.copy()

    deltas = saturated["paired_delta_recent_f1"].astype(float).to_numpy()
    primary = paired_bootstrap_mean(deltas)

    hist_delta = (
        saturated["h_adaptive_historical_f1"].astype(float)
        - saturated["h_baseline_historical_f1"].astype(float)
    )
    stability_pass = (hist_delta >= -STABILITY_GUARD).astype(float)
    stability_pass_rate = float(stability_pass.mean()) if len(stability_pass) else 0.0

    verdict = classify_verdict(primary, stability_pass_rate)
    g_cmp = merge_g_comparison(saturated)
    if not g_cmp.empty:
        _safe_write_csv(g_cmp, report_dir / "g_vs_h_comparison.csv")

    bootstrap_payload = {
        "primary_delta_recent_h_adaptive_minus_baseline": primary,
        "stability_guard": STABILITY_GUARD,
        "stability_pass_rate": stability_pass_rate,
        "n_saturated_evaluations": int(len(saturated)),
    }
    _dump_json(report_dir / "bootstrap_results.json", bootstrap_payload)

    summary = {
        "verdict": verdict,
        "primary_endpoint": primary,
        "stability_guard": STABILITY_GUARD,
        "stability_pass_rate": stability_pass_rate,
        "mean_h_baseline_recent_f1": float(saturated["h_baseline_recent_f1"].mean()),
        "mean_h_adaptive_recent_f1": float(saturated["h_adaptive_recent_f1"].mean()),
        "mean_h_baseline_historical_f1": float(saturated["h_baseline_historical_f1"].mean()),
        "mean_h_adaptive_historical_f1": float(saturated["h_adaptive_historical_f1"].mean()),
        "baseline_vs_v1": baseline_vs_v1,
        "reduced_baseline_manifest": {
            "total_rows": manifest.get("total_rows"),
            "benign_vector_coverage": manifest.get("benign_vector_coverage"),
            "phishing_prevalence": manifest.get("phishing_prevalence"),
        },
        "elapsed_seconds": elapsed_seconds,
        "n_evaluations": int(len(temporal_df)),
        "n_saturated": int(len(saturated)),
    }
    if not g_cmp.empty:
        summary["mean_h_vs_g_recent_delta"] = float(g_cmp["delta_h_vs_g_recent_f1"].mean())
        summary["n_matched_g_evaluations"] = int(len(g_cmp))

    _dump_json(report_dir / "experiment_summary.json", summary)

    md_lines = [
        "# Experiment H Summary",
        "",
        f"**Verdict:** {verdict}",
        "",
        "## Primary endpoint (H-Adaptive − H-Baseline recent F1)",
        "",
        f"- Mean ΔRecent: **{primary['mean']:.4f}**",
        f"- 95% CI: [{primary['bootstrap_ci_low']:.4f}, {primary['bootstrap_ci_high']:.4f}]",
        f"- Saturated evaluations: {len(saturated)}",
        "",
        "## Stability guard (historical F1 ≥ baseline − 0.03)",
        "",
        f"- Pass rate: {stability_pass_rate:.1%}",
        "",
        "## Class-imbalance confound",
        "",
        "O_reduced changes both corpus size and phishing prevalence (6.13% → ~26%).",
        "Effects cannot be attributed solely to adaptive-sample dilution.",
        "",
    ]
    (report_dir / "experiment_summary.md").write_text("\n".join(md_lines), encoding="utf-8")

    generate_experiment_h_figures(
        report_dir=report_dir,
        temporal_df=temporal_df,
        saturated_df=saturated,
        error_df=error_df,
        prob_df=prob_df,
        endpoint_df=endpoint_df,
        manifest=manifest,
        baseline_vs_v1=baseline_vs_v1,
        g_cmp_df=g_cmp,
        primary=primary,
    )
    summary["figures_dir"] = str(report_dir / "figures")
    return summary
