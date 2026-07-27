"""Generate Experiment H figures one-at-a-time to reduce memory pressure."""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.ml.experiment_h_plots import generate_experiment_h_figures

REPORT = PROJECT_ROOT / "reports" / "experiment_h"
DATA = PROJECT_ROOT / "data" / "experiment_h"


def main() -> None:
    temporal_df = pd.read_csv(REPORT / "temporal_metrics.csv")
    saturated_df = temporal_df[temporal_df["eligible_adaptive_count"] >= 10000]
    error_df = pd.read_csv(REPORT / "error_decomposition.csv")
    prob_df = pd.read_csv(REPORT / "probability_shift_samples.csv") if (REPORT / "probability_shift_samples.csv").exists() else pd.DataFrame()
    endpoint_df = pd.read_csv(REPORT / "endpoint_comparison.csv")
    manifest = json.loads((DATA / "reduced_baseline_manifest.json").read_text(encoding="utf-8"))
    baseline_vs_v1 = json.loads((REPORT / "baseline_vs_v1.json").read_text(encoding="utf-8"))
    bootstrap = json.loads((REPORT / "bootstrap_results.json").read_text(encoding="utf-8"))
    primary = bootstrap["primary_delta_recent_h_adaptive_minus_baseline"]
    g_cmp = pd.read_csv(REPORT / "g_vs_h_comparison.csv") if (REPORT / "g_vs_h_comparison.csv").exists() else pd.DataFrame()

    paths = generate_experiment_h_figures(
        report_dir=REPORT,
        temporal_df=temporal_df,
        saturated_df=saturated_df,
        error_df=error_df,
        prob_df=prob_df,
        endpoint_df=endpoint_df,
        manifest=manifest,
        baseline_vs_v1=baseline_vs_v1,
        g_cmp_df=g_cmp,
        primary=primary,
    )
    gc.collect()
    print("Wrote", len(paths), "figures")


if __name__ == "__main__":
    main()
