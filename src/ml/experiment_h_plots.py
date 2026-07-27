"""Figures for Experiment H."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 13,
        "figure.dpi": 160,
        "savefig.dpi": 180,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.4,
    }
)

TEAL = "#2F4F4F"
ACCENT = "#1565C0"
OK = "#2E7D32"
WARN = "#C62828"


def generate_experiment_h_figures(
    *,
    report_dir: Path,
    temporal_df: pd.DataFrame,
    saturated_df: pd.DataFrame,
    error_df: pd.DataFrame,
    prob_df: pd.DataFrame,
    endpoint_df: pd.DataFrame,
    manifest: dict[str, Any],
    baseline_vs_v1: dict[str, Any],
    g_cmp_df: pd.DataFrame,
    primary: dict[str, float],
) -> list[str]:
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def save(name: str) -> None:
        path = fig_dir / name
        plt.savefig(path)
        plt.close()
        written.append(str(path))

    full = manifest.get("full_corpus_audit", {})
    red = manifest.get("reduced_corpus_audit", {})

    # 1. Baseline composition
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = ["Full O", "O_reduced"]
    benign = [full.get("benign_rows", 0), red.get("benign_rows", 0)]
    phish = [full.get("phishing_rows", 0), red.get("phishing_rows", 0)]
    x = np.arange(2)
    ax.bar(x, benign, label="Benign", color=ACCENT)
    ax.bar(x, phish, bottom=benign, label="Phishing", color=WARN)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Rows")
    ax.set_title("Original vs reduced baseline composition")
    ax.legend()
    for i, (b, p) in enumerate(zip(benign, phish)):
        ax.text(i, b + p + 5000, f"{b+p:,}", ha="center", fontweight="bold")
    save("h01_baseline_composition.png")

    # 2. FE redundancy
    fig, ax = plt.subplots(figsize=(9, 5))
    cats = ["Full benign\nvectors", "Reduced benign\nvectors", "Full total\nvectors", "Reduced total\nvectors"]
    vals = [
        full.get("benign_unique_vectors", 0),
        red.get("benign_unique_vectors", 0),
        full.get("unique_fe_vectors", 0),
        red.get("unique_fe_vectors", 0),
    ]
    ax.bar(cats, vals, color=[ACCENT, OK, TEAL, OK])
    ax.set_ylabel("Unique FE-v2 vectors")
    ax.set_title("FE-v2 vector retention (100% coverage at 200k)")
    save("h02_fe_vector_retention.png")

    # 3. Adaptive representation
    fig, ax = plt.subplots(figsize=(8, 5))
    reps = [1.73, 6.98]
    ax.bar(["G (O_full)", "H (O_reduced)"], reps, color=[TEAL, OK])
    ax.set_ylabel("(R + M) / total training corpus (%)")
    ax.set_title("Adaptive training-corpus representation at saturation")
    for i, v in enumerate(reps):
        ax.text(i, v + 0.2, f"{v:.2f}%", ha="center", fontweight="bold")
    save("h03_adaptive_representation.png")

    if not temporal_df.empty:
        sat = saturated_df if not saturated_df.empty else temporal_df
        t = sat.sort_values("train_end_global_index")

        # 4. Recent F1 through time
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(t["train_end_global_index"], t["h_baseline_recent_f1"], label="H-Baseline", alpha=0.9)
        ax.plot(t["train_end_global_index"], t["h_adaptive_recent_f1"], label="H-Adaptive", alpha=0.9)
        ax.set_xlabel("Train-end global index")
        ax.set_ylabel("Recent holdout F1")
        ax.set_title("H-Baseline vs H-Adaptive recent F1 through time")
        ax.legend()
        ax.grid(alpha=0.3)
        save("h04_recent_f1_over_time.png")

        # 5. Paired delta
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(t["train_end_global_index"], t["paired_delta_recent_f1"], color=ACCENT)
        ax.axhline(0, color="black", lw=0.8, linestyle="--")
        ax.set_xlabel("Train-end global index")
        ax.set_ylabel("ΔRecent F1 (H-Adaptive − H-Baseline)")
        ax.set_title("Paired ΔRecent F1 through time")
        ax.grid(alpha=0.3)
        save("h05_paired_delta_recent_f1.png")

        # 6. Precision/recall
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        axes[0].plot(t["train_end_global_index"], t["h_baseline_recent_precision"], label="Baseline")
        axes[0].plot(t["train_end_global_index"], t["h_adaptive_recent_precision"], label="Adaptive")
        axes[0].set_title("Recent precision")
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        axes[1].plot(t["train_end_global_index"], t["h_baseline_recent_recall"], label="Baseline")
        axes[1].plot(t["train_end_global_index"], t["h_adaptive_recent_recall"], label="Adaptive")
        axes[1].set_title("Recent recall")
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        save("h06_precision_recall_over_time.png")

        # 10. Historical stability
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(t["train_end_global_index"], t["h_baseline_historical_f1"], label="H-Baseline")
        ax.plot(t["train_end_global_index"], t["h_adaptive_historical_f1"], label="H-Adaptive")
        if baseline_vs_v1.get("v1_0_historical_f1") is not None:
            ax.axhline(baseline_vs_v1["v1_0_historical_f1"], color="gray", linestyle=":", label="v1.0")
        ax.set_xlabel("Train-end global index")
        ax.set_ylabel("Historical validation F1")
        ax.set_title("Historical stability comparison")
        ax.legend()
        ax.grid(alpha=0.3)
        save("h10_historical_stability.png")

    if not error_df.empty:
        # 7. FP/FN decomposition (mean over saturated evals)
        agg = error_df.groupby("model")[["tp", "tn", "fp", "fn"]].mean()
        if len(agg) >= 2:
            fig, ax = plt.subplots(figsize=(9, 5))
            metrics = ["tp", "tn", "fp", "fn"]
            x = np.arange(len(metrics))
            w = 0.35
            if "H-Baseline" in agg.index and "H-Adaptive" in agg.index:
                ax.bar(x - w / 2, agg.loc["H-Baseline", metrics], w, label="H-Baseline")
                ax.bar(x + w / 2, agg.loc["H-Adaptive", metrics], w, label="H-Adaptive")
            ax.set_xticks(x)
            ax.set_xticklabels(["TP", "TN", "FP", "FN"])
            ax.set_title("Mean confusion counts on recent holdouts (saturated)")
            ax.legend()
            save("h07_fp_fn_decomposition.png")

    if "training_phishing_prevalence" in temporal_df.columns:
        fig, ax = plt.subplots(figsize=(12, 5))
        t2 = temporal_df.sort_values("train_end_global_index")
        ax.plot(t2["train_end_global_index"], t2["training_phishing_prevalence"] * 100)
        ax.set_ylabel("Training corpus phishing %")
        ax.set_xlabel("Train-end global index")
        ax.set_title("Training phishing prevalence through time (H-Adaptive corpus)")
        ax.grid(alpha=0.3)
        save("h08_training_phishing_prevalence.png")

    if not prob_df.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        for model, grp in prob_df.groupby("model"):
            ax.hist(grp["probability"], bins=30, alpha=0.5, label=model, density=True)
        ax.set_xlabel("P(phishing)")
        ax.set_title("Predicted probability distribution (validation)")
        ax.legend()
        save("h09_probability_shift.png")

    if not g_cmp_df.empty:
        fig, ax = plt.subplots(figsize=(12, 5))
        g = g_cmp_df.sort_values("train_end_global_index")
        ax.plot(g["train_end_global_index"], g["h_adaptive_recent_f1"], label="H-Adaptive")
        ax.plot(g["train_end_global_index"], g["g_candidate_recent_f1"], label="G counterfactual")
        ax.set_xlabel("Train-end global index")
        ax.set_ylabel("Recent holdout F1")
        ax.set_title("G vs H-Adaptive on matched December evaluations")
        ax.legend()
        ax.grid(alpha=0.3)
        save("h11_g_vs_h_temporal.png")

    if not endpoint_df.empty and "world" in endpoint_df.columns:
        fig, ax = plt.subplots(figsize=(12, 6))
        models = endpoint_df["model"].unique()
        worlds = ["historical", "recent", "mixed"]
        x = np.arange(len(worlds))
        w = 0.8 / max(len(models), 1)
        for i, m in enumerate(models):
            sub = endpoint_df[endpoint_df["model"] == m].set_index("world")
            vals = [sub.loc[wld, "f1"] if wld in sub.index else np.nan for wld in worlds]
            ax.bar(x + (i - len(models) / 2) * w + w / 2, vals, w, label=m)
        ax.set_xticks(x)
        ax.set_xticklabels(["Historical", "Recent", "Mixed"])
        ax.set_ylabel("F1")
        ax.set_title("Endpoint three-world comparison (Notebook 14 frozen sets)")
        ax.legend(fontsize=8)
        save("h12_endpoint_three_world.png")

    # 13. Bootstrap CI
    fig, ax = plt.subplots(figsize=(7, 5))
    mean = primary.get("mean", 0)
    lo = primary.get("bootstrap_ci_low", 0)
    hi = primary.get("bootstrap_ci_high", 0)
    ax.barh(["ΔRecent F1"], [mean], color=OK if mean > 0 else WARN)
    ax.errorbar([mean], ["ΔRecent F1"], xerr=[[mean - lo], [hi - mean]], fmt="none", color="black", capsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Mean paired ΔRecent F1 (H-Adaptive − H-Baseline)")
    ax.set_title(f"Bootstrap 95% CI (B=2000): [{lo:.4f}, {hi:.4f}]")
    save("h13_bootstrap_ci.png")

    return written
