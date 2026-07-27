"""Figure generation for Experiment F (external DDAP validation)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_experiment_f_figures(
    *,
    comparison_df: pd.DataFrame,
    stream_df: pd.DataFrame,
    cycles_df: pd.DataFrame,
    persistence_df: pd.DataFrame,
    fe_analysis_df: pd.DataFrame,
    model_timeline_df: pd.DataFrame,
    figures_dir: Path,
    holdout_size: int = 500,
) -> list[str]:
    """Write dissertation figures; returns list of saved filenames."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Prevalence over chronological blocks
    if not stream_df.empty:
        block = (stream_df.index // holdout_size).astype(int)
        prev = (
            stream_df.assign(block=block)
            .groupby("block")["label"]
            .agg(["mean", "count"])
            .reset_index()
        )
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(prev["block"], prev["mean"] * 100, "o-", color="#1565C0")
        ax.set_title("DeepURLBench Phishing Prevalence by Chronological Block", fontweight="bold")
        ax.set_xlabel(f"Block index (size={holdout_size})")
        ax.set_ylabel("Prevalence (%)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        name = "prevalence_over_blocks.png"
        fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

    # 2. Drift events over time
    if not cycles_df.empty and "global_stream_row" in cycles_df.columns:
        fig, ax = plt.subplots(figsize=(10, 4))
        drift = cycles_df[cycles_df["drift_detected"] == True]  # noqa: E712
        ax.scatter(
            cycles_df["global_stream_row"],
            cycles_df["drift_detected"].astype(int),
            s=20,
            alpha=0.4,
            label="All cycles",
            color="#90A4AE",
        )
        if not drift.empty:
            ax.scatter(
                drift["global_stream_row"],
                [1] * len(drift),
                s=60,
                marker="x",
                color="#C62828",
                label="Drift detected",
            )
        ax.set_title("Drift Events Over External Stream", fontweight="bold")
        ax.set_xlabel("Global stream index")
        ax.set_ylabel("Drift detected")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        name = "drift_events.png"
        fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

    if comparison_df.empty:
        return saved

    df = comparison_df.sort_values("train_end_global_index").reset_index(drop=True)
    x = df["train_end_global_index"]

    # 3. Delta recent F1
    if "delta_recent_f1" in df.columns:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.axhline(0, color="black", linewidth=1)
        colors = np.where(df["promoted"].astype(bool), "#2E7D32", "#757575")
        ax.scatter(x, df["delta_recent_f1"], c=colors, s=50, alpha=0.85)
        ax.set_title("ΔRecent F1 Across DDAP Evaluations", fontweight="bold")
        ax.set_xlabel("Train-end global stream index")
        ax.set_ylabel("ΔF1")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        name = "delta_recent_f1.png"
        fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

    # 4. Recent candidate vs deployed F1
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x, df["deployed_recent_f1"], "o--", label="Deployed", color="#1565C0")
    ax.plot(x, df["candidate_recent_f1"], "o-", label="Candidate", color="#2E7D32")
    ax.set_title("Recent Holdout F1: Deployed vs Candidate", fontweight="bold")
    ax.set_xlabel("Train-end global stream index")
    ax.set_ylabel("F1")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    name = "recent_holdout_f1.png"
    fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(name)

    # 5. Historical candidate vs deployed F1
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x, df["deployed_historical_f1"], "o--", label="Deployed", color="#1565C0")
    ax.plot(x, df["candidate_historical_f1"], "o-", label="Candidate", color="#EF6C00")
    ax.set_title("Historical Validation F1: Deployed vs Candidate", fontweight="bold")
    ax.set_xlabel("Train-end global stream index")
    ax.set_ylabel("F1")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    name = "historical_f1.png"
    fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(name)

    # 6. Plasticity vs stability scatter
    if "delta_historical_f1" in df.columns and "delta_recent_f1" in df.columns:
        fig, ax = plt.subplots(figsize=(7, 6))
        colors = np.where(df["promoted"].astype(bool), "#2E7D32", "#757575")
        ax.scatter(df["delta_historical_f1"], df["delta_recent_f1"], c=colors, s=60, alpha=0.85)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title("Plasticity vs Stability", fontweight="bold")
        ax.set_xlabel("ΔHistorical F1")
        ax.set_ylabel("ΔRecent F1")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        name = "plasticity_vs_stability.png"
        fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

    # 7. Promotion timeline
    if not model_timeline_df.empty:
        promo_rows = model_timeline_df[model_timeline_df["stream_index"].notna()]
        if not promo_rows.empty:
            fig, ax = plt.subplots(figsize=(10, 4))
            for _, row in promo_rows.iterrows():
                ax.axvline(float(row["stream_index"]), color="#2E7D32", alpha=0.6, linewidth=1.5)
            ax.set_title("Promotion Timeline / Model Version Path", fontweight="bold")
            ax.set_xlabel("Stream index at promotion")
            ax.set_ylabel("Promotion event")
            fig.tight_layout()
            name = "promotion_timeline.png"
            fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
            plt.close(fig)
            saved.append(name)

    # 8. Historical F1 across deployed versions
    if not model_timeline_df.empty and "historical_f1" in model_timeline_df.columns:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(model_timeline_df["version"], model_timeline_df["historical_f1"], "o-", color="#1565C0")
        ax.set_title("Historical F1 Across Deployed Versions", fontweight="bold")
        ax.set_xlabel("Model version")
        ax.set_ylabel("Historical validation F1")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        name = "historical_f1_versions.png"
        fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

    # 9. Delta FP/FN for promotions
    promoted = df[df["promoted"] == True]  # noqa: E712
    if not promoted.empty and "delta_recent_fp" in promoted.columns:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        idx = range(len(promoted))
        ax.bar(idx, promoted["delta_recent_fp"], label="ΔFP", color="#C62828", alpha=0.8)
        ax.bar(idx, promoted["delta_recent_fn"], label="ΔFN", color="#1565C0", alpha=0.8)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title("Recent ΔFP / ΔFN for Promotions", fontweight="bold")
        ax.set_xlabel("Promotion index")
        ax.set_ylabel("Count change")
        ax.legend()
        fig.tight_layout()
        name = "promotion_fp_fn.png"
        fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

    # 10. Persistence
    if not persistence_df.empty and "delta_f1_promoted_vs_replaced" in persistence_df.columns:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.axhline(0, color="black", linewidth=0.8)
        ax.plot(
            persistence_df["future_holdout_start"],
            persistence_df["delta_f1_promoted_vs_replaced"],
            "o-",
            label="Promoted − Replaced",
            color="#2E7D32",
        )
        ax.set_title("Persistence: Promoted vs Replaced on Future Holdouts", fontweight="bold")
        ax.set_xlabel("Future holdout start index")
        ax.set_ylabel("ΔF1")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        name = "persistence.png"
        fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

    # 11. Seen vs unseen FE vector performance
    if not fe_analysis_df.empty and "segment" in fe_analysis_df.columns:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        segments = fe_analysis_df["segment"].unique()
        xpos = np.arange(len(segments))
        for i, model_col in enumerate(["deployed_f1", "candidate_f1"]):
            if model_col in fe_analysis_df.columns:
                vals = [fe_analysis_df.loc[fe_analysis_df["segment"] == s, model_col].iloc[0] for s in segments]
                ax.bar(xpos + i * 0.35, vals, width=0.35, label=model_col.replace("_", " "))
        ax.set_xticks(xpos + 0.175)
        ax.set_xticklabels(segments)
        ax.set_title("FE Vector Seen vs Unseen Performance", fontweight="bold")
        ax.set_ylabel("F1")
        ax.legend()
        fig.tight_layout()
        name = "fe_seen_unseen.png"
        fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

    return saved
