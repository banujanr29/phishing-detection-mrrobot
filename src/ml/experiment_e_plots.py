"""Figure generation for Experiment E-dev (DDAP) artefacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_experiment_e_dev_figures(
    *,
    comparison_df: pd.DataFrame,
    figures_dir: Path,
) -> None:
    """Write dissertation figures under ``figures_dir``."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    if comparison_df.empty:
        return

    df = comparison_df.sort_values("train_end_global_index").reset_index(drop=True)
    x = df["train_end_global_index"]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x, df["deployed_recent_f1"], "o--", label="Deployed recent F1", color="#1565C0")
    ax.plot(x, df["candidate_recent_f1"], "o-", label="Candidate recent F1", color="#2E7D32")
    ax.set_title("Recent Holdout F1: Deployed vs Candidate", fontweight="bold")
    ax.set_xlabel("Train-end global stream index")
    ax.set_ylabel("F1")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "recent_holdout_f1.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    if "delta_recent_f1" in df.columns:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.axhline(0, color="black", linewidth=1)
        ax.plot(x, df["delta_recent_f1"], "o-", color="#6A1B9A")
        ax.set_title("ΔRecent F1 (Candidate − Deployed)", fontweight="bold")
        ax.set_xlabel("Train-end global stream index")
        ax.set_ylabel("ΔF1")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "delta_recent_f1.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x, df["deployed_historical_f1"], "o--", label="Deployed historical F1", color="#1565C0")
    ax.plot(x, df["candidate_historical_f1"], "o-", label="Candidate historical F1", color="#EF6C00")
    ax.set_title("Historical Validation F1: Deployed vs Candidate", fontweight="bold")
    ax.set_xlabel("Train-end global stream index")
    ax.set_ylabel("F1")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "historical_f1.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    if "delta_historical_f1" in df.columns:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.axhline(0, color="black", linewidth=1)
        ax.plot(x, df["delta_historical_f1"], "o-", color="#C62828")
        ax.set_title("ΔHistorical F1 (Candidate − Deployed)", fontweight="bold")
        ax.set_xlabel("Train-end global stream index")
        ax.set_ylabel("ΔF1")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "delta_historical_f1.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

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
        fig.savefig(figures_dir / "plasticity_vs_stability.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    if "delta_recent_fp" in df.columns and "delta_recent_fn" in df.columns:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(x, df["delta_recent_fp"], "o-", label="ΔFP", color="#C62828")
        ax.plot(x, df["delta_recent_fn"], "o-", label="ΔFN", color="#1565C0")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title("Recent Holdout FP/FN Changes (Candidate − Deployed)", fontweight="bold")
        ax.set_xlabel("Train-end global stream index")
        ax.set_ylabel("Count change")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "recent_fp_fn_changes.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    if "delta_historical_fp" in df.columns and "delta_historical_fn" in df.columns:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(x, df["delta_historical_fp"], "o-", label="ΔFP", color="#C62828")
        ax.plot(x, df["delta_historical_fn"], "o-", label="ΔFN", color="#1565C0")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title("Historical Validation FP/FN Changes (Candidate − Deployed)", fontweight="bold")
        ax.set_xlabel("Train-end global stream index")
        ax.set_ylabel("Count change")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "historical_fp_fn_changes.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.5))
    x = df["train_end_global_index"].astype(float)
    promo = df["promoted"].astype(int)
    ax.bar(x, promo, width=max(400, x.diff().median() * 0.8 if len(x) > 1 else 400),
           color=np.where(promo, "#2E7D32", "#BDBDBD"))
    ax.set_title("DDAP Promotion Decisions Over Time", fontweight="bold")
    ax.set_xlabel("Train-end global stream index")
    ax.set_ylabel("Promoted (1/0)")
    ax.set_ylim(-0.1, 1.1)
    fig.tight_layout()
    fig.savefig(figures_dir / "promotion_timeline.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


__all__ = ["generate_experiment_e_dev_figures"]
