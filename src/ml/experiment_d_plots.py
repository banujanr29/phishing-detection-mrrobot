"""Figure generation for Experiment D-dev artefacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_experiment_d_dev_figures(
    *,
    rwr_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    cycles_df: pd.DataFrame,
    matched_a: pd.DataFrame,
    regime_df: pd.DataFrame,
    figures_dir: Path,
) -> None:
    """Write dissertation figures under ``figures_dir``."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if not rwr_df.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        x = rwr_df["global_stream_row"]
        ax.stackplot(
            x,
            rwr_df["rwr_easy_rows"],
            rwr_df["rwr_medium_rows"],
            rwr_df["rwr_hard_rows"],
            labels=["Easy", "Medium", "Hard"],
            colors=["#90CAF9", "#FFB74D", "#E57373"],
            alpha=0.85,
        )
        ax.set_title(
            "RWR Training Window Composition (row counts)",
            fontweight="bold",
        )
        ax.set_xlabel("Global stream row at retrain")
        ax.set_ylabel("Rows in RWR window")
        ax.legend(loc="upper left")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "rwr_window_counts.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(x, rwr_df["rwr_easy_pct"] * 100, label="Easy %", color="#1565C0")
        ax.plot(x, rwr_df["rwr_medium_pct"] * 100, label="Medium %", color="#EF6C00")
        ax.plot(x, rwr_df["rwr_hard_pct"] * 100, label="Hard %", color="#C62828")
        ax.set_title(
            "RWR Window Tier Composition (%)",
            fontweight="bold",
        )
        ax.set_xlabel("Global stream row at retrain")
        ax.set_ylabel("Percentage of RWR window")
        ax.set_ylim(0, 100)
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "rwr_window_pct.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(
            x,
            rwr_df["hard_pct_of_combined"] * 100,
            marker="o",
            color="#C62828",
            label="Hard % of combined corpus",
        )
        ax.set_title(
            "Hard Rows as Share of Combined Training Corpus",
            fontweight="bold",
        )
        ax.set_xlabel("Global stream row at retrain")
        ax.set_ylabel("Hard % of original + RWR")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(
            figures_dir / "hard_pct_combined_corpus.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.close(fig)

    if not cand_df.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(
            cand_df["global_stream_row"],
            cand_df["candidate_f1"],
            marker="o",
            label="Candidate validation F1",
            color="#2E7D32",
        )
        ax.axhline(
            cand_df["deployed_f1"].iloc[0],
            color="#1565C0",
            linestyle="--",
            label="Deployed F1 (reference)",
        )
        ax.set_title("Candidate Validation F1 Across Retrains", fontweight="bold")
        ax.set_xlabel("Global stream row at retrain")
        ax.set_ylabel("F1")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "candidate_f1_timeline.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.axhline(0, color="black", linewidth=1)
        ax.plot(
            cand_df["global_stream_row"],
            cand_df["rejection_margin"],
            marker="o",
            color="#6A1B9A",
        )
        ax.set_title("Rejection Margin (Candidate − Deployed F1)", fontweight="bold")
        ax.set_xlabel("Global stream row at retrain")
        ax.set_ylabel("ΔF1")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "rejection_margin.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    if not matched_a.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        colors = np.where(
            matched_a["d_minus_a_candidate_f1"] >= 0,
            "#2E7D32",
            "#C62828",
        )
        ax.bar(
            matched_a["global_stream_row"].astype(str),
            matched_a["d_minus_a_candidate_f1"],
            color=colors,
        )
        ax.axhline(0, color="black", linewidth=1)
        ax.set_title(
            "Experiment D − A Candidate F1 (paired retrains)",
            fontweight="bold",
        )
        ax.set_xlabel("Global stream row")
        ax.set_ylabel("ΔF1 (D − A)")
        plt.xticks(rotation=45, ha="right")
        fig.tight_layout()
        fig.savefig(figures_dir / "paired_d_minus_a.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    if not regime_df.empty and "delta_f1" in regime_df.columns:
        hard = regime_df.loc[regime_df["tier"] == "hard"]
        if not hard.empty:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.axhline(0, color="black", linewidth=1)
            ax.plot(
                hard["global_stream_row"],
                hard["delta_f1"],
                marker="o",
                color="#AD1457",
            )
            ax.set_title(
                "Hard Regime ΔF1 (Candidate − Deployed, diagnostic)",
                fontweight="bold",
            )
            ax.set_xlabel("Global stream row at retrain")
            ax.set_ylabel("Regime ΔF1")
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(
                figures_dir / "hard_regime_delta_f1.png",
                dpi=160,
                bbox_inches="tight",
            )
            plt.close(fig)

    if not cycles_df.empty and "tier" in cycles_df.columns:
        fig, ax = plt.subplots(figsize=(7, 4))
        tiers = ["easy", "medium", "hard"]
        retrain_counts = [
            int(
                cycles_df.loc[
                    (cycles_df["tier"] == t)
                    & (cycles_df["retraining_triggered"].astype(bool))
                ].shape[0]
            )
            for t in tiers
        ]
        ax.bar([t.title() for t in tiers], retrain_counts, color=["#90CAF9", "#FFB74D", "#E57373"])
        ax.set_title("Retraining Events by Tier", fontweight="bold")
        ax.set_ylabel("Retrains")
        fig.tight_layout()
        fig.savefig(figures_dir / "retrains_by_tier.png", dpi=160, bbox_inches="tight")
        plt.close(fig)


__all__ = ["generate_experiment_d_dev_figures"]
