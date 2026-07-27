"""Figure generation for Experiment G (replay memory)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_experiment_g_figures(
    *,
    comparison_df: pd.DataFrame,
    saturated_df: pd.DataFrame,
    replay_temporal_df: pd.DataFrame,
    replay_coverage_df: pd.DataFrame,
    category_agg_df: pd.DataFrame,
    runtime_df: pd.DataFrame | None = None,
    figures_dir: Path,
) -> list[str]:
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    if not comparison_df.empty:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        x = comparison_df["train_end_global_index"].astype(int)
        ax.plot(x, comparison_df["f_candidate_recent_f1"], label="F candidate", alpha=0.85)
        ax.plot(x, comparison_df["g_candidate_recent_f1"], label="G candidate", alpha=0.85)
        ax.set_title("Recent Holdout F1 — F vs G Candidates", fontweight="bold")
        ax.set_xlabel("Train-end global index")
        ax.set_ylabel("F1")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        name = "f_vs_g_recent_f1_over_time.png"
        fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(x, comparison_df["paired_delta_recent_f1"], color="#6A1B9A")
        ax.axhline(0, color="gray", linestyle="--", linewidth=1)
        ax.set_title("Paired ΔRecent F1 (G − F)", fontweight="bold")
        ax.set_xlabel("Train-end global index")
        ax.set_ylabel("ΔF1")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        name = "paired_delta_recent_f1_over_time.png"
        fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

        if not saturated_df.empty:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.hist(saturated_df["paired_delta_recent_f1"].astype(float), bins=20, color="#1565C0", edgecolor="white")
            ax.axvline(0, color="red", linestyle="--")
            ax.set_title("Distribution of Paired ΔRecent F1 (saturated window)", fontweight="bold")
            ax.set_xlabel("ΔF1")
            ax.set_ylabel("Count")
            fig.tight_layout()
            name = "paired_delta_recent_f1_distribution.png"
            fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
            plt.close(fig)
            saved.append(name)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.boxplot(
            [comparison_df["f_candidate_recent_f1"].astype(float), comparison_df["g_candidate_recent_f1"].astype(float)],
            tick_labels=["F", "G"],
        )
        ax.set_title("Recent F1 Volatility Comparison", fontweight="bold")
        ax.set_ylabel("F1")
        fig.tight_layout()
        name = "recent_f1_volatility_comparison.png"
        fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

        if "deployed_historical_f1" in comparison_df.columns:
            v10 = float(comparison_df.iloc[0]["deployed_historical_f1"])
            fig, ax = plt.subplots(figsize=(10, 4.5))
            ax.plot(x, comparison_df["deployed_historical_f1"] - v10, label="Deployed")
            ax.plot(x, comparison_df["f_candidate_historical_f1"] - v10, label="F candidate")
            ax.plot(x, comparison_df["g_candidate_historical_f1"] - v10, label="G candidate")
            ax.axhline(0, color="gray", linestyle="--")
            ax.set_title("Historical F1 vs v1.0", fontweight="bold")
            ax.set_xlabel("Train-end global index")
            ax.set_ylabel("ΔF1 vs v1.0")
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()
            name = "historical_f1_vs_v10_over_time.png"
            fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
            plt.close(fig)
            saved.append(name)

    if not replay_temporal_df.empty:
        pivot = replay_temporal_df.pivot_table(
            index="current_index",
            columns="source_block",
            values="replay_rows_from_block",
            aggfunc="sum",
            fill_value=0,
        )
        if not pivot.empty:
            fig, ax = plt.subplots(figsize=(11, 5))
            ax.stackplot(pivot.index, *[pivot[c] for c in pivot.columns], labels=[str(c) for c in pivot.columns], alpha=0.8)
            ax.set_title("Replay Memory Temporal Composition", fontweight="bold")
            ax.set_xlabel("Current train-end index")
            ax.set_ylabel("Replay rows from block")
            ax.legend(loc="upper left", fontsize=7, ncol=4)
            fig.tight_layout()
            name = "replay_temporal_composition_stacked.png"
            fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
            plt.close(fig)
            saved.append(name)

    if not replay_coverage_df.empty:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(
            replay_coverage_df["train_end_global_index"],
            replay_coverage_df["replay_old_vector_coverage"],
            label="old coverage",
        )
        ax.plot(
            replay_coverage_df["train_end_global_index"],
            replay_coverage_df["replay_novel_vector_fraction"],
            label="novel vs R",
        )
        ax.set_title("Replay FE-Vector Coverage Over Time", fontweight="bold")
        ax.set_xlabel("Train-end global index")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        name = "replay_fe_vector_coverage_over_time.png"
        fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

    if not category_agg_df.empty:
        cats = category_agg_df["memory_category"].astype(str).tolist()
        fig, ax = plt.subplots(figsize=(9, 4.5))
        xpos = np.arange(len(cats))
        w = 0.35
        ax.bar(xpos - w / 2, category_agg_df["weighted_f_candidate_f1"], width=w, label="F")
        ax.bar(xpos + w / 2, category_agg_df["weighted_g_candidate_f1"], width=w, label="G")
        ax.set_xticks(xpos)
        ax.set_xticklabels(cats, rotation=20, ha="right")
        ax.set_title("C1–C4 Weighted F1 Comparison", fontweight="bold")
        ax.legend()
        fig.tight_layout()
        name = "c1_c4_f1_comparison.png"
        fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.bar(cats, category_agg_df["total_row_count"], color="#455A64")
        ax.set_title("C1–C4 Support Counts", fontweight="bold")
        ax.set_xticklabels(cats, rotation=20, ha="right")
        fig.tight_layout()
        name = "c1_c4_support_counts.png"
        fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

    if not replay_coverage_df.empty and "replay_novel_vector_fraction" in replay_coverage_df.columns:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(replay_coverage_df["train_end_global_index"], replay_coverage_df["replay_novel_vector_fraction"])
        ax.set_title("Replay Novel-Vector Fraction Over Time", fontweight="bold")
        ax.set_xlabel("Train-end global index")
        ax.set_ylabel("|V_M − V_R| / |V_M|")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        name = "replay_novel_vector_fraction_over_time.png"
        fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

    if not category_agg_df.empty:
        c2c3 = category_agg_df[category_agg_df["memory_category"].isin(["C2_replay_only", "C3_old_not_replayed"])]
        if not c2c3.empty:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            cats = c2c3["memory_category"].astype(str).tolist()
            xpos = np.arange(len(cats))
            w = 0.35
            ax.bar(xpos - w / 2, c2c3["weighted_f_candidate_f1"], width=w, label="F")
            ax.bar(xpos + w / 2, c2c3["weighted_g_candidate_f1"], width=w, label="G")
            ax.set_xticks(xpos)
            ax.set_xticklabels(cats, rotation=15, ha="right")
            ax.set_title("C2 vs C3 Weighted F1", fontweight="bold")
            ax.legend()
            fig.tight_layout()
            name = "c2_vs_c3_comparison.png"
            fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
            plt.close(fig)
            saved.append(name)

    if runtime_df is not None and not runtime_df.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.boxplot(
            [runtime_df["f_train_seconds"], runtime_df["g_train_seconds"]],
            tick_labels=["F train", "G train"],
        )
        ax.set_title("Candidate Training Runtime Comparison", fontweight="bold")
        ax.set_ylabel("Seconds")
        fig.tight_layout()
        name = "training_runtime_comparison.png"
        fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

    return saved
