"""Generate clear, readable figures for Project Report v14."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report-figures" / "v14"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 15,
        "axes.labelsize": 12,
        "figure.dpi": 160,
        "savefig.dpi": 180,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.5,
    }
)

TEAL = "#2F4F4F"
LIGHT = "#E8F1F1"
GREEN = "#E8F5E9"
BLUE = "#E3F2FD"
ORANGE = "#FFF3E0"
RED = "#FFEBEE"
PURPLE = "#F3E5F5"
OK = "#2E7D32"
BAD = "#C62828"


def _box(ax, x, y, w, h, text, fc=LIGHT, ec=TEAL, fs=11, weight="normal"):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.8,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight=weight,
        color="#1a1a1a",
        wrap=True,
    )


def _arrow(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.6,
            color=TEAL,
        )
    )


def fig_timeline():
    fig, ax = plt.subplots(figsize=(14, 7.5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8.5)
    ax.axis("off")
    ax.set_title(
        "Milestone timeline since Project Report v13",
        fontweight="bold",
        fontsize=16,
        pad=14,
    )
    steps = [
        (0.3, 6.2, "PPAW\nimplementation\n+ unit tests", GREEN),
        (2.5, 6.2, "PPAW sanity\n(Easy 1 retrain)\nidentities OK", GREEN),
        (4.7, 6.2, "Hard 10k\nPPAW validation\nworse ΔF1", RED),
        (6.9, 6.2, "RCA-2\ntier dilution\n+ FE collapse", ORANGE),
        (9.1, 6.2, "Research\nCompletion\nStrategy", BLUE),
        (11.3, 6.2, "Experiment D\nRWR W=10k\n0 promotions", ORANGE),
        (1.4, 3.8, "RCA-3\nstability–\nplasticity", PURPLE),
        (4.0, 3.8, "DDAP\npre-register\nH, δ", BLUE),
        (6.6, 3.8, "Experiment E-dev\n9 promotions\nv1.0 → v1.9", GREEN),
        (9.2, 3.8, "Notebooks\n10 & 11\nexecuted", LIGHT),
    ]
    for x, y, t, fc in steps:
        _box(ax, x, y, 2.0, 1.6, t, fc=fc, fs=10, weight="bold")
    for i in range(5):
        _arrow(ax, 2.3 + 2.2 * i, 7.0, 2.5 + 2.2 * i, 7.0)
    _arrow(ax, 12.3, 6.2, 2.4, 5.4)
    _arrow(ax, 3.4, 3.8, 5.0, 3.8)
    _arrow(ax, 8.6, 3.8, 9.2, 3.8)
    ax.text(
        7.0,
        1.2,
        "Official progressive PPAW Exp C deferred — Hard postmortem + RWR priority",
        ha="center",
        fontsize=11,
        fontweight="bold",
        color=TEAL,
    )
    fig.savefig(OUT / "v14_milestone_timeline.png")
    plt.close(fig)


def fig_ppaw_sanity():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    labels = ["π̂_w vs π*", "ρ̂_w vs ρ*", "mean(w)=1"]
    target = [0.061254807, 0.15, 1.0]
    actual = [0.061254807, 0.15, 1.0]
    colors = [OK, OK, OK]
    bars = axes[0].bar(labels, actual, color=colors, edgecolor=TEAL, linewidth=1.5)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_title("PPAW identity checks (Easy sanity)", fontweight="bold")
    axes[0].set_ylabel("Value")
    for b, v, t in zip(bars, actual, target):
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            v + 0.03,
            f"{v:.6f}" if v < 1 else "1.000",
            ha="center",
            fontweight="bold",
            fontsize=10,
        )
    axes[0].grid(axis="y", alpha=0.3)

    params = ["λ*", "μ*", "max/min"]
    vals = [304.32, 0.830, 366.7]
    axes[1].barh(params, vals, color=[BLUE, ORANGE, PURPLE], edgecolor=TEAL)
    axes[1].set_xscale("log")
    axes[1].set_title("Solver diagnostics (branch: ppaw_exact)", fontweight="bold")
    for i, v in enumerate(vals):
        axes[1].text(v * 1.1, i, f"{v:.2g}", va="center", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "v14_ppaw_sanity_identities.png")
    plt.close(fig)


def fig_exp_c_hard():
    fig, ax = plt.subplots(figsize=(10, 5.5))
    names = ["Mean candidate\nF1", "Mean ΔF1 vs\ndeployed", "Paired ΔF1\n(PPAW − A)"]
    exp_a = [0.9173, -0.0066, 0.0]
    ppaw = [0.9039, -0.0201, -0.0135]
    x = np.arange(len(names))
    w = 0.35
    ax.bar(x - w / 2, exp_a, w, label="Exp A Hard 10k", color="#90CAF9", edgecolor=TEAL)
    ax.bar(x + w / 2, ppaw, w, label="PPAW Hard val", color="#E57373", edgecolor=TEAL)
    ax.axhline(0, color="#666", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_title(
        "Experiment C Hard 10k — PPAW worsens candidate quality",
        fontweight="bold",
        fontsize=14,
    )
    ax.legend(loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    for i, (a, p) in enumerate(zip(exp_a, ppaw)):
        ax.text(i - w / 2, a + 0.002, f"{a:.4f}", ha="center", fontsize=9, fontweight="bold")
        ax.text(i + w / 2, p - 0.004, f"{p:.4f}", ha="center", fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "v14_experiment_c_hard_comparison.png")
    plt.close(fig)


def fig_tier_accumulation():
    fig, ax = plt.subplots(figsize=(11, 5.5))
    retrains = ["1st Hard\nretrain", "Mid Hard\nretrain", "Last Hard\nretrain"]
    hard_pct_adaptive = [0.63, 17.8, 29.9]
    hard_pct_combined = [0.10, 3.5, 6.23]
    x = np.arange(len(retrains))
    w = 0.35
    ax.bar(
        x - w / 2,
        hard_pct_adaptive,
        w,
        label="Hard % of adaptive bag",
        color=ORANGE,
        edgecolor=TEAL,
    )
    ax.bar(
        x + w / 2,
        hard_pct_combined,
        w,
        label="Hard % of combined corpus",
        color=RED,
        edgecolor=TEAL,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(retrains)
    ax.set_ylabel("Percent (%)")
    ax.set_title(
        "Tier accumulation — Hard remains minority during Hard phase (Exp A)",
        fontweight="bold",
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, (a, c) in enumerate(zip(hard_pct_adaptive, hard_pct_combined)):
        ax.text(i - w / 2, a + 1, f"{a:.1f}%", ha="center", fontweight="bold")
        ax.text(i + w / 2, c + 0.3, f"{c:.2f}%", ha="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "v14_tier_accumulation.png")
    plt.close(fig)


def fig_rwr_corpus():
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_title("Experiment D — Recent-Window Retraining (W = 10,000)", fontweight="bold", fontsize=16)
    _box(
        ax,
        0.5,
        4.5,
        4.5,
        2.0,
        "Experiment A corpus\nO ∪ entire adaptive history\nEasy+Medium dominate Hard phase",
        fc=RED,
        fs=11,
        weight="bold",
    )
    _box(
        ax,
        7.0,
        4.5,
        4.5,
        2.0,
        "Experiment D corpus\nO ∪ tail_W(A)\nW = 10,000 recent rows\nFull history kept for drift",
        fc=GREEN,
        fs=11,
        weight="bold",
    )
    _arrow(ax, 5.0, 5.5, 7.0, 5.5)
    _box(
        ax,
        2.0,
        1.2,
        8.0,
        2.2,
        "Result: validation ΔF1 still ≈ −0.0068 (0 promotions)\n"
        "Paired D−A candidate F1 ≈ 0 — RWR neutral on frozen gate",
        fc=ORANGE,
        fs=12,
        weight="bold",
    )
    fig.savefig(OUT / "v14_rwr_corpus.png")
    plt.close(fig)


def fig_stability_plasticity():
    fig, ax = plt.subplots(figsize=(10, 5.5))
    metrics = ["Validation ΔF1\n(promotion gate)", "Hard regime ΔF1\n(in-sample diagnostic)"]
    vals = [-0.0068, 0.0140]
    colors = [BAD, OK]
    bars = ax.bar(metrics, vals, color=colors, edgecolor=TEAL, linewidth=1.5)
    ax.axhline(0, color="#666", linewidth=1.5)
    ax.set_ylim(-0.02, 0.02)
    ax.set_ylabel("Mean ΔF1 (candidate − deployed)")
    ax.set_title(
        "Experiment D — stability vs plasticity (post-D analysis)",
        fontweight="bold",
        fontsize=14,
    )
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vals):
        y = v + 0.001 if v >= 0 else v - 0.002
        ax.text(
            b.get_x() + b.get_width() / 2,
            y,
            f"{v:+.4f}",
            ha="center",
            fontweight="bold",
            fontsize=12,
        )
    ax.text(
        0.5,
        -0.017,
        "Hard +0.014: 100% train/eval overlap — in-sample only",
        fontsize=10,
        color=BAD,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(OUT / "v14_stability_plasticity.png")
    plt.close(fig)


def fig_ddap_protocol():
    fig, ax = plt.subplots(figsize=(13, 7))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("Experiment E — DDAP temporal protocol", fontweight="bold", fontsize=16)
    boxes = [
        (0.4, 5.5, "Train on\nO ∪ tail_W(A)\nrows ≤ t"),
        (3.2, 5.5, "Freeze\ncandidate"),
        (6.0, 5.5, "Holdout\nrows t+1…t+H\nH = 500"),
        (8.8, 5.5, "Score both\non holdout\n(recent world)"),
        (11.0, 5.5, "Score both\non validation\n(hist. world)"),
    ]
    for x, y, t in boxes:
        _box(ax, x, y, 2.4, 1.6, t, fc=BLUE, fs=10, weight="bold")
    for i in range(4):
        _arrow(ax, 2.8 + 2.8 * i, 6.3, 3.2 + 2.8 * i, 6.3)
    _box(
        ax,
        2.5,
        2.5,
        8.0,
        2.0,
        "PROMOTE iff overlap = ∅ AND F1_recent_c > F1_recent_d\n"
        "AND F1_hist_c ≥ F1_hist_d − δ   (δ = 0.004945)",
        fc=GREEN,
        fs=12,
        weight="bold",
    )
    _arrow(ax, 6.5, 5.5, 6.5, 4.5)
    ax.text(
        6.5,
        0.8,
        "Leakage invariant: training ∩ holdout = ∅",
        ha="center",
        fontsize=11,
        fontweight="bold",
        color=TEAL,
    )
    fig.savefig(OUT / "v14_ddap_protocol.png")
    plt.close(fig)


def fig_experiment_e_outcomes():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    tiers = ["Easy", "Medium", "Hard"]
    promos = [0, 1, 8]
    colors = ["#B0BEC5", "#FFE082", "#E57373"]
    bars = axes[0].bar(tiers, promos, color=colors, edgecolor=TEAL, linewidth=1.5)
    axes[0].set_ylabel("Promotions")
    axes[0].set_title("E-dev promotions by tier (total = 9)", fontweight="bold")
    axes[0].set_ylim(0, 10)
    for b, v in zip(bars, promos):
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            v + 0.2,
            str(v),
            ha="center",
            fontweight="bold",
            fontsize=14,
        )
    axes[0].grid(axis="y", alpha=0.3)

    labels = ["Mean ΔRecent F1\n(all 57 evals)", "Mean ΔHist F1\n(all 57 evals)", "Mean ΔRecent F1\n(9 promoted)"]
    vals = [0.000565, 0.000088, 0.00411]
    bars2 = axes[1].bar(labels, vals, color=[GREEN, BLUE, OK], edgecolor=TEAL)
    axes[1].set_title("Dual-metric outcomes", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    for b, v in zip(bars2, vals):
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            v + 0.0001,
            f"{v:.5f}",
            ha="center",
            fontweight="bold",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(OUT / "v14_experiment_e_outcomes.png")
    plt.close(fig)


def main():
    fig_timeline()
    fig_ppaw_sanity()
    fig_exp_c_hard()
    fig_tier_accumulation()
    fig_rwr_corpus()
    fig_stability_plasticity()
    fig_ddap_protocol()
    fig_experiment_e_outcomes()
    print("Wrote figures to", OUT)


if __name__ == "__main__":
    main()
