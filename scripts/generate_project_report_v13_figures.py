"""Generate clear, readable figures for Project Report v13."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report-figures" / "v13"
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
    fig, ax = plt.subplots(figsize=(14, 7.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title(
        "Milestone Timeline since Project Report v12",
        fontweight="bold",
        fontsize=16,
        pad=12,
    )
    steps = [
        (0.3, 5.8, "Stream\ndifficulty\n+ E/M/H tiers", BLUE),
        (3.0, 5.8, "NB09 plan\n+ Experiment A\nfull run", GREEN),
        (5.7, 5.8, "Rejection\nanalysis\n336 / 336", ORANGE),
        (8.4, 5.8, "MAGG design\n+ implement\n(opt-in)", PURPLE),
        (11.1, 5.8, "Experiment B\ndev validate\n10k/tier", RED),
        (5.7, 2.2, "Experiment C\nroot cause\n+ PPAW maths", ORANGE),
    ]
    for x, y, t, fc in steps:
        _box(ax, x, y, 2.4, 1.8, t, fc=fc, fs=11, weight="bold")
    for i in range(4):
        _arrow(ax, 2.7 + 2.7 * i, 6.7, 3.0 + 2.7 * i, 6.7)
    _arrow(ax, 6.9, 5.8, 6.9, 4.1)
    ax.text(
        7.0,
        1.2,
        "Frozen throughout: FE v2 | XGBoost | PSI∧KS∧Perf | F1 promotion",
        ha="center",
        fontsize=12,
        fontweight="bold",
        color=TEAL,
    )
    fig.savefig(OUT / "v13_milestone_timeline.png")
    plt.close(fig)


def fig_exp_a_protocol():
    fig, ax = plt.subplots(figsize=(13.5, 7.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.set_title("Experiment A — Adaptive Cycle (MAGG off)", fontweight="bold", fontsize=16)
    boxes = [
        (0.4, 7.0, "Stream URL\nEasy→Med→Hard", BLUE),
        (3.2, 7.0, "Predict\nXGBoost v1.0", LIGHT),
        (6.0, 7.0, "Verify label\n+ adaptive append", GREEN),
        (8.8, 7.0, "Cadence every\n500 samples", ORANGE),
        (0.4, 4.2, "Drift?\nPSI ∧ KS ∧ Perf", PURPLE),
        (3.2, 4.2, "Retrain\norig ∪ all adaptive", RED),
        (6.0, 4.2, "Compare F1\ncand > curr?", ORANGE),
        (8.8, 4.2, "Reject 336×\nPromote 0×", RED),
    ]
    for x, y, t, fc in boxes:
        _box(ax, x, y, 2.4, 1.6, t, fc=fc, fs=11, weight="bold")
    for i in range(3):
        _arrow(ax, 2.8 + 2.8 * i, 7.8, 3.2 + 2.8 * i, 7.8)
    _arrow(ax, 10.0, 7.0, 10.0, 5.9)
    _arrow(ax, 10.0, 5.9, 1.6, 5.9)
    _arrow(ax, 1.6, 5.9, 1.6, 5.8)
    for i in range(3):
        _arrow(ax, 2.8 + 2.8 * i, 5.0, 3.2 + 2.8 * i, 5.0)
    ax.text(
        6.0,
        2.8,
        "Result: mean ΔF1 ≈ −0.00691 | candidate F1 ≈ 0.917 < deployed 0.924",
        ha="center",
        fontsize=12,
        fontweight="bold",
    )
    ax.text(
        6.0,
        1.8,
        "Train prior ~6.1% phish | Adaptive bag up to ~43% phish | Validation prior ~6.1%",
        ha="center",
        fontsize=11,
    )
    ax.text(
        6.0,
        0.9,
        "Original n ≈ 850,868 dominates unweighted union → dilution + prior shift",
        ha="center",
        fontsize=11,
    )
    fig.savefig(OUT / "v13_experiment_a_protocol.png")
    plt.close(fig)


def fig_rejection_margins():
    # Approximate histogram from known distribution
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    # left: margin bands
    ax = axes[0]
    labels = [">0.010", "0.007–0.010", "0.005–0.007", "near-tie", "positive"]
    vals = [3, 104, 229, 0, 0]
    colors = [BAD, "#EF6C00", "#F9A825", "#90A4AE", OK]
    ax.barh(labels[::-1], vals[::-1], color=colors[::-1], edgecolor=TEAL)
    ax.set_xlabel("Number of rejected candidates (n=336)")
    ax.set_title("Rejection margin bands (|ΔF1|)", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 3, i, str(v), va="center", fontsize=11, fontweight="bold")

    ax = axes[1]
    tiers = ["Easy", "Medium", "Hard"]
    df1 = [-0.00687, -0.00690, -0.00730]
    dprec = [-0.00727, -0.00704, -0.01503]
    x = np.arange(len(tiers))
    w = 0.35
    ax.bar(x - w / 2, df1, w, label="ΔF1", color="#1565C0", edgecolor=TEAL)
    ax.bar(x + w / 2, dprec, w, label="ΔPrecision", color="#C62828", edgecolor=TEAL)
    ax.axhline(0, color="#333", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(tiers)
    ax.set_ylabel("Candidate − Deployed")
    ax.set_title("Mean deltas by stream tier", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Experiment A — Why every candidate was rejected", fontweight="bold", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT / "v13_rejection_analysis.png")
    plt.close(fig)


def fig_magg():
    fig, ax = plt.subplots(figsize=(13.5, 7.0))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title(
        "Minimum Adaptive Growth Gate (MAGG) — Experiment B factor",
        fontweight="bold",
        fontsize=16,
    )
    _box(ax, 0.4, 5.8, 2.6, 1.6, "Drift detected?\nPSI ∧ KS ∧ Perf", PURPLE, fs=11, weight="bold")
    _box(ax, 3.6, 5.8, 2.8, 1.6, "MAGG check\ngrowth ≥ G=2000\nsince last retrain?", ORANGE, fs=11, weight="bold")
    _box(ax, 7.0, 6.5, 2.4, 1.2, "PASS → Retrain\nXGBoost", GREEN, fs=11, weight="bold")
    _box(ax, 7.0, 4.6, 2.4, 1.2, "FAIL → Suppress\nkeep logging", RED, fs=11, weight="bold")
    _box(ax, 9.8, 5.5, 1.8, 1.4, "Compare F1\npromote?", BLUE, fs=11, weight="bold")
    _arrow(ax, 3.0, 6.6, 3.6, 6.6)
    _arrow(ax, 6.4, 6.8, 7.0, 7.0)
    _arrow(ax, 6.4, 6.2, 7.0, 5.3)
    _arrow(ax, 9.4, 7.1, 9.8, 6.4)
    ax.text(
        6.0,
        3.2,
        "Defaults: ENABLE_MAGG=False (Experiment A identical)\n"
        "Exp B dev (10k/tier): 60 cycles | 58 drift | 15 retrains | 43 suppressions (~74%)",
        ha="center",
        fontsize=12,
        fontweight="bold",
    )
    ax.text(
        6.0,
        1.6,
        "Does NOT change FE v2, XGBoost recipe, drift thresholds, or F1 promotion rule",
        ha="center",
        fontsize=11,
        color=TEAL,
    )
    fig.savefig(OUT / "v13_magg_gate.png")
    plt.close(fig)


def fig_exp_b_stats():
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
    ax = axes[0]
    labels = ["Retrain\ntriggered", "Suppressed\nby MAGG", "No drift"]
    vals = [15, 43, 2]
    colors = ["#2E7D32", "#C62828", "#90A4AE"]
    ax.pie(vals, labels=labels, colors=colors, autopct="%1.0f%%", startangle=90, textprops={"fontsize": 11})
    ax.set_title("Experiment B dev — cycle outcomes (n=60)", fontweight="bold")

    ax = axes[1]
    tiers = ["Easy", "Medium", "Hard"]
    retrain = [5, 5, 5]
    supp = [15, 15, 13]
    x = np.arange(3)
    ax.bar(x, retrain, label="Retrains", color="#2E7D32", edgecolor=TEAL)
    ax.bar(x, supp, bottom=retrain, label="Suppressions", color="#EF9A9A", edgecolor=TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels(tiers)
    ax.set_ylabel("Drift-positive cycle counts")
    ax.set_title("Per-tier MAGG actuation", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "v13_experiment_b_dev_stats.png")
    plt.close(fig)


def fig_ppaw_equations():
    fig, ax = plt.subplots(figsize=(13.5, 8.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title(
        "Experiment C Design — Prior-Preserving Adaptive Weighting (PPAW)",
        fontweight="bold",
        fontsize=16,
    )
    _box(
        ax,
        0.4,
        7.6,
        9.2,
        1.8,
        "Membership unchanged:  D = Original ∪ All adaptive\n"
        "Weight only:  w_i = λ_{group(i)} · μ_{class(i)}   then normalize to mean 1",
        fc=BLUE,
        fs=12,
        weight="bold",
    )
    _box(
        ax,
        0.4,
        5.2,
        4.4,
        2.0,
        "Constraint C1 — Prior\n"
        "Σ w·1[y=1] / Σ w  =  π* ≈ 0.06125\n"
        "(validation phishing rate)",
        fc=GREEN,
        fs=11,
        weight="bold",
    )
    _box(
        ax,
        5.2,
        5.2,
        4.4,
        2.0,
        "Constraint C2 — Anti-dilution\n"
        "Σ_{adaptive} w / Σ w  =  ρ* = 0.15\n"
        "(adaptive weight share)",
        fc=ORANGE,
        fs=11,
        weight="bold",
    )
    _box(
        ax,
        0.4,
        2.8,
        9.2,
        2.0,
        "Solve (λ_O=1, μ_−=1):\n"
        "μ(λ) = r* (n_O− + λ n_A−) / (n_O+ + λ n_A+)\n"
        "choose λ* so adaptive share = ρ*, then μ* = μ(λ*)",
        fc=PURPLE,
        fs=12,
        weight="bold",
    )
    ax.text(
        5.0,
        1.6,
        "Why not adaptive-only upweight? It raises phishing prior further — Exp A showed that hurts ΔF1.",
        ha="center",
        fontsize=11,
    )
    ax.text(
        5.0,
        0.8,
        "Frozen: FE v2 | XGBoost hyperparams | F1 promotion | Drift rule",
        ha="center",
        fontsize=11,
        fontweight="bold",
        color=TEAL,
    )
    fig.savefig(OUT / "v13_ppaw_design.png")
    plt.close(fig)


def fig_root_cause():
    fig, ax = plt.subplots(figsize=(13.5, 6.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_title("Root cause chain (Experiment A → Experiment C)", fontweight="bold", fontsize=16)
    chain = [
        (0.3, 4.5, "Adaptive bag\nphish 20–85%\nmixed tiers", ORANGE),
        (3.1, 4.5, "Unweighted ∪\nwith original\n~6% phish, 851k", RED),
        (5.9, 4.5, "XGBoost fit\nwrong effective\nprior + diluted A", PURPLE),
        (8.7, 4.5, "Val F1 ~0.917\n< deploy 0.924\nreject always", RED),
    ]
    for x, y, t, fc in chain:
        _box(ax, x, y, 2.5, 1.8, t, fc=fc, fs=11, weight="bold")
    for i in range(3):
        _arrow(ax, 2.8 + 2.8 * i, 5.4, 3.1 + 2.8 * i, 5.4)
    _box(
        ax,
        2.5,
        1.5,
        7.0,
        1.8,
        "Experiment C proposal: PPAW\n"
        "Keep all rows; set sample_weight to hit π* and ρ*\n"
        "Highest-probability path to a promotable candidate",
        fc=GREEN,
        fs=12,
        weight="bold",
    )
    fig.savefig(OUT / "v13_root_cause_chain.png")
    plt.close(fig)


def fig_prevalence():
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    names = ["Original\ntrain", "Validation", "Easy\nstream", "Medium\nstream", "Hard\nstream", "Adaptive\ncumulative"]
    vals = [0.0613, 0.0613, 0.1976, 0.2348, 0.8520, 0.4281]
    colors = ["#90CAF9", "#90CAF9", "#FFE082", "#FFB74D", "#E57373", "#AB47BC"]
    bars = ax.bar(names, vals, color=colors, edgecolor=TEAL, linewidth=1.5)
    ax.axhline(0.0613, color=OK, linestyle="--", linewidth=2, label="Promotion-world prior ≈ 6.13%")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Phishing prevalence")
    ax.set_title("Class-prior mismatch motivating PPAW", fontweight="bold", fontsize=15)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.1%}", ha="center", fontweight="bold", fontsize=11)
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "v13_prior_mismatch.png")
    plt.close(fig)


def main():
    fig_timeline()
    fig_exp_a_protocol()
    fig_rejection_margins()
    fig_magg()
    fig_exp_b_stats()
    fig_ppaw_equations()
    fig_root_cause()
    fig_prevalence()
    print("Wrote figures to", OUT)


if __name__ == "__main__":
    main()
